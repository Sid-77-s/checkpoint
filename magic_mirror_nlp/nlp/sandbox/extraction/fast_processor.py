import logging
import re
import time
import threading
import queue

logger = logging.getLogger(__name__)

_STEEL_BALL_ALIASES = (
    "show me the steel ball",
    "summon the steel ball",
    "spin the steel ball",
    "green steel ball",
    "the steel ball",
    "steel ball run",
    "steel ball",
    "gyro zeppeli",
    "gyro",
    "jojo",
    "jo jo",
    "j-o",
    "joe joe",
)
_STEEL_BALL_CONTROL_ALIASES = frozenset({
    "steel ball", "green steel ball", "steel ball run",
    "gyro", "gyro zeppeli", "jojo", "jo jo", "j-o", "joe joe",
})
_TRIGGER_LEAD_PREFIX = re.compile(
    r"^(?:hey|imagine|show me|activate|summon|spawn|start|spin|create|generate|draw|make)\s+",
    re.IGNORECASE,
)


def normalize_trigger_text(text: str) -> str:
    """Normalize whitespace and punctuation while preserving internal hyphens (e.g. J-O)."""
    cleaned = re.sub(r"[^\w\s-]", " ", text.casefold())
    cleaned = re.sub(r"\s*-\s*", "-", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def match_steel_ball_trigger(text: str) -> tuple[str, str] | None:
    """Return (normalized_text, matched_alias) when text is an explicit Steel Ball trigger."""
    norm = normalize_trigger_text(text)
    if not norm:
        return None
    for alias in _STEEL_BALL_ALIASES:
        if norm == alias:
            return norm, alias
    stripped = _TRIGGER_LEAD_PREFIX.sub("", norm, count=1).strip()
    if stripped != norm:
        for alias in _STEEL_BALL_ALIASES:
            if stripped == alias:
                return norm, alias
    return None


_FILLER_PREFIX_RE = re.compile(
    r"^(?:(?:now|please|okay|ok|hey|well|so|just|alright|let's|lets|can you|could you|would you)(?:[,.:!?]+)?\s+)+",
    re.IGNORECASE,
)
_QUESTION_PREFIX_RE = re.compile(r"^(?:can you|could you|would you)\b", re.IGNORECASE)
_DISALLOWED_TOKEN_RE = re.compile(
    r"\b(it|this|that|these|those|not|don't|do not|but|and|or|then|left|right|above|below|beside|behind|between)\b",
    re.IGNORECASE,
)
_FOLLOWUP_DISALLOWED_RE = re.compile(
    r"\b(not|don't|do not|but|and|or|then|maybe)\b|,",
    re.IGNORECASE,
)
_FAST_COMMAND = re.compile(
    r"^(?:(imagine|show me|visualize|display|render|bring up|give me|create|summon|generate|draw|make|show)|(?P<action>update|change|move|put|place|animate|remove|delete|hide))\s+"
    r"(?:(?:a|an|the)\s+)?(?P<body>.+?)[.!?]?$", re.IGNORECASE
)
_EXISTENTIAL_ANCHOR_RE = re.compile(
    r"^(?:there is|there's|i have)\s+(?:(?:a|an|the)\s+)?(?P<body>.+?)\s+"
    r"(?P<anchor>on my left hand|on my right hand|on my left palm|on my right palm|"
    r"onto my left hand|onto my right hand|on my hand|on my palm|on hand|onto my hand|"
    r"on my head|on the head|on my desk|on the desk|on the table|on a desk|on a table|"
    r"onto the table|onto my desk|in front of me)[.!?]?$",
    re.IGNORECASE,
)
_EXPLICIT_ANIM_RE = re.compile(
    r"^(?P<anim>rotate|spin|orbit|bounce|fall|hover|pulse|swing|shake|flip)\s+(?:(?:a|an|the)\s+)?(?P<body>.+?)[.!?]?$",
    re.IGNORECASE,
)
_MAKE_ANIM_RE = re.compile(
    r"^make\s+(?:(?:a|an|the)\s+)?(?P<body>.+?)\s+(?P<anim>rotate|spin|orbit|bounce|fall|hover|pulse|swing|shake|flip|run|stand|stop)[.!?]?$",
    re.IGNORECASE,
)
_COLOR_UPDATE_RE = re.compile(
    r"^(?:change|update|make|turn)\s+(?:(?:a|an|the)\s+)?(?P<body>.+?)\s+(?:to\s+)?"
    r"(?P<color>red|blue|green|yellow|black|white|orange|purple|pink|brown|gray|grey)[.!?]?$",
    re.IGNORECASE,
)
_ANIM_MAP = {
    "rotate": "rotating",
    "spin": "spinning",
    "orbit": "orbiting",
    "bounce": "bouncing",
    "fall": "falling",
    "hover": "hovering",
    "pulse": "pulsing",
    "swing": "swinging",
    "shake": "shaking",
    "flip": "flipping",
    "run": "running",
    "stand": "standing",
    "stop": "stop",
    "pause": "pause",
    "resume": "resume",
}
_COLORS = {"red", "blue", "green", "yellow", "black", "white", "orange", "purple", "pink", "brown", "gray", "grey"}
_COMPOUND_COLOR_CONCEPTS = frozenset({
    "black hole",
    "red blood cell",
    "white blood cell",
    "white dwarf",
    "red giant",
})
_ANCHORS = {
    "on my left hand": "hand",
    "on my right hand": "hand",
    "onto my left hand": "hand",
    "onto my right hand": "hand",
    "on my left palm": "hand",
    "on my right palm": "hand",
    "on my hand": "hand",
    "on my palm": "hand",
    "on hand": "hand",
    "onto my hand": "hand",
    "on my head": "head",
    "on the head": "head",
    "on the desk": "desk",
    "on the table": "desk",
    "on my desk": "desk",
    "on a desk": "desk",
    "on a table": "desk",
    "onto the table": "desk",
    "onto my desk": "desk",
    "in front of me": "person",
    "over there": "pointer",
    "over here": "pointer",
    "right there": "pointer",
    "right here": "pointer",
    "there": "pointer",
    "here": "pointer",
}
_SORTED_ANCHORS = sorted(_ANCHORS.items(), key=lambda item: len(item[0]), reverse=True)
_ANCHOR_OPTION_RE = "|".join(re.escape(k) for k, _ in _SORTED_ANCHORS)
_FOLLOWUP_ANCHORS = {
    **_ANCHORS,
    "back there": "pointer",
    "where i'm pointing": "pointer",
    "where i am pointing": "pointer",
    "to pointer": "pointer",
    "at pointer": "pointer",
    "to the pointer": "pointer",
    "at the pointer": "pointer",
}
_SORTED_FOLLOWUP_ANCHORS = sorted(_FOLLOWUP_ANCHORS.items(), key=lambda item: len(item[0]), reverse=True)
_FOLLOWUP_ANCHOR_OPTION_RE = "|".join(re.escape(k) for k, _ in _SORTED_FOLLOWUP_ANCHORS)
_FOLLOWUP_ANIM_MAKE_RE = re.compile(
    r"^make\s+(?P<ref>it|this|that)\s+(?P<anim>rotate|spin|orbit|bounce|fall|hover|pulse|swing|shake|flip|run|stand|stop)"
    r"(?:\s+(?P<mod>faster|slower))?$",
    re.IGNORECASE,
)
_FOLLOWUP_ANIM_ANIMATE_RE = re.compile(
    r"^animate\s+(?P<ref>it|this|that)\s+to\s+(?P<anim>rotate|spin|orbit|bounce|fall|hover|pulse|swing|shake|flip|run|stand|stop|pause|resume)$",
    re.IGNORECASE,
)
_FOLLOWUP_ANIM_VERB_RE = re.compile(
    r"^(?P<anim>rotate|spin|orbit|bounce|fall|hover|pulse|swing|shake|flip|stop|pause|resume)\s+(?P<ref>it|this|that)$",
    re.IGNORECASE,
)
_FOLLOWUP_ANIM_CONTROL_RE = re.compile(
    r"^(?P<anim>stop|pause|resume)(?:\s+(?:the\s+)?(?:animation|animating))?$",
    re.IGNORECASE,
)
_FOLLOWUP_COLOR_RE = re.compile(
    r"^(?:make|turn|color|change|update)\s+(?P<ref>it|this|that)\s+(?:to\s+)?"
    r"(?P<color>red|blue|green|yellow|black|white|orange|purple|pink|brown|gray|grey)$",
    re.IGNORECASE,
)
_FOLLOWUP_MOVE_RE = re.compile(
    rf"^(?:move|put|place)\s+(?P<ref>it|this|that)\s+(?P<anchor>{_FOLLOWUP_ANCHOR_OPTION_RE})$",
    re.IGNORECASE,
)
_FOLLOWUP_REMOVE_RE = re.compile(
    r"^(?:remove|delete|hide)\s+(?P<ref>it|this|that)$",
    re.IGNORECASE,
)


def _strip_fillers(text_clean: str) -> tuple[str, bool]:
    """Strip optional leading conversational fillers; return (stripped, is_polite_question)."""
    is_polite = False
    work = text_clean
    while True:
        m = _FILLER_PREFIX_RE.match(work)
        if not m:
            break
        prefix = m.group(0)
        if _QUESTION_PREFIX_RE.search(prefix):
            is_polite = True
        work = work[m.end():].strip()
    if work.endswith("?"):
        work = work.rstrip("?").strip()
    return work, is_polite


def _extract_anchor(body: str) -> tuple[str, str | None]:
    for phrase, value in _SORTED_ANCHORS:
        suffix = " " + phrase
        if body.endswith(suffix):
            return body[:-len(suffix)].strip(), value
    return body, None


def _build_nlp_payload(
    text_clean: str,
    intent: str,
    concept: str,
    *,
    entity_id: str | None = None,
    status: str = "new_explicit",
    relationships: list[dict] | None = None,
    explicit_info: list[str] | None = None,
    coreferences: list[dict] | None = None,
) -> dict:
    eid = entity_id or concept.replace(" ", "_")
    return {
        "timestamp": time.time(),
        "is_partial": False,
        "text_segment": text_clean,
        "speaker_activity": [{"intent": intent, "confidence": 1.0}],
        "semantic_graph": {
            "entities": [{"id": eid, "name": concept, "class": "object", "status": status}],
            "relationships": relationships or [],
            "quantities": [],
        },
        "explicit_information": explicit_info or [],
        "inferred_information": [],
        "coreference_resolutions": coreferences or [],
        "explanation_state": {
            "current_topic": concept,
            "active_concept": concept,
            "recent_entities": [concept],
        },
    }


def parse_simple_command(text):
    """Parse single-object, literal commands at sub-millisecond speeds; return None when uncertain."""
    text_clean = text.strip()
    if not text_clean:
        return None
    if match_steel_ball_trigger(text_clean) is not None:
        return _build_nlp_payload(
            text_clean,
            "demonstrating",
            "steel ball",
            relationships=[
                {"subject": "steel ball", "predicate": "anchored_on", "object": "hand", "type": "spatial", "confidence": 1.0},
                {"subject": "steel ball", "predicate": "animation", "object": "spin", "type": "action", "confidence": 1.0},
            ],
            explicit_info=["steel ball anchored on hand", "steel ball spin"],
        )
    work_text, _ = _strip_fillers(text_clean)
    if not work_text:
        return None

    # Allow 'left'/'right' only inside explicit supported hand/palm anchors, never as standalone directions.
    guard_text = re.sub(r"\bon(?:to)? my (?:left|right) (?:hand|palm)\b", "on my hand", work_text, flags=re.IGNORECASE)
    if _DISALLOWED_TOKEN_RE.search(guard_text):
        return None

    anchor = None
    action_detail = None
    explicit_color = None

    m_exist = _EXISTENTIAL_ANCHOR_RE.fullmatch(work_text)
    m_color = _COLOR_UPDATE_RE.fullmatch(work_text) if not m_exist else None
    m_make_anim = _MAKE_ANIM_RE.fullmatch(work_text) if not (m_exist or m_color) else None
    m_imp_anim = _EXPLICIT_ANIM_RE.fullmatch(work_text) if not (m_exist or m_color or m_make_anim) else None
    match = _FAST_COMMAND.fullmatch(work_text) if not (m_exist or m_color or m_make_anim or m_imp_anim) else None

    if m_exist:
        verb = "show me"
        body = m_exist.group("body").strip().lower()
        anchor = _ANCHORS[m_exist.group("anchor").strip().lower()]
    elif m_color:
        verb = "update_color"
        body = m_color.group("body").strip().lower()
        explicit_color = m_color.group("color").strip().lower()
    elif m_make_anim:
        verb = "animate"
        body = m_make_anim.group("body").strip().lower()
        action_detail = _ANIM_MAP[m_make_anim.group("anim").strip().lower()]
    elif m_imp_anim:
        verb = "animate"
        body = m_imp_anim.group("body").strip().lower()
        action_detail = _ANIM_MAP[m_imp_anim.group("anim").strip().lower()]
    elif match:
        lead = match.group(1)
        action = match.group("action") or "create"
        body = match.group("body").strip().lower()
        verb = (lead or action).lower()
    else:
        # Check conversational formulations like 'explain how a volcano works' or 'structure of an oxygen atom'
        m2 = re.match(
            r"^(?:explain how (?:a|an|the)?\s*(?P<exp>.+?)\s*works|show (?:me )?(?:the )?structure of (?:a|an|the )?(?P<struct>.+?))[.!?]?$",
            work_text,
            re.IGNORECASE,
        )
        if m2:
            body = (m2.group("exp") or m2.group("struct")).strip().lower()
            verb = "explain" if m2.group("exp") else "show me"
        else:
            return None

    if verb in {"update", "change"}:
        return None
    if verb == "animate" and action_detail is None:
        for anim_verb, anim_value in _ANIM_MAP.items():
            phrase = f" to {anim_verb}"
            if body.endswith(phrase):
                body, action_detail = body[:-len(phrase)].strip(), anim_value
                break
        if action_detail is None:
            return None

    if anchor is None:
        body, anchor = _extract_anchor(body)
    if verb in {"move", "put", "place"} and anchor is None:
        return None

    # Strip prefixes like "the structure of" or "structure of"
    body = re.sub(r"^(?:the\s+)?(?:structure|shape|model|diagram)\s+of\s+(?:an?|the\s+)?", "", body, flags=re.I).strip()

    words = body.split()
    is_compound_color_concept = (explicit_color is None) and (body in _COMPOUND_COLOR_CONCEPTS)
    modifier = explicit_color or (None if is_compound_color_concept else (words[0] if words and words[0] in _COLORS else None))
    concept_words = words if (explicit_color or is_compound_color_concept) else (words[1:] if modifier else words)
    if not concept_words or len(concept_words) > 4 or (not is_compound_color_concept and any(w in _COLORS for w in concept_words)):
        return None
    concept = " ".join(concept_words)
    if concept in _STEEL_BALL_CONTROL_ALIASES or (modifier == "green" and concept == "steel ball"):
        concept = "steel ball"
        modifier = None
    elif not re.fullmatch(r"[a-z0-9]+(?: [a-z0-9]+){0,3}", concept):
        return None

    if verb in {"imagine", "show me", "visualize", "display", "render", "bring up", "give me", "create", "summon", "generate", "draw", "make", "show"}:
        intent = "demonstrating"
    elif verb == "explain":
        intent = "explaining"
    elif verb in {"remove", "delete", "hide", "move", "put", "place", "animate", "update_color"}:
        intent = "instructing"
    else:
        return None

    relationships = []
    if modifier:
        relationships.append({"subject": concept, "predicate": "color", "object": modifier, "type": "property", "confidence": 1.0})
    if anchor:
        relationships.append({"subject": concept, "predicate": "anchored_on", "object": anchor, "type": "spatial", "confidence": 1.0})
    if action_detail:
        relationships.append({"subject": concept, "predicate": "animation", "object": action_detail, "type": "action", "confidence": 1.0})

    explicit_info = (
        ([f"{concept} color {modifier}"] if modifier else [])
        + ([f"{concept} anchored on {anchor}"] if anchor else [])
        + ([f"{concept} {action_detail}"] if action_detail else [])
    )
    return _build_nlp_payload(
        text_clean,
        intent,
        concept,
        relationships=relationships,
        explicit_info=explicit_info,
    )


class FastProcessor:
    """
    Low-latency coordinator between ASR and the local Qwen extractor.
    Partial transcripts go to the UI.
    Literal supported commands and tracked follow-ups are emitted directly; all other finals go to Qwen.
    """

    def __init__(self):
        self.is_running = False
        self.thread = None
        self.active_concept: str | None = None
        self.active_entity_id: str | None = None
        self._state_lock = threading.Lock()
        self._last_jojo_at: float = 0.0

    def parse_command(self, text: str) -> dict | None:
        """Stateful deterministic command parser with sub-ms follow-up resolution."""
        text_clean = text.strip()
        if not text_clean:
            return None

        state = parse_simple_command(text_clean)
        with self._state_lock:
            if state is not None:
                work_text, _ = _strip_fillers(text_clean)
                if re.match(r"^(?:remove|delete|hide)\b", work_text, re.IGNORECASE):
                    self.active_concept = None
                    self.active_entity_id = None
                else:
                    ent = state["semantic_graph"]["entities"][0]
                    self.active_entity_id = ent["id"]
                    self.active_concept = ent["name"]
                return state

            if not self.active_concept or not self.active_entity_id:
                return None

            work_text, _ = _strip_fillers(text_clean)
            work_text = re.sub(r"[.!?]+$", "", work_text).strip()
            if not work_text or _FOLLOWUP_DISALLOWED_RE.search(work_text):
                return None

            concept = self.active_concept
            entity_id = self.active_entity_id

            m_anim = (
                _FOLLOWUP_ANIM_MAKE_RE.fullmatch(work_text)
                or _FOLLOWUP_ANIM_ANIMATE_RE.fullmatch(work_text)
                or _FOLLOWUP_ANIM_VERB_RE.fullmatch(work_text)
                or _FOLLOWUP_ANIM_CONTROL_RE.fullmatch(work_text)
            )
            if m_anim:
                anim_word = m_anim.group("anim").lower()
                anim_val = _ANIM_MAP[anim_word]
                ref = m_anim.groupdict().get("ref") or "it"
                return _build_nlp_payload(
                    text_clean,
                    "instructing",
                    concept,
                    entity_id=entity_id,
                    status="existing_explicit",
                    relationships=[{
                        "subject": entity_id,
                        "predicate": "animation",
                        "object": anim_val,
                        "type": "action",
                        "confidence": 1.0,
                    }],
                    explicit_info=[f"{concept} {anim_val}"],
                    coreferences=[{"text_reference": ref.lower(), "resolved_entity": entity_id}],
                )

            m_color = _FOLLOWUP_COLOR_RE.fullmatch(work_text)
            if m_color:
                color = m_color.group("color").lower()
                ref = m_color.group("ref").lower()
                return _build_nlp_payload(
                    text_clean,
                    "instructing",
                    concept,
                    entity_id=entity_id,
                    status="existing_explicit",
                    relationships=[{
                        "subject": entity_id,
                        "predicate": "color",
                        "object": color,
                        "type": "property",
                        "confidence": 1.0,
                    }],
                    explicit_info=[f"{concept} color {color}"],
                    coreferences=[{"text_reference": ref, "resolved_entity": entity_id}],
                )

            m_move = _FOLLOWUP_MOVE_RE.fullmatch(work_text)
            if m_move:
                anchor = _FOLLOWUP_ANCHORS[m_move.group("anchor").lower()]
                ref = m_move.group("ref").lower()
                return _build_nlp_payload(
                    text_clean,
                    "instructing",
                    concept,
                    entity_id=entity_id,
                    status="existing_explicit",
                    relationships=[{
                        "subject": entity_id,
                        "predicate": "anchored_on",
                        "object": anchor,
                        "type": "spatial",
                        "confidence": 1.0,
                    }],
                    explicit_info=[f"{concept} anchored on {anchor}"],
                    coreferences=[{"text_reference": ref, "resolved_entity": entity_id}],
                )

            m_remove = _FOLLOWUP_REMOVE_RE.fullmatch(work_text)
            if m_remove:
                ref = m_remove.group("ref").lower()
                self.active_concept = None
                self.active_entity_id = None
                return _build_nlp_payload(
                    text_clean,
                    "instructing",
                    concept,
                    entity_id=entity_id,
                    status="existing_explicit",
                    coreferences=[{"text_reference": ref, "resolved_entity": entity_id}],
                )

            return None

    def start_processing(self, text_queue: queue.Queue, nlp_queue: queue.Queue, ui_queue: queue.Queue):
        if self.is_running:
            return

        self.is_running = True
        self.thread = threading.Thread(
            target=self._process_loop,
            args=(text_queue, nlp_queue, ui_queue),
            daemon=True
        )
        self.thread.start()
        print("Fast Processor started.")

    def stop_processing(self):
        self.is_running = False
        if self.thread:
            self.thread.join()
        print("Fast Processor stopped.")

    def _process_loop(self, text_queue: queue.Queue, nlp_queue: queue.Queue, ui_queue: queue.Queue):
        while self.is_running:
            try:
                update = text_queue.get(timeout=0.1)
                text = update.get("text", "").strip()
                is_partial = update.get("is_partial", True)

                if not text:
                    continue

                if is_partial:
                    ui_queue.put({
                        "type": "transcript_update",
                        "text": text,
                        "is_partial": True
                    })
                else:
                    correlation_id = update.get("correlation_id")
                    finalized_ns = update.get("finalized_ns")
                    ui_queue.put({
                        "type": "transcript_update",
                        "text": text,
                        "is_partial": False
                    })
                    started_ns = time.perf_counter_ns()
                    fast_state = self.parse_command(text)
                    parse_ms = (time.perf_counter_ns() - started_ns) / 1_000_000
                    if fast_state:
                        trigger_match = match_steel_ball_trigger(text)
                        if trigger_match is not None:
                            norm_text, matched_alias = trigger_match
                            now_mono = time.monotonic()
                            if self._last_jojo_at > 0.0 and (now_mono - self._last_jojo_at) < 2.5:
                                msg = (
                                    f"[FAST] Duplicate Steel Ball trigger suppressed: "
                                    f"raw={text!r} normalized={norm_text!r} alias={matched_alias!r}"
                                )
                                logger.info(msg)
                                print(msg)
                                continue
                            self._last_jojo_at = now_mono
                            msg = (
                                f"[FAST] Steel Ball activated: "
                                f"raw={text!r} normalized={norm_text!r} alias={matched_alias!r}"
                            )
                            logger.info(msg)
                            print(msg)
                        fast_state["timestamp"] = update.get("timestamp", fast_state["timestamp"])
                        ui_queue.put({"type": "nlp_update", "state": fast_state,
                                      "correlation_id": correlation_id, "parser": "deterministic",
                                      "parser_ms": parse_ms, "finalized_ns": finalized_ns})
                        print(f"[FAST] Deterministic command ({parse_ms:.3f} ms): {text!r}")
                    else:
                        nlp_queue.put({"text": text, "correlation_id": correlation_id,
                                       "finalized_ns": finalized_ns, "enqueued_ns": time.perf_counter_ns()})
                        print(f"[FAST→QWEN] Final utterance queued: {text!r}")

            except queue.Empty:
                continue
            except Exception as e:
                print(f"[FAST_PROCESSOR_ERROR] {e}")
