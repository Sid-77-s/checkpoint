import copy
import time
import json
import threading
import queue
import os
import re
import ollama

try:
    import spacy
    spacy_nlp = spacy.load("en_core_web_sm")
except ImportError:
    spacy_nlp = None

import sandbox.config as _sb_config
from sandbox.extraction.base_extractor import BaseExtractor
from sandbox.config import DEFAULT_OLLAMA_MODEL, SCHEMA_PATH, RUNTIME_OUTPUTS_DIR, SANDBOX_OUTPUTS_DIR

_ORIG_RUNTIME_OUTPUTS_DIR = RUNTIME_OUTPUTS_DIR
_ORIG_SANDBOX_OUTPUTS_DIR = SANDBOX_OUTPUTS_DIR

class QwenExtractor(BaseExtractor):
    def __init__(self, model_name: str = DEFAULT_OLLAMA_MODEL):
        self.model_name = model_name
        self.is_running = False
        self.thread = None
        self.last_metrics = {}
        
        # Keep track of the current full state (lock + epoch guard against stale async writes)
        self._state_lock = threading.RLock()
        self._state_epoch: int = 0
        self.current_state = {}
        
        # Load schema definition to guide extraction
        try:
            with open(SCHEMA_PATH, 'r', encoding='utf-8') as f:
                self.schema_dict = json.load(f)
        except Exception as e:
            print(f"Warning: could not load schema from {SCHEMA_PATH}: {e}")
            self.schema_dict = {}

        self.system_instruction = """Extract only the meaning of CURRENT TEXT. Use PREVIOUS CONTEXT to resolve pronouns and updates. Return compact JSON only, with this structure:
{"speaker_activity":[{"intent":"explaining","confidence":0.9}],"semantic_graph":{"entities":[{"id":"apple","name":"apple","class":"object","status":"new_explicit"}],"relationships":[],"quantities":[]},"explicit_information":[],"inferred_information":[],"coreference_resolutions":[],"explanation_state":{"current_topic":"","active_concept":"","recent_entities":[]}}
Use the schema's allowed intent/status/relationship values. Provide 1 to 2 speaker_activity entries max; do not repeat intents. Include all required entity IDs and required relationship fields. Preserve object concepts separately from modifiers (e.g. apple is the entity; apple --color--> red), spatial anchors, relationships, quantities, and coreference. Resolve it/this/that from context, and put the spoken pronoun in text_reference. For an explicit update, replace the prior value of the changed property or location; do not repeat stale values. Mark corrections as correcting. Do not invent facts. Keep names and output concise; include only useful visualization inferences. Do not add fields or prose.

Intent Guidelines & Few-Shot Examples:
1. "defining" vs "describing" vs "explaining":
- "A black hole is a region of spacetime..." -> defining (states what an entity is or gives a formal definition).
- "The surface of Mars is rocky with canyons." -> describing (characterizes physical traits, appearance, or visual properties).
- "Water freezes when the temperature drops." -> explaining (describes mechanism, cause/effect, or scientific process).
2. "casual" vs "questioning":
- "Hey, can you grab me a cup of coffee?" -> casual (side remark, conversational request, unrelated to visualization topic).
- "What happens to the energy if the system is closed?" -> questioning (an inquiry or question about the concept)."""

    def _refine_intent(self, intent: str, text: str) -> str:
        """
        Refines broader intents (explaining, describing) to specific categories
        when clear, unambiguous lexical cues exist in the spoken text.
        Guards against false positives (e.g. 'the first atom' vs 'first, ...').
        """
        lower = text.strip().lower()
        
        # Self-correction signals
        if re.search(r'\b(actually|no wait|wait no|i meant|correction)\b', lower):
            return "correcting"
            
        # Example signals
        if re.search(r'\b(for instance|for example|consider a|take the case of)\b', lower):
            return "giving_example"
            
        # Cause / Effect signals (e.g. "Water freezes when temperature drops...")
        if re.search(r'\b(as a result|causes|leads to|due to this|which creates)\b', lower):
            return "cause_effect"
        if re.search(r'\bwhen\b', lower) and re.search(r'\b(drops|falls|rises|increases|decreases|cools|heats|boils|melts|freezes)\b', lower):
            return "cause_effect"
            
        # Process sequencing signals (strictly requiring sequence markers, not ordinal adjectives like 'the first atom')
        if re.search(r'\b(first|second|third|finally|step 1|step 2|firstly)\s*,', lower) or (lower.startswith("first ") and " then " in lower):
            return "process_sequencing"
            
        # Comparison signals
        if re.search(r'\b(unlike|in contrast to|compared to|whereas)\b', lower):
            return "comparing"
            
        # Analogy / Metaphor signals
        if re.search(r'\b(think of|analogous to)\b', lower) and re.search(r'\b(as|like)\b', lower):
            return "analogy"
            
        # Demonstrating / Spatial signals
        if re.search(r'\b(look right here|on my palm|in this hand|watch what happens)\b', lower):
            return "demonstrating"
            
        # Hypothetical signals
        if re.search(r'\b(suppose we|what if|hypothetically|if we were to)\b', lower):
            return "hypothetical"
            
        # Check polite casual/instruction requests before treating ? as a questioning intent
        is_polite_request = bool(re.search(r'\b(can you|could you|hey, can you|would you mind|please)\b', lower))
        has_action_verb = bool(re.search(r'\b(grab|bring|pass|get|hand|pick up|give me)\b', lower))
        if is_polite_request and has_action_verb:
            return "casual"
            
        # Instruction signals (imperatives, directions, manipulation commands)
        is_instructing = False
        if spacy_nlp is not None and text.strip():
            doc = spacy_nlp(text)
            if len(doc) > 0:
                first_token = doc[0]
                if first_token.tag_ == "VB" and first_token.lower_ not in ("suppose", "think", "look", "watch"):
                    has_subj = any(token.dep_ in ("nsubj", "nsubjpass") for token in doc)
                    if not has_subj:
                        is_instructing = True
                    
        instruction_patterns = r'\b(take this|place the|place it|put the|connect the|rotate the|set the|attach the)\b'
        if re.search(instruction_patterns, lower) or is_instructing:
            return "instructing"

        # Question signals
        if lower.endswith("?") or re.match(r'^(what is|why does|how does|can you|where is)\b', lower):
            return "questioning"
            
        # Defining signals (e.g. "A black hole is a region...", "X is defined as...")
        if re.match(r'^(a|an)\s+[\w\s]+\s+is\s+(a|an|the)\b', lower) or re.search(r'\b(is defined as|refers to|can be defined as)\b', lower):
            return "defining"
            
        # Clarification signals
        if re.search(r'\b(to be specific|specifically|in particular)\b', lower):
            return "clarifying"
            
        # Summary signals
        if re.search(r'\b(in short|in summary|to summarize|overall)\b', lower):
            return "summarizing"
            
        return intent

    def _enrich_inferred_information(self, result_dict: dict, current_text: str) -> list[str]:
        """
        Derives high-value spatial, AR grounding, and contextual inferences
        for downstream 3D/AR visualization models if not already generated.
        """
        raw_inferences = result_dict.get("inferred_information", [])
        inferences = [str(item).strip() for item in raw_inferences if isinstance(item, str) and item.strip()]
        lower_text = current_text.lower()
        
        entities = result_dict.get("semantic_graph", {}).get("entities", [])
        quantities = result_dict.get("semantic_graph", {}).get("quantities", [])
        
        # 1. Detect physical body parts / real-world anchors
        anchor_keywords = {
            "left hand": "speaker's physical left hand",
            "right hand": "speaker's physical right hand",
            "palm": "speaker's palm surface",
            "hand": "speaker's hand",
            "head": "speaker's head",
            "wrist": "speaker's wrist",
            "finger": "speaker's finger",
            "desk": "physical desk surface",
            "table": "physical table surface",
        }
        
        found_anchor = None
        for kw, desc in anchor_keywords.items():
            if kw in lower_text or any(kw in str(e.get("name", "")).lower() for e in entities if isinstance(e, dict)):
                found_anchor = desc
                break
                
        # Find non-anchor virtual or target entities
        anchor_words = ["hand", "palm", "wrist", "finger", "desk", "table", "head"]
        target_entities = [
            e.get("name", e.get("id", "object")) 
            for e in entities 
            if isinstance(e, dict)
            and str(e.get("class", "")).lower() != "spatial_anchor"
            and not any(bw in str(e.get("name", "")).lower() for bw in anchor_words)
        ]
        target_name = target_entities[0] if target_entities else "visual asset"
        
        if found_anchor:
            spatial_anchor_inf = f"The {found_anchor} serves as the real-world spatial coordinate anchor in the camera workspace."
            if not any("coordinate anchor" in inf.lower() or found_anchor in inf.lower() for inf in inferences):
                inferences.append(spatial_anchor_inf)
                
            render_inf = f"The visual asset ('{target_name}') should be tracked and pinned directly to the {found_anchor}."
            if not any("pinned" in inf.lower() or "tracked" in inf.lower() for inf in inferences):
                inferences.append(render_inf)
                
        # 2. Check for quantities / distribution
        for q in quantities:
            if isinstance(q, dict) and q.get("amount", 0) > 1:
                amt = q.get("amount")
                ent = q.get("entity", target_name)
                qty_inf = f"{amt} discrete instances of '{ent}' should be procedurally placed or aligned on the anchor surface."
                if not any(str(amt) in inf for inf in inferences):
                    inferences.append(qty_inf)
                    
        # 3. Deduce domain context for scientific / molecular / celestial concepts
        if any(w in lower_text for w in ["hydrogen", "oxygen", "water", "molecule", "atom"]):
            domain_inf = "The discourse references molecular composition; downstream renderer should project molecular bonds and 3D atomic structures."
            if not any("molecular" in inf.lower() for inf in inferences):
                inferences.append(domain_inf)
        elif any(w in lower_text for w in ["earth", "jupiter", "mars", "planet", "sun"]):
            celestial_inf = "Astronomical objects reference orbital scales; render planetary bodies with comparative scaling."
            if not any("planetary" in inf.lower() or "orbital" in inf.lower() for inf in inferences):
                inferences.append(celestial_inf)
                
        return inferences


    @staticmethod
    def _compact_context(context_text: str, max_chars: int = 1800) -> str:
        """Keep recent discourse state useful for coreference without sending full history."""
        if not context_text:
            return "No previous context."
        try:
            data = json.loads(context_text)
            if isinstance(data, dict):
                compact = {}
                graph = data.get("semantic_graph")
                if isinstance(graph, dict):
                    compact["semantic_graph"] = {
                        key: graph.get(key, [])[-12:]
                        for key in ("entities", "relationships", "quantities")
                        if isinstance(graph.get(key, []), list)
                    }
                for key in ("text_segment", "coreference_resolutions", "explanation_state"):
                    if key in data:
                        compact[key] = data[key]
                context_text = json.dumps(compact, ensure_ascii=False, separators=(",", ":"))
        except (json.JSONDecodeError, TypeError):
            pass
        if len(context_text) > max_chars:
            context_text = context_text[-max_chars:]
        return context_text

    @staticmethod
    def _normalize_references_and_updates(result_dict: dict, context_text: str, current_text: str) -> None:
        """Bind spoken pronouns to the prior active object and drop superseded properties."""
        reference = re.search(r"\b(it|this|that|these|those)\b", current_text, re.IGNORECASE)
        if not reference:
            result_dict["coreference_resolutions"] = []
            return
        try:
            previous = json.loads(context_text) if context_text else {}
        except (json.JSONDecodeError, TypeError):
            previous = {}

        graph = previous.get("semantic_graph", {}) if isinstance(previous, dict) else {}
        entities = graph.get("entities", []) if isinstance(graph, dict) else []
        state = previous.get("explanation_state", {}) if isinstance(previous, dict) else {}
        active = str(state.get("active_concept", "")).strip().lower() if isinstance(state, dict) else ""
        anchor_terms = ("hand", "palm", "wrist", "finger", "desk", "table", "surface", "head")
        candidates = [e for e in entities if isinstance(e, dict) and e.get("id")]
        target = next(
            (
                e for e in candidates
                if active
                and active in (str(e.get("id", "")).lower(), str(e.get("name", "")).lower())
                and str(e.get("class", "")).lower() != "spatial_anchor"
                and not any(term in str(e.get("name", "")).lower() for term in anchor_terms)
            ),
            None,
        )
        if target is None:
            target = next(
                (
                    e for e in candidates
                    if str(e.get("class", "")).lower() != "spatial_anchor"
                    and not any(term in str(e.get("name", "")).lower() for term in anchor_terms)
                ),
                None,
            )
        if target:
            resolutions = result_dict.setdefault("coreference_resolutions", [])
            if not isinstance(resolutions, list):
                resolutions = result_dict["coreference_resolutions"] = []
            if not resolutions:
                resolutions.append({"text_reference": reference.group(0), "resolved_entity": str(target["id"])})
            for item in resolutions:
                if isinstance(item, dict):
                    item["text_reference"] = reference.group(0)
                    item["resolved_entity"] = str(target["id"])

        # If a new explicit value for the same property is present, discard stale context values.
        relationships = result_dict.get("semantic_graph", {}).get("relationships", [])
        if not isinstance(relationships, list):
            return
        text = current_text.lower()
        grouped = {}
        for rel in relationships:
            if isinstance(rel, dict) and str(rel.get("predicate", "")).lower() in {"color", "colour", "location", "position"}:
                key = (str(rel.get("subject", "")).lower(), str(rel.get("predicate", "")).lower())
                grouped.setdefault(key, []).append(rel)
        for rels in grouped.values():
            current_values = [r for r in rels if str(r.get("object", "")).replace("_", " ").lower() in text]
            if current_values:
                keep = {id(r) for r in current_values}
                relationships[:] = [r for r in relationships if r not in rels or id(r) in keep]

    @staticmethod
    def _ensure_color_modifiers(result_dict: dict, current_text: str) -> None:
        """Represent explicit color phrases as properties of the base object entity."""
        graph = result_dict.get("semantic_graph", {})
        entities = graph.get("entities", []) if isinstance(graph, dict) else []
        relationships = graph.get("relationships", []) if isinstance(graph, dict) else []
        if not isinstance(entities, list) or not isinstance(relationships, list):
            return
        colors = ("red", "blue", "green", "yellow", "orange", "purple", "pink", "black", "white", "brown", "gray", "grey")
        for color in colors:
            for entity in list(entities):
                if not isinstance(entity, dict) or not entity.get("id") or not entity.get("name"):
                    continue
                name = str(entity["name"]).strip()
                if name.lower() == color:
                    continue
                if not re.search(r"\b" + re.escape(color) + r"\s+" + re.escape(name) + r"\b", current_text, re.IGNORECASE):
                    continue
                color_entity = next((e for e in entities if isinstance(e, dict) and str(e.get("id", "")).lower() == color), None)
                if color_entity is None:
                    color_entity = {"id": color, "name": color, "class": "attribute", "status": "new_explicit"}
                    entities.append(color_entity)
                else:
                    color_entity["class"] = "attribute"
                    color_entity["status"] = "new_explicit"
                if not any(isinstance(r, dict) and r.get("subject") == entity["id"] and r.get("predicate") == "color" and r.get("object") == color_entity["id"] for r in relationships):
                    relationships.append({"subject": entity["id"], "predicate": "color", "object": color_entity["id"], "type": "property"})

    def warmup(self) -> bool:
        """Preload the local Ollama model and compile schema grammar; non-fatal if offline."""
        try:
            ollama.chat(
                model=self.model_name,
                messages=[{"role": "user", "content": "{}"}],
                format=self.schema_dict,
                options={"temperature": 0.0, "num_predict": 1},
                keep_alive="30m",
            )
            return True
        except Exception as exc:
            print(f"[QwenExtractor] Warmup skipped (Ollama unavailable): {exc}")
            return False

    def extract(self, current_text: str, context_text: str, is_partial: bool, num_predict: int | None = None) -> tuple[dict, float]:
        """
        Extract semantic meaning from the text using the local Ollama Qwen model.
        
        Args:
            current_text: The current sentence or transcript chunk.
            context_text: The rolling history of the conversation for coreference and state.
            is_partial: Whether this is a partial stream or a complete sentence.
            num_predict: Optional explicit token cap override.
            
        Returns:
            A tuple of (output_dict, latency_in_seconds) where output_dict matches nlp_schema.json.
        """
        start_time = time.time()
        
        user_message = f"""PREVIOUS CONTEXT (RAW TEXT):
{self._compact_context(context_text)}

CURRENT TEXT TO PROCESS:
"{current_text}"
"""

        # Keep JSON generation bounded while allowing space for multi-entity utterances.
        clauses = current_text.count(',') + current_text.count(';') + current_text.count('...')
        if num_predict is not None:
            adaptive_num_predict = num_predict
        elif (
            clauses >= 1
            or len(current_text.split()) >= 9
            or re.search(r"\b(and|then|but)\b", current_text, re.IGNORECASE)
        ):
            adaptive_num_predict = 384
        else:
            adaptive_num_predict = 224

        try:
            try:
                response = ollama.chat(
                    model=self.model_name,
                    messages=[
                        {"role": "system", "content": self.system_instruction},
                        {"role": "user", "content": user_message}
                    ],
                    format=self.schema_dict,
                    options={
                        "temperature": 0.0,
                        "num_predict": adaptive_num_predict,
                        "repeat_penalty": 1.15
                    },
                    keep_alive="30m"
                )
                raw_content = response.get("message", {}).get("content", "{}").strip()
            except Exception as ollama_err:
                print(f"[QwenExtractor] Notice: Ollama offline/unreachable ({ollama_err}). Using fast rule-based extraction fallback.")
                response = {}
                raw_content = "{}"
            latency = time.time() - start_time
            
            # Record telemetry metrics
            self.last_metrics = {
                "eval_count": response.get("eval_count", 0),
                "eval_duration_sec": (response.get("eval_duration") or 0) / 1e9,
                "prompt_eval_count": response.get("prompt_eval_count", 0),
                "prompt_eval_duration_sec": (response.get("prompt_eval_duration") or 0) / 1e9,
                "load_duration_sec": (response.get("load_duration") or 0) / 1e9,
                "total_duration_sec": (response.get("total_duration") or 0) / 1e9
            }
            
            try:
                result_dict = json.loads(raw_content)
            except (json.JSONDecodeError, TypeError) as parse_err:
                print(f"Warning: JSON decode error in Qwen response ({parse_err}): {raw_content[:200]}")
                return {}, latency
                
            if not isinstance(result_dict, dict):
                return {}, latency

            # Guarantee all 9 required top-level schema keys:
            # 1. timestamp
            result_dict["timestamp"] = int(time.time())
            # 2. is_partial
            result_dict["is_partial"] = is_partial
            # 3. text_segment
            result_dict["text_segment"] = current_text
            
            # 4. speaker_activity
            if "speaker_activity" not in result_dict or not isinstance(result_dict["speaker_activity"], list) or len(result_dict["speaker_activity"]) == 0:
                result_dict["speaker_activity"] = [{"intent": "explaining", "confidence": 0.9}]
            else:
                norm_activities = []
                for act in result_dict["speaker_activity"]:
                    if isinstance(act, dict):
                        if "confidence" not in act:
                            act["confidence"] = 0.9
                        if "intent" not in act:
                            act["intent"] = "explaining"
                        act["intent"] = self._refine_intent(act["intent"], current_text)
                        norm_activities.append(act)
                    elif isinstance(act, str) and act.strip():
                        norm_activities.append({
                            "intent": self._refine_intent(act.strip(), current_text),
                            "confidence": 0.9
                        })
                result_dict["speaker_activity"] = norm_activities if norm_activities else [{"intent": "explaining", "confidence": 0.9}]
            
            # 5. semantic_graph
            if "semantic_graph" not in result_dict or not isinstance(result_dict["semantic_graph"], dict):
                result_dict["semantic_graph"] = {"entities": [], "relationships": [], "quantities": []}
            else:
                if "entities" not in result_dict["semantic_graph"] or not isinstance(result_dict["semantic_graph"]["entities"], list):
                    result_dict["semantic_graph"]["entities"] = []
                if "relationships" not in result_dict["semantic_graph"] or not isinstance(result_dict["semantic_graph"]["relationships"], list):
                    result_dict["semantic_graph"]["relationships"] = []
                else:
                    # Coerce any relationship type not in schema enum to 'composition'
                    _valid_rel_types = {"spatial", "temporal", "causal", "property", "action", "composition"}
                    for rel in result_dict["semantic_graph"]["relationships"]:
                        if isinstance(rel, dict) and rel.get("type") not in _valid_rel_types:
                            rel["type"] = "composition"
                if "quantities" not in result_dict["semantic_graph"] or not isinstance(result_dict["semantic_graph"]["quantities"], list):
                    result_dict["semantic_graph"]["quantities"] = []
                else:
                    # Deduplicate quantities by entity, keeping the latest/corrected entry
                    deduped_quantities = []
                    seen_entities = set()
                    for q in reversed(result_dict["semantic_graph"]["quantities"]):
                        if isinstance(q, dict) and "entity" in q:
                            ent_key = str(q["entity"]).strip().lower()
                            if ent_key and ent_key not in seen_entities:
                                seen_entities.add(ent_key)
                                deduped_quantities.append(q)
                    
                    # If this statement is a self-correction with an explicit number, ensure the corrected quantity is updated
                    is_correction = any(act.get("intent") == "correcting" for act in result_dict.get("speaker_activity", []))
                    if is_correction:
                        words_to_num = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
                        num_found = None
                        digit_match = re.search(r'\b\d+\b', current_text)
                        if digit_match:
                            num_found = int(digit_match.group())
                        else:
                            for w, val in words_to_num.items():
                                if re.search(r'\b' + w + r'\b', current_text.lower()):
                                    num_found = val
                                    break
                        if num_found is not None:
                            resolved_ent = None
                            for cr in result_dict.get("coreference_resolutions", []):
                                if isinstance(cr, dict) and cr.get("resolved_entity"):
                                    resolved_ent = str(cr["resolved_entity"]).strip().lower()
                                    break
                            
                            target_updated = False
                            for q in deduped_quantities:
                                ent_str = str(q.get("entity", "")).strip().lower()
                                if resolved_ent and (resolved_ent in ent_str or ent_str in resolved_ent):
                                    q["amount"] = num_found
                                    target_updated = True
                                    break
                            if not target_updated and deduped_quantities:
                                deduped_quantities[0]["amount"] = num_found

                    if deduped_quantities:
                        result_dict["semantic_graph"]["quantities"] = list(reversed(deduped_quantities))
                        
            # --- Auto-backfill Ghost Entities ---
            existing_ids = {
                str(e["id"]).strip().lower() 
                for e in result_dict["semantic_graph"]["entities"] 
                if isinstance(e, dict) and e.get("id")
            }
            existing_names = {
                str(e["name"]).strip().lower() 
                for e in result_dict["semantic_graph"]["entities"] 
                if isinstance(e, dict) and e.get("name")
            }
            
            referenced_entities = []
            # Scan relationships for subject and object
            for rel in result_dict["semantic_graph"].get("relationships", []):
                if isinstance(rel, dict):
                    for k in ("subject", "object"):
                        val = rel.get(k)
                        if val and isinstance(val, str) and val.strip():
                            referenced_entities.append(val.strip())
                            
            # Scan quantities for entity
            for q in result_dict["semantic_graph"].get("quantities", []):
                if isinstance(q, dict):
                    val = q.get("entity")
                    if val and isinstance(val, str) and val.strip():
                        referenced_entities.append(val.strip())
                        
            # Scan coreference_resolutions for resolved_entity
            for cr in result_dict.get("coreference_resolutions", []):
                if isinstance(cr, dict):
                    val = cr.get("resolved_entity")
                    if val and isinstance(val, str) and val.strip():
                        referenced_entities.append(val.strip())
                        
            # Insert any missing referenced entities
            for raw_name in referenced_entities:
                norm_name = raw_name.lower()
                norm_id = re.sub(r'[^a-z0-9_]+', '_', norm_name).strip('_') or "entity"
                if norm_id not in existing_ids and norm_name not in existing_names:
                    result_dict["semantic_graph"]["entities"].append({
                        "id": norm_id,
                        "name": raw_name,
                        "class": "inferred",
                        "status": "inferred_context"
                    })
                    existing_ids.add(norm_id)
                    existing_names.add(norm_name)
            
            # --- spaCy / Regex Noun Safety Net ---
            # When Ollama is offline this is the sole source of entity extraction.
            # It must yield isolated object nouns, not spatial preposition phrases like
            # "on my hand" or verb-noun compounds like "imagine an apple".
            if current_text.strip():
                candidates = []

                # Spatial/anchor preposition phrases to reject entirely (e.g. "on my hand", "in my palm")
                _spatial_anchor_re = re.compile(
                    r'\b(on|in|above|below|near|behind|in front of|next to|beside|over|under)'
                    r'\s+(my|the|a|an|your|his|her|their)?\s*'
                    r'(hand|palm|wrist|finger|fingers|arm|head|desk|table|surface|floor|wall|screen)\b',
                    re.IGNORECASE,
                )
                # Filler verbs that must not be treated as noun heads in the regex path
                _filler_verbs = {
                    "imagine", "visualize", "show", "see", "look", "put", "place", "move",
                    "think", "picture", "display", "create", "generate", "make", "get",
                    "bring", "draw", "render", "demonstrate", "pretend",
                }

                if spacy_nlp is not None:
                    doc = spacy_nlp(current_text)
                    for chunk in doc.noun_chunks:
                        # Reject chunks whose head is a spatial/anchor anchor word
                        head_lower = chunk.root.text.lower()
                        if head_lower in {"hand", "palm", "wrist", "finger", "desk", "table", "surface", "head"}:
                            continue
                        # Reject if the chunk text matches the spatial anchor pattern
                        if _spatial_anchor_re.search(chunk.text):
                            continue
                        candidates.append(chunk.text)
                    for token in doc:
                        if token.pos_ in ("NOUN", "PROPN"):
                            if token.lower_ not in {"hand", "palm", "wrist", "finger", "desk", "table", "surface", "head"}:
                                candidates.append(token.text)
                else:
                    # Regex-only fallback: extract bare noun phrases (1-3 words) preceded by an article
                    # and reject matches that begin with a filler verb or contain a spatial anchor.
                    for m in re.finditer(
                        r'\b(?:a|an|the|my|this|that)\s+([a-zA-Z][a-zA-Z0-9_\-]*(?:\s+[a-zA-Z][a-zA-Z0-9_\-]*){0,2})\b',
                        current_text, re.IGNORECASE
                    ):
                        cand = m.group(1).strip()
                        # Reject if the first word is a filler verb
                        first_word = cand.split()[0].lower() if cand else ""
                        if first_word in _filler_verbs:
                            continue
                        # Reject if the candidate is a spatial anchor phrase
                        if _spatial_anchor_re.search(cand):
                            continue
                        if cand:
                            candidates.append(cand)

                # Filter candidates
                stop_words = {
                    "it", "this", "that", "they", "he", "she", "we", "i", "you", "a", "an", "the",
                    "some", "any", "my", "your", "his", "her", "their", "there", "here",
                    "hand", "palm", "wrist", "finger", "desk", "table", "surface", "head",
                    "imagine", "visualize", "show", "me", "see", "look", "put", "place", "move", "now",
                    "on", "in", "at", "of", "with", "by", "for", "to", "from", "up", "down",
                }
                # Trailing spatial preposition words to strip from the end of candidates
                _trailing_prep_re = re.compile(
                    r'\s+(on|in|at|above|below|near|behind|over|under|beside|next|front|of|my|the|your|our|their)(\s+.*)?$',
                    re.IGNORECASE,
                )
                for cand in set(candidates):
                    cand_lower = cand.strip().lower()
                    if not cand_lower or cand_lower in stop_words:
                        continue
                    # Reject full spatial preposition phrases
                    if _spatial_anchor_re.search(cand_lower):
                        continue
                    # Strip trailing preposition fragments (e.g. "apple on my" -> "apple")
                    clean_cand_lower = _trailing_prep_re.sub('', cand_lower).strip()
                    # Remove leading articles for comparison
                    clean_cand_lower = re.sub(r'^(the|a|an|my|this|that)\s+', '', clean_cand_lower).strip()
                    if not clean_cand_lower or clean_cand_lower in stop_words or len(clean_cand_lower) < 2:
                        continue

                    # Check if candidate is already in existing_names or overlaps significantly
                    is_found = False
                    for existing_name in existing_names:
                        clean_existing = re.sub(r'^(the|a|an|my|this|that)\s+', '', existing_name).strip()
                        if clean_cand_lower in clean_existing or clean_existing in clean_cand_lower:
                            is_found = True
                            break

                    if not is_found:
                        norm_id = re.sub(r'[^a-z0-9_]+', '_', clean_cand_lower).strip('_') or "entity"
                        if norm_id and norm_id not in existing_ids:
                            result_dict["semantic_graph"]["entities"].append({
                                "id": norm_id,
                                "name": clean_cand_lower,
                                "class": "object",
                                "status": "new_explicit"
                            })
                            existing_ids.add(norm_id)
                            existing_names.add(cand_lower)

            # 6. explicit_information — must be array of strings
            if "explicit_information" not in result_dict or not isinstance(result_dict["explicit_information"], list):
                result_dict["explicit_information"] = [current_text] if current_text else []
            else:
                # Flatten any dicts/objects the model accidentally outputs as {"text": "..."}
                flat_explicit = []
                for item in result_dict["explicit_information"]:
                    if isinstance(item, str):
                        flat_explicit.append(item)
                    elif isinstance(item, dict):
                        flat_explicit.append(item.get("text") or item.get("value") or str(item))
                result_dict["explicit_information"] = flat_explicit
            
            # 7. inferred_information
            result_dict["inferred_information"] = self._enrich_inferred_information(result_dict, current_text)
            
            # 8. coreference_resolutions
            if "coreference_resolutions" not in result_dict or not isinstance(result_dict["coreference_resolutions"], list):
                result_dict["coreference_resolutions"] = []
            else:
                spoken_reference = re.search(r"\b(it|this|that|these|those)\b", current_text, re.IGNORECASE)
                if spoken_reference:
                    for resolution in result_dict["coreference_resolutions"]:
                        if isinstance(resolution, dict) and resolution.get("resolved_entity"):
                            resolution["text_reference"] = spoken_reference.group(0)
            
            self._normalize_references_and_updates(result_dict, context_text, current_text)
            self._ensure_color_modifiers(result_dict, current_text)

            # 9. explanation_state
            if "explanation_state" not in result_dict or not isinstance(result_dict["explanation_state"], dict):
                result_dict["explanation_state"] = {
                    "current_topic": "general",
                    "active_concept": "statement",
                    "recent_entities": []
                }
            else:
                if "recent_entities" not in result_dict["explanation_state"] or not isinstance(result_dict["explanation_state"]["recent_entities"], list):
                    result_dict["explanation_state"]["recent_entities"] = [
                        e.get("id", "") for e in result_dict["semantic_graph"]["entities"] if isinstance(e, dict) and "id" in e
                    ]
                else:
                    # Flatten any objects the model outputs inside recent_entities — schema requires strings
                    flat_recent = []
                    for item in result_dict["explanation_state"]["recent_entities"]:
                        if isinstance(item, str):
                            flat_recent.append(item)
                        elif isinstance(item, dict):
                            flat_recent.append(item.get("id") or item.get("name") or str(item))
                    result_dict["explanation_state"]["recent_entities"] = flat_recent
                if "current_topic" not in result_dict["explanation_state"]:
                    result_dict["explanation_state"]["current_topic"] = "general"
                
                # If active_concept is generic, missing, or an anchor noun, bind to the primary non-anchor entity
                _anchor_concepts = {"hand", "palm", "wrist", "finger", "desk", "table", "surface", "head"}
                curr_concept = str(result_dict["explanation_state"].get("active_concept", "")).strip()
                if not curr_concept or curr_concept.lower() in ("statement", "general", "unknown", "none") or curr_concept.lower() in _anchor_concepts:
                    ents = result_dict["semantic_graph"].get("entities", [])
                    non_anchor = next(
                        (
                            e for e in ents
                            if isinstance(e, dict)
                            and e.get("name")
                            and str(e.get("class", "")).lower() not in {"spatial_anchor", "attribute"}
                            and str(e.get("name", "")).strip().lower() not in _anchor_concepts
                        ),
                        None,
                    )
                    if non_anchor is not None:
                        result_dict["explanation_state"]["active_concept"] = non_anchor["name"]
                    elif ents and isinstance(ents[0], dict) and ents[0].get("name"):
                        result_dict["explanation_state"]["active_concept"] = ents[0]["name"]
                    else:
                        result_dict["explanation_state"]["active_concept"] = "concept"

            return result_dict, latency
            
        except Exception as e:
            latency = time.time() - start_time
            print(f"Qwen Extractor Exception: {e}")
            return {}, latency

    def start_processing(self, nlp_queue: queue.Queue, ui_queue: queue.Queue):
        """Starts background deep processing loop for streaming updates."""
        if self.is_running:
            return
        self.is_running = True
        self.thread = threading.Thread(target=self._process_loop, args=(nlp_queue, ui_queue), daemon=True)
        self.thread.start()
        print("Deep NLP Qwen model processor started.")

    def stop_processing(self):
        """Stops the background processor."""
        self.is_running = False
        if self.thread:
            self.thread.join()
        print("Deep NLP Qwen model processor stopped.")

    def set_current_state(self, state_dict: dict | None) -> None:
        """Thread-safe update of current_state, advancing epoch to invalidate in-flight extractions."""
        with self._state_lock:
            self._state_epoch += 1
            self.current_state = copy.deepcopy(state_dict) if state_dict is not None else {}

    def clear_current_state(self) -> None:
        """Thread-safe reset of current_state, advancing epoch to invalidate in-flight extractions."""
        with self._state_lock:
            self._state_epoch += 1
            self.current_state = {}

    def save_state(self, state_dict: dict = None):
        """Persists the latest NLP state to the runtime_outputs directory."""
        if state_dict is not None:
            target_state = copy.deepcopy(state_dict)
        else:
            with self._state_lock:
                target_state = copy.deepcopy(self.current_state)
        filename = "nlp_state_latest.json"
        rt_dir = (
            RUNTIME_OUTPUTS_DIR
            if RUNTIME_OUTPUTS_DIR != _ORIG_RUNTIME_OUTPUTS_DIR
            else getattr(_sb_config, "RUNTIME_OUTPUTS_DIR", RUNTIME_OUTPUTS_DIR)
        )
        sb_dir = (
            SANDBOX_OUTPUTS_DIR
            if SANDBOX_OUTPUTS_DIR != _ORIG_SANDBOX_OUTPUTS_DIR
            else getattr(_sb_config, "SANDBOX_OUTPUTS_DIR", SANDBOX_OUTPUTS_DIR)
        )
        for d in [rt_dir, sb_dir]:
            try:
                os.makedirs(d, exist_ok=True)
                filepath = os.path.join(d, filename)
                with open(filepath, 'w', encoding='utf-8') as f:
                    json.dump(target_state, f, indent=2)
            except Exception as e:
                print(f"Warning: could not save state to {d}: {e}")

    def _process_loop(self, nlp_queue: queue.Queue, ui_queue: queue.Queue):
        self.warmup()
        while self.is_running:
            try:
                task = nlp_queue.get(timeout=0.5)
                coalesced = 0
                while True:
                    try:
                        newer = nlp_queue.get_nowait()
                        if newer and newer.get("text"):
                            task = newer
                            coalesced += 1
                    except queue.Empty:
                        break
                if coalesced:
                    print(f"[QwenExtractor] Coalesced {coalesced} stale queued utterance(s); processing latest.")

                text = task.get("text", "")
                queue_wait_ms = ((time.perf_counter_ns() - task["enqueued_ns"]) / 1_000_000.0
                                 if task.get("enqueued_ns") else None)
                
                if not text:
                    continue
                
                with self._state_lock:
                    epoch = self._state_epoch
                    ctx_snapshot = json.dumps(self.current_state)

                updated_state, latency = self.extract(text, ctx_snapshot, is_partial=False)

                if updated_state:
                    with self._state_lock:
                        if self._state_epoch != epoch:
                            continue
                        self.current_state = updated_state
                        state_to_emit = copy.deepcopy(self.current_state)

                    self.save_state(state_to_emit)

                    ui_queue.put({
                        "type": "nlp_update",
                        "state": state_to_emit,
                        "latency": latency,
                        "correlation_id": task.get("correlation_id"),
                        "queue_wait_ms": queue_wait_ms,
                        "ollama_metrics": dict(self.last_metrics),
                    })
                
            except queue.Empty:
                continue
            except Exception as e:
                print(f"[QwenExtractor] Error in processing loop: {e}")
