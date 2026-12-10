import re
import threading
import uuid
import logging
from collections import OrderedDict
from typing import Any, Optional, Tuple

from integration.multimodal_fusion.schemas import (
    NormalizedNlpEvent,
    VisualPlan,
    ActionType,
    NlpIntent,
    Representation,
    RepresentationType,
    SemanticState,
    SpatialInfo,
    AnchorType,
    AnimationInfo,
    ConfidenceScore,
    VisualOpportunityType
)
from integration.multimodal_fusion.context_manager import ContextManager
from integration.multimodal_fusion.visual_state import VisualStateManager, ActiveVisual

logger = logging.getLogger(__name__)

class VisualPlanner:
    """Generates a VisualPlan based on multimodal context and visual opportunity."""

    _NON_TARGET_CLASSES = frozenset({
        "spatial_anchor", "anchor", "attribute", "property", "modifier", "location",
    })
    _ANCHOR_NAMES = frozenset({
        "hand", "palm", "left hand", "right hand", "left palm", "right palm",
        "head", "wrist", "finger", "fingers", "arm", "desk", "table", "surface",
        "floor", "wall", "screen", "my hand", "your hand", "my head",
    })
    _ANIM_REL_MAP = {
        "pause": "pause",
        "paused": "pause",
        "stop": "stop",
        "stopped": "stop",
        "resume": "resume",
        "resumed": "resume",
        "rotate": "rotate",
        "rotating": "rotate",
        "orbit": "orbit",
        "orbiting": "orbit",
        "bounce": "bounce",
        "bouncing": "bounce",
        "fall": "fall",
        "falling": "fall",
        "hover": "hover",
        "hovering": "hover",
        "pulse": "pulse",
        "pulsing": "pulse",
        "swing": "swing",
        "swinging": "swing",
        "shake": "shake",
        "shaking": "shake",
        "flip": "flip",
        "flipping": "flip",
        "spin": "spin",
        "spinning": "spin",
        "run": "running",
        "running": "running",
        "stand": "standing",
        "standing": "standing",
        "faster": "speed_up",
        "speed_up": "speed_up",
        "slower": "speed_down",
        "speed_down": "speed_down",
    }
    _BARE_ANIM_CONTROL_RE = re.compile(
        r"^(?:(?:now|please|okay|ok|hey|well|so|just|alright|let's|lets|can you|could you|would you)(?:[,.:!?]+)?\s+)*"
        r"(?P<ctrl>pause|stop|resume)(?:\s+(?:it|this|that|(?:the\s+)?(?:animation|animating)))?[.!?]*$",
        re.IGNORECASE,
    )
    _ANCHOR_ALIASES = {
        "hand": "hand",
        "palm": "hand",
        "left hand": "hand",
        "right hand": "hand",
        "left palm": "hand",
        "right palm": "hand",
        "my hand": "hand",
        "my palm": "hand",
        "your hand": "hand",
        "finger": "hand",
        "fingers": "hand",
        "wrist": "hand",
        "desk": "desk",
        "table": "desk",
        "surface": "desk",
        "my desk": "desk",
        "the desk": "desk",
        "my table": "desk",
        "the table": "desk",
        "head": "head",
        "my head": "head",
        "your head": "head",
        "the head": "head",
        "face": "head",
        "person": "person",
        "me": "person",
        "in front of me": "person",
        "in front of person": "person",
        "pointer": "pointer",
        "pointing": "pointer",
        "pointing_target": "pointer",
        "there": "pointer",
        "here": "pointer",
        "auto": "auto",
        "free": "auto",
        "free_space": "auto",
    }
    _ANCHOR_TEXT_PATTERNS = (
        (re.compile(r"\b(?:on|onto|in)\s+(?:my\s+|your\s+|the\s+|a\s+)?(?:left\s+|right\s+)?(?:hand|palm)\b", re.IGNORECASE), "hand"),
        (re.compile(r"\b(?:on|onto)\s+(?:my\s+|the\s+|a\s+)?(?:desk|table|surface)\b", re.IGNORECASE), "desk"),
        (re.compile(r"\b(?:on|above|over)\s+(?:my\s+|your\s+|the\s+)?head\b", re.IGNORECASE), "head"),
        (re.compile(r"\b(?:in\s+front\s+of\s+(?:me|the\s+person|person)|(?:next\s+to|beside|near)\s+(?:me|the\s+person|person))\b", re.IGNORECASE), "person"),
        (re.compile(r"\b(?:where\s+i(?:'m|\s+am)?\s+pointing|(?:on|at)\s+(?:the\s+)?pointer)\b", re.IGNORECASE), "pointer"),
        (re.compile(r"\b(?:move|put|place)\s+(?:it|this|that|\w+)\s+(?:over\s+)?(?:there|here)\b", re.IGNORECASE), "pointer"),
        (re.compile(r"\b(?:reset\s+anchor|auto\s+anchor|free\s+space)\b", re.IGNORECASE), "auto"),
    )
    _scene_cache_lock = threading.Lock()
    _scene_cache: "OrderedDict[Tuple[int, float], Any]" = OrderedDict()

    @classmethod
    def register_scene_state(cls, scene_state: Any) -> None:
        if scene_state is None:
            return
        fid = getattr(scene_state, "frame_id", None)
        ts = getattr(scene_state, "timestamp", None)
        if fid is None or ts is None:
            return
        key = (int(fid), round(float(ts), 4))
        with cls._scene_cache_lock:
            cls._scene_cache[key] = scene_state
            cls._scene_cache.move_to_end(key)
            while len(cls._scene_cache) > 32:
                cls._scene_cache.popitem(last=False)

    @classmethod
    def lookup_scene_state(cls, vision_event: Any) -> Optional[Any]:
        if vision_event is None:
            return None
        fid = getattr(vision_event, "frame_id", None)
        ts = getattr(vision_event, "timestamp", None)
        if fid is None or ts is None:
            return None
        key = (int(fid), round(float(ts), 4))
        with cls._scene_cache_lock:
            return cls._scene_cache.get(key)

    @classmethod
    def extract_anchor_target(cls, nlp_event: NormalizedNlpEvent) -> Optional[str]:
        for rel in nlp_event.relationships:
            pred = rel.predicate.strip().lower()
            if pred == "anchored_on" or (
                rel.type == "spatial" and pred in ("on", "at", "above", "near", "beside", "in_front_of", "to")
            ):
                obj = rel.object.strip().lower()
                if obj in cls._ANCHOR_ALIASES:
                    return cls._ANCHOR_ALIASES[obj]
                for alias, canonical in cls._ANCHOR_ALIASES.items():
                    if alias in obj:
                        return canonical
        text = nlp_event.text_segment or ""
        for pattern, canonical in cls._ANCHOR_TEXT_PATTERNS:
            if pattern.search(text):
                return canonical
        return None

    @staticmethod
    def _clamp_bbox(cx: float, cy: float, w: float, h: float) -> Tuple[float, float, float, float]:
        cx_c = max(w * 0.5, min(1.0 - w * 0.5, float(cx)))
        cy_c = max(h * 0.5, min(1.0 - h * 0.5, float(cy)))
        return (cx_c - w * 0.5, cy_c - h * 0.5, cx_c + w * 0.5, cy_c + h * 0.5)

    @classmethod
    def resolve_anchor_position(
        cls,
        anchor_target: str,
        scene_state: Any = None,
        vision_event: Any = None,
    ) -> Tuple[AnchorType, Tuple[float, float], Tuple[float, float, float, float], str]:
        """Resolve spoken anchor target deterministically against SceneState / NormalizedVisionEvent."""
        target = cls._ANCHOR_ALIASES.get(anchor_target.strip().lower(), anchor_target.strip().lower())
        hp = getattr(scene_state, "human_perception", None) if scene_state is not None else None
        opp = getattr(scene_state, "visual_opportunity", None) if scene_state is not None else None
        vis_anchor = getattr(vision_event, "visual_anchor", None) if vision_event is not None else None

        if target == "hand":
            w, h = 0.16, 0.16
            if opp is not None and getattr(opp, "available", False):
                otype = getattr(getattr(opp, "type", None), "value", getattr(opp, "type", None))
                if otype == "on_hand" and getattr(opp, "center", None):
                    cx, cy = float(opp.center[0]), float(opp.center[1])
                    bbox = tuple(float(v) for v in opp.bbox) if getattr(opp, "bbox", None) else cls._clamp_bbox(cx, cy, w, h)
                    return AnchorType.HAND, (cx, cy), bbox, "ON_HAND"
            hands = getattr(hp, "hands", None) if hp is not None else None
            if hands:
                chosen = hands[0]
                lms = getattr(chosen, "landmarks", ())
                palm_pts = [lms[i] for i in (0, 5, 9, 13, 17) if i < len(lms)]
                if palm_pts:
                    cx = sum(float(p.x) for p in palm_pts) / len(palm_pts)
                    cy = sum(float(p.y) for p in palm_pts) / len(palm_pts)
                elif getattr(chosen, "index_tip", None):
                    cx, cy = float(chosen.index_tip.x), float(chosen.index_tip.y)
                elif getattr(chosen, "wrist", None):
                    cx, cy = float(chosen.wrist.x), float(chosen.wrist.y)
                else:
                    cx, cy = 0.50, 0.50
                bbox = cls._clamp_bbox(cx, cy, w, h)
                return AnchorType.HAND, ((bbox[0] + bbox[2]) * 0.5, (bbox[1] + bbox[3]) * 0.5), bbox, "ON_HAND"
            if vis_anchor is not None and getattr(vis_anchor, "available", False) and vis_anchor.type == VisualOpportunityType.ON_HAND and vis_anchor.center:
                cx, cy = float(vis_anchor.center[0]), float(vis_anchor.center[1])
                bbox = tuple(float(v) for v in vis_anchor.bbox) if vis_anchor.bbox else cls._clamp_bbox(cx, cy, w, h)
                return AnchorType.HAND, (cx, cy), bbox, "ON_HAND"
            bbox = cls._clamp_bbox(0.50, 0.50, w, h)
            return AnchorType.HAND, (0.50, 0.50), bbox, "ON_HAND"

        if target == "head":
            w, h = 0.22, 0.20
            face_bbox = getattr(scene_state, "face_bbox", None) if scene_state is not None else None
            if face_bbox is None and hp is not None:
                face_bbox = getattr(hp, "face_bbox", None)
            pose = getattr(hp, "pose", None) if hp is not None else None
            if face_bbox is None and pose is not None and getattr(pose, "landmarks", None):
                lms = pose.landmarks
                face_lms = [
                    lms[i] for i in range(min(11, len(lms)))
                    if getattr(lms[i], "visibility", None) is None or lms[i].visibility > 0.5
                ]
                if face_lms:
                    fx1 = min(float(lm.x) for lm in face_lms)
                    fx2 = max(float(lm.x) for lm in face_lms)
                    fy1 = min(float(lm.y) for lm in face_lms)
                    fy2 = max(float(lm.y) for lm in face_lms)
                    fw, fh = fx2 - fx1, fy2 - fy1
                    face_bbox = (
                        max(0.0, fx1 - fw * 0.2),
                        max(0.0, fy1 - fh * 0.2),
                        min(1.0, fx2 + fw * 0.2),
                        min(1.0, fy2 + fh * 0.2),
                    )
            if face_bbox is not None and len(face_bbox) == 4:
                fx1, fy1, fx2, fy2 = (float(v) for v in face_bbox)
                cx = (fx1 + fx2) * 0.5
                fh = max(0.08, fy2 - fy1)
                cy = max(0.11, fy1 - fh * 0.45)
            elif pose is not None and getattr(pose, "nose", None) is not None:
                cx = float(pose.nose.x)
                cy = max(0.11, float(pose.nose.y) - 0.16)
            else:
                cx, cy = 0.50, 0.18
            bbox = cls._clamp_bbox(cx, cy, w, h)
            return AnchorType.REGION, ((bbox[0] + bbox[2]) * 0.5, (bbox[1] + bbox[3]) * 0.5), bbox, "FREE_SPACE"

        if target == "person":
            w, h = 0.22, 0.20
            pose = getattr(hp, "pose", None) if hp is not None else None
            if pose is not None and getattr(pose, "landmarks", None):
                valid_lms = [
                    lm for lm in pose.landmarks
                    if getattr(lm, "visibility", None) is None or lm.visibility > 0.5
                ]
                if valid_lms:
                    px1 = max(0.0, min(float(lm.x) for lm in valid_lms))
                    px2 = min(1.0, max(float(lm.x) for lm in valid_lms))
                    py1 = max(0.0, min(float(lm.y) for lm in valid_lms))
                    py2 = min(1.0, max(float(lm.y) for lm in valid_lms))
                    pcx = (px1 + px2) * 0.5
                    pcy = (py1 + py2) * 0.5
                    ls = getattr(pose, "left_shoulder", None)
                    rs = getattr(pose, "right_shoulder", None)
                    if ls is not None and rs is not None:
                        cy = (float(ls.y) + float(rs.y)) * 0.5
                    else:
                        cy = max(0.15, pcy - 0.08)
                    cx = min(0.86, px2 + 0.16) if pcx <= 0.55 else max(0.14, px1 - 0.16)
                    bbox = cls._clamp_bbox(cx, cy, w, h)
                    return AnchorType.REGION, ((bbox[0] + bbox[2]) * 0.5, (bbox[1] + bbox[3]) * 0.5), bbox, "FREE_SPACE"
            if opp is not None and getattr(opp, "available", False):
                otype = getattr(getattr(opp, "type", None), "value", getattr(opp, "type", None))
                if otype in ("in_front_of_person", "near_person") and getattr(opp, "center", None):
                    cx, cy = float(opp.center[0]), float(opp.center[1])
                    bbox = tuple(float(v) for v in opp.bbox) if getattr(opp, "bbox", None) else cls._clamp_bbox(cx, cy, w, h)
                    return AnchorType.REGION, (cx, cy), bbox, "FREE_SPACE"
            bbox = cls._clamp_bbox(0.50, 0.42, w, h)
            return AnchorType.REGION, (0.50, 0.42), bbox, "FREE_SPACE"

        if target == "desk":
            w, h = 0.30, 0.27
            cx, cy = 0.50, 0.72
            for obj in getattr(scene_state, "tracked_objects", ()) or ():
                cname = str(getattr(obj, "class_name", "")).lower()
                if "table" in cname or "desk" in cname:
                    ob = getattr(obj, "bbox", None)
                    if ob is not None:
                        cx = float(getattr(ob, "center_x", 0.50))
                        cy = max(0.25, min(0.85, float(getattr(ob, "y_min", 0.66)) + 0.06))
                        break
            bbox = cls._clamp_bbox(cx, cy, w, h)
            return AnchorType.WORLD, ((bbox[0] + bbox[2]) * 0.5, (bbox[1] + bbox[3]) * 0.5), bbox, "FREE_SPACE"

        if target == "pointer":
            w, h = 0.22, 0.20
            if opp is not None and getattr(opp, "available", False):
                otype = getattr(getattr(opp, "type", None), "value", getattr(opp, "type", None))
                if otype == "pointing_target" and getattr(opp, "center", None):
                    cx, cy = float(opp.center[0]), float(opp.center[1])
                    bbox = tuple(float(v) for v in opp.bbox) if getattr(opp, "bbox", None) else cls._clamp_bbox(cx, cy, w, h)
                    return AnchorType.POINTING, (cx, cy), bbox, "FREE_SPACE"
            if vis_anchor is not None and getattr(vis_anchor, "available", False) and vis_anchor.type == VisualOpportunityType.POINTING_TARGET and vis_anchor.center:
                cx, cy = float(vis_anchor.center[0]), float(vis_anchor.center[1])
                bbox = tuple(float(v) for v in vis_anchor.bbox) if vis_anchor.bbox else cls._clamp_bbox(cx, cy, w, h)
                return AnchorType.POINTING, (cx, cy), bbox, "FREE_SPACE"
            hands = getattr(hp, "hands", None) if hp is not None else None
            if hands:
                for hand in hands:
                    mcp = getattr(hand, "index_mcp", None)
                    tip = getattr(hand, "index_tip", None)
                    if mcp is not None and tip is not None:
                        dx = float(tip.x) - float(mcp.x)
                        dy = float(tip.y) - float(mcp.y)
                        mag = (dx * dx + dy * dy) ** 0.5
                        if mag > 1e-6:
                            t_use = mag + 0.18
                            cx = float(mcp.x) + (dx / mag) * t_use
                            cy = float(mcp.y) + (dy / mag) * t_use
                            bbox = cls._clamp_bbox(cx, cy, w, h)
                            return AnchorType.POINTING, ((bbox[0] + bbox[2]) * 0.5, (bbox[1] + bbox[3]) * 0.5), bbox, "FREE_SPACE"
            if opp is not None and getattr(opp, "available", False) and getattr(opp, "center", None):
                cx, cy = float(opp.center[0]), float(opp.center[1])
                bbox = tuple(float(v) for v in opp.bbox) if getattr(opp, "bbox", None) else cls._clamp_bbox(cx, cy, w, h)
                return AnchorType.POINTING, (cx, cy), bbox, "FREE_SPACE"
            bbox = cls._clamp_bbox(0.50, 0.50, w, h)
            return AnchorType.POINTING, (0.50, 0.50), bbox, "FREE_SPACE"

        bbox = cls._clamp_bbox(0.50, 0.50, 0.25, 0.25)
        return AnchorType.NONE, (0.50, 0.50), bbox, "FREE_SPACE"

    @classmethod
    def _select_target_entities(cls, entities, allow_anchor_name_fallback: bool = True):
        preferred = [
            e for e in entities
            if e.class_name.strip().lower() not in cls._NON_TARGET_CLASSES
            and e.name.strip().lower() not in cls._ANCHOR_NAMES
            and e.id.strip().lower() not in cls._ANCHOR_NAMES
        ]
        if preferred:
            return preferred
        if not allow_anchor_name_fallback:
            return []
        return [
            e for e in entities
            if e.class_name.strip().lower() not in cls._NON_TARGET_CLASSES
        ]

    @classmethod
    def plan(cls, 
             nlp_event: NormalizedNlpEvent, 
             context_manager: ContextManager, 
             visual_state: VisualStateManager,
             opportunity_confidence: float,
             opportunity_reason: str,
             scene_state: Optional[Any] = None) -> VisualPlan:
        
        event_id = str(uuid.uuid4())
        context = context_manager.get_context()
        
        # Default plan is NONE
        plan = VisualPlan(
            event_id=event_id,
            timestamp=nlp_event.timestamp,
            action=ActionType.NONE,
            reason=opportunity_reason,
            confidence=ConfidenceScore(
                overall=0.0, semantic=0.0, reference=0.0, spatial=0.0, opportunity=opportunity_confidence
            )
        )

        if opportunity_confidence < 0.5:
            return plan

        # 1. Identify primary entity or referenced entity
        primary_entity_id = None
        target_visual = None
        action_type = ActionType.CREATE
        reference_visual = None
        
        # Check explicit coreferences first (e.g., "it", "this") to establish context
        for coref in nlp_event.coreference_resolutions:
            resolved = context_manager.resolve_reference(coref.text_reference) or coref.resolved_entity
            if resolved:
                reference_visual = visual_state.get_visual(resolved)
                if reference_visual:
                    target_visual = reference_visual
                    primary_entity_id = resolved
                    action_type = ActionType.UPDATE
                    break

        # If there are new explicit non-anchor entities, they take priority as the primary target for CREATE/MOVE
        new_entities = cls._select_target_entities(
            [e for e in nlp_event.entities if e.status == "new_explicit"],
            allow_anchor_name_fallback=(target_visual is None),
        )
        if new_entities:
            ent = new_entities[0]
            primary_entity_id = ent.id
            if visual_state.get_visual(primary_entity_id) or visual_state.get_visual_by_concept(ent.name):
                action_type = ActionType.UPDATE
                target_visual = visual_state.get_visual(primary_entity_id) or visual_state.get_visual_by_concept(ent.name)
                primary_entity_id = target_visual.visual_id
            else:
                action_type = ActionType.CREATE
                target_visual = None # We are creating it, so it doesn't exist yet
        elif not primary_entity_id and nlp_event.entities:
            # If they are existing/inferred, maybe update (skipping spatial anchors)
            fallback_entities = cls._select_target_entities(nlp_event.entities)
            if fallback_entities:
                ent = fallback_entities[0]
                primary_entity_id = ent.id
                target_visual = visual_state.get_visual(primary_entity_id) or visual_state.get_visual_by_concept(ent.name)
                if target_visual:
                    action_type = ActionType.UPDATE
                    primary_entity_id = target_visual.visual_id
                else:
                    action_type = ActionType.CREATE

        # Fallback coreference resolution for imperative move/put/remove without explicit coref list
        text_lower = nlp_event.text_segment.lower()
        if not target_visual and not new_entities and any(kw in text_lower for kw in ("move", "put", "place")):
            resolved_it = context_manager.resolve_reference("it")
            cand_vis = visual_state.get_visual(resolved_it) if resolved_it else None
            if cand_vis is None and len(visual_state.active_visuals) == 1:
                cand_vis = next(iter(visual_state.active_visuals.values()))
            if cand_vis is not None:
                target_visual = cand_vis
                primary_entity_id = cand_vis.visual_id
                action_type = ActionType.MOVE

        # Handle specific intent actions (like remove or animate)
        anim_rel = next((r for r in nlp_event.relationships if r.predicate == "animation"), None)
        speed_rel = next((r for r in nlp_event.relationships if r.predicate == "speed_modifier"), None)
        bare_ctrl_match = cls._BARE_ANIM_CONTROL_RE.fullmatch(text_lower.strip())
        is_instructing = any(a.intent == NlpIntent.INSTRUCTING for a in nlp_event.speaker_activity)
        has_existing_only = bool(target_visual) and not new_entities
        is_control_rel = (
            anim_rel is not None
            and anim_rel.object.strip().lower() in ("pause", "paused", "stop", "stopped", "resume", "resumed")
        )
        anim_rel_applies = (anim_rel is not None or speed_rel is not None) and (
            is_instructing or has_existing_only or is_control_rel
        )
        if any(kw in text_lower for kw in ("remove", "delete", "hide")):
            if target_visual:
                action_type = ActionType.REMOVE
            else:
                plan.reason = "No active visual matches removal target."
                return plan
        elif (
            anim_rel_applies
            or bare_ctrl_match is not None
            or any(term in text_lower for term in (
                "animate", "rotate", "orbit", "bounce", "fall", "hover", "pulse", "swing",
                "shake", "spin", "flip", "make it run", "running", "stand",
                "speed up", "faster", "slow down", "slower",
                "pause the animation", "resume the animation", "stop the animation",
                "pause animation", "resume animation", "stop animation",
                "pause animating", "resume animating", "stop animating",
                "pause it", "resume it", "stop it",
            ))
        ):
             if target_visual:
                 action_type = ActionType.ANIMATE
        elif "move" in text_lower or "put" in text_lower:
             if target_visual:
                 action_type = ActionType.MOVE

        if not primary_entity_id and not target_visual:
            plan.reason = "Could not identify primary entity or reference."
            return plan

        # Extract semantic state
        concept = target_visual.concept if target_visual else next((e.name for e in nlp_event.entities if e.id == primary_entity_id), "unknown")
        
        semantic_state = SemanticState(
            entities=[e.id for e in nlp_event.entities],
            actions=[act.intent.value for act in nlp_event.speaker_activity],
            relationships=[f"{r.subject}_{r.predicate}_{r.object}" for r in nlp_event.relationships],
            properties=[f"{r.predicate}:{r.object}" for r in nlp_event.relationships if r.type == "property"],
        )

        # Grounding with Vision & Spoken Anchor Targets
        spatial_info = SpatialInfo(anchored=False, anchor_type=AnchorType.NONE)
        vision = context.last_vision_event
        effective_scene = scene_state if scene_state is not None else cls.lookup_scene_state(vision)
        anchor_target = cls.extract_anchor_target(nlp_event)

        if anchor_target == "auto":
            spatial_info = SpatialInfo(
                anchored=False,
                anchor_type=AnchorType.NONE,
                anchor_id="auto",
                position=[0.0, 0.0, 0.0],
            )
        elif anchor_target is not None:
            atype, center, _bbox, _pmode = cls.resolve_anchor_position(
                anchor_target,
                scene_state=effective_scene,
                vision_event=vision,
            )
            spatial_info = SpatialInfo(
                anchored=True,
                anchor_type=atype,
                anchor_id=anchor_target,
                position=[float(center[0]), float(center[1]), 0.0],
            )
        elif vision and vision.visual_anchor and vision.visual_anchor.available:
            anchor = vision.visual_anchor
            spatial_info.anchored = True

            # Map vision opportunity type to planner anchor type
            if anchor.type == VisualOpportunityType.ON_HAND:
                spatial_info.anchor_type = AnchorType.HAND
                spatial_info.anchor_id = "hand"
            elif anchor.type == VisualOpportunityType.POINTING_TARGET:
                spatial_info.anchor_type = AnchorType.POINTING
                spatial_info.anchor_id = "pointer"
            else:
                spatial_info.anchor_type = AnchorType.WORLD

            if anchor.center:
                spatial_info.position = [anchor.center[0], anchor.center[1], 0.0]
        elif (
            action_type == ActionType.MOVE
            and target_visual is not None
            and getattr(target_visual, "spatial", None) is not None
            and target_visual.spatial.anchored
        ):
            spatial_info = target_visual.spatial.model_copy()

        # Determine representation type based on context
        rep_type = RepresentationType.TYPE_3D
        if "molecule" in text_lower or "atom" in text_lower or "scientific" in text_lower:
            rep_type = RepresentationType.TYPE_3D
        elif "graph" in text_lower:
            rep_type = RepresentationType.GRAPH

        representation = Representation(
            type=rep_type,
            description=f"Representation for {concept}"
        )

        animation_info = None
        if action_type == ActionType.ANIMATE:
             animation_type = "procedural"
             anim_state = "moving"
             if anim_rel is not None and anim_rel.object:
                 rel_obj = anim_rel.object.strip().lower()
                 mapped = cls._ANIM_REL_MAP.get(rel_obj)
                 if mapped in ("running", "standing"):
                     anim_state = mapped
                 elif mapped:
                     animation_type = mapped
                     anim_state = mapped
                 else:
                     animation_type = rel_obj
                     anim_state = rel_obj
             if animation_type == "procedural" and speed_rel is not None and speed_rel.object:
                 spd_obj = speed_rel.object.strip().lower()
                 mapped_spd = cls._ANIM_REL_MAP.get(spd_obj)
                 if mapped_spd:
                     animation_type = mapped_spd
                     anim_state = mapped_spd
             if animation_type == "procedural" and bare_ctrl_match is not None:
                 ctrl = bare_ctrl_match.group("ctrl").lower()
                 animation_type = ctrl
                 anim_state = ctrl
             if animation_type == "procedural":
                 for phrase, name in (("pause the animation", "pause"), ("resume the animation", "resume"),
                                      ("stop the animation", "stop"), ("pause animation", "pause"),
                                      ("resume animation", "resume"), ("stop animation", "stop"),
                                      ("pause animating", "pause"), ("resume animating", "resume"),
                                      ("stop animating", "stop"), ("pause it", "pause"),
                                      ("resume it", "resume"), ("stop it", "stop"),
                                      ("speed up", "speed_up"), ("faster", "speed_up"),
                                      ("slow down", "speed_down"), ("slower", "speed_down"),
                                      ("rotate", "rotate"), ("orbit", "orbit"),
                                      ("bounce", "bounce"), ("fall", "fall"), ("hover", "hover"),
                                      ("pulse", "pulse"), ("swing", "swing"), ("shake", "shake"),
                                      ("spin", "spin"), ("flip", "flip")):
                     if phrase in text_lower:
                         animation_type = name
                         anim_state = name
                         break
             if animation_type == "procedural":
                 if "run" in text_lower: anim_state = "running"
                 elif "stand" in text_lower: anim_state = "standing"
             speed_val = 1.0
             if speed_rel is not None and speed_rel.object:
                 spd_obj = speed_rel.object.strip().lower()
                 if spd_obj in ("faster", "speed_up"):
                     speed_val = 1.5
                 elif spd_obj in ("slower", "speed_down"):
                     speed_val = 0.6
             animation_info = AnimationInfo(type=animation_type, state=anim_state, speed=speed_val)

        # Confidence calculation
        semantic_conf = sum(a.confidence for a in nlp_event.speaker_activity) / max(1, len(nlp_event.speaker_activity))
        ref_conf = 1.0 if target_visual else 0.8
        spatial_conf = 0.9 if spatial_info.anchored else 0.5
        overall_conf = (semantic_conf + ref_conf + spatial_conf + opportunity_confidence) / 4.0

        plan.action = action_type
        plan.visual_id = primary_entity_id
        plan.concept = concept
        plan.representation = representation
        plan.semantic_state = semantic_state
        plan.spatial = spatial_info
        plan.animation = animation_info
        plan.reason = "Visual plan generated successfully based on opportunity."
        plan.confidence = ConfidenceScore(
            overall=overall_conf,
            semantic=semantic_conf,
            reference=ref_conf,
            spatial=spatial_conf,
            opportunity=opportunity_confidence
        )

        return plan
