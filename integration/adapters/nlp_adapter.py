import json
import logging
from typing import Dict, Any

from integration.multimodal_fusion.schemas import (
    NormalizedNlpEvent,
    SpeakerActivity,
    Entity,
    SemanticRelationship,
    CoreferenceResolution,
    ExplanationState,
    NlpIntent
)

logger = logging.getLogger(__name__)

class NlpAdapter:
    """Adapts raw NLP subsystem JSON output into NormalizedNlpEvent."""
    
    @staticmethod
    def adapt(raw_json_str: str) -> NormalizedNlpEvent:
        try:
            data = json.loads(raw_json_str)
            
            speaker_activities = []
            for act in data.get("speaker_activity", []) or []:
                if not isinstance(act, dict):
                    continue
                try:
                    intent_raw = act.get("intent") or "casual"
                    conf_raw = act.get("confidence", 0.5)
                    confidence = 0.5 if conf_raw is None else float(conf_raw)
                    speaker_activities.append(SpeakerActivity(
                        intent=NlpIntent(intent_raw),
                        confidence=confidence
                    ))
                except (ValueError, TypeError):
                    # Fallback if unknown intent or invalid confidence
                    pass

            entities = []
            semantic_graph = data.get("semantic_graph") or {}
            if not isinstance(semantic_graph, dict):
                semantic_graph = {}
            for ent in semantic_graph.get("entities", []) or []:
                if not isinstance(ent, dict):
                    continue
                entities.append(Entity(
                    id=str(ent.get("id") or ""),
                    name=str(ent.get("name") or ""),
                    class_name=str(ent.get("class") or "object"),
                    reference=ent.get("reference"),
                    status=str(ent.get("status") or "new_explicit"),
                ))

            relationships = []
            for rel in semantic_graph.get("relationships", []) or []:
                if not isinstance(rel, dict):
                    continue
                conf_val = rel.get("confidence", 1.0)
                relationships.append(SemanticRelationship(
                    subject=str(rel.get("subject") or ""),
                    predicate=str(rel.get("predicate") or ""),
                    object=str(rel.get("object") or ""),
                    type=str(rel.get("type") or "composition"),
                    confidence=1.0 if conf_val is None else float(conf_val),
                ))

            coref_resolutions = []
            for coref in data.get("coreference_resolutions", []) or []:
                if not isinstance(coref, dict):
                    continue
                coref_resolutions.append(CoreferenceResolution(
                    text_reference=str(coref.get("text_reference") or ""),
                    resolved_entity=str(coref.get("resolved_entity") or ""),
                ))

            expl_state_raw = data.get("explanation_state")
            explanation_state = None
            if isinstance(expl_state_raw, dict) and expl_state_raw:
                recent = expl_state_raw.get("recent_entities") or []
                explanation_state = ExplanationState(
                    current_topic=str(expl_state_raw.get("current_topic") or ""),
                    active_concept=str(expl_state_raw.get("active_concept") or ""),
                    recent_entities=[str(x) for x in recent if x is not None],
                )

            return NormalizedNlpEvent(
                timestamp=data.get("timestamp", 0.0),
                is_partial=data.get("is_partial", False),
                text_segment=data.get("text_segment", ""),
                speaker_activity=speaker_activities,
                entities=entities,
                relationships=relationships,
                explicit_information=data.get("explicit_information", []),
                inferred_information=data.get("inferred_information", []),
                coreference_resolutions=coref_resolutions,
                explanation_state=explanation_state
            )

        except Exception as e:
            logger.error(f"Failed to adapt NLP event: {e}")
            raise
