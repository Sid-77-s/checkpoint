export const NLP_INTENTS = [
  'explaining',
  'defining',
  'describing',
  'giving_example',
  'demonstrating',
  'comparing',
  'contrasting',
  'analogy',
  'hypothetical',
  'reasoning',
  'cause_effect',
  'process_sequencing',
  'questioning',
  'answering',
  'instructing',
  'emphasizing',
  'correcting',
  'clarifying',
  'summarizing',
  'recalling',
  'introducing',
  'transitioning',
  'concluding',
  'speculating',
  'predicting',
  'casual',
] as const;

export type NlpIntent = (typeof NLP_INTENTS)[number];

export interface SpeakerActivity {
  intent: NlpIntent;
  confidence: number;
}

export interface Entity {
  id: string;
  name: string;
  class: string;
  reference?: string | null;
  status: string;
}

export interface SemanticRelationship {
  subject: string;
  predicate: string;
  object: string;
  type: string;
  confidence: number;
}

export interface CoreferenceResolution {
  text_reference: string;
  resolved_entity: string;
}

export interface ExplanationState {
  current_topic: string;
  active_concept: string;
  recent_entities: string[];
}

export interface RawNlpPayload {
  timestamp: number;
  is_partial: boolean;
  text_segment: string;
  speaker_activity: SpeakerActivity[];
  semantic_graph: {
    entities: Entity[];
    relationships: SemanticRelationship[];
    quantities: unknown[];
  };
  explicit_information: string[];
  inferred_information: string[];
  coreference_resolutions: CoreferenceResolution[];
  explanation_state: ExplanationState;
  parser?: 'deterministic' | 'semantic';
}

export interface NormalizedNlpEvent {
  timestamp: number;
  is_partial: boolean;
  text_segment: string;
  speaker_activity: SpeakerActivity[];
  entities: Entity[];
  relationships: SemanticRelationship[];
  explicit_information: string[];
  inferred_information: string[];
  coreference_resolutions: CoreferenceResolution[];
  explanation_state?: ExplanationState | null;
  parser?: 'deterministic' | 'semantic';
}

export type Gesture = 'pointing' | 'raised_hand' | 'none' | 'unknown';

export type VisualOpportunityType =
  | 'on_hand'
  | 'pointing_target'
  | 'in_front_of_person'
  | 'near_person'
  | 'background'
  | 'empty_space';

export interface AnchorInfo {
  available: boolean;
  type?: VisualOpportunityType | null;
  bbox?: [number, number, number, number] | null;
  center?: [number, number] | null;
}

export interface NormalizedVisionEvent {
  timestamp: number;
  frame_id: number;
  left_hand_gesture: Gesture;
  right_hand_gesture: Gesture;
  motion: string;
  pointing_at_object_id?: number | null;
  visual_anchor?: AnchorInfo | null;
}

export type ActionType = 'CREATE' | 'UPDATE' | 'MOVE' | 'ANIMATE' | 'REMOVE' | 'NONE';

export type RepresentationType =
  | '2d'
  | '3d'
  | 'graph'
  | 'diagram'
  | 'process'
  | 'animation'
  | 'text'
  | 'other';

export interface Representation {
  type: RepresentationType;
  description: string;
}

export interface SemanticState {
  entities: string[];
  actions: string[];
  relationships: string[];
  properties: string[];
}

export type AnchorType = 'hand' | 'pointing' | 'object' | 'region' | 'world' | 'none';

export interface SpatialInfo {
  anchored: boolean;
  anchor_type: AnchorType;
  anchor_id?: string | null;
  position?: [number, number, number] | null;
  orientation?: [number, number, number] | null;
  scale?: number | null;
}

export interface AnimationInfo {
  type?: string | null;
  state?: string | null;
  speed: number;
  direction: number;
  intensity: number;
  transition_seconds: number;
  axis: string;
  distance: number;
  loop: boolean;
  target_node?: string | null;
  pivot_node?: string | null;
}

export interface ConfidenceScore {
  overall: number;
  semantic: number;
  reference: number;
  spatial: number;
  opportunity: number;
}

export interface VisualPlan {
  event_id: string;
  timestamp: number;
  action: ActionType;
  visual_id?: string | null;
  concept?: string | null;
  representation?: Representation | null;
  semantic_state?: SemanticState | null;
  spatial?: SpatialInfo | null;
  animation?: AnimationInfo | null;
  reason: string;
  confidence?: ConfidenceScore | null;
}

export interface ActiveVisual {
  visual_id: string;
  concept: string;
  representation?: Representation | null;
  spatial?: SpatialInfo | null;
  animation?: AnimationInfo | null;
  color?: string | null;
  status: string;
  last_spatial_timestamp?: number;
}

export interface MultimodalContext {
  current_topic: string;
  active_concept: string;
  recent_entities: Entity[];
  recent_relationships: SemanticRelationship[];
  active_speaker_intents: NlpIntent[];
  coreference_map: Record<string, string>;
  last_vision_event: NormalizedVisionEvent | null;
  last_nlp_timestamp: number;
}

export interface OpportunityEvaluation {
  is_opportunity: boolean;
  confidence: number;
  reason: string;
}

export interface CatalogModelEntry {
  uid: string;
  name: string;
  category: string;
  subcategory: string;
  file: string;
  aliases: string[];
  triangles: number;
  vertices: number;
  size_bytes: number;
  license?: string;
  distinguishing_features: string[];
  description: string;
}

export interface AssetManifest {
  manifest_version: string;
  library_name: string;
  description: string;
  total_models: number;
  total_categories: number;
  categories_summary: Record<string, { slug: string; count: number }>;
  models: CatalogModelEntry[];
}

export type DoodleTool = 'pen' | 'eraser';
export type InteractionMode = 'doodle' | 'interact3d';
export type MirrorTheme = 'daylight' | 'chalkboard';
export type DoodleColorName = 'ink' | 'coral' | 'cobalt' | 'emerald' | 'amber' | 'violet';
export type BrushSizeName = 's' | 'm' | 'l';

export interface ActiveEntityState {
  entityId: string | null;
  concept: string | null;
}

export interface SharedEntityTracker {
  getActiveEntity(): ActiveEntityState;
  setActiveEntity(id: string, concept: string): void;
  clearActiveEntity(): void;
}

export interface TranscriptUpdate {
  text: string;
  is_partial: boolean;
  source: 'text' | 'voice-live' | 'voice-simulated' | 'preset' | 'atlas' | 'whisper' | 'ui';
  timestamp: number;
}

export interface PipelineStepResult {
  utterance: string;
  parser: 'deterministic' | 'semantic' | 'none';
  nlpEvent: NormalizedNlpEvent | null;
  opportunity: OpportunityEvaluation;
  plan: VisualPlan;
}

export type BackendAnchorMode = 'auto' | 'hand' | 'pointing' | 'desk';

export interface BackendTranscriptEvent {
  text: string;
  is_partial: boolean;
  source: 'whisper' | 'atlas' | 'ui';
  timestamp: number;
}

export interface BackendNlpState {
  intent: string;
  confidence: number;
  entities: Entity[];
  coreference_resolutions: CoreferenceResolution[];
  parser: 'deterministic' | 'semantic' | 'atlas' | 'none' | string;
}

export interface BackendVisualOpportunity {
  available: boolean;
  type?: VisualOpportunityType | string | null;
  bbox?: [number, number, number, number] | null;
  center?: [number, number] | null;
  region_label?: string | null;
}

export interface BackendVisionState {
  seq?: number;
  frame_id: number;
  left_hand_gesture: Gesture | string;
  right_hand_gesture: Gesture | string;
  anchor_mode: BackendAnchorMode;
  anchor_locked: boolean;
  pointing_spot: [number, number];
  visual_opportunity: BackendVisualOpportunity;
}

export type RuntimeEngineMode = 'local' | 'web';
export type ListeningMode = 'continuous' | 'wake_word' | 'push_to_talk';

export interface AudioGateTelemetry {
  rms: number;
  noiseFloor: number;
  onsetThreshold: number;
  inSpeech: boolean;
  mode: ListeningMode;
  rejectedHallucinations?: number;
  statusText?: string;
}

export interface MediaDeviceOption {
  deviceId: string;
  label: string;
  kind: 'videoinput' | 'audioinput';
}

export interface BackendAudioDiagnostics {
  rms: number;
  noise_floor: number;
  onset_threshold: number;
  in_speech: boolean;
  mode: ListeningMode | string;
  rejected_hallucinations?: number;
}

export interface BackendHardwareState {
  camera_active: boolean;
  camera_label: string;
  mic_active: boolean;
  mic_label: string;
  mic_mode?: ListeningMode;
  ptt_active?: boolean;
  audio?: BackendAudioDiagnostics;
}

export interface BackendTimelineEntry {
  id: string;
  timestamp: number;
  action: ActionType;
  intent: string;
  concept?: string | null;
  utterance: string;
  source: 'whisper' | 'atlas' | 'ui' | string;
}

export interface BackendStateSnapshot {
  transcript: BackendTranscriptEvent;
  nlp: BackendNlpState;
  plan: VisualPlan | null;
  active_concept: string | null;
  active_visual_id: string | null;
  generation_error?: string | null;
  vision: BackendVisionState;
  hardware: BackendHardwareState;
  timeline: BackendTimelineEntry[];
}

export interface BackendPipelineEvent {
  utterance: string;
  parser: 'deterministic' | 'semantic' | 'atlas' | 'none' | string;
  nlp: BackendNlpState;
  plan: VisualPlan;
  active_concept?: string | null;
  active_visual_id?: string | null;
  generation_error?: string | null;
  timeline_entry?: BackendTimelineEntry | null;
}

export interface BackendHealthStatus {
  ok: boolean;
  error?: string;
  camera: {
    enabled: boolean;
    opened: boolean;
    device: number;
    fps?: number;
  };
  perception: {
    ready: boolean;
  };
  mic: {
    enabled: boolean;
    listening: boolean;
    mode?: ListeningMode;
    ptt_active?: boolean;
    device: number;
  };
  audio?: BackendAudioDiagnostics;
  whisper: {
    ready: boolean;
    model?: string;
  };
  ollama: {
    model?: string;
  };
  clients?: {
    sse: number;
    mjpeg: number;
  };
}

export interface BackendControlResponse {
  ok: boolean;
  text?: string;
  state?: BackendStateSnapshot;
  error?: string;
}
