import type {
  ActionType,
  ActiveEntityState,
  ActiveVisual,
  AnchorType,
  AnimationInfo,
  CatalogModelEntry,
  ConfidenceScore,
  Entity,
  MultimodalContext,
  NlpIntent,
  NormalizedNlpEvent,
  NormalizedVisionEvent,
  OpportunityEvaluation,
  PipelineStepResult,
  RepresentationType,
  SharedEntityTracker,
  SpatialInfo,
  VisualOpportunityType,
  VisualPlan,
} from '../types/mirror.js';
import { DefaultEntityTracker, FastProcessor, rawPayloadToNormalizedNlpEvent } from '../nlp/fastProcessor.js';
import { SemanticExtractor } from '../nlp/semanticExtractor.js';

function createUuid(): string {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return crypto.randomUUID();
  }
  return `mm-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
}

const ANIM_CANONICAL: Record<string, string> = {
  rotating: 'rotate',
  spinning: 'spin',
  orbiting: 'orbit',
  bouncing: 'bounce',
  pulsing: 'pulse',
  oscillating: 'oscillate',
  hovering: 'hover',
  falling: 'fall',
  swinging: 'swing',
  shaking: 'shake',
  flipping: 'flip',
  scaling: 'scale',
  moving: 'move',
  running: 'run',
  standing: 'stand',
  stopped: 'stop',
  paused: 'pause',
  resumed: 'resume',
};

function normalizeAnimationName(raw: string): string {
  const lower = raw.trim().toLowerCase();
  return ANIM_CANONICAL[lower] ?? lower;
}

const EXPLICIT_ANCHOR_SPATIAL: Record<
  'hand' | 'desk' | 'head' | 'person',
  { anchor_type: AnchorType; anchor_id: string; position: [number, number, number] }
> = {
  hand: { anchor_type: 'hand', anchor_id: 'hand', position: [0.32, 0.58, 0] },
  desk: { anchor_type: 'region', anchor_id: 'desk', position: [0.5, 0.72, 0] },
  head: { anchor_type: 'region', anchor_id: 'head', position: [0.5, 0.28, 0] },
  person: { anchor_type: 'world', anchor_id: 'person', position: [0.5, 0.5, 0] },
};

export class ContextManager implements SharedEntityTracker {
  private context: MultimodalContext;
  private tracker: SharedEntityTracker;

  constructor(tracker?: SharedEntityTracker) {
    this.tracker = tracker ?? new DefaultEntityTracker();
    this.context = {
      current_topic: '',
      active_concept: '',
      recent_entities: [],
      recent_relationships: [],
      active_speaker_intents: [],
      coreference_map: {},
      last_vision_event: null,
      last_nlp_timestamp: 0,
    };
  }

  getActiveEntity(): ActiveEntityState {
    return this.tracker.getActiveEntity();
  }

  setActiveEntity(id: string, concept: string): void {
    this.tracker.setActiveEntity(id, concept);
    this.context.active_concept = concept;
    this.context.current_topic = concept;
    this.context.coreference_map['it'] = id;
    this.context.coreference_map['this'] = id;
    this.context.coreference_map['that'] = id;
    this.context.recent_entities = this.context.recent_entities.filter((e) => e.id !== id);
    this.context.recent_entities.push({
      id,
      name: concept,
      class: 'object',
      status: 'existing_explicit',
    });
    if (this.context.recent_entities.length > 10) {
      this.context.recent_entities = this.context.recent_entities.slice(-10);
    }
  }

  clearActiveEntity(): void {
    const prev = this.tracker.getActiveEntity().entityId;
    this.tracker.clearActiveEntity();
    this.context.active_concept = '';
    this.context.current_topic = '';
    delete this.context.coreference_map['it'];
    delete this.context.coreference_map['this'];
    delete this.context.coreference_map['that'];
    if (prev) {
      this.context.recent_entities = this.context.recent_entities.filter((e) => e.id !== prev);
    }
  }

  updateFromNlp(nlpEvent: NormalizedNlpEvent): void {
    const intents: NlpIntent[] = nlpEvent.speaker_activity.map((a) => a.intent);
    const isLowViz =
      intents.length > 0 &&
      intents.every((i) => i === 'casual' || i === 'transitioning' || i === 'concluding');

    if (nlpEvent.explanation_state && !isLowViz) {
      if (nlpEvent.explanation_state.current_topic) {
        this.context.current_topic = nlpEvent.explanation_state.current_topic;
      }
      if (nlpEvent.explanation_state.active_concept) {
        this.context.active_concept = nlpEvent.explanation_state.active_concept;
      }
    }

    if (!isLowViz) {
      for (const entity of nlpEvent.entities) {
        if (entity.status === 'mentioned') continue;
        this.context.recent_entities = this.context.recent_entities.filter((e) => e.id !== entity.id);
        this.context.recent_entities.push(entity);
      }
      if (this.context.recent_entities.length > 10) {
        this.context.recent_entities = this.context.recent_entities.slice(-10);
      }

      const primary = nlpEvent.entities.find((e) => e.status !== 'mentioned');
      if (primary && !/\b(remove|delete|hide)\b/i.test(nlpEvent.text_segment)) {
        this.tracker.setActiveEntity(primary.id, primary.name);
        this.context.coreference_map['it'] = primary.id;
        this.context.coreference_map['this'] = primary.id;
        this.context.coreference_map['that'] = primary.id;
      }
    }

    this.context.recent_relationships = nlpEvent.relationships;
    this.context.active_speaker_intents = intents;

    for (const coref of nlpEvent.coreference_resolutions) {
      this.context.coreference_map[coref.text_reference.toLowerCase()] = coref.resolved_entity;
    }

    this.context.last_nlp_timestamp = nlpEvent.timestamp;
  }

  updateFromVision(visionEvent: NormalizedVisionEvent): void {
    this.context.last_vision_event = visionEvent;
  }

  getContext(): MultimodalContext {
    return this.context;
  }

  resolveReference(reference: string): string | null {
    const referenceLower = reference.toLowerCase();
    if (referenceLower in this.context.coreference_map) {
      return this.context.coreference_map[referenceLower];
    }
    if (referenceLower === 'it' || referenceLower === 'this' || referenceLower === 'that' || referenceLower === 'the') {
      const tracked = this.tracker.getActiveEntity().entityId;
      if (tracked) return tracked;
      if (this.context.recent_entities.length > 0) {
        return this.context.recent_entities[this.context.recent_entities.length - 1].id;
      }
    }
    return null;
  }
}

export class VisualStateManager {
  private activeVisuals = new Map<string, ActiveVisual>();

  createVisual(visual: ActiveVisual): void {
    this.activeVisuals.set(visual.visual_id, visual);
  }

  updateVisual(visualId: string, updates: Partial<ActiveVisual>): void {
    const visual = this.activeVisuals.get(visualId);
    if (!visual) return;
    if (updates.representation !== undefined) visual.representation = updates.representation;
    if (updates.spatial !== undefined) visual.spatial = updates.spatial;
    if (updates.animation !== undefined) visual.animation = updates.animation;
    if (updates.color !== undefined) visual.color = updates.color;
    if (updates.status !== undefined) visual.status = updates.status;
    if (updates.last_spatial_timestamp !== undefined) {
      visual.last_spatial_timestamp = updates.last_spatial_timestamp;
    }
  }

  removeVisual(visualId: string): void {
    this.activeVisuals.delete(visualId);
  }

  clearAll(): void {
    this.activeVisuals.clear();
  }

  getVisual(visualId: string): ActiveVisual | null {
    return this.activeVisuals.get(visualId) ?? null;
  }

  getAllActive(): ActiveVisual[] {
    return Array.from(this.activeVisuals.values());
  }

  getVisualByConcept(concept: string): ActiveVisual | null {
    const target = concept.toLowerCase();
    for (const vis of this.activeVisuals.values()) {
      if (vis.concept.toLowerCase() === target) {
        return vis;
      }
    }
    return null;
  }

  getMostRecentVisual(): ActiveVisual | null {
    const all = this.getAllActive();
    return all.length > 0 ? all[all.length - 1] : null;
  }
}

export class OpportunityDetector {
  static readonly HIGH_VIZ_INTENTS = new Set<string>([
    'explaining',
    'demonstrating',
    'comparing',
    'hypothetical',
    'cause_effect',
    'process_sequencing',
    'instructing',
  ]);

  static readonly LOW_VIZ_INTENTS = new Set<string>([
    'casual',
    'transitioning',
    'concluding',
    'greeting',
    'filler',
  ]);

  static evaluate(
    nlpEvent: NormalizedNlpEvent,
    context: MultimodalContext,
    visualState: VisualStateManager
  ): OpportunityEvaluation {
    if (nlpEvent.entities.length === 0) {
      const hasActionableCoref = nlpEvent.coreference_resolutions.some(
        (coref) => visualState.getVisual(coref.resolved_entity) !== null
      );
      const hasActionOrSpatial = nlpEvent.relationships.some(
        (r) => r.type === 'action' || r.type === 'spatial'
      );
      if (!hasActionableCoref && !hasActionOrSpatial) {
        return {
          is_opportunity: false,
          confidence: 0.0,
          reason: 'No new entities or actionable references',
        };
      }
    }

    const intents = nlpEvent.speaker_activity.map((act) => act.intent);
    const hasHighIntent = intents.some((i) => OpportunityDetector.HIGH_VIZ_INTENTS.has(i));
    const hasLowIntent = intents.some((i) => OpportunityDetector.LOW_VIZ_INTENTS.has(i));

    let confidence = 0.5;
    let reason = 'Neutral opportunity';

    if (hasHighIntent) {
      confidence += 0.3;
      reason = `High visualization intent detected: [${intents.join(', ')}]`;
    } else if (hasLowIntent) {
      confidence -= 0.3;
      reason = `Low visualization intent detected: [${intents.join(', ')}]`;
    }

    const hasSpatialRel = nlpEvent.relationships.some((rel) => rel.type === 'spatial');
    if (hasSpatialRel) {
      confidence += 0.2;
      reason = 'Spatial relationship detected';
    }

    if (context.last_vision_event?.visual_anchor?.available) {
      confidence += 0.1;
      reason += ' (Physical anchor available)';
    }

    confidence = Math.max(0.0, Math.min(1.0, Number(confidence.toFixed(4))));
    const isOpportunity = confidence >= 0.5;

    if (!isOpportunity) {
      reason = 'Confidence too low for visualization';
    }

    return {
      is_opportunity: isOpportunity,
      confidence,
      reason,
    };
  }
}

export class VisualPlanner {
  private static readonly NON_TARGET_CLASSES = new Set<string>([
    'spatial_anchor',
    'anchor',
    'attribute',
    'property',
    'modifier',
    'location',
  ]);

  private static readonly ANCHOR_NAMES = new Set<string>([
    'hand',
    'palm',
    'left hand',
    'right hand',
    'left palm',
    'right palm',
    'head',
    'wrist',
    'finger',
    'fingers',
    'arm',
    'desk',
    'table',
    'surface',
    'floor',
    'wall',
    'screen',
    'my hand',
    'your hand',
    'my head',
  ]);

  private static selectTargetEntities(
    entities: Entity[],
    allowAnchorNameFallback = true
  ): Entity[] {
    const preferred = entities.filter(
      (e) =>
        !VisualPlanner.NON_TARGET_CLASSES.has(e.class.trim().toLowerCase()) &&
        !VisualPlanner.ANCHOR_NAMES.has(e.name.trim().toLowerCase()) &&
        !VisualPlanner.ANCHOR_NAMES.has(e.id.trim().toLowerCase())
    );
    if (preferred.length > 0) return preferred;
    if (!allowAnchorNameFallback) return [];
    return entities.filter(
      (e) => !VisualPlanner.NON_TARGET_CLASSES.has(e.class.trim().toLowerCase())
    );
  }

  private static mapVisionAnchorType(opportunityType?: VisualOpportunityType | null): AnchorType {
    if (opportunityType === 'on_hand') return 'hand';
    if (opportunityType === 'pointing_target') return 'pointing';
    if (opportunityType === 'background') return 'region';
    return 'world';
  }

  static plan(
    nlpEvent: NormalizedNlpEvent,
    contextManager: ContextManager,
    visualState: VisualStateManager,
    opportunityConfidence: number,
    opportunityReason: string
  ): VisualPlan {
    const eventId = createUuid();
    const context = contextManager.getContext();

    const emptyPlan: VisualPlan = {
      event_id: eventId,
      timestamp: nlpEvent.timestamp,
      action: 'NONE',
      visual_id: null,
      concept: null,
      representation: null,
      semantic_state: null,
      spatial: null,
      animation: null,
      reason: opportunityReason,
      confidence: {
        overall: 0.0,
        semantic: 0.0,
        reference: 0.0,
        spatial: 0.0,
        opportunity: opportunityConfidence,
      },
    };

    if (opportunityConfidence < 0.5) {
      return emptyPlan;
    }

    let primaryEntityId: string | null = null;
    let targetVisual: ActiveVisual | null = null;
    let actionType: ActionType = 'CREATE';

    // 1. Check explicit coreference resolutions first
    for (const coref of nlpEvent.coreference_resolutions) {
      const resolved = contextManager.resolveReference(coref.text_reference);
      if (resolved) {
        const refVisual = visualState.getVisual(resolved);
        if (refVisual) {
          targetVisual = refVisual;
          primaryEntityId = resolved;
          actionType = 'UPDATE';
          break;
        }
      }
    }

    // 2. New explicit non-anchor entities
    const newEntities = VisualPlanner.selectTargetEntities(
      nlpEvent.entities.filter((e) => e.status === 'new_explicit'),
      targetVisual === null
    );

    if (newEntities.length > 0) {
      const ent = newEntities[0];
      primaryEntityId = ent.id;
      const existing =
        visualState.getVisual(primaryEntityId) ?? visualState.getVisualByConcept(ent.name);
      if (existing) {
        actionType = 'UPDATE';
        targetVisual = existing;
        primaryEntityId = existing.visual_id;
      } else {
        actionType = 'CREATE';
        targetVisual = null;
      }
    } else if (!primaryEntityId && nlpEvent.entities.length > 0) {
      const fallbackEntities = VisualPlanner.selectTargetEntities(nlpEvent.entities);
      if (fallbackEntities.length > 0) {
        const ent = fallbackEntities[0];
        primaryEntityId = ent.id;
        const existing =
          visualState.getVisual(primaryEntityId) ?? visualState.getVisualByConcept(ent.name);
        if (existing) {
          actionType = 'UPDATE';
          targetVisual = existing;
          primaryEntityId = existing.visual_id;
        } else {
          actionType = 'CREATE';
        }
      }
    }

    // 3. Specific intent actions (REMOVE / ANIMATE / MOVE)
    const textLower = nlpEvent.text_segment.toLowerCase();
    const animRel = nlpEvent.relationships.find((r) => r.predicate === 'animation');
    const speedRel = nlpEvent.relationships.find((r) => r.predicate === 'speed_modifier');
    const anchoredRel = nlpEvent.relationships.find(
      (r) =>
        r.predicate === 'anchored_on' &&
        (r.object === 'hand' || r.object === 'desk' || r.object === 'head' || r.object === 'person')
    );

    if (/\b(remove|delete|hide)\b/.test(textLower)) {
      if (targetVisual) {
        actionType = 'REMOVE';
      } else {
        return {
          ...emptyPlan,
          reason: 'No active visual matches removal target.',
        };
      }
    } else if (
      animRel ||
      speedRel ||
      /\b(animate|rotate|orbit|bounce|fall|hover|pulse|swing|shake|flip|spin|faster|slower|make it run|running|stand)\b/.test(
        textLower
      ) ||
      /\b(pause|resume|stop)(?:\s+the)?\s+(?:animation|animating)\b/.test(textLower)
    ) {
      if (targetVisual) {
        actionType = 'ANIMATE';
      }
    } else if (
      /\b(move|put)\b/.test(textLower) ||
      (targetVisual && anchoredRel && nlpEvent.coreference_resolutions.length > 0)
    ) {
      if (targetVisual) {
        actionType = 'MOVE';
      }
    }

    if (!primaryEntityId && !targetVisual) {
      return {
        ...emptyPlan,
        reason: 'Could not identify primary entity or reference.',
      };
    }

    const concept =
      targetVisual?.concept ??
      nlpEvent.entities.find((e) => e.id === primaryEntityId)?.name ??
      'unknown';

    const semanticState = {
      entities: nlpEvent.entities.map((e) => e.id),
      actions: nlpEvent.speaker_activity.map((act) => act.intent),
      relationships: nlpEvent.relationships.map((r) => `${r.subject}_${r.predicate}_${r.object}`),
      properties: nlpEvent.relationships
        .filter((r) => r.type === 'property')
        .map((r) => `${r.predicate}:${r.object}`),
    };

    // 4. Spatial Anchor Precedence:
    //    (a) Explicit NLP anchored_on ('hand'|'desk'|'head'|'person') overrides vision anchor
    //    (b) Otherwise preserve existing visual anchor across follow-ups if vision hasn't updated newer
    //    (c) Otherwise fall back to context.last_vision_event.visual_anchor
    let spatialInfo: SpatialInfo = { anchored: false, anchor_type: 'none' };
    const vision = context.last_vision_event;

    if (anchoredRel) {
      const anchorKey = anchoredRel.object.toLowerCase() as 'hand' | 'desk' | 'head' | 'person';
      const spec = EXPLICIT_ANCHOR_SPATIAL[anchorKey];
      spatialInfo = {
        anchored: true,
        anchor_type: spec.anchor_type,
        anchor_id: spec.anchor_id,
        position: [...spec.position],
      };
    } else if (
      targetVisual?.spatial?.anchored &&
      (actionType === 'ANIMATE' || actionType === 'UPDATE') &&
      (!vision || (targetVisual.last_spatial_timestamp ?? 0) >= vision.timestamp)
    ) {
      spatialInfo = {
        ...targetVisual.spatial,
        position: targetVisual.spatial.position ? [...targetVisual.spatial.position] : null,
      };
    } else if (vision?.visual_anchor?.available) {
      const anchor = vision.visual_anchor;
      spatialInfo = {
        anchored: true,
        anchor_type: VisualPlanner.mapVisionAnchorType(anchor.type),
        anchor_id: anchor.type ?? 'world',
        position: anchor.center ? [anchor.center[0], anchor.center[1], 0.0] : [0.5, 0.5, 0.0],
      };
    } else if (targetVisual?.spatial) {
      spatialInfo = {
        ...targetVisual.spatial,
        position: targetVisual.spatial.position ? [...targetVisual.spatial.position] : null,
      };
    }

    // 5. Representation type
    let repType: RepresentationType = '3d';
    if (textLower.includes('graph') || textLower.includes('chart')) {
      repType = 'graph';
    }

    // 6. AnimationInfo & speed scaling
    let animationInfo: AnimationInfo | null = null;
    const prevSpeed = targetVisual?.animation?.speed ?? 1.0;
    let nextSpeed = prevSpeed;

    const speedModifier =
      speedRel?.object.toLowerCase() ??
      (/\bfaster\b/.test(textLower) ? 'faster' : /\bslower\b/.test(textLower) ? 'slower' : null);

    if (speedModifier === 'faster') {
      nextSpeed = Math.min(4.0, Math.max(0.25, Number((prevSpeed * 1.5).toFixed(4))));
    } else if (speedModifier === 'slower') {
      nextSpeed = Math.min(4.0, Math.max(0.25, Number((prevSpeed * 0.6).toFixed(4))));
    }

    const extractAnimationName = (): string | null => {
      if (animRel) return normalizeAnimationName(animRel.object);
      const phraseOrder: Array<[string, string]> = [
        ['pause the animation', 'pause'],
        ['resume the animation', 'resume'],
        ['stop the animation', 'stop'],
        ['pause animation', 'pause'],
        ['resume animation', 'resume'],
        ['stop animation', 'stop'],
        ['pause animating', 'pause'],
        ['resume animating', 'resume'],
        ['stop animating', 'stop'],
        ['pause', 'pause'],
        ['resume', 'resume'],
        ['stop', 'stop'],
        ['rotate', 'rotate'],
        ['orbit', 'orbit'],
        ['bounce', 'bounce'],
        ['fall', 'fall'],
        ['hover', 'hover'],
        ['pulse', 'pulse'],
        ['swing', 'swing'],
        ['shake', 'shake'],
        ['spin', 'spin'],
        ['flip', 'flip'],
        ['run', 'run'],
        ['stand', 'stand'],
      ];
      for (const [phrase, name] of phraseOrder) {
        if (textLower.includes(phrase)) return name;
      }
      return null;
    };

    if (actionType === 'ANIMATE') {
      const detected = extractAnimationName();
      const animType =
        detected ?? targetVisual?.animation?.type ?? (speedModifier ? 'spin' : 'rotate');
      const animState =
        animType === 'pause'
          ? 'paused'
          : animType === 'stop'
            ? 'stopped'
            : animType === 'resume'
              ? 'resumed'
              : animType;

      animationInfo = {
        type: animType,
        state: animState,
        speed: animType === 'stop' ? 1.0 : nextSpeed,
        direction: targetVisual?.animation?.direction ?? 1.0,
        intensity: targetVisual?.animation?.intensity ?? 1.0,
        transition_seconds: 0.25,
        axis: targetVisual?.animation?.axis ?? 'y',
        distance: targetVisual?.animation?.distance ?? 0.5,
        loop: true,
        target_node: null,
        pivot_node: null,
      };
    } else if (actionType === 'CREATE') {
      const detected = extractAnimationName();
      if (detected) {
        animationInfo = {
          type: detected,
          state: detected,
          speed: 1.0,
          direction: 1.0,
          intensity: 1.0,
          transition_seconds: 0.25,
          axis: 'y',
          distance: 0.5,
          loop: true,
          target_node: null,
          pivot_node: null,
        };
      }
    } else if ((actionType === 'UPDATE' || actionType === 'MOVE') && targetVisual?.animation) {
      animationInfo = { ...targetVisual.animation };
    }

    // 7. Confidence score
    const activitySum = nlpEvent.speaker_activity.reduce((acc, a) => acc + a.confidence, 0);
    const semanticConf = activitySum / Math.max(1, nlpEvent.speaker_activity.length);
    const refConf = targetVisual ? 1.0 : 0.8;
    const spatialConf = spatialInfo.anchored ? 0.9 : 0.5;
    const overallConf = Number(
      ((semanticConf + refConf + spatialConf + opportunityConfidence) / 4.0).toFixed(4)
    );

    const confidence: ConfidenceScore = {
      overall: overallConf,
      semantic: Number(semanticConf.toFixed(4)),
      reference: refConf,
      spatial: spatialConf,
      opportunity: opportunityConfidence,
    };

    return {
      event_id: eventId,
      timestamp: nlpEvent.timestamp,
      action: actionType,
      visual_id: primaryEntityId,
      concept,
      representation: {
        type: repType,
        description: `Representation for ${concept}`,
      },
      semantic_state: semanticState,
      spatial: spatialInfo,
      animation: animationInfo,
      reason: anchoredRel
        ? `Visual plan generated with NLP anchor (${anchoredRel.object}).`
        : 'Visual plan generated successfully based on opportunity.',
      confidence,
    };
  }
}

export class MultimodalFusionEngine {
  readonly contextManager: ContextManager;
  readonly visualState: VisualStateManager;
  private onPlanEmitted?: (plan: VisualPlan) => void;
  private lastNlpEvent: NormalizedNlpEvent | null = null;

  constructor(
    tracker?: SharedEntityTracker,
    onPlanEmitted?: (plan: VisualPlan) => void
  ) {
    this.contextManager = new ContextManager(tracker);
    this.visualState = new VisualStateManager();
    this.onPlanEmitted = onPlanEmitted;
  }

  processNlpUpdate(nlpEvent: NormalizedNlpEvent): VisualPlan | null {
    this.lastNlpEvent = nlpEvent;
    this.contextManager.updateFromNlp(nlpEvent);
    if (!nlpEvent.is_partial) {
      return this.triggerFusion();
    }
    return null;
  }

  processVisionUpdate(visionEvent: NormalizedVisionEvent): void {
    this.contextManager.updateFromVision(visionEvent);
  }

  private triggerFusion(): VisualPlan | null {
    if (!this.lastNlpEvent) return null;
    const nlpEvent = this.lastNlpEvent;

    const evaluation = OpportunityDetector.evaluate(
      nlpEvent,
      this.contextManager.getContext(),
      this.visualState
    );

    const plan = VisualPlanner.plan(
      nlpEvent,
      this.contextManager,
      this.visualState,
      evaluation.confidence,
      evaluation.reason
    );

    if (plan.action !== 'NONE' && plan.visual_id) {
      const colorProp = plan.semantic_state?.properties.find((p) => p.startsWith('color:'));
      const colorVal = colorProp ? colorProp.split(':')[1] : undefined;
      const visionTs = this.contextManager.getContext().last_vision_event?.timestamp ?? 0;
      const hasExplicitAnchor = nlpEvent.relationships.some((r) => r.predicate === 'anchored_on');

      if (plan.action === 'CREATE') {
        this.visualState.createVisual({
          visual_id: plan.visual_id,
          concept: plan.concept ?? 'unknown',
          representation: plan.representation,
          spatial: plan.spatial,
          animation: plan.animation,
          color: colorVal ?? null,
          status: 'active',
          last_spatial_timestamp: hasExplicitAnchor ? nlpEvent.timestamp : visionTs,
        });
        this.contextManager.setActiveEntity(plan.visual_id, plan.concept ?? 'unknown');
      } else if (
        plan.action === 'UPDATE' ||
        plan.action === 'MOVE' ||
        plan.action === 'ANIMATE'
      ) {
        const updates: Partial<ActiveVisual> = {
          representation: plan.representation,
          spatial: plan.spatial,
          animation: plan.animation,
        };
        if (colorVal) {
          updates.color = colorVal;
        }
        if (plan.action === 'MOVE' || hasExplicitAnchor) {
          updates.last_spatial_timestamp = nlpEvent.timestamp;
        }
        this.visualState.updateVisual(plan.visual_id, updates);
        this.contextManager.setActiveEntity(plan.visual_id, plan.concept ?? 'unknown');
      } else if (plan.action === 'REMOVE') {
        this.visualState.removeVisual(plan.visual_id);
        this.contextManager.clearActiveEntity();
      }
    }

    this.onPlanEmitted?.(plan);
    return plan;
  }

  getActiveVisual(): ActiveVisual | null {
    const activeId = this.contextManager.getActiveEntity().entityId;
    if (activeId) {
      const vis = this.visualState.getVisual(activeId);
      if (vis) return vis;
    }
    return this.visualState.getMostRecentVisual();
  }
}

export class MagicMirrorPipeline {
  readonly tracker: SharedEntityTracker;
  readonly fastProcessor: FastProcessor;
  readonly semanticExtractor: SemanticExtractor;
  readonly fusionEngine: MultimodalFusionEngine;

  constructor(
    catalog: CatalogModelEntry[] = [],
    onPlanEmitted?: (plan: VisualPlan) => void
  ) {
    this.tracker = new DefaultEntityTracker();
    this.fastProcessor = new FastProcessor(this.tracker);
    this.semanticExtractor = new SemanticExtractor(catalog, this.tracker);
    this.fusionEngine = new MultimodalFusionEngine(this.tracker, onPlanEmitted);
  }

  setCatalog(catalog: CatalogModelEntry[]): void {
    this.semanticExtractor.setCatalog(catalog);
  }

  processVision(visionEvent: NormalizedVisionEvent): void {
    this.fusionEngine.processVisionUpdate(visionEvent);
  }

  processText(text: string): PipelineStepResult {
    const trimmed = text.trim();
    let parser: 'deterministic' | 'semantic' | 'none' = 'none';
    let nlpEvent: NormalizedNlpEvent | null = null;

    const fastRaw = this.fastProcessor.parseCommand(trimmed);
    if (fastRaw) {
      parser = 'deterministic';
      nlpEvent = rawPayloadToNormalizedNlpEvent(fastRaw);
    } else {
      const semEvent = this.semanticExtractor.extract(trimmed);
      if (semEvent) {
        parser = 'semantic';
        nlpEvent = semEvent;
      }
    }

    if (!nlpEvent) {
      const emptyEvent: NormalizedNlpEvent = {
        timestamp: Date.now() / 1000,
        is_partial: false,
        text_segment: trimmed,
        speaker_activity: [{ intent: 'casual', confidence: 0.5 }],
        entities: [],
        relationships: [],
        explicit_information: [],
        inferred_information: [],
        coreference_resolutions: [],
        explanation_state: null,
      };
      const opp = OpportunityDetector.evaluate(
        emptyEvent,
        this.fusionEngine.contextManager.getContext(),
        this.fusionEngine.visualState
      );
      const plan =
        this.fusionEngine.processNlpUpdate(emptyEvent) ??
        VisualPlanner.plan(
          emptyEvent,
          this.fusionEngine.contextManager,
          this.fusionEngine.visualState,
          opp.confidence,
          opp.reason
        );
      return { utterance: trimmed, parser: 'none', nlpEvent: emptyEvent, opportunity: opp, plan };
    }

    const opp = OpportunityDetector.evaluate(
      nlpEvent,
      this.fusionEngine.contextManager.getContext(),
      this.fusionEngine.visualState
    );
    const plan =
      this.fusionEngine.processNlpUpdate(nlpEvent) ??
      VisualPlanner.plan(
        nlpEvent,
        this.fusionEngine.contextManager,
        this.fusionEngine.visualState,
        opp.confidence,
        opp.reason
      );

    return {
      utterance: trimmed,
      parser,
      nlpEvent,
      opportunity: opp,
      plan,
    };
  }

  summonConcept(conceptName: string): PipelineStepResult {
    return this.processText(`Show me ${conceptName}`);
  }
}
