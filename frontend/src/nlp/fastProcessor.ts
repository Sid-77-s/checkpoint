import type {
  ActiveEntityState,
  CoreferenceResolution,
  Entity,
  NlpIntent,
  NormalizedNlpEvent,
  RawNlpPayload,
  SemanticRelationship,
  SharedEntityTracker,
} from '../types/mirror.js';

const STEEL_BALL_ALIASES = [
  'show me the steel ball',
  'summon the steel ball',
  'spin the steel ball',
  'green steel ball',
  'the steel ball',
  'steel ball run',
  'steel ball',
  'gyro zeppeli',
  'gyro',
  'jojo',
  'jo jo',
  'j-o',
  'joe joe',
] as const;

const STEEL_BALL_CONTROL_ALIASES = new Set<string>([
  'steel ball',
  'green steel ball',
  'steel ball run',
  'gyro',
  'gyro zeppeli',
  'jojo',
  'jo jo',
  'j-o',
  'joe joe',
]);

const TRIGGER_LEAD_PREFIX =
  /^(?:hey|imagine|show me|activate|summon|spawn|start|spin|create|draw|make)\s+/i;

export function normalizeTriggerText(text: string): string {
  return text
    .toLowerCase()
    .replace(/[^\w\s-]/g, ' ')
    .replace(/\s*-\s*/g, '-')
    .replace(/\s+/g, ' ')
    .trim();
}

export function matchSteelBallTrigger(text: string): [string, string] | null {
  const norm = normalizeTriggerText(text);
  if (!norm) return null;

  for (const alias of STEEL_BALL_ALIASES) {
    if (norm === alias) return [norm, alias];
  }

  const stripped = norm.replace(TRIGGER_LEAD_PREFIX, '').trim();
  if (stripped !== norm) {
    for (const alias of STEEL_BALL_ALIASES) {
      if (stripped === alias) return [norm, alias];
    }
  }
  return null;
}

const FILLER_PREFIX_RE =
  /^(?:(?:now|please|okay|ok|hey|well|so|just|alright|let's|lets|can you|could you|would you)(?:[,.:!?]+)?\s+)+/i;
const QUESTION_PREFIX_RE = /^(?:can you|could you|would you)\b/i;

const DISALLOWED_TOKEN_RE =
  /\b(it|this|that|these|those|not|don't|do not|but|and|or|then|left|right|above|below|beside|behind|between)\b/i;

const FOLLOWUP_DISALLOWED_RE = /\b(not|don't|do not|but|and|or|then|maybe)\b|,/i;

const FAST_COMMAND_RE =
  /^(?:(imagine|show me|visualize|display|render|bring up|give me|create|draw|make|show)|(update|change|move|put|animate|remove|delete|hide))\s+(?:(?:a|an|the)\s+)?(.+?)[.!?]?$/i;

const EXISTENTIAL_ANCHOR_RE =
  /^(?:there is|there's|i have)\s+(?:(?:a|an|the)\s+)?(.+?)\s+(on my left hand|on my right hand|on my left palm|on my right palm|onto my left hand|onto my right hand|on my hand|on my palm|on hand|onto my hand|on my head|on the head|on my desk|on the desk|on the table|on a desk|on a table|onto the table|onto my desk|in front of me)[.!?]?$/i;

const EXPLICIT_ANIM_RE =
  /^(rotate|spin|orbit|bounce|fall|hover|pulse|swing|shake|flip)\s+(?:(?:a|an|the)\s+)?(.+?)[.!?]?$/i;

const MAKE_ANIM_RE =
  /^make\s+(?:(?:a|an|the)\s+)?(.+?)\s+(rotate|spin|orbit|bounce|fall|hover|pulse|swing|shake|flip|run|stand|stop)[.!?]?$/i;

const COLOR_UPDATE_RE =
  /^(?:change|update|make|turn)\s+(?:(?:a|an|the)\s+)?(.+?)\s+(?:to\s+)?(red|blue|green|yellow|black|white|orange|purple|pink|brown|gray|grey)[.!?]?$/i;

const EXPLAIN_OR_STRUCT_RE =
  /^(?:explain how (?:a|an|the)?\s*(.+?)\s*works|show (?:me )?(?:the )?structure of (?:a|an|the )?(.+?))[.!?]?$/i;

const ANIM_MAP: Record<string, string> = {
  rotate: 'rotating',
  spin: 'spinning',
  orbit: 'orbiting',
  bounce: 'bouncing',
  fall: 'falling',
  hover: 'hovering',
  pulse: 'pulsing',
  swing: 'swinging',
  shake: 'shaking',
  flip: 'flipping',
  run: 'running',
  stand: 'standing',
  stop: 'stop',
  pause: 'pause',
  resume: 'resume',
};

const COLORS = new Set<string>([
  'red',
  'blue',
  'green',
  'yellow',
  'black',
  'white',
  'orange',
  'purple',
  'pink',
  'brown',
  'gray',
  'grey',
]);

const COMPOUND_COLOR_CONCEPTS = new Set<string>([
  'black hole',
  'red blood cell',
  'white blood cell',
  'white dwarf',
  'red giant',
]);

const ANCHORS: Record<string, 'hand' | 'head' | 'desk' | 'person'> = {
  'on my left hand': 'hand',
  'on my right hand': 'hand',
  'onto my left hand': 'hand',
  'onto my right hand': 'hand',
  'on my left palm': 'hand',
  'on my right palm': 'hand',
  'on my hand': 'hand',
  'on my palm': 'hand',
  'on hand': 'hand',
  'onto my hand': 'hand',
  'on my head': 'head',
  'on the head': 'head',
  'on the desk': 'desk',
  'on the table': 'desk',
  'on my desk': 'desk',
  'on a desk': 'desk',
  'on a table': 'desk',
  'onto the table': 'desk',
  'onto my desk': 'desk',
  'in front of me': 'person',
};

const SORTED_ANCHORS = Object.entries(ANCHORS).sort((a, b) => b[0].length - a[0].length);
const ANCHOR_OPTION_RE = SORTED_ANCHORS.map(([k]) => k.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('|');

const FOLLOWUP_ANIM_MAKE_RE =
  /^make\s+(it|this|that)\s+(rotate|spin|orbit|bounce|fall|hover|pulse|swing|shake|flip|run|stand|stop)(?:\s+(faster|slower))?$/i;

const FOLLOWUP_ANIM_ANIMATE_RE =
  /^animate\s+(it|this|that)\s+to\s+(rotate|spin|orbit|bounce|fall|hover|pulse|swing|shake|flip|run|stand|stop|pause|resume)(?:\s+(faster|slower))?$/i;

const FOLLOWUP_ANIM_VERB_RE =
  /^(rotate|spin|orbit|bounce|fall|hover|pulse|swing|shake|flip|stop|pause|resume)\s+(it|this|that)(?:\s+(faster|slower))?$/i;

const FOLLOWUP_ANIM_CONTROL_RE =
  /^(stop|pause|resume)(?:\s+(?:the\s+)?(?:animation|animating))?$/i;

const FOLLOWUP_SPEED_ONLY_RE =
  /^(?:make\s+(it|this|that)\s+)?(faster|slower)$/i;

const FOLLOWUP_COLOR_RE =
  /^(?:make|turn|color|change|update)\s+(it|this|that)\s+(?:to\s+)?(red|blue|green|yellow|black|white|orange|purple|pink|brown|gray|grey)$/i;

const FOLLOWUP_MOVE_RE = new RegExp(
  `^(?:move|put)\\s+(it|this|that)\\s+(${ANCHOR_OPTION_RE})$`,
  'i'
);

const FOLLOWUP_REMOVE_RE = /^(?:remove|delete|hide)\s+(it|this|that)$/i;

export function stripLeadingFillers(textClean: string): [string, boolean] {
  let isPolite = false;
  let work = textClean;
  while (true) {
    const m = FILLER_PREFIX_RE.exec(work);
    if (!m) break;
    const prefix = m[0];
    if (QUESTION_PREFIX_RE.test(prefix)) {
      isPolite = true;
    }
    work = work.slice(prefix.length).trim();
  }
  if (work.endsWith('?')) {
    work = work.replace(/\?+$/, '').trim();
  }
  return [work, isPolite];
}

function extractAnchor(body: string): [string, 'hand' | 'head' | 'desk' | 'person' | null] {
  for (const [phrase, value] of SORTED_ANCHORS) {
    const suffix = ` ${phrase}`;
    if (body.endsWith(suffix)) {
      return [body.slice(0, -suffix.length).trim(), value];
    }
  }
  return [body, null];
}

export function buildNlpPayload(
  textClean: string,
  intent: NlpIntent,
  concept: string,
  options: {
    entityId?: string;
    status?: string;
    relationships?: SemanticRelationship[];
    explicitInfo?: string[];
    inferredInfo?: string[];
    coreferences?: CoreferenceResolution[];
    parser?: 'deterministic' | 'semantic';
  } = {}
): RawNlpPayload {
  const eid = options.entityId || concept.replace(/\s+/g, '_');
  const entity: Entity = {
    id: eid,
    name: concept,
    class: 'object',
    status: options.status ?? 'new_explicit',
  };
  return {
    timestamp: Date.now() / 1000,
    is_partial: false,
    text_segment: textClean,
    speaker_activity: [{ intent, confidence: 1.0 }],
    semantic_graph: {
      entities: [entity],
      relationships: options.relationships ?? [],
      quantities: [],
    },
    explicit_information: options.explicitInfo ?? [],
    inferred_information: options.inferredInfo ?? [],
    coreference_resolutions: options.coreferences ?? [],
    explanation_state: {
      current_topic: concept,
      active_concept: concept,
      recent_entities: [concept],
    },
    parser: options.parser ?? 'deterministic',
  };
}

export function rawPayloadToNormalizedNlpEvent(payload: RawNlpPayload): NormalizedNlpEvent {
  return {
    timestamp: payload.timestamp ?? Date.now() / 1000,
    is_partial: Boolean(payload.is_partial),
    text_segment: payload.text_segment ?? '',
    speaker_activity: payload.speaker_activity ?? [],
    entities: payload.semantic_graph?.entities ?? [],
    relationships: payload.semantic_graph?.relationships ?? [],
    explicit_information: payload.explicit_information ?? [],
    inferred_information: payload.inferred_information ?? [],
    coreference_resolutions: payload.coreference_resolutions ?? [],
    explanation_state: payload.explanation_state ?? null,
    parser: payload.parser,
  };
}

export function parseSimpleCommand(text: string): RawNlpPayload | null {
  const textClean = text.trim();
  if (!textClean) return null;

  if (matchSteelBallTrigger(textClean) !== null) {
    return buildNlpPayload(textClean, 'demonstrating', 'steel ball', {
      relationships: [
        { subject: 'steel ball', predicate: 'anchored_on', object: 'hand', type: 'spatial', confidence: 1.0 },
        { subject: 'steel ball', predicate: 'animation', object: 'spin', type: 'action', confidence: 1.0 },
      ],
      explicitInfo: ['steel ball anchored on hand', 'steel ball spin'],
    });
  }

  const [workText] = stripLeadingFillers(textClean);
  if (!workText) return null;

  // Allow 'left'/'right' only inside explicit supported hand/palm anchors
  const guardText = workText.replace(/\bon(?:to)? my (?:left|right) (?:hand|palm)\b/gi, 'on my hand');
  if (DISALLOWED_TOKEN_RE.test(guardText)) {
    return null;
  }

  let anchor: 'hand' | 'head' | 'desk' | 'person' | null = null;
  let actionDetail: string | null = null;
  let explicitColor: string | null = null;
  let verb = '';
  let body = '';

  const mExist = EXISTENTIAL_ANCHOR_RE.exec(workText);
  const mColor = !mExist ? COLOR_UPDATE_RE.exec(workText) : null;
  const mMakeAnim = !mExist && !mColor ? MAKE_ANIM_RE.exec(workText) : null;
  const mImpAnim = !mExist && !mColor && !mMakeAnim ? EXPLICIT_ANIM_RE.exec(workText) : null;
  const mFast = !mExist && !mColor && !mMakeAnim && !mImpAnim ? FAST_COMMAND_RE.exec(workText) : null;

  if (mExist) {
    verb = 'show me';
    body = mExist[1].trim().toLowerCase();
    anchor = ANCHORS[mExist[2].trim().toLowerCase()] ?? null;
  } else if (mColor) {
    verb = 'update_color';
    body = mColor[1].trim().toLowerCase();
    explicitColor = mColor[2].trim().toLowerCase();
  } else if (mMakeAnim) {
    verb = 'animate';
    body = mMakeAnim[1].trim().toLowerCase();
    actionDetail = ANIM_MAP[mMakeAnim[2].trim().toLowerCase()] ?? null;
  } else if (mImpAnim) {
    verb = 'animate';
    body = mImpAnim[2].trim().toLowerCase();
    actionDetail = ANIM_MAP[mImpAnim[1].trim().toLowerCase()] ?? null;
  } else if (mFast) {
    const lead = mFast[1];
    const action = mFast[2] || 'create';
    body = mFast[3].trim().toLowerCase();
    verb = (lead || action).toLowerCase();
  } else {
    const m2 = EXPLAIN_OR_STRUCT_RE.exec(workText);
    if (!m2) return null;
    body = (m2[1] || m2[2]).trim().toLowerCase();
    verb = m2[1] ? 'explain' : 'show me';
  }

  if (verb === 'update' || verb === 'change') {
    return null;
  }

  if (verb === 'animate' && actionDetail === null) {
    for (const [animVerb, animValue] of Object.entries(ANIM_MAP)) {
      const phrase = ` to ${animVerb}`;
      if (body.endsWith(phrase)) {
        body = body.slice(0, -phrase.length).trim();
        actionDetail = animValue;
        break;
      }
    }
    if (actionDetail === null) return null;
  }

  if (anchor === null) {
    [body, anchor] = extractAnchor(body);
  }
  if ((verb === 'move' || verb === 'put') && anchor === null) {
    return null;
  }

  body = body.replace(/^(?:the\s+)?(?:structure|shape|model|diagram)\s+of\s+(?:an?|the\s+)?/i, '').trim();

  const words = body.split(/\s+/).filter(Boolean);
  const isCompoundColorConcept = !explicitColor && COMPOUND_COLOR_CONCEPTS.has(body);
  const modifier =
    explicitColor || (!isCompoundColorConcept && words.length > 0 && COLORS.has(words[0]) ? words[0] : null);
  const conceptWords = explicitColor || isCompoundColorConcept ? words : modifier ? words.slice(1) : words;

  if (
    conceptWords.length === 0 ||
    conceptWords.length > 4 ||
    (!isCompoundColorConcept && conceptWords.some((w) => COLORS.has(w)))
  ) {
    return null;
  }

  let concept = conceptWords.join(' ');
  let finalModifier = modifier;
  if (STEEL_BALL_CONTROL_ALIASES.has(concept) || (finalModifier === 'green' && concept === 'steel ball')) {
    concept = 'steel ball';
    finalModifier = null;
  } else if (!/^[a-z0-9]+(?: [a-z0-9]+){0,3}$/.test(concept)) {
    return null;
  }

  let intent: NlpIntent;
  if (
    verb === 'imagine' ||
    verb === 'show me' ||
    verb === 'visualize' ||
    verb === 'display' ||
    verb === 'render' ||
    verb === 'bring up' ||
    verb === 'give me' ||
    verb === 'create' ||
    verb === 'draw' ||
    verb === 'make' ||
    verb === 'show'
  ) {
    intent = 'demonstrating';
  } else if (verb === 'explain') {
    intent = 'explaining';
  } else if (
    verb === 'remove' ||
    verb === 'delete' ||
    verb === 'hide' ||
    verb === 'move' ||
    verb === 'put' ||
    verb === 'animate' ||
    verb === 'update_color'
  ) {
    intent = 'instructing';
  } else {
    return null;
  }

  const relationships: SemanticRelationship[] = [];
  const explicitInfo: string[] = [];

  if (finalModifier) {
    relationships.push({
      subject: concept,
      predicate: 'color',
      object: finalModifier,
      type: 'property',
      confidence: 1.0,
    });
    explicitInfo.push(`${concept} color ${finalModifier}`);
  }
  if (anchor) {
    relationships.push({
      subject: concept,
      predicate: 'anchored_on',
      object: anchor,
      type: 'spatial',
      confidence: 1.0,
    });
    explicitInfo.push(`${concept} anchored on ${anchor}`);
  }
  if (actionDetail) {
    relationships.push({
      subject: concept,
      predicate: 'animation',
      object: actionDetail,
      type: 'action',
      confidence: 1.0,
    });
    explicitInfo.push(`${concept} ${actionDetail}`);
  }

  return buildNlpPayload(textClean, intent, concept, {
    relationships,
    explicitInfo,
  });
}

export class DefaultEntityTracker implements SharedEntityTracker {
  private entityId: string | null = null;
  private concept: string | null = null;

  getActiveEntity(): ActiveEntityState {
    return { entityId: this.entityId, concept: this.concept };
  }

  setActiveEntity(id: string, concept: string): void {
    this.entityId = id;
    this.concept = concept;
  }

  clearActiveEntity(): void {
    this.entityId = null;
    this.concept = null;
  }
}

export class FastProcessor {
  private tracker: SharedEntityTracker;

  constructor(tracker?: SharedEntityTracker) {
    this.tracker = tracker ?? new DefaultEntityTracker();
  }

  get activeConcept(): string | null {
    return this.tracker.getActiveEntity().concept;
  }

  get activeEntityId(): string | null {
    return this.tracker.getActiveEntity().entityId;
  }

  setActiveEntity(id: string, concept: string): void {
    this.tracker.setActiveEntity(id, concept);
  }

  clearActiveEntity(): void {
    this.tracker.clearActiveEntity();
  }

  getActiveEntity(): ActiveEntityState {
    return this.tracker.getActiveEntity();
  }

  parseCommand(text: string): RawNlpPayload | null {
    const textClean = text.trim();
    if (!textClean) return null;

    const state = parseSimpleCommand(textClean);
    if (state !== null) {
      const [workText] = stripLeadingFillers(textClean);
      if (/^(?:remove|delete|hide)\b/i.test(workText)) {
        this.tracker.clearActiveEntity();
      } else {
        const ent = state.semantic_graph.entities[0];
        if (ent) {
          this.tracker.setActiveEntity(ent.id, ent.name);
        }
      }
      return state;
    }

    const { entityId, concept } = this.tracker.getActiveEntity();
    if (!concept || !entityId) {
      return null;
    }

    let [workText] = stripLeadingFillers(textClean);
    workText = workText.replace(/[.!?]+$/, '').trim();
    if (!workText || FOLLOWUP_DISALLOWED_RE.test(workText)) {
      return null;
    }

    // 1. Animation follow-ups
    const mMake = FOLLOWUP_ANIM_MAKE_RE.exec(workText);
    const mAnimTo = !mMake ? FOLLOWUP_ANIM_ANIMATE_RE.exec(workText) : null;
    const mVerb = !mMake && !mAnimTo ? FOLLOWUP_ANIM_VERB_RE.exec(workText) : null;
    const mCtrl = !mMake && !mAnimTo && !mVerb ? FOLLOWUP_ANIM_CONTROL_RE.exec(workText) : null;
    const mSpeedOnly = !mMake && !mAnimTo && !mVerb && !mCtrl ? FOLLOWUP_SPEED_ONLY_RE.exec(workText) : null;

    if (mMake || mAnimTo || mVerb || mCtrl) {
      let animWord = '';
      let ref = 'it';
      let speedMod: string | undefined;

      if (mMake) {
        ref = mMake[1].toLowerCase();
        animWord = mMake[2].toLowerCase();
        speedMod = mMake[3]?.toLowerCase();
      } else if (mAnimTo) {
        ref = mAnimTo[1].toLowerCase();
        animWord = mAnimTo[2].toLowerCase();
        speedMod = mAnimTo[3]?.toLowerCase();
      } else if (mVerb) {
        animWord = mVerb[1].toLowerCase();
        ref = mVerb[2].toLowerCase();
        speedMod = mVerb[3]?.toLowerCase();
      } else if (mCtrl) {
        animWord = mCtrl[1].toLowerCase();
        ref = 'it';
      }

      const animVal = ANIM_MAP[animWord] ?? animWord;
      const relationships: SemanticRelationship[] = [
        {
          subject: entityId,
          predicate: 'animation',
          object: animVal,
          type: 'action',
          confidence: 1.0,
        },
      ];
      const explicitInfo = [`${concept} ${animVal}`];

      if (speedMod === 'faster' || speedMod === 'slower') {
        relationships.push({
          subject: entityId,
          predicate: 'speed_modifier',
          object: speedMod,
          type: 'action',
          confidence: 1.0,
        });
        explicitInfo.push(`${concept} ${animVal} ${speedMod}`);
      }

      return buildNlpPayload(textClean, 'instructing', concept, {
        entityId,
        status: 'existing_explicit',
        relationships,
        explicitInfo,
        coreferences: [{ text_reference: ref, resolved_entity: entityId }],
      });
    }

    if (mSpeedOnly) {
      const ref = (mSpeedOnly[1] || 'it').toLowerCase();
      const speedMod = mSpeedOnly[2].toLowerCase();
      return buildNlpPayload(textClean, 'instructing', concept, {
        entityId,
        status: 'existing_explicit',
        relationships: [
          {
            subject: entityId,
            predicate: 'speed_modifier',
            object: speedMod,
            type: 'action',
            confidence: 1.0,
          },
        ],
        explicitInfo: [`${concept} ${speedMod}`],
        coreferences: [{ text_reference: ref, resolved_entity: entityId }],
      });
    }

    // 2. Color follow-up
    const mColor = FOLLOWUP_COLOR_RE.exec(workText);
    if (mColor) {
      const ref = mColor[1].toLowerCase();
      const color = mColor[2].toLowerCase();
      return buildNlpPayload(textClean, 'instructing', concept, {
        entityId,
        status: 'existing_explicit',
        relationships: [
          {
            subject: entityId,
            predicate: 'color',
            object: color,
            type: 'property',
            confidence: 1.0,
          },
        ],
        explicitInfo: [`${concept} color ${color}`],
        coreferences: [{ text_reference: ref, resolved_entity: entityId }],
      });
    }

    // 3. Spatial move follow-up
    const mMove = FOLLOWUP_MOVE_RE.exec(workText);
    if (mMove) {
      const ref = mMove[1].toLowerCase();
      const anchorPhrase = mMove[2].toLowerCase();
      const anchor = ANCHORS[anchorPhrase];
      if (anchor) {
        return buildNlpPayload(textClean, 'instructing', concept, {
          entityId,
          status: 'existing_explicit',
          relationships: [
            {
              subject: entityId,
              predicate: 'anchored_on',
              object: anchor,
              type: 'spatial',
              confidence: 1.0,
            },
          ],
          explicitInfo: [`${concept} anchored on ${anchor}`],
          coreferences: [{ text_reference: ref, resolved_entity: entityId }],
        });
      }
    }

    // 4. Removal follow-up
    const mRemove = FOLLOWUP_REMOVE_RE.exec(workText);
    if (mRemove) {
      const ref = mRemove[1].toLowerCase();
      this.tracker.clearActiveEntity();
      return buildNlpPayload(textClean, 'instructing', concept, {
        entityId,
        status: 'existing_explicit',
        coreferences: [{ text_reference: ref, resolved_entity: entityId }],
      });
    }

    return null;
  }

  parseToNormalizedEvent(text: string): NormalizedNlpEvent | null {
    const raw = this.parseCommand(text);
    return raw ? rawPayloadToNormalizedNlpEvent(raw) : null;
  }
}
