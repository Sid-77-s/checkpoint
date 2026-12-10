import type {
  CatalogModelEntry,
  CoreferenceResolution,
  NlpIntent,
  NormalizedNlpEvent,
  RawNlpPayload,
  SemanticRelationship,
  SharedEntityTracker,
} from '../types/mirror.js';
import {
  buildNlpPayload,
  DefaultEntityTracker,
  matchSteelBallTrigger,
  rawPayloadToNormalizedNlpEvent,
  stripLeadingFillers,
} from './fastProcessor.js';

const PROCEDURAL_CONCEPTS = [
  'water molecule',
  'h2o',
  'co2',
  'carbon dioxide',
  'oxygen atom',
  'hydrogen atom',
  'atom',
  'solar system',
  'wave',
  'heart',
  'human heart',
  'gear train',
  'electrical circuit',
  'circuit',
  'steel ball',
] as const;

const PROCEDURAL_CANONICAL: Record<string, string> = {
  h2o: 'water molecule',
  co2: 'carbon dioxide',
  'gear train': 'planetary gear',
  circuit: 'electrical circuit',
  heart: 'human heart',
};

const SPEECH_SYNONYM_MAP: Record<string, string> = {
  puppy: 'dog',
  doggy: 'dog',
  hound: 'dog',
  kitty: 'cat',
  kitten: 'cat',
  feline: 'cat',
  globe: 'earth',
  world: 'earth',
  planet: 'saturn',
  spaceship: 'rocket',
  spacecraft: 'rocket',
  starship: 'rocket',
  dino: 'dinosaur',
  trex: 'tyrannosaurus',
  't rex': 'tyrannosaurus',
  chopper: 'helicopter',
  plane: 'airplane',
  jet: 'airplane',
  aeroplane: 'airplane',
  bike: 'bicycle',
  motorbike: 'motorcycle',
  cycle: 'bicycle',
  skull: 'human skull',
  galaxy: 'solar system',
  universe: 'solar system',
  cup: 'coffee mug',
  mug: 'coffee mug',
  bottle: 'water bottle',
  ball: 'soccer ball',
  football: 'soccer ball',
  guitar: 'acoustic guitar',
  piano: 'grand piano',
  tree: 'oak tree',
  flower: 'sunflower',
  shoe: 'sneaker',
  watch: 'wristwatch',
  phone: 'smartphone',
  mobile: 'smartphone',
  laptop: 'laptop computer',
  computer: 'laptop computer',
  chair: 'wooden chair',
  table: 'wooden table',
  lamp: 'desk lamp',
  sword: 'medieval sword',
  shield: 'knight shield',
  crown: 'royal crown',
  diamond: 'cut diamond',
  gem: 'cut diamond',
  fruit: 'apple',
  orb: 'steel ball',
  gyro: 'steel ball',
  jojo: 'steel ball',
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

const TOKEN_STOP_WORDS = new Set<string>([
  'the',
  'and',
  'for',
  'with',
  'from',
  'this',
  'that',
  'these',
  'those',
  'into',
  'onto',
  'your',
  'our',
  'are',
  'was',
  'were',
  'has',
  'have',
  'had',
  'can',
  'could',
  'would',
  'will',
  'what',
  'which',
  'who',
  'how',
  'why',
  'when',
  'where',
  'about',
  'show',
  'make',
  'turn',
  'move',
  'put',
  'pause',
  'resume',
  'stop',
  'animation',
  'animating',
  'one',
  'fast',
  'big',
  'free',
  'test',
  'just',
  'not',
  'now',
  'out',
  'yes',
  'yeah',
]);

const SPATIAL_PATTERNS: Array<{ re: RegExp; anchor: 'hand' | 'head' | 'desk' | 'person' }> = [
  { re: /\bon(?:to)? my (?:left |right )?(?:hand|palm)\b/i, anchor: 'hand' },
  { re: /\bon hand\b/i, anchor: 'hand' },
  { re: /\bon (?:my|the) head\b/i, anchor: 'head' },
  { re: /\bon(?:to)? (?:my|the|a) (?:desk|table)\b/i, anchor: 'desk' },
  { re: /\bin front of me\b/i, anchor: 'person' },
];

const CASUAL_PAST_ANECDOTE_RE =
  /^(?:i|we|my\s+\w+|he|she|they)\s+(?:saw|watched|met|visited|ate|drank|bought|found|heard|went|had|got)\b/i;

const POLITE_ERRAND_RE =
  /\b(?:can you|could you|would you mind|hey,?\s*can you)\s+(?:grab|bring|pass|get|hand|pick up|fetch)\b/i;

const GREETING_OR_FILLER_RE =
  /^(?:hi|hello|hey|good morning|good afternoon|good evening|thanks|thank you|bye|goodbye|see you|never mind|ok|okay|alright|cool|nice|wow)[.!?\s]*$/i;

const VISUAL_IMPERATIVE_RE =
  /\b(?:show|visualize|display|render|imagine|create|generate|spawn|summon|build|draw|make|explain|demonstrate|animate|spin|rotate|orbit|bounce|move|put|remove|delete|hide|structure of|pull up|give me)\b/i;

const UNRESOLVED_FOLLOWUP_RE =
  /^(?:(?:now|please|okay|ok|hey|well|so|just|alright|let's|lets|can you|could you|would you)(?:[,.:!?]+)?\s+)*(?:(?:move|put|make|turn|color|change|update|remove|delete|hide|animate|spin|rotate|bounce|orbit|fall|hover|pulse|swing|shake|flip|pause|resume|stop)\s+(?:it|this|that)\b|(?:pause|resume|stop)(?:\s+(?:the\s+)?(?:animation|animating))?[.!?\s]*$)/i;

function normalizeKey(value: string): string {
  return value
    .toLowerCase()
    .replace(/[^\w\s-]/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

function singularize(word: string): string {
  if (word.length > 3 && word.endsWith('ies')) {
    return `${word.slice(0, -3)}y`;
  }
  if (word.length > 3 && word.endsWith('es') && !word.endsWith('ses')) {
    return word.slice(0, -2);
  }
  if (word.length > 2 && word.endsWith('s') && !word.endsWith('ss')) {
    return word.slice(0, -1);
  }
  return word;
}

export class SemanticExtractor {
  private catalog: CatalogModelEntry[] = [];
  private exactIndex = new Map<string, CatalogModelEntry>();
  private aliasIndex = new Map<string, CatalogModelEntry>();
  private tokenIndex = new Map<string, CatalogModelEntry[]>();
  private tracker: SharedEntityTracker;

  constructor(catalog: CatalogModelEntry[] = [], tracker?: SharedEntityTracker) {
    this.tracker = tracker ?? new DefaultEntityTracker();
    this.setCatalog(catalog);
  }

  setCatalog(catalog: CatalogModelEntry[]): void {
    this.catalog = catalog;
    this.exactIndex.clear();
    this.aliasIndex.clear();
    this.tokenIndex.clear();

    for (const entry of catalog) {
      const normName = normalizeKey(entry.name);
      if (normName) {
        this.exactIndex.set(normName, entry);
      }
      for (const alias of entry.aliases ?? []) {
        const normAlias = normalizeKey(alias);
        if (normAlias && !this.aliasIndex.has(normAlias)) {
          this.aliasIndex.set(normAlias, entry);
        }
      }
      const tokens = new Set(
        [normName, ...(entry.aliases ?? []).map(normalizeKey)]
          .join(' ')
          .split(' ')
          .filter((t) => t.length >= 2 && !COLORS.has(t) && !TOKEN_STOP_WORDS.has(t))
      );
      for (const tok of tokens) {
        const list = this.tokenIndex.get(tok) ?? [];
        list.push(entry);
        this.tokenIndex.set(tok, list);
      }
    }
  }

  getCatalog(): CatalogModelEntry[] {
    return this.catalog;
  }

  setActiveEntity(id: string, concept: string): void {
    this.tracker.setActiveEntity(id, concept);
  }

  clearActiveEntity(): void {
    this.tracker.clearActiveEntity();
  }

  classifyIntent(text: string, matchedConcept: string | null, isConciseNounPhrase: boolean): NlpIntent {
    const lower = text.trim().toLowerCase();

    if (GREETING_OR_FILLER_RE.test(lower)) {
      return 'casual';
    }

    if (POLITE_ERRAND_RE.test(lower)) {
      return 'casual';
    }

    if (/\b(actually|no wait|wait no|i meant|correction)\b/i.test(lower)) {
      return 'correcting';
    }

    if (/\b(for instance|for example|consider a|take the case of|such as)\b/i.test(lower)) {
      return 'giving_example';
    }

    if (
      /\b(as a result|causes|leads to|due to this|which creates|because of)\b/i.test(lower) ||
      (/\bwhen\b/i.test(lower) &&
        /\b(drops|falls|rises|increases|decreases|cools|heats|boils|melts|freezes)\b/i.test(lower))
    ) {
      return 'cause_effect';
    }

    if (
      /\b(first|second|third|finally|step 1|step 2|firstly)\s*,/i.test(lower) ||
      (lower.startsWith('first ') && lower.includes(' then '))
    ) {
      return 'process_sequencing';
    }

    if (/\b(unlike|in contrast to|compared to|whereas|versus|vs\.?)\b/i.test(lower)) {
      return 'comparing';
    }

    if (/\b(think of|analogous to)\b/i.test(lower) && /\b(as|like)\b/i.test(lower)) {
      return 'analogy';
    }

    if (/\b(suppose we|what if|hypothetically|if we were to|imagine if)\b/i.test(lower)) {
      return 'hypothetical';
    }

    // Anecdotal past-tense chatter without visualization imperative -> casual
    if (
      (CASUAL_PAST_ANECDOTE_RE.test(lower) || /\b(yesterday|last night|last week|this morning)\b/i.test(lower)) &&
      !VISUAL_IMPERATIVE_RE.test(lower)
    ) {
      return 'casual';
    }

    if (/\b(look right here|on my palm|in this hand|watch what happens)\b/i.test(lower)) {
      return 'demonstrating';
    }

    if (
      /\b(take this|place the|place it|put the|connect the|rotate the|set the|attach the|make it|turn it|move it)\b/i.test(
        lower
      )
    ) {
      return 'instructing';
    }

    if (
      lower.endsWith('?') ||
      /^(what is|what are|why does|why is|how does|how do|where is)\b/i.test(lower)
    ) {
      return 'questioning';
    }

    if (/^(?:a|an)\s+[\w\s]+\s+is\s+(?:a|an|the)\b/i.test(lower) || /\b(is defined as|refers to)\b/i.test(lower)) {
      return 'defining';
    }

    if (/\b(how .+ works|mechanism|process|explain)\b/i.test(lower)) {
      return 'explaining';
    }

    // Concise noun-phrase / parenthetical concept prompts resolve to high-viz demonstrating
    if (isConciseNounPhrase && matchedConcept) {
      return 'demonstrating';
    }

    if (matchedConcept && VISUAL_IMPERATIVE_RE.test(lower)) {
      return 'demonstrating';
    }

    if (matchedConcept) {
      return 'describing';
    }

    return 'casual';
  }

  resolveConcept(text: string): { concept: string; entry?: CatalogModelEntry } | null {
    // Extract parenthetical hints such as "Water molecule (H2O)"
    const parenMatches = Array.from(text.matchAll(/\(([^)]+)\)/g)).map((m) => m[1].trim());
    const withoutParens = text.replace(/\([^)]*\)/g, ' ').replace(/\s+/g, ' ').trim();
    const withoutSpatial = SPATIAL_PATTERNS.reduce(
      (acc, p) => acc.replace(p.re, ' '),
      withoutParens
    )
      .replace(/\s+/g, ' ')
      .trim();
    const primaryText = withoutSpatial || withoutParens;

    const candidates: string[] = [];
    if (primaryText) candidates.push(primaryText);
    for (const p of parenMatches) {
      if (p) candidates.push(p);
    }

    // Strip leading articles/fillers from candidates
    const expanded: string[] = [];
    for (const raw of candidates) {
      const [stripped] = stripLeadingFillers(raw);
      const clean = normalizeKey(
        stripped
          .replace(/^(?:show me|give me|pull up|visualize|display|render|imagine|create|generate|spawn|summon|build|draw|make|explain|what is|a|an|the)\s+/i, '')
          .replace(/\b(?:structure|shape|model|diagram)\s+of\s+(?:a|an|the)?/i, '')
      );
      if (clean) {
        expanded.push(clean);
        const syn = SPEECH_SYNONYM_MAP[clean] ?? SPEECH_SYNONYM_MAP[singularize(clean)];
        if (syn) expanded.push(syn);
      }
      const normRaw = normalizeKey(raw);
      if (normRaw && normRaw !== clean) {
        expanded.push(normRaw);
      }
    }

    // 1. Exact catalog name match
    for (const cand of expanded) {
      const exact = this.exactIndex.get(cand);
      if (exact) {
        return { concept: exact.name.toLowerCase(), entry: exact };
      }
    }

    // 2. Alias match in catalog
    for (const cand of expanded) {
      const aliasHit = this.aliasIndex.get(cand);
      if (aliasHit) {
        return { concept: aliasHit.name.toLowerCase(), entry: aliasHit };
      }
    }

    // 3. Procedural concept match (exact or substring)
    for (const cand of expanded) {
      for (const proc of PROCEDURAL_CONCEPTS) {
        if (cand === proc || cand.includes(proc)) {
          const canonical = PROCEDURAL_CANONICAL[proc] ?? proc;
          const catEntry = this.exactIndex.get(canonical) ?? this.aliasIndex.get(canonical);
          return { concept: canonical, entry: catEntry };
        }
      }
    }

    // 4. N-gram / substring match against catalog names & aliases
    const allWords = expanded.join(' ').split(' ').filter(Boolean);
    for (let n = Math.min(4, allWords.length); n >= 1; n -= 1) {
      for (let i = 0; i <= allWords.length - n; i += 1) {
        const phrase = allWords.slice(i, i + n).join(' ');
        const exact = this.exactIndex.get(phrase) ?? this.aliasIndex.get(phrase);
        if (exact) {
          return { concept: exact.name.toLowerCase(), entry: exact };
        }
        const singularPhrase = allWords
          .slice(i, i + n)
          .map(singularize)
          .join(' ');
        const singHit = this.exactIndex.get(singularPhrase) ?? this.aliasIndex.get(singularPhrase);
        if (singHit) {
          return { concept: singHit.name.toLowerCase(), entry: singHit };
        }
        const synPhrase = SPEECH_SYNONYM_MAP[phrase] ?? SPEECH_SYNONYM_MAP[singularPhrase];
        if (synPhrase) {
          const synHit = this.exactIndex.get(synPhrase) ?? this.aliasIndex.get(synPhrase);
          if (synHit) {
            return { concept: synHit.name.toLowerCase(), entry: synHit };
          }
          if (PROCEDURAL_CONCEPTS.includes(synPhrase as (typeof PROCEDURAL_CONCEPTS)[number])) {
            return { concept: synPhrase };
          }
        }
      }
    }

    // 5. Token score fallback against catalog
    const meaningfulTokens = allWords
      .map(singularize)
      .filter((w) => w.length >= 3 && !COLORS.has(w) && !TOKEN_STOP_WORDS.has(w));
    if (meaningfulTokens.length > 0 && this.catalog.length > 0) {
      const scores = new Map<CatalogModelEntry, number>();
      for (const tok of meaningfulTokens) {
        const hits = this.tokenIndex.get(tok) ?? [];
        for (const entry of hits) {
          scores.set(entry, (scores.get(entry) ?? 0) + 1);
        }
      }
      let best: CatalogModelEntry | null = null;
      let bestScore = 0;
      for (const [entry, score] of scores.entries()) {
        if (score > bestScore) {
          best = entry;
          bestScore = score;
        }
      }
      if (best && bestScore >= 1) {
        return { concept: best.name.toLowerCase(), entry: best };
      }
    }

    return null;
  }

  private isConciseNounPhrase(text: string): boolean {
    const clean = text
      .replace(/\([^)]*\)/g, ' ')
      .replace(/[.!?]+$/g, '')
      .replace(/\s+/g, ' ')
      .trim();
    if (!clean) return false;
    const words = clean.split(' ');
    if (words.length > 6) return false;
    if (CASUAL_PAST_ANECDOTE_RE.test(clean)) return false;
    if (/\b(yesterday|last night|last week|please|grab|pass|coffee)\b/i.test(clean)) return false;
    // Reject full conversational sentences with conjugated personal verbs
    if (/\b(i|we|you|he|she|they)\s+(am|are|is|was|were|have|had|saw|want|like|think)\b/i.test(clean)) {
      return false;
    }
    return true;
  }

  extractRaw(text: string): RawNlpPayload | null {
    const textClean = text.trim();
    if (!textClean) return null;

    if (matchSteelBallTrigger(textClean) !== null) {
      this.tracker.setActiveEntity('steel_ball', 'steel ball');
      return buildNlpPayload(textClean, 'demonstrating', 'steel ball', {
        relationships: [
          { subject: 'steel ball', predicate: 'anchored_on', object: 'hand', type: 'spatial', confidence: 1.0 },
          { subject: 'steel ball', predicate: 'animation', object: 'spin', type: 'action', confidence: 1.0 },
        ],
        explicitInfo: ['steel ball anchored on hand', 'steel ball spin'],
        parser: 'semantic',
      });
    }

    const active = this.tracker.getActiveEntity();
    const hasCoref = /\b(it|this|that)\b/i.test(textClean);

    // Guard against orphan follow-up commands when no active entity exists
    // (e.g. "Move it onto the table" must not match "table" as a new concept).
    if ((!active.entityId || !active.concept) && UNRESOLVED_FOLLOWUP_RE.test(textClean)) {
      return {
        timestamp: Date.now() / 1000,
        is_partial: false,
        text_segment: textClean,
        speaker_activity: [{ intent: 'casual', confidence: 0.9 }],
        semantic_graph: {
          entities: [],
          relationships: [],
          quantities: [],
        },
        explicit_information: [],
        inferred_information: [],
        coreference_resolutions: [],
        explanation_state: {
          current_topic: '',
          active_concept: '',
          recent_entities: [],
        },
        parser: 'semantic',
      };
    }

    // Check conversational correction/update on active entity
    if (hasCoref && active.entityId && active.concept) {
      const colorMatch = /\b(red|blue|green|yellow|black|white|orange|purple|pink|brown|gray|grey)\b/i.exec(textClean);
      const animMatch = /\b(rotate|spin|orbit|bounce|fall|hover|pulse|swing|shake|flip|stop|pause|resume)\b/i.exec(
        textClean
      );
      const speedMatch = /\b(faster|slower)\b/i.exec(textClean);
      const spatialHit = SPATIAL_PATTERNS.find((p) => p.re.test(textClean));
      const removeHit = /\b(remove|delete|hide)\b/i.test(textClean);

      if (removeHit) {
        const entityId = active.entityId;
        const concept = active.concept;
        this.tracker.clearActiveEntity();
        return buildNlpPayload(textClean, 'instructing', concept, {
          entityId,
          status: 'existing_explicit',
          coreferences: [{ text_reference: 'it', resolved_entity: entityId }],
          parser: 'semantic',
        });
      }

      if (colorMatch || animMatch || speedMatch || spatialHit) {
        const relationships: SemanticRelationship[] = [];
        const explicitInfo: string[] = [];
        const coreferences: CoreferenceResolution[] = [
          { text_reference: 'it', resolved_entity: active.entityId },
        ];
        if (colorMatch) {
          const c = colorMatch[1].toLowerCase();
          relationships.push({
            subject: active.entityId,
            predicate: 'color',
            object: c,
            type: 'property',
            confidence: 0.9,
          });
          explicitInfo.push(`${active.concept} color ${c}`);
        }
        if (animMatch) {
          const a = animMatch[1].toLowerCase();
          relationships.push({
            subject: active.entityId,
            predicate: 'animation',
            object: a,
            type: 'action',
            confidence: 0.9,
          });
          explicitInfo.push(`${active.concept} ${a}`);
        }
        if (speedMatch) {
          const s = speedMatch[1].toLowerCase();
          relationships.push({
            subject: active.entityId,
            predicate: 'speed_modifier',
            object: s,
            type: 'action',
            confidence: 0.9,
          });
          explicitInfo.push(`${active.concept} ${s}`);
        }
        if (spatialHit) {
          relationships.push({
            subject: active.entityId,
            predicate: 'anchored_on',
            object: spatialHit.anchor,
            type: 'spatial',
            confidence: 0.9,
          });
          explicitInfo.push(`${active.concept} anchored on ${spatialHit.anchor}`);
        }

        const intent = this.classifyIntent(textClean, active.concept, false);
        return buildNlpPayload(textClean, intent === 'casual' ? 'instructing' : intent, active.concept, {
          entityId: active.entityId,
          status: 'existing_explicit',
          relationships,
          explicitInfo,
          coreferences,
          parser: 'semantic',
        });
      }
    }

    const concise = this.isConciseNounPhrase(textClean);
    const resolved = this.resolveConcept(textClean);
    const matchedConcept = resolved?.concept ?? null;
    const intent = this.classifyIntent(textClean, matchedConcept, concise);

    if (intent === 'casual' || intent === 'transitioning' || intent === 'concluding') {
      return {
        timestamp: Date.now() / 1000,
        is_partial: false,
        text_segment: textClean,
        speaker_activity: [{ intent, confidence: 0.9 }],
        semantic_graph: {
          entities: matchedConcept
            ? [{ id: matchedConcept.replace(/\s+/g, '_'), name: matchedConcept, class: 'object', status: 'mentioned' }]
            : [],
          relationships: [],
          quantities: [],
        },
        explicit_information: [],
        inferred_information: [],
        coreference_resolutions: [],
        explanation_state: {
          current_topic: '',
          active_concept: active.concept ?? '',
          recent_entities: matchedConcept ? [matchedConcept] : [],
        },
        parser: 'semantic',
      };
    }

    if (!matchedConcept) {
      return {
        timestamp: Date.now() / 1000,
        is_partial: false,
        text_segment: textClean,
        speaker_activity: [{ intent, confidence: 0.75 }],
        semantic_graph: {
          entities: [],
          relationships: [],
          quantities: [],
        },
        explicit_information: [],
        inferred_information: [],
        coreference_resolutions: [],
        explanation_state: {
          current_topic: '',
          active_concept: active.concept ?? '',
          recent_entities: [],
        },
        parser: 'semantic',
      };
    }

    const entityId = matchedConcept.replace(/\s+/g, '_');
    const relationships: SemanticRelationship[] = [];
    const explicitInfo: string[] = [];

    const colorMatch = /\b(red|blue|green|yellow|black|white|orange|purple|pink|brown|gray|grey)\b/i.exec(textClean);
    if (colorMatch) {
      const c = colorMatch[1].toLowerCase();
      relationships.push({
        subject: matchedConcept,
        predicate: 'color',
        object: c,
        type: 'property',
        confidence: 0.9,
      });
      explicitInfo.push(`${matchedConcept} color ${c}`);
    }

    const spatialHit = SPATIAL_PATTERNS.find((p) => p.re.test(textClean));
    if (spatialHit) {
      relationships.push({
        subject: matchedConcept,
        predicate: 'anchored_on',
        object: spatialHit.anchor,
        type: 'spatial',
        confidence: 0.9,
      });
      explicitInfo.push(`${matchedConcept} anchored on ${spatialHit.anchor}`);
    }

    const animMatch = /\b(rotate|spin|orbit|bounce|fall|hover|pulse|swing|shake|flip)\b/i.exec(textClean);
    if (animMatch) {
      const a = animMatch[1].toLowerCase();
      relationships.push({
        subject: matchedConcept,
        predicate: 'animation',
        object: a,
        type: 'action',
        confidence: 0.9,
      });
      explicitInfo.push(`${matchedConcept} ${a}`);
    }

    this.tracker.setActiveEntity(entityId, matchedConcept);

    return buildNlpPayload(textClean, intent, matchedConcept, {
      entityId,
      status: 'new_explicit',
      relationships,
      explicitInfo,
      inferredInfo: resolved?.entry ? [`catalog:${resolved.entry.file}`] : [],
      parser: 'semantic',
    });
  }

  extract(text: string): NormalizedNlpEvent | null {
    const raw = this.extractRaw(text);
    return raw ? rawPayloadToNormalizedNlpEvent(raw) : null;
  }
}
