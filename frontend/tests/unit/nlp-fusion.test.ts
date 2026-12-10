import { describe, it, before } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import type {
  AssetManifest,
  CatalogModelEntry,
  NormalizedVisionEvent,
} from '../../src/types/mirror.js';
import {
  DefaultEntityTracker,
  FastProcessor,
  rawPayloadToNormalizedNlpEvent,
} from '../../src/nlp/fastProcessor.js';
import { SemanticExtractor } from '../../src/nlp/semanticExtractor.js';
import {
  ContextManager,
  MagicMirrorPipeline,
  MultimodalFusionEngine,
  OpportunityDetector,
  VisualPlanner,
  VisualStateManager,
} from '../../src/fusion/multimodalEngine.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

function loadManifestCatalog(): CatalogModelEntry[] {
  const candidates = [
    path.resolve(__dirname, '../../../assets/manifest.json'),
    path.resolve(__dirname, '../../public/assets/manifest.json'),
  ];
  for (const candidate of candidates) {
    if (fs.existsSync(candidate)) {
      const raw = fs.readFileSync(candidate, 'utf-8');
      const parsed = JSON.parse(raw) as AssetManifest;
      return parsed.models;
    }
  }
  throw new Error(`Could not locate manifest.json in: ${candidates.join(', ')}`);
}

function makeVisionEvent(
  type: 'on_hand' | 'pointing_target' | 'in_front_of_person' | 'background',
  center: [number, number] = [0.5, 0.5],
  timestamp = Date.now() / 1000
): NormalizedVisionEvent {
  return {
    timestamp,
    frame_id: 1,
    left_hand_gesture: type === 'on_hand' ? 'raised_hand' : 'none',
    right_hand_gesture: type === 'pointing_target' ? 'pointing' : 'none',
    motion: 'steady',
    pointing_at_object_id: null,
    visual_anchor: {
      available: true,
      type,
      bbox: [center[0] - 0.1, center[1] - 0.1, center[0] + 0.1, center[1] + 0.1],
      center,
    },
  };
}

describe('Magic Mirror NLP & Multimodal Fusion', () => {
  let catalog: CatalogModelEntry[] = [];

  before(() => {
    catalog = loadManifestCatalog();
    assert.ok(catalog.length >= 220, `Expected >= 220 catalog entries, got ${catalog.length}`);
  });

  it('handles FastProcessor deterministic creation and full follow-up lifecycle', () => {
    const pipeline = new MagicMirrorPipeline(catalog);

    // 1. Creation with spatial anchor
    const createStep = pipeline.processText('Imagine a dog on my hand');
    assert.equal(createStep.parser, 'deterministic');
    assert.ok(createStep.nlpEvent);
    assert.equal(createStep.nlpEvent.speaker_activity[0]?.intent, 'demonstrating');
    assert.equal(createStep.nlpEvent.entities[0]?.name, 'dog');
    assert.equal(createStep.plan.action, 'CREATE');
    assert.equal(createStep.plan.concept, 'dog');
    assert.equal(createStep.plan.spatial?.anchor_type, 'hand');
    assert.equal(createStep.plan.spatial?.anchor_id, 'hand');
    const visualId = createStep.plan.visual_id;
    assert.ok(visualId, 'CREATE plan must allocate a visual_id');

    // 2. Spin follow-up
    const spinStep = pipeline.processText('Make it spin');
    assert.equal(spinStep.parser, 'deterministic');
    assert.equal(spinStep.plan.action, 'ANIMATE');
    assert.equal(spinStep.plan.visual_id, visualId);
    assert.equal(spinStep.plan.concept, 'dog');
    assert.equal(spinStep.plan.animation?.type, 'spin');
    assert.equal(spinStep.plan.animation?.speed, 1);

    // 3. Speed up (x1.5)
    const fasterStep = pipeline.processText('Make it rotate faster');
    assert.equal(fasterStep.plan.action, 'ANIMATE');
    assert.equal(fasterStep.plan.visual_id, visualId);
    assert.equal(fasterStep.plan.animation?.type, 'rotate');
    assert.equal(fasterStep.plan.animation?.speed, 1.5);

    // 4. Slow down (x0.6 -> 1.5 * 0.6 = 0.9)
    const slowerStep = pipeline.processText('Make it bounce slower');
    assert.equal(slowerStep.plan.action, 'ANIMATE');
    assert.equal(slowerStep.plan.visual_id, visualId);
    assert.equal(slowerStep.plan.animation?.type, 'bounce');
    assert.equal(slowerStep.plan.animation?.speed, 0.9);

    // 5. Color update
    const colorStep = pipeline.processText('Change it to blue');
    assert.equal(colorStep.plan.action, 'UPDATE');
    assert.equal(colorStep.plan.visual_id, visualId);
    assert.ok(colorStep.plan.semantic_state?.properties.includes('color:blue'));
    assert.equal(pipeline.fusionEngine.visualState.getVisual(visualId)?.color, 'blue');

    // 6. Move onto table -> region / desk
    const moveStep = pipeline.processText('Move it onto the table');
    assert.equal(moveStep.plan.action, 'MOVE');
    assert.equal(moveStep.plan.visual_id, visualId);
    assert.equal(moveStep.plan.spatial?.anchor_type, 'region');
    assert.equal(moveStep.plan.spatial?.anchor_id, 'desk');

    // 7. Pause and resume animation
    const pauseStep = pipeline.processText('Pause the animation');
    assert.equal(pauseStep.plan.action, 'ANIMATE');
    assert.equal(pauseStep.plan.visual_id, visualId);
    assert.equal(pauseStep.plan.animation?.type, 'pause');
    assert.equal(pauseStep.plan.animation?.state, 'paused');

    const resumeStep = pipeline.processText('Resume the animation');
    assert.equal(resumeStep.plan.action, 'ANIMATE');
    assert.equal(resumeStep.plan.visual_id, visualId);
    assert.equal(resumeStep.plan.animation?.type, 'resume');
    assert.equal(resumeStep.plan.animation?.state, 'resumed');

    // 8. Remove
    const removeStep = pipeline.processText('Remove it');
    assert.equal(removeStep.plan.action, 'REMOVE');
    assert.equal(removeStep.plan.visual_id, visualId);
    assert.equal(pipeline.fusionEngine.getActiveVisual(), null);
  });

  it('enforces spatial anchor precedence (explicit NLP anchor overrides vision; fallback uses vision)', () => {
    const pipeline = new MagicMirrorPipeline(catalog);

    // Active vision anchor is pointing_target at [0.76, 0.28]
    pipeline.processVision(makeVisionEvent('pointing_target', [0.76, 0.28], 100));

    // Explicit NLP anchor "on my hand" overrides active pointing vision anchor
    const handStep = pipeline.processText('Imagine a dog on my hand');
    assert.equal(handStep.plan.action, 'CREATE');
    assert.equal(handStep.plan.spatial?.anchor_type, 'hand');
    assert.equal(handStep.plan.spatial?.anchor_id, 'hand');

    // Explicit NLP anchor "onto the table" overrides with region / desk
    const tableStep = pipeline.processText('Move it onto the table');
    assert.equal(tableStep.plan.action, 'MOVE');
    assert.equal(tableStep.plan.spatial?.anchor_type, 'region');
    assert.equal(tableStep.plan.spatial?.anchor_id, 'desk');

    // Remove and test command WITHOUT anchored_on falls back to active vision pointing anchor
    pipeline.processText('Remove it');
    pipeline.processVision(makeVisionEvent('pointing_target', [0.76, 0.28], 200));

    const saturnStep = pipeline.processText('Show me saturn');
    assert.equal(saturnStep.plan.action, 'CREATE');
    assert.equal(saturnStep.plan.concept, 'saturn');
    assert.equal(saturnStep.plan.spatial?.anchor_type, 'pointing');
    assert.deepEqual(saturnStep.plan.spatial?.position, [0.76, 0.28, 0]);

    // Update vision anchor to on_hand and test fallback without anchored_on
    pipeline.processText('Remove it');
    pipeline.processVision(makeVisionEvent('on_hand', [0.3, 0.6], 300));
    const appleStep = pipeline.processText('Show me apple');
    assert.equal(appleStep.plan.action, 'CREATE');
    assert.equal(appleStep.plan.spatial?.anchor_type, 'hand');
  });

  it('resolves noun-phrase and parenthetical concept prompts via injected manifest without DOM/fetch', () => {
    const tracker = new DefaultEntityTracker();
    const extractor = new SemanticExtractor(catalog, tracker);
    const fast = new FastProcessor(tracker);

    assert.equal(fast.parseCommand('Water molecule (H2O)'), null);

    const extracted = extractor.extract('Water molecule (H2O)');
    assert.ok(extracted);
    assert.equal(extracted.speaker_activity[0]?.intent, 'demonstrating');
    assert.equal(extracted.entities[0]?.name, 'water molecule');

    const pipeline = new MagicMirrorPipeline(catalog);
    const step = pipeline.processText('Water molecule (H2O)');
    assert.equal(step.parser, 'semantic');
    assert.equal(step.nlpEvent?.speaker_activity[0]?.intent, 'demonstrating');
    assert.equal(step.plan.action, 'CREATE');
    assert.equal(step.plan.concept, 'water molecule');

    // Also test a catalog noun phrase without parentheses
    const pipeline2 = new MagicMirrorPipeline(catalog);
    const step2 = pipeline2.processText('Oxygen atom');
    assert.equal(step2.plan.action, 'CREATE');
    assert.equal(step2.nlpEvent?.speaker_activity[0]?.intent, 'demonstrating');
  });

  it('supports Steel Ball / JoJo Easter egg triggers with hand anchor and spin animation', () => {
    for (const phrase of ['Gyro', 'Show me the steel ball']) {
      const pipeline = new MagicMirrorPipeline(catalog);
      const step = pipeline.processText(phrase);
      assert.equal(step.nlpEvent?.speaker_activity[0]?.intent, 'demonstrating');
      assert.equal(step.plan.action, 'CREATE');
      assert.equal(step.plan.concept, 'steel ball');
      assert.equal(step.plan.spatial?.anchor_type, 'hand');
      assert.equal(step.plan.animation?.type, 'spin');
    }
  });

  it('suppresses casual utterances to ActionType.NONE without creating visuals', () => {
    for (const casualPhrase of ['I saw a dog yesterday', 'Hey can you pass me the coffee']) {
      const pipeline = new MagicMirrorPipeline(catalog);
      const step = pipeline.processText(casualPhrase);
      assert.equal(step.nlpEvent?.speaker_activity[0]?.intent, 'casual');
      assert.equal(step.opportunity.is_opportunity, false);
      assert.ok(step.opportunity.confidence < 0.5);
      assert.equal(step.plan.action, 'NONE');
      assert.equal(pipeline.fusionEngine.getActiveVisual(), null);
    }
  });

  it('suppresses orphan coreference follow-ups to ActionType.NONE when no active visual exists', () => {
    for (const orphanFollowUp of ['Move it onto the table', 'Make it spin', 'Change it to blue']) {
      const pipeline = new MagicMirrorPipeline(catalog);
      const step = pipeline.processText(orphanFollowUp);
      assert.equal(step.plan.action, 'NONE', `Expected NONE for orphan follow-up: "${orphanFollowUp}"`);
      assert.equal(pipeline.fusionEngine.getActiveVisual(), null);
    }
  });

  it('preserves visual_id across CREATE -> ANIMATE -> UPDATE -> MOVE -> REMOVE including after summonConcept and SemanticExtractor creation', () => {
    // Part A: summonConcept('Saturn')
    const pipelineA = new MagicMirrorPipeline(catalog);
    const summon = pipelineA.summonConcept('Saturn');
    assert.equal(summon.plan.action, 'CREATE');
    assert.equal(summon.plan.concept, 'saturn');
    const saturnId = summon.plan.visual_id;
    assert.ok(saturnId);

    const a1 = pipelineA.processText('Make it spin');
    assert.equal(a1.plan.action, 'ANIMATE');
    assert.equal(a1.plan.visual_id, saturnId);

    const a2 = pipelineA.processText('Change it to blue');
    assert.equal(a2.plan.action, 'UPDATE');
    assert.equal(a2.plan.visual_id, saturnId);

    const a3 = pipelineA.processText('Move it on my hand');
    assert.equal(a3.plan.action, 'MOVE');
    assert.equal(a3.plan.visual_id, saturnId);
    assert.equal(a3.plan.spatial?.anchor_type, 'hand');

    const a4 = pipelineA.processText('Remove it');
    assert.equal(a4.plan.action, 'REMOVE');
    assert.equal(a4.plan.visual_id, saturnId);

    // Part B: SemanticExtractor creation ("Water molecule (H2O)") followed by follow-ups
    const pipelineB = new MagicMirrorPipeline(catalog);
    const semCreate = pipelineB.processText('Water molecule (H2O)');
    assert.equal(semCreate.parser, 'semantic');
    assert.equal(semCreate.plan.action, 'CREATE');
    const waterId = semCreate.plan.visual_id;
    assert.ok(waterId);

    const b1 = pipelineB.processText('Make it spin');
    assert.equal(b1.plan.action, 'ANIMATE');
    assert.equal(b1.plan.visual_id, waterId);

    const b2 = pipelineB.processText('Change it to green');
    assert.equal(b2.plan.action, 'UPDATE');
    assert.equal(b2.plan.visual_id, waterId);

    const b3 = pipelineB.processText('Move it onto the table');
    assert.equal(b3.plan.action, 'MOVE');
    assert.equal(b3.plan.visual_id, waterId);

    const b4 = pipelineB.processText('Remove it');
    assert.equal(b4.plan.action, 'REMOVE');
    assert.equal(b4.plan.visual_id, waterId);

    // Part C: Direct low-level fusion primitives sanity check
    const tracker = new DefaultEntityTracker();
    const fast = new FastProcessor(tracker);
    const contextMgr = new ContextManager(tracker);
    const visualState = new VisualStateManager();
    const fusion = new MultimodalFusionEngine(tracker);

    const raw = fast.parseCommand('Show me earth');
    assert.ok(raw);
    const evt = rawPayloadToNormalizedNlpEvent(raw);
    const opp = OpportunityDetector.evaluate(evt, contextMgr.getContext(), visualState);
    assert.equal(opp.is_opportunity, true);
    const plan = VisualPlanner.plan(evt, contextMgr, visualState, opp.confidence, opp.reason);
    assert.equal(plan.action, 'CREATE');
    assert.equal(plan.concept, 'earth');
    assert.ok(fusion);
  });

  it('RC-5: strips punctuated fillers and trailing ?, handles bare pause/resume/stop, and blocks stop-word false positives', () => {
    // 1. Comma-after-filler & trailing ? parsing
    const pipeline = new MagicMirrorPipeline(catalog);

    const redApple = pipeline.processText('Okay, show me a red apple.');
    assert.equal(redApple.parser, 'deterministic');
    assert.equal(redApple.plan.action, 'CREATE');
    assert.equal(redApple.plan.concept, 'apple');
    assert.ok(redApple.plan.semantic_state?.properties.includes('color:red'));
    const appleId = redApple.plan.visual_id;
    assert.ok(appleId);

    const spin = pipeline.processText('Okay, make it spin.');
    assert.equal(spin.parser, 'deterministic');
    assert.equal(spin.plan.action, 'ANIMATE');
    assert.equal(spin.plan.visual_id, appleId);
    assert.equal(spin.plan.animation?.type, 'spin');

    const pauseFilled = pipeline.processText('Okay, pause the animation.');
    assert.equal(pauseFilled.parser, 'deterministic');
    assert.equal(pauseFilled.plan.action, 'ANIMATE');
    assert.equal(pauseFilled.plan.visual_id, appleId);
    assert.equal(pauseFilled.plan.concept, 'apple');
    assert.equal(pauseFilled.plan.animation?.type, 'pause');
    assert.equal(pauseFilled.plan.animation?.state, 'paused');

    // Bare control verbs with active entity -> ANIMATE
    const bareResume = pipeline.processText('Resume?');
    assert.equal(bareResume.parser, 'deterministic');
    assert.equal(bareResume.plan.action, 'ANIMATE');
    assert.equal(bareResume.plan.visual_id, appleId);
    assert.equal(bareResume.plan.animation?.type, 'resume');
    assert.equal(bareResume.plan.animation?.state, 'resumed');

    const barePause = pipeline.processText('Pause.');
    assert.equal(barePause.parser, 'deterministic');
    assert.equal(barePause.plan.action, 'ANIMATE');
    assert.equal(barePause.plan.visual_id, appleId);
    assert.equal(barePause.plan.animation?.type, 'pause');
    assert.equal(barePause.plan.animation?.state, 'paused');

    const bareStop = pipeline.processText('Stop!');
    assert.equal(bareStop.parser, 'deterministic');
    assert.equal(bareStop.plan.action, 'ANIMATE');
    assert.equal(bareStop.plan.visual_id, appleId);
    assert.equal(bareStop.plan.animation?.type, 'stop');
    assert.equal(bareStop.plan.animation?.state, 'stopped');

    // Trailing ? on creation ("Hey, show me a dragon?")
    const dragon = pipeline.processText('Hey, show me a dragon?');
    assert.equal(dragon.parser, 'deterministic');
    assert.equal(dragon.plan.action, 'CREATE');
    assert.equal(dragon.plan.concept, 'dragon');

    // 2. Idle bare control verbs & stop-word collision probes -> ActionType.NONE, never summon Earth/Car/Lion/Test Tube
    const idleProbes = [
      'Okay, pause the animation.',
      'Pause.',
      'Resume?',
      'Stop!',
      'Make it go fast',
      'Test',
      'Just wait',
      'Yes',
      'Yeah',
      'Not now',
    ];
    for (const phrase of idleProbes) {
      const idlePipeline = new MagicMirrorPipeline(catalog);
      const step = idlePipeline.processText(phrase);
      assert.equal(
        step.plan.action,
        'NONE',
        `Expected ActionType.NONE for idle probe "${phrase}", got ${step.plan.action} (${step.plan.concept ?? 'null'})`
      );
      assert.equal(idlePipeline.fusionEngine.getActiveVisual(), null);
    }

    // 3. SemanticExtractor stop-word token exclusion (never matches "the" -> Earth, "fast" -> Sports Car, "big"/"one" -> Lion/Formula 1 Car, "test" -> Test Tube)
    const extractor = new SemanticExtractor(catalog);
    for (const stopWordProbe of [
      'Okay, pause the animation.',
      'Make it go fast',
      'Show me a big one',
      'Test',
    ]) {
      assert.equal(
        extractor.resolveConcept(stopWordProbe),
        null,
        `Expected SemanticExtractor.resolveConcept("${stopWordProbe}") to return null`
      );
    }
    const bigOnePipeline = new MagicMirrorPipeline(catalog);
    const bigOneStep = bigOnePipeline.processText('Show me a big one');
    assert.notEqual(bigOneStep.plan.concept, 'lion');
    assert.notEqual(bigOneStep.plan.concept, 'formula 1 car');
  });
});
