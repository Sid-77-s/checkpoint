import { after, before, describe, it } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import * as THREE from 'three';

import {
  WebAudioVad,
  extractWakeWordCommand,
  isHallucinatedTranscript,
} from '../../src/audio/webAudioVad.js';
import {
  OpportunitySmoother,
  POINTING_RAY_DISTANCE,
  WebVisionEngine,
  analyzeHandLandmarks,
  clampNormalizedSpot,
  type HandLandmarkPoint,
} from '../../src/vision/webVisionEngine.js';
import {
  BrowserWebBridge,
  probeLocalBackend,
} from '../../src/api/runtimeBridge.js';
import {
  MirrorScene3D,
  disposeObject3D,
} from '../../src/scene3d/mirrorScene3d.js';
import { HudPanel } from '../../src/ui/hudPanel.js';
import type {
  AssetManifest,
  AudioGateTelemetry,
  BackendPipelineEvent,
  BackendTranscriptEvent,
  BackendVisualOpportunity,
  CatalogModelEntry,
} from '../../src/types/mirror.js';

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

class MockClassList {
  private set = new Set<string>();
  constructor(initial = '') {
    for (const token of initial.split(/\s+/).filter(Boolean)) {
      this.set.add(token);
    }
  }
  add(...tokens: string[]): void {
    for (const t of tokens) if (t) this.set.add(t);
  }
  remove(...tokens: string[]): void {
    for (const t of tokens) this.set.delete(t);
  }
  contains(token: string): boolean {
    return this.set.has(token);
  }
  toggle(token: string, force?: boolean): boolean {
    if (force === true) {
      this.set.add(token);
      return true;
    }
    if (force === false) {
      this.set.delete(token);
      return false;
    }
    if (this.set.has(token)) {
      this.set.delete(token);
      return false;
    }
    this.set.add(token);
    return true;
  }
  toString(): string {
    return Array.from(this.set).join(' ');
  }
}

class MockElement {
  tagName: string;
  children: MockElement[] = [];
  parentNode: MockElement | null = null;
  attributes = new Map<string, string>();
  dataset: Record<string, string> = {};
  style: Record<string, string> = {};
  classList = new MockClassList();
  listeners = new Map<string, Set<(ev: unknown) => void>>();
  width = 640;
  height = 400;
  textContent = '';

  constructor(tagName: string) {
    this.tagName = tagName.toUpperCase();
  }

  get className(): string {
    return this.classList.toString();
  }

  set className(val: string) {
    this.classList = new MockClassList(val);
  }

  setAttribute(name: string, value: string): void {
    this.attributes.set(name, value);
    if (name === 'class') {
      this.classList = new MockClassList(value);
    } else if (name.startsWith('data-')) {
      const camel = name
        .slice(5)
        .replace(/-([a-z])/g, (_, ch: string) => ch.toUpperCase());
      this.dataset[camel] = value;
    }
  }

  getAttribute(name: string): string | null {
    if (name === 'class') return this.className;
    return this.attributes.get(name) ?? null;
  }

  private _innerHTML = '';

  get innerHTML(): string {
    return this._innerHTML;
  }

  set innerHTML(html: string) {
    this._innerHTML = html;
    this.children = [];
    if (!html || !html.includes('<')) return;
    const tagRe = /<([a-zA-Z0-9-]+)([^>]*)>/g;
    let match: RegExpExecArray | null;
    while ((match = tagRe.exec(html)) !== null) {
      const tag = match[1];
      if (tag.startsWith('/')) continue;
      const attrsRaw = match[2];
      const child = new MockElement(tag);
      const attrRe = /([a-zA-Z0-9_-]+)="([^"]*)"/g;
      let attrMatch: RegExpExecArray | null;
      while ((attrMatch = attrRe.exec(attrsRaw)) !== null) {
        child.setAttribute(attrMatch[1], attrMatch[2]);
      }
      this.appendChild(child);
    }
  }

  get lastElementChild(): MockElement | null {
    return this.children.length > 0 ? this.children[this.children.length - 1] : null;
  }

  append(...nodes: MockElement[]): void {
    for (const node of nodes) {
      this.appendChild(node);
    }
  }

  prepend(...nodes: MockElement[]): void {
    for (let i = nodes.length - 1; i >= 0; i -= 1) {
      const node = nodes[i];
      node.parentNode = this;
      this.children.unshift(node);
    }
  }

  replaceWith(replacement: MockElement): void {
    if (!this.parentNode) return;
    const idx = this.parentNode.children.indexOf(this);
    if (idx >= 0) {
      replacement.parentNode = this.parentNode;
      this.parentNode.children.splice(idx, 1, replacement);
      this.parentNode = null;
    }
  }

  appendChild<T extends MockElement>(child: T): T {
    child.parentNode = this;
    this.children.push(child);
    return child;
  }

  remove(): void {
    if (!this.parentNode) return;
    const idx = this.parentNode.children.indexOf(this);
    if (idx >= 0) {
      this.parentNode.children.splice(idx, 1);
    }
    this.parentNode = null;
  }

  addEventListener(type: string, cb: (ev: unknown) => void): void {
    let set = this.listeners.get(type);
    if (!set) {
      set = new Set();
      this.listeners.set(type, set);
    }
    set.add(cb);
  }

  removeEventListener(type: string, cb: (ev: unknown) => void): void {
    this.listeners.get(type)?.delete(cb);
  }

  getBoundingClientRect(): { left: number; top: number; width: number; height: number } {
    return { left: 0, top: 0, width: 640, height: 400 };
  }

  getContext(): null {
    return null;
  }

  private matchesSelector(el: MockElement, selector: string): boolean {
    const attrEq = selector.match(/^\[([a-zA-Z0-9_-]+)="([^"]*)"\]$/);
    if (attrEq) return el.getAttribute(attrEq[1]) === attrEq[2];
    const attrHas = selector.match(/^\[([a-zA-Z0-9_-]+)\]$/);
    if (attrHas) return el.getAttribute(attrHas[1]) !== null;
    if (selector.startsWith('.')) return el.classList.contains(selector.slice(1));
    return false;
  }

  querySelector(selector: string): MockElement | null {
    for (const child of this.children) {
      if (this.matchesSelector(child, selector)) return child;
      const nested = child.querySelector(selector);
      if (nested) return nested;
    }
    return null;
  }

  querySelectorAll(selector: string): MockElement[] {
    const out: MockElement[] = [];
    for (const child of this.children) {
      if (this.matchesSelector(child, selector)) out.push(child);
      out.push(...child.querySelectorAll(selector));
    }
    return out;
  }
}

function makeSineFrame(amplitude: number, sampleCount = 512, freqHz = 220): Float32Array {
  const frame = new Float32Array(sampleCount);
  const twoPiF = 2 * Math.PI * freqHz;
  for (let i = 0; i < sampleCount; i += 1) {
    frame[i] = amplitude * Math.sin((twoPiF * i) / 16000);
  }
  return frame;
}

function makeSpokenClip(vad: WebAudioVad, nowMs: number): void {
  // 4 loud onset/speech frames (rms ~ 0.14) followed by 20 quiet trailing silence frames (~0.64s)
  const speechFrame = makeSineFrame(0.20, 512);
  const silenceFrame = makeSineFrame(0.002, 512);
  for (let i = 0; i < 4; i += 1) {
    vad.processAudioFrame(speechFrame, 16000, nowMs + i * 32);
  }
  for (let i = 0; i < 20; i += 1) {
    vad.processAudioFrame(silenceFrame, 16000, nowMs + (4 + i) * 32);
  }
}

describe('Magic Mirror Public Web Mode Verification (M5)', () => {
  const prevDocument = globalThis.document;
  const prevWindow = (globalThis as Record<string, unknown>).window;
  const prevRaf = globalThis.requestAnimationFrame;
  const prevCancelRaf = globalThis.cancelAnimationFrame;
  const prevFetch = globalThis.fetch;
  const prevNavigatorDescriptor = Object.getOwnPropertyDescriptor(globalThis, 'navigator');

  let catalog: CatalogModelEntry[] = [];

  before(() => {
    catalog = loadManifestCatalog();
    (globalThis as Record<string, unknown>).document = {
      createElement: (tag: string) => new MockElement(tag),
    };
    (globalThis as Record<string, unknown>).window = {
      devicePixelRatio: 1,
    };
    (globalThis as Record<string, unknown>).requestAnimationFrame = () => 1;
    (globalThis as Record<string, unknown>).cancelAnimationFrame = () => {};
  });

  after(() => {
    (globalThis as Record<string, unknown>).document = prevDocument;
    (globalThis as Record<string, unknown>).window = prevWindow;
    (globalThis as Record<string, unknown>).requestAnimationFrame = prevRaf;
    (globalThis as Record<string, unknown>).cancelAnimationFrame = prevCancelRaf;
    (globalThis as Record<string, unknown>).fetch = prevFetch;
    if (prevNavigatorDescriptor) {
      Object.defineProperty(globalThis, 'navigator', prevNavigatorDescriptor);
    }
  });

  describe('WebAudioVad', () => {
    it('tracks adaptive noise-floor EMA to prevent false triggers under rising fan noise', async () => {
      let transcribeCalls = 0;
      const transcripts: BackendTranscriptEvent[] = [];

      const vad = new WebAudioVad(
        {
          onTranscript: (ev) => transcripts.push(ev),
        },
        {
          transcribeFn: async () => {
            transcribeCalls += 1;
            return 'Show me saturn';
          },
        }
      );

      // Gradually rising fan noise from amplitude 0.006 (rms ~0.0042) to 0.036 (rms ~0.0255)
      for (let i = 0; i < 120; i += 1) {
        const amp = 0.006 + (0.030 * i) / 119;
        vad.processAudioFrame(makeSineFrame(amp, 512), 16000, i * 32);
        assert.equal(
          vad.getTelemetry().inSpeech,
          false,
          `Unexpected speech trigger during rising fan noise at frame ${i}`
        );
      }

      const telemetry = vad.getTelemetry();
      assert.ok(telemetry.noiseFloor > 0.01, `Expected noiseFloor to adapt upward, got ${telemetry.noiseFloor}`);
      assert.equal(transcribeCalls, 0);
      assert.equal(transcripts.length, 0);
      vad.destroy();
    });

    it('rejects 1-frame and 2-frame click spikes via >= 3-frame onset debounce', async () => {
      let transcribeCalls = 0;
      const vad = new WebAudioVad(
        {},
        {
          transcribeFn: async () => {
            transcribeCalls += 1;
            return 'Show me atom';
          },
        }
      );

      const clickFrame = makeSineFrame(0.35, 512);
      const quietFrame = makeSineFrame(0.002, 512);

      // 1-frame click spike
      vad.processAudioFrame(clickFrame, 16000, 0);
      assert.equal(vad.getTelemetry().inSpeech, false);
      vad.processAudioFrame(quietFrame, 16000, 32);
      assert.equal(vad.getTelemetry().inSpeech, false);

      // 2-frame click spike
      vad.processAudioFrame(clickFrame, 16000, 64);
      vad.processAudioFrame(clickFrame, 16000, 96);
      assert.equal(vad.getTelemetry().inSpeech, false);
      vad.processAudioFrame(quietFrame, 16000, 128);
      assert.equal(vad.getTelemetry().inSpeech, false);

      // Wait a bit then flush: should have nothing buffered
      assert.equal(await vad.flushUtterance(200), null);
      assert.equal(transcribeCalls, 0);

      // 3 consecutive loud frames DO enter speech
      vad.processAudioFrame(clickFrame, 16000, 300);
      vad.processAudioFrame(clickFrame, 16000, 332);
      assert.equal(vad.getTelemetry().inSpeech, false);
      vad.processAudioFrame(clickFrame, 16000, 364);
      assert.equal(vad.getTelemetry().inSpeech, true);

      vad.destroy();
    });

    it('supports continuous (default), wake_word (12s window + phrase stripping), and push_to_talk modes', async () => {
      let currentNow = 1000;
      let nextText = 'Show me saturn';
      const emitted: string[] = [];

      const vad = new WebAudioVad(
        {
          onTranscript: (ev) => emitted.push(ev.text),
        },
        {
          nowMsFn: () => currentNow,
          transcribeFn: async () => nextText,
        }
      );

      // Default mode is continuous
      assert.equal(vad.getMode(), 'continuous');
      makeSpokenClip(vad, currentNow);
      await new Promise((r) => setTimeout(r, 15));
      assert.deepEqual(emitted, ['Show me saturn']);

      // Wake-word mode: drops utterances without "Mirror"
      vad.setMode('wake_word');
      nextText = 'Show me dog';
      currentNow = 5000;
      makeSpokenClip(vad, currentNow);
      await new Promise((r) => setTimeout(r, 15));
      assert.deepEqual(emitted, ['Show me saturn']);

      // Utterance with "Hey Mirror," strips wake phrase and opens 12s follow-up window
      nextText = 'Hey Mirror, show me earth';
      currentNow = 10_000;
      makeSpokenClip(vad, currentNow);
      await new Promise((r) => setTimeout(r, 15));
      assert.deepEqual(emitted, ['Show me saturn', 'show me earth']);

      // Follow-up within 12s window accepted without repeating "Mirror"
      nextText = 'Make it spin';
      currentNow = 18_000; // 8s after 10_000 (< 12s)
      makeSpokenClip(vad, currentNow);
      await new Promise((r) => setTimeout(r, 15));
      assert.deepEqual(emitted, ['Show me saturn', 'show me earth', 'Make it spin']);

      // Follow-up after 12s window expires is dropped
      nextText = 'Change it to blue';
      currentNow = 25_000; // > 10_000 + 12_000
      makeSpokenClip(vad, currentNow);
      await new Promise((r) => setTimeout(r, 15));
      assert.deepEqual(emitted, ['Show me saturn', 'show me earth', 'Make it spin']);

      // Push-to-talk mode: captures ONLY while active and flushes on release
      vad.setMode('push_to_talk');
      nextText = 'Show me dna';
      currentNow = 30_000;
      // Loud frames while PTT inactive are ignored
      for (let i = 0; i < 6; i += 1) {
        vad.processAudioFrame(makeSineFrame(0.25, 512), 16000, currentNow + i * 32);
      }
      assert.equal(vad.getTelemetry().inSpeech, false);
      assert.equal(await vad.flushUtterance(currentNow + 250), null);

      // Hold PTT, feed audio (>= 800 samples), release PTT -> flushes and transcribes
      vad.setPushToTalkActive(true);
      assert.equal(vad.getTelemetry().inSpeech, true);
      for (let i = 0; i < 4; i += 1) {
        vad.processAudioFrame(makeSineFrame(0.2, 512), 16000, currentNow + 400 + i * 32);
      }
      vad.setPushToTalkActive(false);
      await new Promise((r) => setTimeout(r, 15));
      assert.deepEqual(emitted, ['Show me saturn', 'show me earth', 'Make it spin', 'Show me dna']);

      vad.destroy();
    });

    it('isHallucinatedTranscript filters phantom phrases, punctuation-only, and 3x+ repetitions', () => {
      const hallucinations = [
        'thank you',
        'Thank you.',
        'thanks for watching',
        'Thanks for watching.',
        'you',
        'bye',
        'subtitles by',
        '...',
        '!!??',
        '   ',
        'yeah yeah yeah',
        'no no no no',
      ];
      for (const sample of hallucinations) {
        assert.equal(
          isHallucinatedTranscript(sample),
          true,
          `Expected hallucination rejection for "${sample}"`
        );
      }

      const valid = ['Show me saturn', 'Make it spin', 'Water molecule', 'Hey Mirror, show me dna'];
      for (const sample of valid) {
        assert.equal(
          isHallucinatedTranscript(sample),
          false,
          `Expected valid transcript acceptance for "${sample}"`
        );
      }
    });

    it('never loads Whisper WASM when transcribeFn is injected or when getUserMedia is denied', async () => {
      const statusTexts: string[] = [];
      const toasts: Array<{ msg: string; level: string }> = [];

      // Case 1: transcribeFn injected during processAudioFrame / flushUtterance
      const vadWithInjected = new WebAudioVad(
        {
          onTelemetry: (t) => {
            if (t.statusText) statusTexts.push(t.statusText);
          },
        },
        {
          transcribeFn: async () => 'Show me apple',
        }
      );
      makeSpokenClip(vadWithInjected, 1000);
      await new Promise((r) => setTimeout(r, 15));

      const internal1 = vadWithInjected as unknown as {
        asrPipeline: unknown;
        asrLoadPromise: unknown;
      };
      assert.equal(internal1.asrPipeline, null);
      assert.equal(internal1.asrLoadPromise, null);
      assert.equal(
        statusTexts.some((s) => s.includes('Loading Whisper WASM')),
        false
      );
      vadWithInjected.destroy();

      // Case 2: getUserMedia denied / unavailable without transcribeFn
      Object.defineProperty(globalThis, 'navigator', {
        configurable: true,
        writable: true,
        value: {
          mediaDevices: {
            getUserMedia: async () => {
              throw new Error('NotAllowedError: Permission denied');
            },
          },
        },
      });

      const statusTextsDenied: string[] = [];
      const vadDenied = new WebAudioVad({
        onTelemetry: (t) => {
          if (t.statusText) statusTextsDenied.push(t.statusText);
        },
        onToast: (msg, level) => toasts.push({ msg, level }),
      });

      const started = await vadDenied.start();
      assert.equal(started, false);
      assert.equal(vadDenied.isMicEnabled(), false);
      assert.ok(toasts.length >= 1);

      const internal2 = vadDenied as unknown as {
        asrPipeline: unknown;
        asrLoadPromise: unknown;
      };
      assert.equal(internal2.asrPipeline, null);
      assert.equal(internal2.asrLoadPromise, null);
      assert.equal(
        statusTextsDenied.some((s) => s.includes('Loading Whisper WASM')),
        false
      );
      vadDenied.destroy();
    });
  });

  describe('WebVisionEngine / OpportunitySmoother', () => {
    it('OpportunitySmoother converges smoothly toward target without NaN or overshoot', () => {
      const smoother = new OpportunitySmoother(0.055);
      const startOpp: BackendVisualOpportunity = {
        available: true,
        type: 'in_front_of_person',
        bbox: [0.1, 0.1, 0.3, 0.3],
      };
      const first = smoother.smooth(startOpp, 0, true);
      assert.deepEqual(first?.bbox, [0.1, 0.1, 0.3, 0.3]);

      const targetBbox: [number, number, number, number] = [0.5, 0.4, 0.8, 0.7];
      let prevX1 = 0.1;
      for (let i = 1; i <= 30; i += 1) {
        const res = smoother.smooth(
          { available: true, type: 'on_hand', bbox: targetBbox },
          i * (1 / 60),
          false
        );
        assert.ok(res && res.bbox);
        for (const v of res.bbox) {
          assert.ok(Number.isFinite(v), `Expected finite bbox value, got ${v}`);
        }
        // Monotonic convergence without overshooting target (0.1 -> 0.5)
        assert.ok(res.bbox[0] >= prevX1, `Expected monotonic approach: ${res.bbox[0]} >= ${prevX1}`);
        assert.ok(res.bbox[0] <= targetBbox[0] + 1e-6, `Expected no overshoot: ${res.bbox[0]} <= ${targetBbox[0]}`);
        prevX1 = res.bbox[0];
      }

      const final = smoother.getSmoothedBbox();
      assert.ok(final && final[0] > 0.48, `Expected convergence near 0.5, got ${final?.[0]}`);
    });

    it('clampNormalizedSpot clamps pointer coordinates to [0.05, 0.95]', () => {
      assert.equal(clampNormalizedSpot(-0.4), 0.05);
      assert.equal(clampNormalizedSpot(0), 0.05);
      assert.equal(clampNormalizedSpot(0.049), 0.05);
      assert.equal(clampNormalizedSpot(0.5), 0.5);
      assert.equal(clampNormalizedSpot(0.951), 0.95);
      assert.equal(clampNormalizedSpot(1.8), 0.95);
      assert.equal(clampNormalizedSpot(Number.NaN), 0.5);
      assert.equal(clampNormalizedSpot(Number.POSITIVE_INFINITY), 0.5);
    });

    function makeHandLandmarks(opts: {
      wrist: [number, number];
      indexMcp: [number, number];
      indexTip: [number, number];
      middleMcp: [number, number];
      middleTip: [number, number];
      ringMcp: [number, number];
      ringTip: [number, number];
      pinkyMcp: [number, number];
      pinkyTip: [number, number];
    }): HandLandmarkPoint[] {
      const pts: HandLandmarkPoint[] = Array.from({ length: 21 }, () => ({
        x: opts.wrist[0],
        y: opts.wrist[1],
        z: 0,
      }));
      pts[0] = { x: opts.wrist[0], y: opts.wrist[1], z: 0 };
      pts[5] = { x: opts.indexMcp[0], y: opts.indexMcp[1], z: 0 };
      pts[8] = { x: opts.indexTip[0], y: opts.indexTip[1], z: 0 };
      pts[9] = { x: opts.middleMcp[0], y: opts.middleMcp[1], z: 0 };
      pts[12] = { x: opts.middleTip[0], y: opts.middleTip[1], z: 0 };
      pts[13] = { x: opts.ringMcp[0], y: opts.ringMcp[1], z: 0 };
      pts[16] = { x: opts.ringTip[0], y: opts.ringTip[1], z: 0 };
      pts[17] = { x: opts.pinkyMcp[0], y: opts.pinkyMcp[1], z: 0 };
      pts[20] = { x: opts.pinkyTip[0], y: opts.pinkyTip[1], z: 0 };
      return pts;
    }

    it('analyzeHandLandmarks computes ON_HAND palm center, POINTING_TARGET ray, and multi-hand precedence', () => {
      // 1. Empty hands
      const empty = analyzeHandLandmarks([]);
      assert.equal(empty.detected, false);
      assert.equal(empty.leftHandGesture, 'none');
      assert.equal(empty.rightHandGesture, 'none');
      assert.equal(empty.palmCenter, null);
      assert.equal(empty.pointingTarget, null);

      // 2. Open hand -> ON_HAND palm center = mean of [0, 5, 9, 13, 17]
      const openRight = makeHandLandmarks({
        wrist: [0.40, 0.70],
        indexMcp: [0.38, 0.55],
        indexTip: [0.37, 0.35],
        middleMcp: [0.41, 0.54],
        middleTip: [0.41, 0.34],
        ringMcp: [0.44, 0.55],
        ringTip: [0.44, 0.36],
        pinkyMcp: [0.47, 0.56],
        pinkyTip: [0.47, 0.40],
      });
      const openRes = analyzeHandLandmarks([openRight], [[{ categoryName: 'Right' }]]);
      assert.equal(openRes.detected, true);
      assert.equal(openRes.isPointing, false);
      assert.equal(openRes.pointingTarget, null);
      assert.equal(openRes.rightHandGesture, 'raised_hand');
      assert.equal(openRes.leftHandGesture, 'none');
      assert.equal(openRes.activeHand, 'Right');
      assert.ok(openRes.palmCenter);
      assert.ok(Math.abs(openRes.palmCenter[0] - 0.42) < 1e-6);
      assert.ok(Math.abs(openRes.palmCenter[1] - 0.58) < 1e-6);
      assert.ok(openRes.bboxWidth >= 0.16 && openRes.bboxWidth <= 0.34);
      assert.ok(openRes.bboxHeight >= 0.16 && openRes.bboxHeight <= 0.34);

      // 3. Pointing hand -> POINTING_TARGET ray extended by POINTING_RAY_DISTANCE (0.18), clamped [0.10, 0.90]
      const pointingLeft = makeHandLandmarks({
        wrist: [0.20, 0.50],
        indexMcp: [0.30, 0.50],
        indexTip: [0.50, 0.50],
        middleMcp: [0.29, 0.53],
        middleTip: [0.25, 0.53],
        ringMcp: [0.29, 0.56],
        ringTip: [0.24, 0.56],
        pinkyMcp: [0.28, 0.59],
        pinkyTip: [0.23, 0.59],
      });
      const pointRes = analyzeHandLandmarks([pointingLeft], [[{ categoryName: 'Left' }]]);
      assert.equal(pointRes.detected, true);
      assert.equal(pointRes.isPointing, true);
      assert.equal(pointRes.leftHandGesture, 'pointing');
      assert.equal(pointRes.rightHandGesture, 'none');
      assert.ok(pointRes.pointingTarget);
      assert.ok(Math.abs(pointRes.pointingTarget[0] - (0.50 + POINTING_RAY_DISTANCE)) < 1e-6);
      assert.ok(Math.abs(pointRes.pointingTarget[1] - 0.50) < 1e-6);

      // Clamping near edge [0.10, 0.90]
      const edgePoint = makeHandLandmarks({
        wrist: [0.60, 0.12],
        indexMcp: [0.70, 0.10],
        indexTip: [0.86, 0.06],
        middleMcp: [0.68, 0.14],
        middleTip: [0.64, 0.14],
        ringMcp: [0.68, 0.17],
        ringTip: [0.64, 0.17],
        pinkyMcp: [0.67, 0.20],
        pinkyTip: [0.63, 0.20],
      });
      const edgeRes = analyzeHandLandmarks([edgePoint], [[{ categoryName: 'Right' }]]);
      assert.equal(edgeRes.isPointing, true);
      assert.deepEqual(edgeRes.pointingTarget, [0.90, 0.10]);

      // 4. Multi-hand precedence: pointing Left beats open Right; Right breaks ties within same gesture class
      const multiPointBeatsOpen = analyzeHandLandmarks(
        [openRight, pointingLeft],
        [[{ categoryName: 'Right' }], [{ categoryName: 'Left' }]]
      );
      assert.equal(multiPointBeatsOpen.isPointing, true);
      assert.equal(multiPointBeatsOpen.activeHand, 'Left');
      assert.equal(multiPointBeatsOpen.leftHandGesture, 'pointing');
      assert.equal(multiPointBeatsOpen.rightHandGesture, 'raised_hand');

      const multiOpenTieBreaker = analyzeHandLandmarks(
        [openRight, openRight],
        [[{ categoryName: 'Left' }], [{ categoryName: 'Right' }]]
      );
      assert.equal(multiOpenTieBreaker.isPointing, false);
      assert.equal(multiOpenTieBreaker.activeHand, 'Right');
      assert.equal(multiOpenTieBreaker.leftHandGesture, 'raised_hand');
      assert.equal(multiOpenTieBreaker.rightHandGesture, 'raised_hand');
    });
  });

  describe('RuntimeBridge', () => {
    it('probeLocalBackend returns health on 200 application/json and null on 200 text/html SPA fallback', async () => {
      (globalThis as Record<string, unknown>).fetch = async () => ({
        ok: true,
        status: 200,
        headers: { get: (h: string) => (h.toLowerCase() === 'content-type' ? 'application/json; charset=utf-8' : null) },
        json: async () => ({
          ok: true,
          camera: { enabled: true, opened: true, device: 0 },
          perception: { ready: true },
          mic: { enabled: true, listening: true, device: 0 },
          whisper: { ready: true },
          ollama: {},
        }),
      });
      const jsonHealth = await probeLocalBackend(500);
      assert.ok(jsonHealth);
      assert.equal(jsonHealth.ok, true);

      // Static host SPA fallback returning 200 text/html MUST return null
      (globalThis as Record<string, unknown>).fetch = async () => ({
        ok: true,
        status: 200,
        headers: { get: (h: string) => (h.toLowerCase() === 'content-type' ? 'text/html; charset=utf-8' : null) },
        json: async () => {
          throw new SyntaxError('Unexpected token < in JSON');
        },
      });
      const htmlFallback = await probeLocalBackend(500);
      assert.equal(htmlFallback, null);
    });

    it('BrowserWebBridge.summonConcept enforces single-active-visual CREATE (including parens) and syncs tracker for follow-ups', async () => {
      const pipelineEvents: Array<{ action: string; concept: string | null; visual_id: string | null }> = [];
      const bridge = new BrowserWebBridge({
        catalog,
        autoStartMedia: false,
        transcribeFn: async () => '',
        callbacks: {
          onPipeline: (evt) => {
            pipelineEvents.push({
              action: evt.plan.action,
              concept: evt.plan.concept ?? null,
              visual_id: evt.plan.visual_id ?? null,
            });
          },
        },
      });

      await bridge.start();

      // Summon first concept
      await bridge.summonConcept('Apple', 'apple-uid');
      assert.equal(bridge.pipeline.fusionEngine.visualState.getAllActive().length, 1);

      // Summon second concept with parens & punctuation -> replaces first (single-active-visual)
      await bridge.summonConcept('Water Molecule (H2O)', 'h2o-uid');
      const allActive = bridge.pipeline.fusionEngine.visualState.getAllActive();
      assert.equal(allActive.length, 1);
      const activeVisual = allActive[0];
      assert.equal(activeVisual.concept, 'Water Molecule (H2O)');
      const summonedId = activeVisual.visual_id;

      // Follow-up commands must target the summoned visual_id
      await bridge.sendCommand('Make it spin');
      const spinEvt = pipelineEvents[pipelineEvents.length - 1];
      assert.equal(spinEvt.action, 'ANIMATE');
      assert.equal(spinEvt.visual_id, summonedId);

      await bridge.sendCommand('Change it to blue');
      const colorEvt = pipelineEvents[pipelineEvents.length - 1];
      assert.equal(colorEvt.action, 'UPDATE');
      assert.equal(colorEvt.visual_id, summonedId);
      assert.equal(bridge.pipeline.fusionEngine.visualState.getVisual(summonedId)?.color, 'blue');

      bridge.destroy();
    });

    it('BrowserWebBridge.processUtterance keeps anchorMode in "auto" on implicit live-vision hand anchor and locks "hand" only on explicit command', async () => {
      const stageEl = new MockElement('div') as unknown as HTMLElement;
      const pipelines: BackendPipelineEvent[] = [];
      const bridge = new BrowserWebBridge({
        stageEl,
        catalog,
        autoStartMedia: false,
        transcribeFn: async () => '',
        callbacks: {
          onPipeline: (evt) => pipelines.push(evt),
        },
      });

      await bridge.start();
      const visionEngine = (bridge as unknown as { visionEngine: WebVisionEngine }).visionEngine;
      assert.ok(visionEngine);
      assert.equal(visionEngine.getAnchorMode(), 'auto');

      // Inject live vision on_hand while remaining in 'auto' anchor mode
      visionEngine.injectVisionState({
        anchor_mode: 'auto',
        visual_opportunity: {
          available: true,
          type: 'on_hand',
          bbox: [0.30, 0.30, 0.50, 0.50],
          center: [0.40, 0.40],
          region_label: 'ON_HAND',
        },
      });
      assert.equal(visionEngine.getAnchorMode(), 'auto');

      // Implicit hand anchor inherited from live vision must NOT lock anchorMode to 'hand'
      await bridge.sendCommand('Show me a red apple.');
      const appleEvt = pipelines[pipelines.length - 1];
      assert.equal(appleEvt.plan.action, 'CREATE');
      assert.equal(appleEvt.plan.spatial?.anchor_type, 'hand');
      assert.equal(visionEngine.getAnchorMode(), 'auto');

      // Explicit "on my hand" utterance DOES lock anchorMode to 'hand'
      await bridge.sendCommand('Show me Saturn on my hand');
      assert.equal(visionEngine.getAnchorMode(), 'hand');

      // Reset to 'auto' and verify "Steel Ball" explicit hand anchor locks 'hand'
      await bridge.setAnchor('auto');
      assert.equal(visionEngine.getAnchorMode(), 'auto');
      await bridge.sendCommand('Steel Ball');
      assert.equal(visionEngine.getAnchorMode(), 'hand');

      bridge.destroy();
    });
  });

  describe('MirrorScene3D', () => {
    it('repeated color re-tints reset from base material color rather than compound-lerping and dispose prior overrides', async () => {
      const container = new MockElement('div') as unknown as HTMLElement;
      let disposeCalls = 0;

      const makeMeshGroup = (baseHex: number): THREE.Group => {
        const group = new THREE.Group();
        const geo = new THREE.BoxGeometry(1, 1, 1);
        const mat = new THREE.MeshStandardMaterial({ color: baseHex, vertexColors: true });
        const mesh = new THREE.Mesh(geo, mat);
        group.add(mesh);
        return group;
      };

      const scene3d = new MirrorScene3D(container, {
        catalog,
        loadGltfFn: async () => makeMeshGroup(0xffffff),
      });

      const root = makeMeshGroup(0x22c55e);
      // Spy on material.clone() to count disposals of override materials
      const mesh = root.children[0] as THREE.Mesh;
      const origMat = mesh.material as THREE.MeshStandardMaterial;
      const origClone = origMat.clone.bind(origMat);
      origMat.clone = () => {
        const cloned = origClone();
        const origDispose = cloned.dispose.bind(cloned);
        cloned.dispose = () => {
          disposeCalls += 1;
          origDispose();
        };
        return cloned;
      };

      // Tint blue, then re-tint red
      scene3d.applyColorTint(root, 'blue');
      const afterBlueMat = mesh.material as THREE.MeshStandardMaterial;
      assert.equal(afterBlueMat.vertexColors, false);
      assert.notEqual(afterBlueMat, origMat);

      scene3d.applyColorTint(root, 'red');
      const afterRedMat = mesh.material as THREE.MeshStandardMaterial;
      assert.equal(disposeCalls, 1, 'Expected prior blue override material to be disposed on red re-tint');
      assert.notEqual(afterRedMat, afterBlueMat);

      // Compare against a fresh single-tint 'red' directly from the same base 0x22c55e
      const controlRoot = makeMeshGroup(0x22c55e);
      scene3d.applyColorTint(controlRoot, 'red');
      const controlRedMat = (controlRoot.children[0] as THREE.Mesh).material as THREE.MeshStandardMaterial;

      assert.equal(
        afterRedMat.color.getHex(),
        controlRedMat.color.getHex(),
        'Expected re-tint to match single-tint from base color without compound-lerp'
      );

      disposeObject3D(root, true);
      disposeObject3D(controlRoot, true);
      scene3d.destroy();
    });

    it('syncVisualOpportunity keeps .opportunity-box hidden by default, updates detached badge, keeps controls.target at (0,0,0), and moves anchor without clobbering AnimationEngine phase', async () => {
      const containerEl = new MockElement('div');
      const container = containerEl as unknown as HTMLElement;
      const scene3d = new MirrorScene3D(container, {
        catalog,
        loadGltfFn: async () => {
          const g = new THREE.Group();
          g.add(new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), new THREE.MeshStandardMaterial()));
          return g;
        },
      });

      const internal = scene3d as unknown as {
        animationEngine: {
          getTrack: (id: string) => { startTimeSec: number; lastT: number; state: string } | null;
          apply: (id: string, obj: THREE.Object3D, nowSec?: number) => number;
        };
        activeObjectWrapper: THREE.Object3D | null;
        activeAnchorGroup: THREE.Group | null;
        opportunityBoxEl: MockElement;
        opportunityBadgeEl: MockElement;
        controls: { target: THREE.Vector3; update: () => void; reset: () => void } | null;
      };

      // Detached opportunityBadgeEl starts hidden directly under .mirror-stage (not inside .opportunity-box)
      assert.equal(internal.opportunityBoxEl.classList.contains('is-hidden'), true);
      assert.equal(internal.opportunityBoxEl.getAttribute('aria-hidden'), 'true');
      assert.equal(internal.opportunityBadgeEl.classList.contains('is-hidden'), true);
      assert.equal(internal.opportunityBadgeEl.parentNode, containerEl);
      assert.notEqual(internal.opportunityBadgeEl.parentNode, internal.opportunityBoxEl);

      // Attach stub controls to assert controls.target remains fixed at (0,0,0)
      let controlsUpdateCalls = 0;
      internal.controls = {
        target: new THREE.Vector3(0, 0, 0),
        update: () => {
          controlsUpdateCalls += 1;
        },
        reset: () => {},
        dispose: () => {},
      } as unknown as typeof internal.controls;

      scene3d.applyVisualPlan({
        event_id: 'evt-saturn',
        timestamp: 1000,
        action: 'CREATE',
        visual_id: 'vis-saturn',
        concept: 'saturn',
        representation: { type: '3d', description: 'saturn' },
        spatial: { anchored: true, anchor_type: 'world', anchor_id: 'world' },
        animation: {
          type: 'spin',
          speed: 1,
          direction: 1,
          intensity: 1,
          transition_seconds: 0.2,
          axis: 'y',
          distance: 0,
          loop: true,
        },
        reason: 'Created',
      });

      await new Promise((r) => setTimeout(r, 10));

      const trackBefore = internal.animationEngine.getTrack('vis-saturn');
      assert.ok(trackBefore);
      const startSecBefore = trackBefore.startTimeSec;
      assert.ok(internal.activeObjectWrapper);

      // Advance animation phase by applying at startSecBefore + 2.5s
      internal.animationEngine.apply('vis-saturn', internal.activeObjectWrapper!, startSecBefore + 2.5);
      const lastTBefore = trackBefore.lastT;
      assert.ok(lastTBefore > 2.0);

      // Sync visual opportunity at nx = 0.70 (right of center)
      scene3d.syncVisualOpportunity(
        {
          available: true,
          type: 'on_hand',
          bbox: [0.55, 0.35, 0.85, 0.65],
          center: [0.70, 0.50],
        },
        'hand'
      );

      // Box stays invisible by default; detached badge shows concept text
      assert.equal(internal.opportunityBoxEl.classList.contains('is-hidden'), true);
      assert.equal(internal.opportunityBoxEl.getAttribute('aria-hidden'), 'true');
      assert.equal(internal.opportunityBadgeEl.classList.contains('is-hidden'), false);
      assert.equal(internal.opportunityBadgeEl.textContent, 'Saturn');
      assert.ok(internal.activeAnchorGroup!.position.x > 0, 'Expected outer anchor group to shift right for nx=0.70');

      // Sync visual opportunity at nx = 0.30 (left of center)
      scene3d.syncVisualOpportunity(
        {
          available: true,
          type: 'on_hand',
          bbox: [0.15, 0.35, 0.45, 0.65],
          center: [0.30, 0.50],
        },
        'hand'
      );
      assert.ok(internal.activeAnchorGroup!.position.x < 0, 'Expected outer anchor group to shift left for nx=0.30');

      // controls.target remains fixed at (0,0,0) and controls.update() was never called during sync/applySpatialTransform
      assert.equal(internal.controls.target.x, 0);
      assert.equal(internal.controls.target.y, 0);
      assert.equal(internal.controls.target.z, 0);
      assert.equal(controlsUpdateCalls, 0);

      const trackAfter = internal.animationEngine.getTrack('vis-saturn');
      assert.equal(trackAfter?.startTimeSec, startSecBefore);
      assert.equal(trackAfter?.lastT, lastTBefore);
      assert.equal(trackAfter?.state, 'running');

      // Clearing hides detached badge too
      scene3d.clearActiveVisual();
      assert.equal(internal.opportunityBadgeEl.classList.contains('is-hidden'), true);
      assert.equal(internal.opportunityBadgeEl.textContent, '');

      scene3d.destroy();
    });

    it('drawCompositeTo omits dashed yellow strokeRect and floating bbox badge when showOpportunityBox is false', () => {
      const container = new MockElement('div') as unknown as HTMLElement;
      const scene3d = new MirrorScene3D(container, { catalog });

      scene3d.applyVisualPlan({
        event_id: 'evt-heart',
        timestamp: 1000,
        action: 'CREATE',
        visual_id: 'vis-heart',
        concept: 'heart',
        representation: { type: '3d', description: 'heart' },
        spatial: { anchored: true, anchor_type: 'hand', anchor_id: 'hand', position: [0.6, 0.5, 0] },
        animation: null,
        reason: 'Created',
      });

      const makeMockCtx = () => {
        const calls = { drawImage: 0, strokeRect: 0, fillRect: 0, fillText: 0, lineDash: [] as number[][] };
        const ctx = {
          save: () => {},
          restore: () => {},
          drawImage: () => {
            calls.drawImage += 1;
          },
          setLineDash: (d: number[]) => {
            calls.lineDash.push(d);
          },
          strokeRect: () => {
            calls.strokeRect += 1;
          },
          fillRect: () => {
            calls.fillRect += 1;
          },
          fillText: () => {
            calls.fillText += 1;
          },
          measureText: (t: string) => ({ width: t.length * 8 }),
          strokeStyle: '',
          fillStyle: '',
          lineWidth: 1,
          font: '',
        } as unknown as CanvasRenderingContext2D;
        return { ctx, calls };
      };

      const defaultMock = makeMockCtx();
      scene3d.drawCompositeTo(defaultMock.ctx, 640, 400);
      assert.equal(defaultMock.calls.drawImage, 1);
      assert.equal(defaultMock.calls.strokeRect, 0);
      assert.equal(defaultMock.calls.fillRect, 0);
      assert.equal(defaultMock.calls.fillText, 0);

      // Opt-in shows dashed box + floating badge on composite
      scene3d.setOpportunityBoxVisible(true);
      const optInMock = makeMockCtx();
      scene3d.drawCompositeTo(optInMock.ctx, 640, 400);
      assert.equal(optInMock.calls.drawImage, 1);
      assert.equal(optInMock.calls.strokeRect, 2);
      assert.equal(optInMock.calls.fillRect, 1);
      assert.equal(optInMock.calls.fillText, 1);

      scene3d.destroy();
    });

    it('disposeObject3D disposes geometries, materials, and texture maps cleanly', () => {
      let geoDisposed = 0;
      let matDisposed = 0;
      let texMapDisposed = 0;
      let normalMapDisposed = 0;

      const geo = new THREE.BoxGeometry(1, 1, 1);
      const origGeoDispose = geo.dispose.bind(geo);
      geo.dispose = () => {
        geoDisposed += 1;
        origGeoDispose();
      };

      const texMap = new THREE.Texture();
      const origTexDispose = texMap.dispose.bind(texMap);
      texMap.dispose = () => {
        texMapDisposed += 1;
        origTexDispose();
      };

      const normalMap = new THREE.Texture();
      const origNormalDispose = normalMap.dispose.bind(normalMap);
      normalMap.dispose = () => {
        normalMapDisposed += 1;
        origNormalDispose();
      };

      const mat = new THREE.MeshStandardMaterial({ map: texMap, normalMap });
      const origMatDispose = mat.dispose.bind(mat);
      mat.dispose = () => {
        matDisposed += 1;
        origMatDispose();
      };

      const group = new THREE.Group();
      group.add(new THREE.Mesh(geo, mat));

      disposeObject3D(group, true);

      assert.equal(geoDisposed, 1);
      assert.equal(matDisposed, 1);
      assert.equal(texMapDisposed, 1);
      assert.equal(normalMapDisposed, 1);
    });

    it('LRU GLB template cache caps at 15 entries and disposes evicted templates', async () => {
      const container = new MockElement('div') as unknown as HTMLElement;
      const disposedGeos: string[] = [];

      const subset = catalog.slice(0, 16);
      assert.equal(subset.length, 16);

      const scene3d = new MirrorScene3D(container, {
        catalog: subset,
        loadGltfFn: async (url) => {
          const g = new THREE.Group();
          const geo = new THREE.BoxGeometry(1, 1, 1);
          const origDispose = geo.dispose.bind(geo);
          geo.dispose = () => {
            disposedGeos.push(url);
            origDispose();
          };
          g.add(new THREE.Mesh(geo, new THREE.MeshStandardMaterial()));
          return g;
        },
      });

      for (let i = 0; i < subset.length; i += 1) {
        scene3d.applyVisualPlan({
          event_id: `evt-${i}`,
          timestamp: 1000 + i,
          action: 'CREATE',
          visual_id: `vis-${i}`,
          concept: subset[i].name,
          representation: { type: '3d', description: subset[i].name },
          reason: 'LRU test',
        });
        await new Promise((r) => setTimeout(r, 2));
      }

      const keys = scene3d.getGlbCacheKeys();
      assert.equal(keys.length, 15);
      assert.equal(keys.includes(subset[0].file), false, 'Oldest GLB entry should be evicted');
      assert.equal(keys.includes(subset[15].file), true, 'Newest GLB entry should be retained');
      assert.ok(
        disposedGeos.some((u) => u.includes(subset[0].file)),
        'Evicted GLB template geometry should be disposed'
      );

      scene3d.destroy();
    });

    it('handles 25+ rapid concepts including unknown/XSS strings and color cycles without NaN or >15 cache entries', async () => {
      const container = new MockElement('div') as unknown as HTMLElement;
      const disposedUrls: string[] = [];
      const scene3d = new MirrorScene3D(container, {
        catalog,
        loadGltfFn: async (url) => {
          const g = new THREE.Group();
          const geo = new THREE.BoxGeometry(1, 1, 1);
          const origDispose = geo.dispose.bind(geo);
          geo.dispose = () => {
            disposedUrls.push(url);
            origDispose();
          };
          g.add(new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ color: 0xffffff })));
          return g;
        },
      });

      const concepts = [
        ...catalog.slice(0, 22).map((c) => c.name),
        'quantum flux capacitor',
        'Apollo 11',
        'Water Molecule (H2O)',
        '<img src=x onerror=alert(1)>',
      ];
      for (let i = 0; i < concepts.length; i += 1) {
        scene3d.applyVisualPlan({
          event_id: `stress-${i}`,
          timestamp: 2000 + i,
          action: 'CREATE',
          visual_id: `vis-stress-${i}`,
          concept: concepts[i],
          representation: { type: '3d', description: concepts[i] },
          reason: 'Stress test',
        });
        await new Promise((r) => setTimeout(r, 1));
        assert.ok(scene3d.getGlbCacheKeys().length <= 15);
      }

      const internal = scene3d as unknown as {
        activeObjectWrapper: THREE.Group | null;
        opportunityBadgeEl: MockElement;
      };
      assert.equal(internal.opportunityBadgeEl.children.length, 0);
      assert.ok(disposedUrls.length >= 7);

      if (internal.activeObjectWrapper) {
        for (const color of ['red', 'blue', 'green', 'gold', 'purple']) {
          scene3d.applyColorTint(internal.activeObjectWrapper, color);
        }
        internal.activeObjectWrapper.traverse((obj) => {
          for (const v of [obj.position.x, obj.position.y, obj.position.z, obj.scale.x, obj.scale.y, obj.scale.z]) {
            assert.ok(Number.isFinite(v), `Non-finite transform value: ${v}`);
          }
        });
      }

      scene3d.destroy();
    });
  });

  describe('Challenger Regression Probes', () => {
    it('WebAudioVad handles 5,500-frame rising fan noise (0.004 -> 0.045 RMS) with 0 false triggers and recovers on speech', async () => {
      let calls = 0;
      const emitted: string[] = [];
      let now = 0;
      const vad = new WebAudioVad(
        { onTranscript: (ev) => emitted.push(ev.text) },
        {
          nowMsFn: () => now,
          transcribeFn: async () => {
            calls += 1;
            return 'Show me saturn';
          },
        }
      );

      for (let i = 0; i < 5500; i += 1) {
        const targetRms = 0.004 + (0.041 * i) / 5499;
        now = i * 32;
        vad.processAudioFrame(makeSineFrame(targetRms * Math.SQRT2, 512), 16000, now);
        assert.equal(vad.getTelemetry().inSpeech, false);
      }
      assert.equal(calls, 0);

      for (let i = 0; i < 6; i += 1) {
        now += 32;
        vad.processAudioFrame(makeSineFrame(0.32, 512), 16000, now);
      }
      assert.equal(vad.getTelemetry().inSpeech, true);
      for (let i = 0; i < 20; i += 1) {
        now += 32;
        vad.processAudioFrame(makeSineFrame(0.002, 512), 16000, now);
      }
      await new Promise((r) => setTimeout(r, 15));
      assert.equal(calls, 1);
      assert.deepEqual(emitted, ['Show me saturn']);
      vad.destroy();
    });

    it('wake_word strips sentence punctuation (! . ?) after "Mirror" so FastProcessor parses the command', async () => {
      for (const [input, expected] of [
        ['Mirror! Show me Apollo 11', 'Show me Apollo 11'],
        ['Mirror. Show me quantum flux capacitor', 'Show me quantum flux capacitor'],
        ['Hey Magic Mirror? Make it spin', 'Make it spin'],
      ] as const) {
        const res = extractWakeWordCommand(input, 1000, 0, 12000);
        assert.equal(res.accepted, true);
        assert.equal(res.text, expected);
      }

      let nextSpeech = 'Mirror! Show me Apollo 11';
      const plans: Array<{ action: string; concept: string | null }> = [];
      const bridge = new BrowserWebBridge({
        catalog,
        autoStartMedia: false,
        transcribeFn: async () => nextSpeech,
        callbacks: {
          onPipeline: (evt) => {
            plans.push({ action: evt.plan.action, concept: evt.plan.concept ?? null });
          },
        },
      });
      await bridge.start();
      await bridge.setListeningMode('wake_word');
      const vad = bridge.getAudioVad()!;
      makeSpokenClip(vad, 1000);
      await new Promise((r) => setTimeout(r, 20));
      assert.equal(plans[plans.length - 1]?.action, 'CREATE');
      assert.equal(plans[plans.length - 1]?.concept, 'apollo 11');
      bridge.destroy();
    });
  });

  describe('RC-1..RC-4 & End-to-End Public Web Mode Regressions', () => {
    it('RC-1: omits { language, task } for English-only ASR pipelines, preserves them for multilingual, and surfaces rate-limited warn toasts on error', async () => {
      // 1. Strict English-only ASR pipeline (generation_config.is_multilingual === false)
      //    throws if { language, task } options are passed (matching @huggingface/transformers@4.3.2).
      const strictCalls: Array<{ options: Record<string, unknown> | undefined }> = [];
      const emittedEn: string[] = [];
      const vadEn = new WebAudioVad(
        { onTranscript: (ev) => emittedEn.push(ev.text) },
        { modelId: 'custom/whisper-english-without-dot-en-suffix' }
      );
      const strictEnglishAsr = Object.assign(
        async (_audio: Float32Array, options?: Record<string, unknown>) => {
          strictCalls.push({ options });
          if (options?.language || options?.task) {
            throw new Error(
              'Cannot specify `task` or `language` for an English-only model.'
            );
          }
          return { text: 'Show me a red apple.' };
        },
        {
          model: {
            generation_config: { is_multilingual: false },
          },
        }
      );
      (vadEn as unknown as { asrPipeline: unknown }).asrPipeline = strictEnglishAsr;

      makeSpokenClip(vadEn, 1000);
      await new Promise((r) => setTimeout(r, 20));
      assert.equal(strictCalls.length, 1);
      assert.equal(strictCalls[0].options, undefined);
      assert.deepEqual(emittedEn, ['Show me a red apple.']);
      vadEn.destroy();

      // 2. Fallback when model.generation_config is missing on a *.en modelId
      const fallbackCalls: Array<{ options: Record<string, unknown> | undefined }> = [];
      const emittedFallback: string[] = [];
      const vadFallback = new WebAudioVad(
        { onTranscript: (ev) => emittedFallback.push(ev.text) },
        { modelId: 'onnx-community/whisper-tiny.en' }
      );
      (vadFallback as unknown as { asrPipeline: unknown }).asrPipeline = async (
        _audio: Float32Array,
        options?: Record<string, unknown>
      ) => {
        fallbackCalls.push({ options });
        if (options?.language || options?.task) {
          throw new Error('Cannot specify `task` or `language` for an English-only model.');
        }
        return { text: 'Show me saturn' };
      };
      makeSpokenClip(vadFallback, 2000);
      await new Promise((r) => setTimeout(r, 20));
      assert.equal(fallbackCalls.length, 1);
      assert.equal(fallbackCalls[0].options, undefined);
      assert.deepEqual(emittedFallback, ['Show me saturn']);
      vadFallback.destroy();

      // 3. Multilingual model (is_multilingual: true) still receives { language: 'english', task: 'transcribe' }
      const multiCalls: Array<{ options: Record<string, unknown> | undefined }> = [];
      const emittedMulti: string[] = [];
      const vadMulti = new WebAudioVad(
        { onTranscript: (ev) => emittedMulti.push(ev.text) },
        { modelId: 'onnx-community/whisper-base' }
      );
      const multiAsr = Object.assign(
        async (_audio: Float32Array, options?: Record<string, unknown>) => {
          multiCalls.push({ options });
          return { text: 'Make it spin' };
        },
        {
          model: {
            generation_config: { is_multilingual: true },
          },
        }
      );
      (vadMulti as unknown as { asrPipeline: unknown }).asrPipeline = multiAsr;
      makeSpokenClip(vadMulti, 3000);
      await new Promise((r) => setTimeout(r, 20));
      assert.equal(multiCalls.length, 1);
      assert.deepEqual(multiCalls[0].options, { language: 'english', task: 'transcribe' });
      assert.deepEqual(emittedMulti, ['Make it spin']);
      vadMulti.destroy();

      // 4. ASR error surfaces rate-limited 'warn' toast instead of silent failure
      let nowMs = 50_000;
      const toasts: Array<{ msg: string; level: string }> = [];
      const vadErr = new WebAudioVad(
        { onToast: (msg, level) => toasts.push({ msg, level }) },
        {
          nowMsFn: () => nowMs,
          modelId: 'onnx-community/whisper-tiny.en',
        }
      );
      (vadErr as unknown as { asrPipeline: unknown }).asrPipeline = async () => {
        throw new Error('Simulated WASM inference failure');
      };

      // Suppress expected console.warn noise during this assertion
      const origConsoleWarn = console.warn;
      const warnLogs: unknown[][] = [];
      console.warn = (...args: unknown[]) => {
        warnLogs.push(args);
      };
      try {
        makeSpokenClip(vadErr, nowMs);
        await new Promise((r) => setTimeout(r, 20));
        assert.equal(toasts.length, 1);
        assert.equal(toasts[0].level, 'warn');
        assert.ok(warnLogs.length >= 1);

        // Second error 2s later (within 10s cooldown) is rate-limited
        nowMs += 2000;
        makeSpokenClip(vadErr, nowMs);
        await new Promise((r) => setTimeout(r, 20));
        assert.equal(toasts.length, 1);

        // Third error >= 10s later emits another warn toast
        nowMs += 10_500;
        makeSpokenClip(vadErr, nowMs);
        await new Promise((r) => setTimeout(r, 20));
        assert.equal(toasts.length, 2);
        assert.equal(toasts[1].level, 'warn');
      } finally {
        console.warn = origConsoleWarn;
        vadErr.destroy();
      }
    });

    it('RC-2: suspended AudioContext does not hang start(), installs guarded user-gesture unlock, and restores status on resume', async () => {
      const savedWindow = (globalThis as Record<string, unknown>).window;
      const savedDocument = globalThis.document;
      const savedNavigator = Object.getOwnPropertyDescriptor(globalThis, 'navigator');

      const fakeStream = {
        getTracks: () => [{ stop: () => {} }],
        getAudioTracks: () => [{ label: 'Test Mic', stop: () => {} }],
      };

      const makeMockAudioCtxCtor = (hangFirstResume: boolean) => {
        return class MockAudioContext {
          state: 'suspended' | 'running' = 'suspended';
          sampleRate = 16000;
          destination = {};
          resumeCalls = 0;
          private listeners = new Map<string, Set<() => void>>();

          createMediaStreamSource() {
            return { connect: () => {}, disconnect: () => {} };
          }
          createGain() {
            return { gain: { value: 1 }, connect: () => {}, disconnect: () => {} };
          }
          createScriptProcessor() {
            return { onaudioprocess: null, connect: () => {}, disconnect: () => {} };
          }
          addEventListener(type: string, cb: () => void) {
            let set = this.listeners.get(type);
            if (!set) {
              set = new Set();
              this.listeners.set(type, set);
            }
            set.add(cb);
          }
          removeEventListener(type: string, cb: () => void) {
            this.listeners.get(type)?.delete(cb);
          }
          resume(): Promise<void> {
            this.resumeCalls += 1;
            if (hangFirstResume && this.resumeCalls === 1) {
              return new Promise<void>(() => {
                // Intentionally never resolves on pre-gesture auto-start
              });
            }
            if (this.resumeCalls >= 2) {
              this.state = 'running';
              for (const cb of this.listeners.get('statechange') ?? []) cb();
            }
            return Promise.resolve();
          }
          close(): Promise<void> {
            return Promise.resolve();
          }
        };
      };

      try {
        Object.defineProperty(globalThis, 'navigator', {
          configurable: true,
          writable: true,
          value: {
            mediaDevices: {
              getUserMedia: async () => fakeStream,
            },
          },
        });

        // Part A: window & document WITHOUT addEventListener (safe guard)
        (globalThis as Record<string, unknown>).window = {
          devicePixelRatio: 1,
          AudioContext: makeMockAudioCtxCtor(true),
        };
        (globalThis as Record<string, unknown>).document = {
          createElement: (tag: string) => new MockElement(tag),
        };

        const vadNoListeners = new WebAudioVad(
          {},
          { transcribeFn: async () => '' }
        );
        const startedA = await vadNoListeners.start();
        assert.equal(startedA, true);
        assert.equal(vadNoListeners.isMicEnabled(), true);
        assert.equal(vadNoListeners.getTelemetry().statusText, 'Click/Tap to Enable Mic Audio');
        vadNoListeners.destroy();

        // Part B: window & document WITH addEventListener -> user gesture unlocks AudioContext
        const winListeners = new Map<string, Set<() => void>>();
        const docListeners = new Map<string, Set<() => void>>();
        (globalThis as Record<string, unknown>).window = {
          devicePixelRatio: 1,
          AudioContext: makeMockAudioCtxCtor(false),
          addEventListener: (type: string, cb: () => void) => {
            let s = winListeners.get(type);
            if (!s) {
              s = new Set();
              winListeners.set(type, s);
            }
            s.add(cb);
          },
          removeEventListener: (type: string, cb: () => void) => {
            winListeners.get(type)?.delete(cb);
          },
        };
        (globalThis as Record<string, unknown>).document = {
          createElement: (tag: string) => new MockElement(tag),
          addEventListener: (type: string, cb: () => void) => {
            let s = docListeners.get(type);
            if (!s) {
              s = new Set();
              docListeners.set(type, s);
            }
            s.add(cb);
          },
          removeEventListener: (type: string, cb: () => void) => {
            docListeners.get(type)?.delete(cb);
          },
        };

        const telemetryLog: AudioGateTelemetry[] = [];
        const vadWithListeners = new WebAudioVad(
          { onTelemetry: (t) => telemetryLog.push(t) },
          { transcribeFn: async () => '' }
        );
        const startedB = await vadWithListeners.start();
        assert.equal(startedB, true);
        assert.equal(vadWithListeners.getTelemetry().statusText, 'Click/Tap to Enable Mic Audio');
        assert.ok((winListeners.get('pointerdown')?.size ?? 0) >= 1);
        assert.ok((docListeners.get('keydown')?.size ?? 0) >= 1);

        // Simulate user gesture (pointerdown)
        for (const cb of Array.from(winListeners.get('pointerdown') ?? [])) {
          cb();
        }
        await new Promise((r) => setTimeout(r, 15));

        const internalCtx = (vadWithListeners as unknown as { audioCtx: { state: string } }).audioCtx;
        assert.equal(internalCtx.state, 'running');
        assert.equal(vadWithListeners.getTelemetry().statusText, 'Listening');
        assert.equal(winListeners.get('pointerdown')?.size ?? 0, 0);
        assert.equal(docListeners.get('keydown')?.size ?? 0, 0);
        assert.equal(telemetryLog[telemetryLog.length - 1]?.statusText, 'Listening');
        vadWithListeners.destroy();
      } finally {
        (globalThis as Record<string, unknown>).window = savedWindow;
        (globalThis as Record<string, unknown>).document = savedDocument;
        if (savedNavigator) {
          Object.defineProperty(globalThis, 'navigator', savedNavigator);
        }
      }
    });

    it('RC-3 & RC-4: allows "Steel Ball" and "Gyro Zeppeli", strips "Hey, Mirror,", and keeps wake_word window post-inference across >12s cold start', async () => {
      // RC-3: isHallucinatedTranscript & WebAudioVad never reject "Steel Ball" / "Gyro Zeppeli"
      assert.equal(isHallucinatedTranscript('Steel Ball'), false);
      assert.equal(isHallucinatedTranscript('Gyro Zeppeli'), false);
      // 4+ word prompt echo still rejected when initialPrompt is supplied
      assert.equal(isHallucinatedTranscript('JoJo Gyro Zeppeli Steel Ball'), true);

      const wakeStripped = extractWakeWordCommand('Hey, Mirror, show me Saturn', 1000, 0, 12_000);
      assert.equal(wakeStripped.accepted, true);
      assert.equal(wakeStripped.text, 'show me Saturn');

      let currentNow = 1000;
      const queued: Array<{ text: string; delayMs: number }> = [
        { text: 'Steel Ball', delayMs: 0 },
        { text: 'Gyro Zeppeli', delayMs: 0 },
        { text: 'Hey, Mirror, show me Saturn', delayMs: 15_000 }, // >12s cold start during inference
        { text: 'Make it spin', delayMs: 0 }, // spoken 4s after cold start finished (19s after utterance start)
      ];
      const emitted: string[] = [];

      const vad = new WebAudioVad(
        { onTranscript: (ev) => emitted.push(ev.text) },
        {
          nowMsFn: () => currentNow,
          wakeWindowMs: 12_000,
          transcribeFn: async () => {
            const item = queued.shift()!;
            currentNow += item.delayMs;
            return item.text;
          },
        }
      );

      // Continuous mode: Steel Ball & Gyro Zeppeli both pass cleanly
      makeSpokenClip(vad, currentNow);
      await new Promise((r) => setTimeout(r, 15));
      currentNow += 2000;
      makeSpokenClip(vad, currentNow);
      await new Promise((r) => setTimeout(r, 15));
      assert.deepEqual(emitted, ['Steel Ball', 'Gyro Zeppeli']);
      assert.equal(vad.getTelemetry().rejectedHallucinations, 0);

      // Wake-word mode: cold-start >12s inference does not expire follow-up window
      vad.setMode('wake_word');
      currentNow = 10_000;
      makeSpokenClip(vad, currentNow); // advances currentNow to 25_000 inside transcribeFn
      await new Promise((r) => setTimeout(r, 15));
      assert.deepEqual(emitted, ['Steel Ball', 'Gyro Zeppeli', 'show me Saturn']);

      // 4s after inference completed (currentNow = 29_000, which is 19s after 10_000 > 12s, but <= 25_000 + 12_000)
      currentNow = 29_000;
      makeSpokenClip(vad, currentNow);
      await new Promise((r) => setTimeout(r, 15));
      assert.deepEqual(emitted, ['Steel Ball', 'Gyro Zeppeli', 'show me Saturn', 'Make it spin']);
      vad.destroy();
    });

    it('Full Public Web Mode pipeline: WebAudioVad -> BrowserWebBridge -> MagicMirrorPipeline -> HudPanel + MirrorScene3D + telemetry', async () => {
      const stageEl = new MockElement('div') as unknown as HTMLElement;
      const transcripts: BackendTranscriptEvent[] = [];
      const pipelines: BackendPipelineEvent[] = [];
      const telemetries: AudioGateTelemetry[] = [];

      const queuedResponses = [
        'Okay, show me a red apple.',
        'Make it spin.',
        'Okay, pause the animation.',
        'Steel Ball',
      ];

      let bridge!: BrowserWebBridge;
      const hudPanel = new HudPanel({
        onSelectAnchor: (mode) => void bridge.setAnchor(mode),
        onQuickCommand: (cmd) => void bridge.sendCommand(cmd),
        onToggleWebcam: () => {},
        onEnterPointMode: () => void bridge.setAnchor('pointing'),
      });

      bridge = new BrowserWebBridge({
        stageEl,
        catalog,
        autoStartMedia: false,
        transcribeFn: async () => queuedResponses.shift() ?? '',
        callbacks: {
          onTranscript: (evt) => {
            transcripts.push(evt);
            hudPanel.updateTranscript(evt);
          },
          onPipeline: (evt) => {
            pipelines.push(evt);
            hudPanel.updateFromBackendPipeline(evt);
          },
          onAudioTelemetry: (t) => {
            telemetries.push(t);
            hudPanel.updateAudioTelemetry(t);
          },
          onSnapshot: (snap) => {
            hudPanel.updateFromBackendSnapshot(snap);
          },
        },
      });

      await bridge.start();
      const vad = bridge.getAudioVad()!;
      const scene3d = (bridge as unknown as {
        scene3d: {
          opportunityBoxEl: MockElement;
          opportunityBadgeEl: MockElement;
          activeConcept: string | null;
          activeAnimation: { type: string; state?: string } | null;
        };
      }).scene3d;

      const hudEl = hudPanel.element as unknown as MockElement;
      const hudTranscript = hudEl.querySelector('[data-testid="hud-transcript"]')!;
      const hudIntent = hudEl.querySelector('[data-testid="hud-intent"]')!;
      const hudAction = hudEl.querySelector('[data-testid="hud-action"]')!;
      const hudConcept = hudEl.querySelector('[data-testid="hud-concept"]')!;
      const hudAnchor = hudEl.querySelector('[data-testid="hud-anchor"]')!;

      // 1. "Okay, show me a red apple."
      makeSpokenClip(vad, 1000);
      await new Promise((r) => setTimeout(r, 25));
      assert.equal(transcripts[0]?.text, 'Okay, show me a red apple.');
      assert.equal(pipelines[0]?.plan.action, 'CREATE');
      assert.equal(pipelines[0]?.active_concept, 'apple');
      assert.equal(hudTranscript.textContent, 'Okay, show me a red apple.');
      assert.equal(hudAction.textContent, 'CREATE');
      assert.equal(hudConcept.textContent, 'apple');
      assert.match(hudIntent.textContent, /^demonstrating/);
      assert.equal(scene3d.activeConcept, 'apple');
      assert.equal(scene3d.opportunityBoxEl.classList.contains('is-hidden'), true);
      assert.equal(scene3d.opportunityBadgeEl.classList.contains('is-hidden'), false);
      assert.equal(scene3d.opportunityBadgeEl.parentNode, stageEl as unknown as MockElement);
      assert.equal(scene3d.opportunityBadgeEl.textContent, 'Apple');
      assert.ok(telemetries.length >= 1);

      // 2. "Make it spin."
      makeSpokenClip(vad, 3000);
      await new Promise((r) => setTimeout(r, 25));
      assert.equal(pipelines[1]?.plan.action, 'ANIMATE');
      assert.equal(pipelines[1]?.plan.animation?.type, 'spin');
      assert.equal(hudAction.textContent, 'ANIMATE');
      assert.equal(hudConcept.textContent, 'apple');
      assert.equal(scene3d.activeAnimation?.type, 'spin');

      // 3. "Okay, pause the animation."
      makeSpokenClip(vad, 5000);
      await new Promise((r) => setTimeout(r, 25));
      assert.equal(pipelines[2]?.plan.action, 'ANIMATE');
      assert.equal(pipelines[2]?.plan.animation?.type, 'pause');
      assert.equal(pipelines[2]?.plan.animation?.state, 'paused');
      assert.equal(pipelines[2]?.active_concept, 'apple');
      assert.equal(hudConcept.textContent, 'apple');
      assert.equal(scene3d.activeAnimation?.type, 'pause');
      assert.equal(scene3d.activeAnimation?.state, 'paused');

      // 4. "Steel Ball"
      makeSpokenClip(vad, 7000);
      await new Promise((r) => setTimeout(r, 25));
      assert.equal(pipelines[3]?.plan.action, 'CREATE');
      assert.equal(pipelines[3]?.active_concept, 'steel ball');
      assert.equal(pipelines[3]?.plan.spatial?.anchor_type, 'hand');
      assert.equal(pipelines[3]?.plan.animation?.type, 'spin');
      assert.equal(hudConcept.textContent, 'steel ball');
      assert.equal(hudAnchor.textContent, 'hand');
      assert.equal(scene3d.activeConcept, 'steel ball');
      assert.equal(scene3d.opportunityBadgeEl.textContent, 'Steel Ball');

      bridge.destroy();
    });
  });
});
