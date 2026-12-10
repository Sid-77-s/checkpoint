import { after, before, describe, it } from 'node:test';
import assert from 'node:assert/strict';

import {
  BACKEND_URL_STORAGE_KEY,
  fetchRuntimeConfig,
  isCrossOriginBackend,
  normalizeBackendOrigin,
  probeBackend,
  resolveApiUrl,
  resolveBackendConnection,
  type StorageLike,
} from '../../src/api/backendConfig.js';
import { MirrorClient } from '../../src/api/mirrorClient.js';
import { LocalBackendBridge } from '../../src/api/runtimeBridge.js';
import { encodeWavPcm16 } from '../../src/audio/webAudioVad.js';
import { MirrorFeed } from '../../src/mirror/mirrorFeed.js';
import type { BackendHealthStatus, BackendStateSnapshot } from '../../src/types/mirror.js';
import { HudPanel } from '../../src/ui/hudPanel.js';

class MemoryStorage implements StorageLike {
  private map = new Map<string, string>();

  getItem(key: string): string | null {
    return this.map.get(key) ?? null;
  }

  setItem(key: string, value: string): void {
    this.map.set(key, value);
  }

  removeItem(key: string): void {
    this.map.delete(key);
  }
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
  src = '';
  alt = '';
  draggable = true;
  crossOrigin: string | null = null;
  naturalWidth = 0;
  naturalHeight = 0;
  textContent = '';
  private _innerHTML = '';
  private rect = { left: 0, top: 0, width: 800, height: 500 };

  constructor(tagName: string) {
    this.tagName = tagName.toUpperCase();
  }

  get innerHTML(): string {
    return this._innerHTML;
  }

  set innerHTML(html: string) {
    this._innerHTML = html;
    this.children = [];
    this.textContent = '';
    if (!html.trim()) return;
    parseHtmlInto(html, this);
  }

  setBoundingRect(rect: { left: number; top: number; width: number; height: number }): void {
    this.rect = rect;
  }

  getBoundingClientRect(): { left: number; top: number; width: number; height: number } {
    return this.rect;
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

  get lastElementChild(): MockElement | null {
    return this.children.length > 0 ? this.children[this.children.length - 1] : null;
  }

  append(...nodes: MockElement[]): void {
    for (const node of nodes) this.appendChild(node);
  }

  prepend(node: MockElement): void {
    node.parentNode = this;
    this.children.unshift(node);
  }

  replaceWith(next: MockElement): void {
    if (!this.parentNode) return;
    const idx = this.parentNode.children.indexOf(this);
    if (idx >= 0) {
      next.parentNode = this.parentNode;
      this.parentNode.children[idx] = next;
      this.parentNode = null;
    }
  }

  querySelector(selector: string): MockElement | null {
    return this.querySelectorAll(selector)[0] ?? null;
  }

  querySelectorAll(selector: string): MockElement[] {
    const out: MockElement[] = [];
    const visit = (node: MockElement): void => {
      for (const child of node.children) {
        if (matchesMockSelector(child, selector)) out.push(child);
        visit(child);
      }
    };
    visit(this);
    return out;
  }

  removeAttribute(name: string): void {
    this.attributes.delete(name);
    if (name === 'crossorigin') this.crossOrigin = null;
  }

  appendChild<T extends MockElement>(child: T): T {
    child.parentNode = this;
    this.children.push(child);
    return child;
  }

  remove(): void {
    if (!this.parentNode) return;
    const idx = this.parentNode.children.indexOf(this);
    if (idx >= 0) this.parentNode.children.splice(idx, 1);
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

  emit(type: string, ev: unknown = {}): void {
    for (const cb of this.listeners.get(type) ?? []) {
      cb(ev);
    }
  }
}

function parseHtmlInto(html: string, root: MockElement): void {
  const stack: MockElement[] = [root];
  const tokenRe = /<\/([a-zA-Z0-9-]+)\s*>|<([a-zA-Z0-9-]+)([^>]*)>|([^<]+)/g;
  let match: RegExpExecArray | null;
  while ((match = tokenRe.exec(html)) !== null) {
    const [, closeTag, openTag, rawAttrs, text] = match;
    if (closeTag) {
      if (stack.length > 1) stack.pop();
      continue;
    }
    if (openTag) {
      const el = new MockElement(openTag);
      const attrRe = /([a-zA-Z0-9_-]+)\s*=\s*"([^"]*)"/g;
      let aMatch: RegExpExecArray | null;
      while ((aMatch = attrRe.exec(rawAttrs)) !== null) {
        el.setAttribute(aMatch[1], aMatch[2]);
      }
      stack[stack.length - 1].appendChild(el);
      const selfClosing = rawAttrs.trim().endsWith('/') || openTag.toLowerCase() === 'img';
      if (!selfClosing) {
        stack.push(el);
      }
      continue;
    }
    if (text && stack.length > 0) {
      const cleaned = text.trim();
      if (cleaned) {
        const current = stack[stack.length - 1];
        current.textContent = current.textContent ? `${current.textContent} ${cleaned}` : cleaned;
      }
    }
  }
}

function matchesMockSelector(el: MockElement, selector: string): boolean {
  const attrEq = selector.match(/^\[([a-zA-Z0-9_-]+)="([^"]*)"\]$/);
  if (attrEq) return el.getAttribute(attrEq[1]) === attrEq[2];
  const attrHas = selector.match(/^\[([a-zA-Z0-9_-]+)\]$/);
  if (attrHas) return el.attributes.has(attrHas[1]);
  if (selector.startsWith('.')) return el.classList.contains(selector.slice(1));
  return el.tagName.toLowerCase() === selector.toLowerCase();
}

function makeValidHealth(): BackendHealthStatus {
  return {
    ok: true,
    camera: { enabled: true, opened: true, device: 0 },
    perception: { ready: true },
    mic: { enabled: true, listening: true, device: 1 },
    whisper: { ready: true, model: 'base.en' },
    ollama: { model: 'qwen2.5:3b' },
  };
}

describe('Backend Origin Config, Health Probing & Cross-Origin Stream Safety', () => {
  const prevFetch = globalThis.fetch;
  const prevDocument = globalThis.document;
  const prevWindow = (globalThis as Record<string, unknown>).window;

  before(() => {
    (globalThis as Record<string, unknown>).document = {
      createElement: (tag: string) => new MockElement(tag),
    };
    (globalThis as Record<string, unknown>).window = {
      location: {
        origin: 'https://magic-mirror-loadingg.pages.dev',
        hostname: 'magic-mirror-loadingg.pages.dev',
        search: '',
      },
    };
  });

  after(() => {
    (globalThis as Record<string, unknown>).fetch = prevFetch;
    (globalThis as Record<string, unknown>).document = prevDocument;
    (globalThis as Record<string, unknown>).window = prevWindow;
  });

  it('normalizeBackendOrigin validates http/https and strips trailing slash/path', () => {
    assert.equal(normalizeBackendOrigin('https://demo.trycloudflare.com/'), 'https://demo.trycloudflare.com');
    assert.equal(normalizeBackendOrigin('http://127.0.0.1:8765/api/health'), 'http://127.0.0.1:8765');
    assert.equal(normalizeBackendOrigin('  https://loadingg.xyz/  '), 'https://loadingg.xyz');
    assert.equal(normalizeBackendOrigin('javascript:alert(1)'), null);
    assert.equal(normalizeBackendOrigin('ftp://example.com'), null);
    assert.equal(normalizeBackendOrigin('not-a-url'), null);
    assert.equal(normalizeBackendOrigin(''), null);
  });

  it('probeBackend validates application/json and BackendHealthStatus schema while rejecting text/html', async () => {
    const validHealth = makeValidHealth();

    // 1. Valid JSON health passes
    let sawSignal = false;
    (globalThis as Record<string, unknown>).fetch = async (_url: string, init?: RequestInit) => {
      sawSignal = Boolean(init?.signal);
      return {
        ok: true,
        status: 200,
        headers: { get: (h: string) => (h.toLowerCase() === 'content-type' ? 'application/json; charset=utf-8' : null) },
        json: async () => validHealth,
      };
    };
    const okRes = await probeBackend('https://demo.trycloudflare.com', 1500);
    assert.equal(sawSignal, true);
    assert.ok(okRes);
    assert.equal(okRes.ok, true);

    // 2. Static host SPA fallback returning 200 text/html is rejected
    (globalThis as Record<string, unknown>).fetch = async () => ({
      ok: true,
      status: 200,
      headers: { get: (h: string) => (h.toLowerCase() === 'content-type' ? 'text/html; charset=utf-8' : null) },
      json: async () => validHealth,
    });
    assert.equal(await probeBackend('https://magic-mirror-loadingg.pages.dev', 1500), null);

    // 3. JSON missing required camera/mic objects or ok !== true is rejected
    (globalThis as Record<string, unknown>).fetch = async () => ({
      ok: true,
      status: 200,
      headers: { get: () => 'application/json' },
      json: async () => ({ ok: true, camera: null, mic: {} }),
    });
    assert.equal(await probeBackend('https://demo.trycloudflare.com', 1500), null);

    (globalThis as Record<string, unknown>).fetch = async () => ({
      ok: true,
      status: 200,
      headers: { get: () => 'application/json' },
      json: async () => ({ ok: false, camera: {}, mic: {} }),
    });
    assert.equal(await probeBackend('https://demo.trycloudflare.com', 1500), null);
  });

  it('resolveBackendConnection respects ?backend= query param, localStorage, ?backend=local/clear, and /runtime-config.json', async () => {
    const storage = new MemoryStorage();
    const validHealth = makeValidHealth();
    const fetchedUrls: Array<{ url: string; cache?: RequestCache }> = [];

    (globalThis as Record<string, unknown>).fetch = async (url: string, init?: RequestInit) => {
      fetchedUrls.push({ url, cache: init?.cache });
      if (url === 'https://tunnel-1.trycloudflare.com/api/health') {
        return {
          ok: true,
          status: 200,
          headers: { get: () => 'application/json' },
          json: async () => validHealth,
        };
      }
      if (url === 'https://tunnel-2.trycloudflare.com/api/health') {
        return {
          ok: true,
          status: 200,
          headers: { get: () => 'application/json' },
          json: async () => validHealth,
        };
      }
      if (url === '/runtime-config.json') {
        return {
          ok: true,
          status: 200,
          headers: { get: () => 'application/json' },
          json: async () => ({ backendUrl: 'https://tunnel-2.trycloudflare.com/' }),
        };
      }
      if (url === '/api/health') {
        // Simulate static Pages SPA HTML fallback
        return {
          ok: true,
          status: 200,
          headers: { get: () => 'text/html; charset=utf-8' },
          json: async () => {
            throw new SyntaxError('Unexpected token <');
          },
        };
      }
      return { ok: false, status: 404, headers: { get: () => 'text/plain' } };
    };

    // 1. ?backend= persists normalized URL in localStorage and connects
    const qRes = await resolveBackendConnection({
      search: '?backend=https://tunnel-1.trycloudflare.com/',
      hostname: 'magic-mirror-loadingg.pages.dev',
      currentOrigin: 'https://magic-mirror-loadingg.pages.dev',
      storage,
    });
    assert.equal(qRes.source, 'query');
    assert.equal(qRes.origin, 'https://tunnel-1.trycloudflare.com');
    assert.ok(qRes.health);
    assert.equal(storage.getItem(BACKEND_URL_STORAGE_KEY), 'https://tunnel-1.trycloudflare.com');

    // 2. Subsequent load without ?backend= reads from localStorage
    const sRes = await resolveBackendConnection({
      search: '',
      hostname: 'magic-mirror-loadingg.pages.dev',
      currentOrigin: 'https://magic-mirror-loadingg.pages.dev',
      storage,
    });
    assert.equal(sRes.source, 'storage');
    assert.equal(sRes.origin, 'https://tunnel-1.trycloudflare.com');
    assert.ok(sRes.health);

    // 3. ?backend=clear clears localStorage and falls back through same-origin -> /runtime-config.json
    fetchedUrls.length = 0;
    const cRes = await resolveBackendConnection({
      search: '?backend=clear',
      hostname: 'magic-mirror-loadingg.pages.dev',
      currentOrigin: 'https://magic-mirror-loadingg.pages.dev',
      storage,
    });
    assert.equal(storage.getItem(BACKEND_URL_STORAGE_KEY), null);
    assert.equal(cRes.source, 'runtime-config');
    assert.equal(cRes.origin, 'https://tunnel-2.trycloudflare.com');
    assert.ok(cRes.health);
    const rcFetch = fetchedUrls.find((f) => f.url === '/runtime-config.json');
    assert.ok(rcFetch);
    assert.equal(rcFetch.cache, 'no-store');

    // 4. ?backend=local clears localStorage and uses same-origin when /api/health returns JSON
    storage.setItem(BACKEND_URL_STORAGE_KEY, 'https://tunnel-1.trycloudflare.com');
    (globalThis as Record<string, unknown>).fetch = async (url: string) => {
      if (url === '/api/health') {
        return {
          ok: true,
          status: 200,
          headers: { get: () => 'application/json' },
          json: async () => validHealth,
        };
      }
      return { ok: false, status: 404, headers: { get: () => 'text/plain' } };
    };
    const lRes = await resolveBackendConnection({
      search: '?backend=local',
      hostname: '127.0.0.1',
      currentOrigin: 'http://127.0.0.1:8765',
      storage,
    });
    assert.equal(storage.getItem(BACKEND_URL_STORAGE_KEY), null);
    assert.equal(lRes.source, 'same-origin');
    assert.equal(lRes.origin, '');
    assert.ok(lRes.health);
  });

  it('resolveBackendConnection clears stale unreachable localStorage URL and returns configuredOrigin: null unless ?backend= is explicit', async () => {
    const storage = new MemoryStorage();
    storage.setItem(BACKEND_URL_STORAGE_KEY, 'https://dead-tunnel.trycloudflare.com');

    (globalThis as Record<string, unknown>).fetch = async (url: string) => {
      if (url.startsWith('https://dead-tunnel.trycloudflare.com') || url.startsWith('https://explicit-dead.trycloudflare.com')) {
        throw new Error('ECONNREFUSED');
      }
      // Simulate static host SPA HTML fallback for /api/health and /runtime-config.json
      return {
        ok: true,
        status: 200,
        headers: { get: () => 'text/html; charset=utf-8' },
        json: async () => {
          throw new SyntaxError('Unexpected token <');
        },
      };
    };

    const res = await resolveBackendConnection({
      search: '',
      hostname: 'magic-mirror-loadingg.pages.dev',
      currentOrigin: 'https://magic-mirror-loadingg.pages.dev',
      storage,
    });
    assert.equal(storage.getItem(BACKEND_URL_STORAGE_KEY), null);
    assert.equal(res.source, 'none');
    assert.equal(res.origin, '');
    assert.equal(res.health, null);
    assert.equal(res.configuredOrigin, null);

    // Explicit ?backend= query param still surfaces configuredOrigin even when unreachable
    const explicitRes = await resolveBackendConnection({
      search: '?backend=https://explicit-dead.trycloudflare.com/',
      hostname: 'magic-mirror-loadingg.pages.dev',
      currentOrigin: 'https://magic-mirror-loadingg.pages.dev',
      storage,
    });
    assert.equal(explicitRes.source, 'query');
    assert.equal(explicitRes.origin, 'https://explicit-dead.trycloudflare.com');
    assert.equal(explicitRes.health, null);
    assert.equal(explicitRes.configuredOrigin, 'https://explicit-dead.trycloudflare.com');
  });

  it('fetchRuntimeConfig returns null on text/html or 404', async () => {
    (globalThis as Record<string, unknown>).fetch = async () => ({
      ok: true,
      status: 200,
      headers: { get: () => 'text/html' },
      json: async () => ({ backendUrl: 'https://demo.trycloudflare.com' }),
    });
    assert.equal(await fetchRuntimeConfig(500), null);

    (globalThis as Record<string, unknown>).fetch = async () => ({
      ok: false,
      status: 404,
      headers: { get: () => 'application/json' },
    });
    assert.equal(await fetchRuntimeConfig(500), null);
  });

  it('MirrorFeed sets crossOrigin="anonymous" for cross-origin streams and avoids aborting while connecting', () => {
    assert.equal(resolveApiUrl('/api/state', 'https://demo.trycloudflare.com/'), 'https://demo.trycloudflare.com/api/state');
    assert.equal(isCrossOriginBackend('https://demo.trycloudflare.com', 'https://magic-mirror-loadingg.pages.dev'), true);
    assert.equal(isCrossOriginBackend('', 'https://magic-mirror-loadingg.pages.dev'), false);

    const container = new MockElement('div') as unknown as HTMLElement;
    const feed = new MirrorFeed(container, {
      baseUrl: 'https://demo.trycloudflare.com/',
    });
    const img = feed.img as unknown as MockElement;
    assert.equal(img.crossOrigin, 'anonymous');
    assert.equal(img.src, 'https://demo.trycloudflare.com/api/video/stream');
    assert.equal(feed.getStreamState(), 'connecting');

    // Initial hardware tick arrives while MJPEG stream is still connecting (naturalWidth === 0):
    // MUST NOT call reconnectStream() and abort the in-flight request!
    feed.updateFromBackend(undefined, {
      camera_active: true,
      camera_label: 'Live Camera',
      mic_active: true,
      mic_label: 'Whisper Mic On',
    });
    assert.equal(img.src, 'https://demo.trycloudflare.com/api/video/stream');
    assert.equal(feed.getStreamState(), 'connecting');

    // Once first frame loads, streamState transitions to 'streaming'
    img.naturalWidth = 640;
    img.naturalHeight = 480;
    img.emit('load');
    assert.equal(feed.getStreamState(), 'streaming');

    feed.destroy();
  });

  it('MirrorClient.uploadAudio posts binary WAV bytes to resolved /api/mirror/audio and encodeWavPcm16 writes valid RIFF header', async () => {
    const samples = new Float32Array([0, 0.5, -0.5, 1.0, -1.0]);
    const wav = encodeWavPcm16(samples, 16000);
    assert.equal(wav.byteLength, 44 + samples.length * 2);
    assert.equal(String.fromCharCode(wav[0], wav[1], wav[2], wav[3]), 'RIFF');
    assert.equal(String.fromCharCode(wav[8], wav[9], wav[10], wav[11]), 'WAVE');

    let postedUrl = '';
    let postedMethod = '';
    let postedContentType = '';
    (globalThis as Record<string, unknown>).fetch = async (url: string, init?: RequestInit) => {
      postedUrl = url;
      postedMethod = init?.method ?? 'GET';
      const headers = (init?.headers ?? {}) as Record<string, string>;
      postedContentType = headers['Content-Type'] ?? '';
      return {
        ok: true,
        status: 200,
        json: async () => ({ ok: true, text: 'Show me Saturn' }),
      };
    };

    const client = new MirrorClient({ baseUrl: 'https://demo.trycloudflare.com' });
    const resp = await client.uploadAudio(wav);
    assert.equal(postedUrl, 'https://demo.trycloudflare.com/api/mirror/audio');
    assert.equal(postedMethod, 'POST');
    assert.equal(postedContentType, 'audio/wav');
    assert.equal(resp.ok, true);
    assert.equal(resp.text, 'Show me Saturn');
  });

  it('MirrorFeed keeps .opportunity-box hidden by default while updating badge, and aligns when showOpportunityBox is enabled', () => {
    const container = new MockElement('div');
    container.setBoundingRect({ left: 0, top: 0, width: 800, height: 500 });
    const feed = new MirrorFeed(container as unknown as HTMLElement);
    const img = feed.img as unknown as MockElement;
    img.setBoundingRect({ left: 0, top: 0, width: 800, height: 500 });
    img.naturalWidth = 640;
    img.naturalHeight = 480;
    img.emit('load');

    feed.setActiveConcept('saturn');
    feed.updateFromBackend({
      frame_id: 10,
      left_hand_gesture: 'none',
      right_hand_gesture: 'none',
      anchor_mode: 'auto',
      anchor_locked: false,
      pointing_spot: [0.5, 0.5],
      visual_opportunity: {
        available: true,
        type: 'in_front_of_person',
        bbox: [0.25, 0.2, 0.75, 0.8],
        center: [0.5, 0.5],
        region_label: 'WORLD',
      },
    });

    const oppBox = container.querySelector('.opportunity-box');
    const oppBadge = container.querySelector('[data-testid="opportunity-badge"]');
    assert.ok(oppBox);
    assert.ok(oppBadge);
    // Default showOpportunityBox=false keeps .opportunity-box hidden while badge updates
    assert.equal(oppBox.classList.contains('is-hidden'), true);
    assert.equal(oppBox.getAttribute('aria-hidden'), 'true');
    assert.equal(oppBadge.classList.contains('is-hidden'), false);
    assert.equal(oppBadge.textContent, 'Saturn');

    // Opt-in showOpportunityBox=true aligns .opportunity-box against object-fit: contain bounds
    feed.setOpportunityBoxVisible(true);
    assert.equal(oppBox.classList.contains('is-hidden'), false);
    assert.equal(oppBox.getAttribute('aria-hidden'), 'false');

    // 640x480 inside 800x500 with object-fit: contain -> scale = 500/480, drawnW = 666.67, offsetX = 66.67
    const drawnW = (640 * 500) / 480;
    const offsetX = (800 - drawnW) / 2;
    assert.equal(oppBox.style.left, `${Math.round(offsetX + 0.25 * drawnW)}px`);
    assert.equal(oppBox.style.top, '100px');
    assert.equal(oppBox.style.width, `${Math.round(0.5 * drawnW)}px`);
    assert.equal(oppBox.style.height, '300px');

    feed.destroy();

    // Constructor opt-in { showOpportunityBox: true } also reveals & aligns .opportunity-box
    const optInContainer = new MockElement('div');
    optInContainer.setBoundingRect({ left: 0, top: 0, width: 800, height: 500 });
    const optInFeed = new MirrorFeed(optInContainer as unknown as HTMLElement, { showOpportunityBox: true });
    const optInImg = optInFeed.img as unknown as MockElement;
    optInImg.setBoundingRect({ left: 0, top: 0, width: 800, height: 500 });
    optInImg.naturalWidth = 640;
    optInImg.naturalHeight = 480;
    optInImg.emit('load');
    optInFeed.setActiveConcept('saturn');
    optInFeed.updateFromBackend({
      frame_id: 11,
      left_hand_gesture: 'none',
      right_hand_gesture: 'none',
      anchor_mode: 'auto',
      anchor_locked: false,
      pointing_spot: [0.5, 0.5],
      visual_opportunity: {
        available: true,
        type: 'in_front_of_person',
        bbox: [0.25, 0.2, 0.75, 0.8],
        center: [0.5, 0.5],
        region_label: 'WORLD',
      },
    });
    const optInBox = optInContainer.querySelector('.opportunity-box');
    assert.ok(optInBox);
    assert.equal(optInBox.classList.contains('is-hidden'), false);
    optInFeed.destroy();
  });

  it('HudPanel displays generation_error banner when non-empty and hides it when cleared', () => {
    const hud = new HudPanel({
      onSelectAnchor: () => {},
      onQuickCommand: () => {},
      onToggleWebcam: () => {},
      onEnterPointMode: () => {},
    });
    const el = hud.element as unknown as MockElement;
    // Build minimal snapshot verification via updateGenerationError + updateFromBackendSnapshot
    const errBanner = el.querySelector('[data-testid="hud-generation-error"]');
    assert.ok(errBanner);
    assert.equal(errBanner.classList.contains('is-hidden'), true);

    const baseSnap: BackendStateSnapshot = {
      transcript: { text: 'Show me missing widget', is_partial: false, source: 'whisper', timestamp: 1 },
      nlp: { intent: 'demonstrating', confidence: 0.9, entities: [], coreference_resolutions: [], parser: 'semantic' },
      plan: null,
      active_concept: null,
      active_visual_id: null,
      generation_error: 'No 3D representation available for "missing widget".',
      vision: {
        frame_id: 1,
        left_hand_gesture: 'none',
        right_hand_gesture: 'none',
        anchor_mode: 'auto',
        anchor_locked: false,
        pointing_spot: [0.5, 0.5],
        visual_opportunity: { available: false, type: null, bbox: null, center: null, region_label: null },
      },
      hardware: {
        camera_active: true,
        camera_label: 'Live Camera',
        mic_active: true,
        mic_label: 'Whisper Mic On',
      },
      timeline: [],
    };

    hud.updateFromBackendSnapshot(baseSnap);
    assert.equal(errBanner.classList.contains('is-hidden'), false);
    assert.equal(errBanner.textContent, 'No 3D representation available for "missing widget".');

    hud.updateFromBackendSnapshot({ ...baseSnap, generation_error: null });
    assert.equal(errBanner.classList.contains('is-hidden'), true);
    assert.equal(errBanner.textContent, '');
  });

  it('LocalBackendBridge.setPushToTalkActive does not activate PTT if released before getUserMedia resolves', async () => {
    const prevNavigatorDesc = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
    let resolveMic!: (stream: MediaStream) => void;

    Object.defineProperty(globalThis, 'navigator', {
      configurable: true,
      writable: true,
      value: {
        mediaDevices: {
          getUserMedia: () =>
            new Promise<MediaStream>((resolve) => {
              resolveMic = resolve;
            }),
        },
      },
    });

    (globalThis as Record<string, unknown>).fetch = async () => ({
      ok: true,
      status: 200,
      json: async () => ({ ok: true }),
    });

    const bridge = new LocalBackendBridge({
      backendOrigin: 'https://demo.trycloudflare.com',
    });

    try {
      // Press PTT while browserMicActive is false (starts async getUserMedia)
      bridge.setPushToTalkActive(true);
      // Release PTT BEFORE getUserMedia resolves
      bridge.setPushToTalkActive(false);

      const fakeTrack = { label: 'Remote Mic', stop: () => {} };
      resolveMic({
        getAudioTracks: () => [fakeTrack],
        getTracks: () => [fakeTrack],
      } as unknown as MediaStream);

      await new Promise((r) => setTimeout(r, 15));

      const internal = bridge as unknown as {
        remoteAudioVad: { isPushToTalkActive: () => boolean } | null;
      };
      assert.ok(internal.remoteAudioVad);
      assert.equal(internal.remoteAudioVad.isPushToTalkActive(), false);
    } finally {
      bridge.destroy();
      if (prevNavigatorDesc) {
        Object.defineProperty(globalThis, 'navigator', prevNavigatorDesc);
      } else {
        delete (globalThis as Record<string, unknown>).navigator;
      }
    }
  });

  it('MirrorClient falls back to /api/state polling when EventSource opens with 0 events and stops when SSE events arrive', async () => {
    class MockEventSource {
      static readonly CONNECTING = 0;
      static readonly OPEN = 1;
      static readonly CLOSED = 2;
      static instances: MockEventSource[] = [];

      readonly url: string;
      readyState = MockEventSource.CONNECTING;
      closed = false;
      onopen: ((ev: Event) => void) | null = null;
      onerror: ((ev: Event) => void) | null = null;
      private listeners = new Map<string, Set<(ev: MessageEvent<string>) => void>>();

      constructor(url: string) {
        this.url = url;
        MockEventSource.instances.push(this);
      }

      addEventListener(type: string, cb: (ev: MessageEvent<string>) => void): void {
        let set = this.listeners.get(type);
        if (!set) {
          set = new Set();
          this.listeners.set(type, set);
        }
        set.add(cb);
      }

      close(): void {
        this.closed = true;
        this.readyState = MockEventSource.CLOSED;
      }

      triggerOpen(): void {
        this.readyState = MockEventSource.OPEN;
        this.onopen?.({} as Event);
      }

      dispatchServerEvent(type: string, data?: unknown): void {
        const payload =
          typeof data === 'string' ? data : data === undefined ? '' : JSON.stringify(data);
        const ev = { data: payload } as MessageEvent<string>;
        for (const cb of this.listeners.get(type) ?? []) {
          cb(ev);
        }
      }
    }

    const makeSnapshot = (frameId: number, transcriptText: string, seq = frameId): BackendStateSnapshot => ({
      transcript: { text: transcriptText, is_partial: false, source: 'whisper', timestamp: frameId },
      nlp: { intent: 'demonstrating', confidence: 0.9, entities: [], coreference_resolutions: [], parser: 'semantic' },
      plan: null,
      active_concept: frameId >= 2 ? 'Saturn' : null,
      active_visual_id: frameId >= 2 ? 'saturn' : null,
      generation_error: null,
      vision: {
        seq,
        frame_id: frameId,
        left_hand_gesture: 'none',
        right_hand_gesture: 'pointing',
        anchor_mode: 'auto',
        anchor_locked: false,
        pointing_spot: [0.5, 0.5],
        visual_opportunity: { available: false, type: null, bbox: null, center: null, region_label: null },
      },
      hardware: {
        camera_active: true,
        camera_label: 'Live Camera',
        mic_active: true,
        mic_label: 'Whisper Mic On',
      },
      timeline: [],
    });

    const prevEventSourceDesc = Object.getOwnPropertyDescriptor(globalThis, 'EventSource');
    const prevFetchDesc = Object.getOwnPropertyDescriptor(globalThis, 'fetch');

    try {
      MockEventSource.instances = [];
      (globalThis as Record<string, unknown>).EventSource = MockEventSource;

      let stateFetchCount = 0;
      const pollResponses: BackendStateSnapshot[] = [
        makeSnapshot(1, 'Initial resync', 1),
        makeSnapshot(2, 'Show me Saturn', 2),
        makeSnapshot(3, 'Rotate it faster', 3),
        // Stale vision regression test: seq=1 < current seq=3 should keep seq=3
        makeSnapshot(1, 'Follow-up transcript', 1),
      ];

      (globalThis as Record<string, unknown>).fetch = async (url: string) => {
        if (url === 'https://demo.trycloudflare.com/api/state') {
          const idx = Math.min(stateFetchCount, pollResponses.length - 1);
          stateFetchCount += 1;
          return {
            ok: true,
            status: 200,
            headers: { get: () => 'application/json' },
            json: async () => pollResponses[idx],
          };
        }
        return { ok: false, status: 404 };
      };

      const receivedSnapshots: BackendStateSnapshot[] = [];
      const client = new MirrorClient({
        baseUrl: 'https://demo.trycloudflare.com',
        sseFallbackDelayMs: 25,
        pollIntervalMs: 20,
        onSnapshot: (snap) => receivedSnapshots.push(snap),
      });

      client.connect();
      assert.equal(MockEventSource.instances.length, 1);
      const es1 = MockEventSource.instances[0];
      // Simulate Cloudflare quick tunnel: 200 OK onopen fires, but 0 SSE body events arrive
      es1.triggerOpen();

      // Wait long enough for watchdog (25ms) + multiple poll intervals (20ms each)
      await new Promise((r) => setTimeout(r, 120));

      assert.ok(stateFetchCount >= 3, `expected >= 3 /api/state fetches via fallback polling, got ${stateFetchCount}`);
      assert.ok(
        receivedSnapshots.some((s) => s.transcript.text === 'Show me Saturn' && s.active_concept === 'Saturn'),
        'expected polled snapshot to deliver updated transcript and active_concept'
      );
      const latestSnap = receivedSnapshots[receivedSnapshots.length - 1];
      assert.equal(latestSnap.vision.seq, 3, 'stale vision in polled snapshot must not overwrite newer vision.seq');

      // Real SSE 'snapshot' event must stop polling automatically
      es1.dispatchServerEvent('snapshot', makeSnapshot(10, 'SSE recovered', 10));
      const countAfterSseSnapshot = stateFetchCount;
      await new Promise((r) => setTimeout(r, 90));
      assert.equal(
        stateFetchCount,
        countAfterSseSnapshot,
        'polling must stop after a real SSE snapshot event arrives'
      );
      assert.equal(receivedSnapshots[receivedSnapshots.length - 1].transcript.text, 'SSE recovered');
      client.disconnect();

      // Real SSE 'heartbeat' event must also stop fallback polling
      stateFetchCount = 0;
      const client2 = new MirrorClient({
        baseUrl: 'https://demo.trycloudflare.com',
        sseFallbackDelayMs: 25,
        pollIntervalMs: 20,
      });
      client2.connect();
      const es2 = MockEventSource.instances[1];
      es2.triggerOpen();
      await new Promise((r) => setTimeout(r, 80));
      assert.ok(stateFetchCount >= 2, `expected polling before heartbeat, got ${stateFetchCount}`);

      es2.dispatchServerEvent('heartbeat');
      const countAfterHeartbeat = stateFetchCount;
      await new Promise((r) => setTimeout(r, 90));
      assert.equal(
        stateFetchCount,
        countAfterHeartbeat,
        'polling must stop after an SSE heartbeat event arrives'
      );
      client2.disconnect();
    } finally {
      if (prevEventSourceDesc) {
        Object.defineProperty(globalThis, 'EventSource', prevEventSourceDesc);
      } else {
        delete (globalThis as Record<string, unknown>).EventSource;
      }
      if (prevFetchDesc) {
        Object.defineProperty(globalThis, 'fetch', prevFetchDesc);
      } else {
        delete (globalThis as Record<string, unknown>).fetch;
      }
    }
  });

  it('MirrorClient.disconnect() clears watchdog/poll/reconnect timers cleanly and tolerates missing EventSource/fetch', async () => {
    class MinimalMockEventSource {
      static readonly CLOSED = 2;
      readyState = 1;
      closed = false;
      onopen: ((ev: Event) => void) | null = null;
      onerror: ((ev: Event) => void) | null = null;
      addEventListener(): void {}
      close(): void {
        this.closed = true;
        this.readyState = MinimalMockEventSource.CLOSED;
      }
    }

    const prevEventSourceDesc = Object.getOwnPropertyDescriptor(globalThis, 'EventSource');
    const prevFetchDesc = Object.getOwnPropertyDescriptor(globalThis, 'fetch');

    try {
      // 1. Safe when EventSource and fetch are omitted
      delete (globalThis as Record<string, unknown>).EventSource;
      delete (globalThis as Record<string, unknown>).fetch;
      const bareClient = new MirrorClient({ sseFallbackDelayMs: 15, pollIntervalMs: 15 });
      bareClient.connect();
      await new Promise((r) => setTimeout(r, 40));
      bareClient.disconnect();
      assert.equal(bareClient.isConnected(), false);

      // 2. disconnect() clears active polling and watchdog timers so no fetches occur afterward
      (globalThis as Record<string, unknown>).EventSource = MinimalMockEventSource;
      let fetchCalls = 0;
      (globalThis as Record<string, unknown>).fetch = async () => {
        fetchCalls += 1;
        return {
          ok: true,
          status: 200,
          json: async () => ({
            transcript: { text: '', is_partial: false, source: 'whisper', timestamp: 1 },
            nlp: { intent: 'idle', confidence: 0, entities: [], coreference_resolutions: [], parser: 'none' },
            plan: null,
            active_concept: null,
            active_visual_id: null,
            vision: {
              frame_id: 1,
              left_hand_gesture: 'none',
              right_hand_gesture: 'none',
              anchor_mode: 'auto',
              anchor_locked: false,
              pointing_spot: [0.5, 0.5],
              visual_opportunity: { available: false, type: null, bbox: null, center: null, region_label: null },
            },
            hardware: {
              camera_active: false,
              camera_label: 'Off',
              mic_active: false,
              mic_label: 'Off',
            },
            timeline: [],
          }),
        };
      };

      const client = new MirrorClient({
        baseUrl: 'https://demo.trycloudflare.com',
        sseFallbackDelayMs: 20,
        pollIntervalMs: 15,
      });
      client.connect();
      await new Promise((r) => setTimeout(r, 70));
      assert.ok(fetchCalls >= 2);

      client.disconnect();
      const countAtDisconnect = fetchCalls;
      const internal = client as unknown as {
        sseWatchdogTimer: unknown;
        pollTimer: unknown;
        reconnectTimer: unknown;
        sseEventReceived: boolean;
        pollingActive: boolean;
      };
      assert.equal(internal.sseWatchdogTimer, null);
      assert.equal(internal.pollTimer, null);
      assert.equal(internal.reconnectTimer, null);
      assert.equal(internal.sseEventReceived, false);
      assert.equal(internal.pollingActive, false);

      await new Promise((r) => setTimeout(r, 70));
      assert.equal(fetchCalls, countAtDisconnect, 'no /api/state poll requests should fire after disconnect()');
    } finally {
      if (prevEventSourceDesc) {
        Object.defineProperty(globalThis, 'EventSource', prevEventSourceDesc);
      } else {
        delete (globalThis as Record<string, unknown>).EventSource;
      }
      if (prevFetchDesc) {
        Object.defineProperty(globalThis, 'fetch', prevFetchDesc);
      } else {
        delete (globalThis as Record<string, unknown>).fetch;
      }
    }
  });
});
