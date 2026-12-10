import { test, expect, type Page, type Locator } from '@playwright/test';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const FRONTEND_DIR = path.resolve(__dirname, '../..');
const SRC_DIR = path.join(FRONTEND_DIR, 'src');
const DIST_DIR = path.join(FRONTEND_DIR, 'dist');
const SCREENSHOT_DIR = path.resolve(FRONTEND_DIR, 'test-results/screenshots');

interface ErrorTracker {
  errors: string[];
  assertZeroErrors: () => void;
}

function attachZeroErrorGate(page: Page): ErrorTracker {
  const errors: string[] = [];

  page.on('console', (msg) => {
    if (msg.type() === 'error') {
      errors.push(`console.error: ${msg.text()}`);
    }
  });
  page.on('pageerror', (err) => {
    errors.push(`pageerror: ${err.message}`);
  });
  page.on('requestfailed', (req) => {
    errors.push(`requestfailed: ${req.method()} ${req.url()} (${req.failure()?.errorText ?? 'unknown'})`);
  });
  page.on('response', (res) => {
    if (res.status() >= 400) {
      errors.push(`http_${res.status()}: ${res.url()}`);
    }
  });

  return {
    errors,
    assertZeroErrors: () => {
      expect(errors, `Expected zero runtime/console/network errors, got:\n${errors.join('\n')}`).toEqual([]);
    },
  };
}

function collectFilesRecursive(dir: string, exts: Set<string>): string[] {
  if (!fs.existsSync(dir)) return [];
  const results: string[] = [];
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      results.push(...collectFilesRecursive(full, exts));
    } else if (entry.isFile() && exts.has(path.extname(entry.name).toLowerCase())) {
      results.push(full);
    }
  }
  return results;
}

async function assertNoHorizontalOverflow(page: Page): Promise<void> {
  const { scrollWidth, innerWidth } = await page.evaluate(() => ({
    scrollWidth: document.documentElement.scrollWidth,
    innerWidth: window.innerWidth,
  }));
  expect(
    scrollWidth,
    `Horizontal overflow detected: scrollWidth=${scrollWidth} > innerWidth=${innerWidth}`
  ).toBeLessThanOrEqual(innerWidth);
}

async function assertWithinHorizontalViewport(locator: Locator, label: string): Promise<void> {
  await expect(locator, `${label} should be visible`).toBeVisible();
  const box = await locator.boundingBox();
  expect(box, `${label} should have a bounding box`).not.toBeNull();
  if (!box) return;
  const innerWidth = await locator.page().evaluate(() => window.innerWidth);
  expect(box.width, `${label} width > 0`).toBeGreaterThan(0);
  expect(box.height, `${label} height > 0`).toBeGreaterThan(0);
  expect(box.x, `${label} left edge >= -1`).toBeGreaterThanOrEqual(-1);
  expect(box.x + box.width, `${label} right edge <= viewport`).toBeLessThanOrEqual(innerWidth + 1);
}

async function assertMonochromeTheme(page: Page, expectedTheme: 'daylight' | 'chalkboard'): Promise<void> {
  await expect(page.locator('body')).toHaveAttribute('data-theme', expectedTheme);
  const colors = await page.evaluate(() => {
    const cs = getComputedStyle(document.body);
    return { bg: cs.backgroundColor, fg: cs.color };
  });
  for (const [label, rgb] of Object.entries(colors)) {
    const match = rgb.match(/rgba?\((\d+),\s*(\d+),\s*(\d+)/);
    expect(match, `Expected RGB color for body ${label}, got ${rgb}`).not.toBeNull();
    if (match) {
      const channels = [Number(match[1]), Number(match[2]), Number(match[3])];
      const spread = Math.max(...channels) - Math.min(...channels);
      expect(spread, `Expected monochrome ${label} (${rgb}) in ${expectedTheme} theme`).toBeLessThanOrEqual(16);
    }
  }
}

test.describe('Magic Mirror Integrated E2E & Compliance Verification', () => {
  test.beforeAll(() => {
    fs.mkdirSync(SCREENSHOT_DIR, { recursive: true });
  });

  test('Compliance: zero SpeechRecognition/webkitSpeechRecognition in source and built bundle', () => {
    const srcFiles = collectFilesRecursive(SRC_DIR, new Set(['.ts', '.tsx', '.js', '.jsx']));
    expect(srcFiles.length).toBeGreaterThan(0);
    for (const file of srcFiles) {
      const content = fs.readFileSync(file, 'utf8');
      expect(content, `Unexpected SpeechRecognition reference in ${file}`).not.toMatch(
        /\b(?:webkit)?SpeechRecognition\b/
      );
    }

    const distFiles = collectFilesRecursive(DIST_DIR, new Set(['.js', '.html', '.css']));
    expect(distFiles.length, 'Expected built frontend/dist files to exist').toBeGreaterThan(0);
    for (const file of distFiles) {
      const content = fs.readFileSync(file, 'utf8');
      expect(content, `Unexpected SpeechRecognition reference in built bundle ${file}`).not.toMatch(
        /\b(?:webkit)?SpeechRecognition\b/
      );
    }
  });

  test('Desktop (1280x800): Live MJPEG, SSE HUD/Timeline, Atlas Summon, Anchors, Quick Anim, Snapshots & Theme', async ({
    page,
  }) => {
    await page.setViewportSize({ width: 1280, height: 800 });
    const gate = attachZeroErrorGate(page);

    await page.goto('/');

    // 1. Preserve 5 panels, monochrome editorial doodle theme, zero typing box, zero Three.js canvas
    await expect(page.getByTestId('mirror-stage')).toBeVisible();
    await expect(page.getByTestId('tab-atlas')).toContainText(/3D Concept Atlas \(220\)/);
    await expect(page.locator('[data-section="hud"]')).toBeVisible();
    await expect(page.locator('[data-section="anchors"]')).toBeVisible();
    await expect(page.locator('[data-section="timeline"]')).toBeVisible();
    await expect(page.locator('[data-section="snapshots"]')).toBeVisible();

    await expect(page.getByTestId('command-input')).toHaveCount(0);
    await expect(page.locator('.mirror-studio input, .mirror-studio textarea')).toHaveCount(0);
    await expect(page.locator('.mirror-3d-canvas')).toHaveCount(0);
    await expect(page.getByTestId('runtime-mode-badge')).toHaveText(/Local Python Engine/i, { timeout: 10_000 });
    await expect(page.locator('.app-shell')).toHaveClass(/is-local-mode/);
    await expect(page.locator('.app-shell')).not.toHaveClass(/is-web-mode/);
    await expect(page.getByTestId('mic-mode-continuous')).toHaveClass(/is-active/);
    await expect(page.getByTestId('ptt-hold-btn')).toHaveClass(/is-hidden/);

    const domHtml = await page.evaluate(() => document.documentElement.outerHTML);
    expect(domHtml).not.toMatch(/\b(?:webkit)?SpeechRecognition\b/);

    await assertMonochromeTheme(page, 'daylight');
    await assertNoHorizontalOverflow(page);

    // 2. Live MJPEG stream loaded with naturalWidth > 0
    const streamImg = page.locator('[data-testid="mirror-stage"] img.mirror-feed-stream');
    await expect(streamImg).toBeVisible();
    await expect(streamImg).toHaveAttribute('src', /\/api\/video\/stream/);
    await expect
      .poll(async () => streamImg.evaluate((el: HTMLImageElement) => el.complete && el.naturalWidth > 0), {
        timeout: 15_000,
      })
      .toBe(true);

    // Wait for SSE initial snapshot & hardware state sync
    await expect(page.getByTestId('voice-sim-btn')).toContainText(/Mic Always On/i, { timeout: 10_000 });
    await expect(page.getByTestId('opportunity-badge')).toHaveClass(/is-hidden/);

    // 3. Backend SSE Whisper transcript + NLP + Fusion HUD & Timeline updates
    const whisperRes = await page.request.post('/api/test/whisper', {
      data: { text: 'Show me a dog' },
    });
    expect(whisperRes.status()).toBe(200);

    await expect(page.getByTestId('hud-transcript')).toContainText(/Show me a dog/i, { timeout: 10_000 });
    await expect(page.getByTestId('hud-action')).toHaveText(/CREATE/i, { timeout: 10_000 });
    await expect(page.getByTestId('hud-concept')).toContainText(/dog/i, { timeout: 10_000 });
    await expect(page.getByTestId('opportunity-badge')).toContainText(/dog/i, { timeout: 10_000 });
    await expect(page.locator('[data-role="timeline-list"]')).toContainText(/dog/i, { timeout: 10_000 });

    // 4. 3D Concept Atlas (220): search "saturn" -> Summon to Mirror -> real /api/mirror/summon
    await page.getByTestId('tab-atlas').click();
    const atlasSearch = page.getByTestId('atlas-search');
    await expect(atlasSearch).toBeVisible();
    await atlasSearch.fill('saturn');
    const summonBtn = page.getByRole('button', { name: /summon to mirror/i }).first();
    await expect(summonBtn).toBeVisible();
    await assertNoHorizontalOverflow(page);

    const summonWait = page.waitForResponse(
      (res) => res.url().includes('/api/mirror/summon') && res.request().method() === 'POST'
    );
    await summonBtn.click();
    const summonResp = await summonWait;
    expect(summonResp.status()).toBe(200);

    await expect(page.getByTestId('mirror-stage')).toBeVisible();
    await expect(page.getByTestId('hud-action')).toHaveText(/CREATE/i, { timeout: 10_000 });
    await expect(page.getByTestId('hud-concept')).toContainText(/saturn/i, { timeout: 10_000 });
    await expect(page.getByTestId('opportunity-badge')).toContainText(/saturn/i, { timeout: 10_000 });
    await expect(page.locator('[data-role="timeline-list"]')).toContainText(/saturn/i, { timeout: 10_000 });

    // 5. Spatial Anchors (On Hand, On Desk, Pointing Target, Point & Place click, Auto) & live hud-anchor sync
    for (const [testId, mode, expectedHudAnchor] of [
      ['anchor-hand', 'hand', 'hand'],
      ['anchor-desk', 'desk', 'world'],
      ['anchor-pointing', 'pointing', 'pointing'],
      ['anchor-auto', 'auto', 'world'],
    ] as const) {
      const anchorWait = page.waitForResponse(
        (res) => res.url().includes('/api/mirror/anchor') && res.request().method() === 'POST'
      );
      await page.getByTestId(testId).click();
      const anchorResp = await anchorWait;
      expect(anchorResp.status()).toBe(200);
      const body = anchorResp.request().postDataJSON() as { mode?: string };
      expect(body.mode).toBe(mode);
      await expect(page.getByTestId(testId)).toHaveClass(/is-active/);
      await expect(page.getByTestId('hud-anchor')).toHaveText(expectedHudAnchor, { timeout: 5_000 });
    }

    // Point & Place button + click directly on MJPEG stage
    const pointBtnWait = page.waitForResponse(
      (res) => res.url().includes('/api/mirror/anchor') && res.request().method() === 'POST'
    );
    await page.getByTestId('mirror-point-btn').click();
    expect((await pointBtnWait).status()).toBe(200);

    const stageBox = await streamImg.boundingBox();
    expect(stageBox).not.toBeNull();
    if (stageBox) {
      const pointClickWait = page.waitForResponse(
        (res) => res.url().includes('/api/mirror/anchor') && res.request().method() === 'POST'
      );
      await page.mouse.click(stageBox.x + stageBox.width * 0.65, stageBox.y + stageBox.height * 0.42);
      const clickResp = await pointClickWait;
      expect(clickResp.status()).toBe(200);
      const clickPayload = clickResp.request().postDataJSON() as { mode?: string; nx?: number; ny?: number };
      expect(clickPayload.mode).toBe('pointing');
      expect(typeof clickPayload.nx).toBe('number');
      expect(typeof clickPayload.ny).toBe('number');
    }

    // 6. Quick Anim buttons (Spin, Pause, Resume, Stop)
    for (const cmd of ['Make it spin', 'Pause the animation', 'Resume the animation', 'Stop the animation']) {
      const cmdWait = page.waitForResponse(
        (res) => res.url().includes('/api/mirror/command') && res.request().method() === 'POST'
      );
      await page.locator(`button[data-anim="${cmd}"]`).click();
      expect((await cmdWait).status()).toBe(200);
    }
    await expect(page.locator('[data-role="timeline-list"]')).toContainText(/Stop the animation|Make it spin/i);

    // 7. Capture Snapshot increments snapshot-count and adds Polaroid card
    const snapCountBefore = Number.parseInt(
      (await page.getByTestId('snapshot-count').innerText()).replace(/\D+/g, '') || '0',
      10
    );
    await page.getByTestId('mirror-snapshot-btn').click();
    await expect
      .poll(async () =>
        Number.parseInt((await page.getByTestId('snapshot-count').innerText()).replace(/\D+/g, '') || '0', 10)
      )
      .toBe(snapCountBefore + 1);
    await expect(page.locator('[data-role="snapshots-grid"] .polaroid-card')).toHaveCount(snapCountBefore + 1);

    await page.evaluate(() => window.scrollTo(0, 0));
    await page.screenshot({
      path: path.join(SCREENSHOT_DIR, 'desktop-daylight-mirror.png'),
      fullPage: false,
    });

    // 8. Reset 3D, Clear 3D, Mic toggle, and Theme toggle (daylight <-> chalkboard)
    const resetWait = page.waitForResponse((res) => res.url().includes('/api/mirror/reset'));
    await page.getByTestId('mirror-reset-3d').click();
    expect((await resetWait).status()).toBe(200);

    const clearWait = page.waitForResponse((res) => res.url().includes('/api/mirror/clear'));
    await page.getByTestId('mirror-clear-3d').click();
    expect((await clearWait).status()).toBe(200);
    await expect(page.getByTestId('opportunity-badge')).toHaveClass(/is-hidden/);
    await expect(page.getByTestId('hud-anchor')).toHaveText('none', { timeout: 5_000 });

    // 8b. Rejected-concept guard: LiveState._is_valid_concept() rejects "unknown"
    const rejectedRes = await page.request.post('/api/test/whisper', {
      data: { text: 'Show me unknown' },
    });
    expect(rejectedRes.status()).toBe(200);
    await expect(page.getByTestId('hud-transcript')).toContainText(/Show me unknown/i, { timeout: 10_000 });
    await expect(page.getByTestId('hud-action')).toHaveText(/CREATE/i, { timeout: 10_000 });
    await expect(page.getByTestId('hud-concept')).toHaveText('—');
    await expect(page.getByTestId('opportunity-badge')).toHaveClass(/is-hidden/);

    // 8c. Tab-switch MirrorFeed stream recovery (Atlas -> Mirror Studio)
    await page.getByTestId('tab-atlas').click();
    await expect(page.getByTestId('atlas-search')).toBeVisible();
    await page.getByTestId('tab-mirror').click();
    await expect(page.getByTestId('mirror-stage')).toBeVisible();
    await expect
      .poll(async () => streamImg.evaluate((el: HTMLImageElement) => el.complete && el.naturalWidth > 0), {
        timeout: 15_000,
      })
      .toBe(true);

    const micOffWait = page.waitForResponse((res) => res.url().includes('/api/mirror/mic'));
    await page.getByTestId('voice-sim-btn').click();
    expect((await micOffWait).status()).toBe(200);
    await expect(page.getByTestId('voice-sim-btn')).toContainText(/Start Mic/i);

    const micOnWait = page.waitForResponse((res) => res.url().includes('/api/mirror/mic'));
    await page.getByTestId('voice-sim-btn').click();
    expect((await micOnWait).status()).toBe(200);
    await expect(page.getByTestId('voice-sim-btn')).toContainText(/Mic Always On/i);

    // 8d. Listening mode selector (wake_word -> push_to_talk -> continuous) and read-only local Device Settings
    const wakeWait = page.waitForResponse(
      (res) => res.url().includes('/api/mirror/mic') && res.request().method() === 'POST'
    );
    await page.getByTestId('mic-mode-wake_word').click();
    const wakeResp = await wakeWait;
    expect(wakeResp.status()).toBe(200);
    expect((wakeResp.request().postDataJSON() as { mode?: string }).mode).toBe('wake_word');
    await expect(page.getByTestId('mic-mode-wake_word')).toHaveClass(/is-active/);

    const pttWait = page.waitForResponse(
      (res) => res.url().includes('/api/mirror/mic') && res.request().method() === 'POST'
    );
    await page.getByTestId('mic-mode-push_to_talk').click();
    const pttResp = await pttWait;
    expect(pttResp.status()).toBe(200);
    expect((pttResp.request().postDataJSON() as { mode?: string }).mode).toBe('push_to_talk');
    await expect(page.getByTestId('mic-mode-push_to_talk')).toHaveClass(/is-active/);
    await expect(page.getByTestId('ptt-hold-btn')).not.toHaveClass(/is-hidden/);

    const contWait = page.waitForResponse(
      (res) => res.url().includes('/api/mirror/mic') && res.request().method() === 'POST'
    );
    await page.getByTestId('mic-mode-continuous').click();
    expect((await contWait).status()).toBe(200);
    await expect(page.getByTestId('mic-mode-continuous')).toHaveClass(/is-active/);
    await expect(page.getByTestId('ptt-hold-btn')).toHaveClass(/is-hidden/);

    await page.getByTestId('device-settings-btn').click();
    await expect(page.getByTestId('device-settings-popover')).toBeVisible();
    await expect(page.getByTestId('camera-device-select')).toBeDisabled();
    await expect(page.getByTestId('mic-device-select')).toBeDisabled();
    await expect(page.locator('[data-role="device-settings-note"]')).toContainText(/local Python server/i);
    await expect(page.locator('.mirror-studio input, .mirror-studio textarea')).toHaveCount(0);
    await page.getByTestId('device-settings-btn').click();
    await expect(page.getByTestId('device-settings-popover')).toHaveClass(/is-hidden/);

    await page.getByTestId('theme-toggle').click();
    await assertMonochromeTheme(page, 'chalkboard');
    await page.getByTestId('theme-toggle').click();
    await assertMonochromeTheme(page, 'daylight');

    await assertWithinHorizontalViewport(page.getByTestId('mirror-stage'), 'mirror-stage');
    await assertWithinHorizontalViewport(page.getByTestId('mirror-camera-btn'), 'mirror-camera-btn');
    await assertWithinHorizontalViewport(page.getByTestId('voice-sim-btn'), 'voice-sim-btn');
    await assertWithinHorizontalViewport(page.getByTestId('hud-action'), 'hud-action');

    gate.assertZeroErrors();
  });

  test('Mobile (375x812): Live MJPEG, Summon, Mobile Tabs, Zero Horizontal Overflow', async ({ page }) => {
    await page.setViewportSize({ width: 375, height: 812 });
    const gate = attachZeroErrorGate(page);

    await page.goto('/');
    await expect(page.getByTestId('mirror-stage')).toBeVisible();
    await expect(page.getByTestId('command-input')).toHaveCount(0);
    await expect(page.locator('.mirror-studio input, .mirror-studio textarea')).toHaveCount(0);
    await expect(page.locator('.mirror-3d-canvas')).toHaveCount(0);
    await expect(page.getByTestId('runtime-mode-badge')).toHaveText(/Local Python Engine/i, { timeout: 10_000 });
    await expect(page.getByTestId('mic-mode-continuous')).toHaveClass(/is-active/);
    await assertNoHorizontalOverflow(page);

    const streamImg = page.locator('[data-testid="mirror-stage"] img.mirror-feed-stream');
    await expect
      .poll(async () => streamImg.evaluate((el: HTMLImageElement) => el.complete && el.naturalWidth > 0), {
        timeout: 15_000,
      })
      .toBe(true);

    // Switch through mobile HUD sub-tabs without horizontal overflow
    for (const tab of ['anchors', 'timeline', 'snapshots', 'hud'] as const) {
      await page.locator(`.hud-mobile-tab[data-subtab="${tab}"]`).click();
      await expect(page.locator(`[data-section="${tab}"]`)).toBeVisible();
      await assertNoHorizontalOverflow(page);
    }

    // Atlas search + Summon on mobile
    await page.getByTestId('tab-atlas').click();
    await expect(page.getByTestId('atlas-search')).toBeVisible();
    await page.getByTestId('atlas-search').fill('atom');
    await assertNoHorizontalOverflow(page);

    const summonWait = page.waitForResponse((res) => res.url().includes('/api/mirror/summon'));
    await page.getByRole('button', { name: /summon to mirror/i }).first().click();
    expect((await summonWait).status()).toBe(200);

    await expect(page.getByTestId('mirror-stage')).toBeVisible();
    await expect(page.getByTestId('hud-concept')).toContainText(/atom/i, { timeout: 10_000 });

    await page.getByTestId('device-settings-btn').click();
    await expect(page.getByTestId('device-settings-popover')).toBeVisible();
    await assertNoHorizontalOverflow(page);
    await page.getByTestId('device-settings-btn').click();

    await page.evaluate(() => window.scrollTo(0, 0));
    await page.screenshot({
      path: path.join(SCREENSHOT_DIR, 'mobile-daylight-mirror.png'),
      fullPage: false,
    });

    await assertWithinHorizontalViewport(page.getByTestId('runtime-mode-badge'), 'mobile-runtime-mode-badge');
    await assertWithinHorizontalViewport(page.getByTestId('audio-gate-pill'), 'mobile-audio-gate-pill');
    await assertWithinHorizontalViewport(page.getByTestId('mirror-stage'), 'mobile-mirror-stage');
    await assertWithinHorizontalViewport(page.getByTestId('mirror-camera-btn'), 'mobile-camera-btn');
    await assertWithinHorizontalViewport(page.getByTestId('voice-sim-btn'), 'mobile-voice-btn');
    await assertNoHorizontalOverflow(page);

    gate.assertZeroErrors();
  });

  test('Public Web Mode Desktop (1280x800): Web Edge Engine, MirrorScene3D, Invisible Opportunity Box, Modes & Theme', async ({
    page,
  }) => {
    await page.setViewportSize({ width: 1280, height: 800 });
    const gate = attachZeroErrorGate(page);

    // Simulate static SPA fallback returning 200 text/html for /api/health (never 404!)
    await page.route('**/api/health', async (route) => {
      await route.fulfill({
        status: 200,
        contentType: 'text/html; charset=utf-8',
        body: '<!doctype html><html><body>SPA Fallback</body></html>',
      });
    });

    await page.goto('/');

    // 1. Web Edge Engine detected cleanly without console/page/network errors
    await expect(page.getByTestId('runtime-mode-badge')).toHaveText(/Web Edge Engine/i, { timeout: 10_000 });
    await expect(page.locator('.app-shell')).toHaveClass(/is-web-mode/);
    await expect(page.getByTestId('mirror-stage')).toHaveClass(/is-web-mode/);
    await expect(page.getByTestId('tab-atlas')).toContainText(/3D Concept Atlas \(220\)/);

    // 2. MirrorScene3D canvas + WebVisionEngine standby canvas visible; 0 MJPEG img; 0 typing box; 0 SpeechRecognition
    const canvas3d = page.locator('[data-testid="mirror-stage"] canvas.mirror-3d-canvas');
    await expect(canvas3d).toHaveCount(1);
    await expect(canvas3d).toBeVisible();
    await expect(page.locator('[data-testid="mirror-stage"] canvas.mirror-feed-canvas')).toBeVisible();
    await expect(page.locator('[data-testid="mirror-stage"] img.mirror-feed-stream')).toHaveCount(0);
    await expect(page.getByTestId('command-input')).toHaveCount(0);
    await expect(page.locator('.mirror-studio input, .mirror-studio textarea')).toHaveCount(0);

    const domHtml = await page.evaluate(() => document.documentElement.outerHTML);
    expect(domHtml).not.toMatch(/\b(?:webkit)?SpeechRecognition\b/);

    await assertMonochromeTheme(page, 'daylight');
    await assertNoHorizontalOverflow(page);

    // 3. Atlas Summon ("saturn") -> hidden .opportunity-box + visible detached opportunity-badge + HUD/Timeline update
    await page.getByTestId('tab-atlas').click();
    const atlasSearch = page.getByTestId('atlas-search');
    await expect(atlasSearch).toBeVisible();
    await atlasSearch.fill('saturn');
    await page.getByRole('button', { name: /summon to mirror/i }).first().click();

    await expect(page.getByTestId('mirror-stage')).toBeVisible();
    const oppBox = page.locator('[data-testid="mirror-stage"] .opportunity-box');
    await expect(oppBox).toBeHidden();
    await expect(oppBox).toHaveClass(/is-hidden/);
    await expect(oppBox).toHaveAttribute('aria-hidden', 'true');
    const oppBadge = page.getByTestId('opportunity-badge');
    await expect(oppBadge).toHaveCount(1);
    await expect(page.locator('[data-testid="mirror-stage"] > [data-testid="opportunity-badge"]')).toHaveCount(1);
    await expect(oppBadge).toBeVisible();
    await expect(oppBadge).toContainText(/saturn/i);

    await expect(page.getByTestId('hud-action')).toHaveText(/CREATE/i);
    await expect(page.getByTestId('hud-concept')).toContainText(/saturn/i);
    await expect(page.locator('[data-role="timeline-list"]')).toContainText(/saturn/i);

    // 4. Spatial anchors & Quick Anim + Color follow-up via runtime bridge
    for (const [testId, expectedHudAnchor] of [
      ['anchor-hand', 'hand'],
      ['anchor-desk', 'world'],
      ['anchor-pointing', 'pointing'],
      ['anchor-auto', 'world'],
    ] as const) {
      await page.getByTestId(testId).click();
      await expect(page.getByTestId(testId)).toHaveClass(/is-active/);
      await expect(page.getByTestId('hud-anchor')).toHaveText(expectedHudAnchor);
    }

    await page.locator('button[data-anim="Make it spin"]').click();
    await expect(page.getByTestId('hud-action')).toHaveText(/ANIMATE/i);
    await expect(page.locator('[data-role="timeline-list"]')).toContainText(/Make it spin/i);

    await page.evaluate(async () => {
      const w = window as unknown as { __mirrorBridge?: { sendCommand: (cmd: string) => Promise<void> } };
      await w.__mirrorBridge?.sendCommand('Change it to blue');
    });
    await expect(page.getByTestId('hud-action')).toHaveText(/UPDATE/i);
    await expect(page.getByTestId('hud-concept')).toContainText(/saturn/i);
    await expect(page.locator('[data-role="timeline-list"]')).toContainText(/Change it to blue/i);

    // 5. Listening mode toggle (continuous default -> wake_word -> push_to_talk -> continuous)
    await expect(page.getByTestId('mic-mode-continuous')).toHaveClass(/is-active/);
    await expect(page.getByTestId('ptt-hold-btn')).toHaveClass(/is-hidden/);

    await page.getByTestId('mic-mode-wake_word').click();
    await expect(page.getByTestId('mic-mode-wake_word')).toHaveClass(/is-active/);
    await expect(page.getByTestId('ptt-hold-btn')).toHaveClass(/is-hidden/);

    await page.getByTestId('mic-mode-push_to_talk').click();
    await expect(page.getByTestId('mic-mode-push_to_talk')).toHaveClass(/is-active/);
    const pttBtn = page.getByTestId('ptt-hold-btn');
    await expect(pttBtn).toBeVisible();
    await expect(pttBtn).not.toHaveClass(/is-hidden/);
    await pttBtn.dispatchEvent('pointerdown', { button: 0 });
    await expect(pttBtn).toHaveClass(/is-active/);
    await pttBtn.dispatchEvent('pointerup', { button: 0 });
    await expect(pttBtn).not.toHaveClass(/is-active/);

    await page.getByTestId('mic-mode-continuous').click();
    await expect(page.getByTestId('mic-mode-continuous')).toHaveClass(/is-active/);

    // 6. Device Settings popover (<select> only, enabled in Web Mode, 0 <input>/<textarea>)
    await page.getByTestId('device-settings-btn').click();
    await expect(page.getByTestId('device-settings-popover')).toBeVisible();
    await expect(page.getByTestId('camera-device-select')).toBeEnabled();
    await expect(page.getByTestId('mic-device-select')).toBeEnabled();
    await expect(page.locator('.mirror-studio input, .mirror-studio textarea')).toHaveCount(0);
    await page.getByTestId('device-settings-btn').click();
    await expect(page.getByTestId('device-settings-popover')).toHaveClass(/is-hidden/);

    // 7. Snapshots & Theme toggle (daylight <-> chalkboard preserves monochrome body & yellow box)
    const snapBefore = Number.parseInt(
      (await page.getByTestId('snapshot-count').innerText()).replace(/\D+/g, '') || '0',
      10
    );
    await page.getByTestId('mirror-snapshot-btn').click();
    await expect
      .poll(async () =>
        Number.parseInt((await page.getByTestId('snapshot-count').innerText()).replace(/\D+/g, '') || '0', 10)
      )
      .toBe(snapBefore + 1);
    await expect(page.locator('[data-role="snapshots-grid"] .polaroid-card')).toHaveCount(snapBefore + 1);

    await page.getByTestId('theme-toggle').click();
    await assertMonochromeTheme(page, 'chalkboard');
    await expect(oppBox).toBeHidden();
    await expect(oppBox).toHaveClass(/is-hidden/);
    await expect(oppBadge).toBeVisible();

    await page.getByTestId('theme-toggle').click();
    await assertMonochromeTheme(page, 'daylight');

    // 8. Reset 3D & Clear 3D
    await page.getByTestId('mirror-reset-3d').click();
    await expect(page.getByTestId('anchor-auto')).toHaveClass(/is-active/);

    await page.getByTestId('mirror-clear-3d').click();
    await expect(oppBox).toHaveClass(/is-hidden/);
    await expect(oppBadge).toBeHidden();
    await expect(oppBadge).toHaveClass(/is-hidden/);
    await expect(page.getByTestId('hud-action')).toHaveText(/REMOVE/i);
    await expect(page.getByTestId('hud-concept')).toHaveText('—');
    await expect(page.getByTestId('hud-anchor')).toHaveText('none');

    await assertNoHorizontalOverflow(page);
    gate.assertZeroErrors();
  });

  test('Public Web Mode Mobile (375x812): Zero Horizontal Overflow with Audio Gate, Mode Badge, Popover & Summon', async ({
    page,
  }) => {
    await page.setViewportSize({ width: 375, height: 812 });
    const gate = attachZeroErrorGate(page);

    await page.route('**/api/health', async (route) => {
      await route.fulfill({
        status: 200,
        contentType: 'text/html; charset=utf-8',
        body: '<!doctype html><html><body>SPA Fallback</body></html>',
      });
    });

    await page.goto('/');

    await expect(page.getByTestId('runtime-mode-badge')).toHaveText(/Web Edge Engine/i, { timeout: 10_000 });
    await expect(page.locator('.app-shell')).toHaveClass(/is-web-mode/);
    await expect(page.locator('[data-testid="mirror-stage"] canvas.mirror-3d-canvas')).toBeVisible();
    await expect(page.locator('.mirror-studio input, .mirror-studio textarea')).toHaveCount(0);
    await assertNoHorizontalOverflow(page);

    // Verify zero horizontal overflow with PTT hold button + audio gate pill + mode badge + device popover open
    await page.getByTestId('mic-mode-push_to_talk').click();
    await expect(page.getByTestId('ptt-hold-btn')).toBeVisible();
    await page.getByTestId('device-settings-btn').click();
    await expect(page.getByTestId('device-settings-popover')).toBeVisible();
    await assertWithinHorizontalViewport(page.getByTestId('runtime-mode-badge'), 'web-mobile-mode-badge');
    await assertWithinHorizontalViewport(page.getByTestId('audio-gate-pill'), 'web-mobile-audio-gate-pill');
    await assertWithinHorizontalViewport(page.getByTestId('device-settings-popover'), 'web-mobile-device-popover');
    await assertNoHorizontalOverflow(page);

    await page.getByTestId('device-settings-btn').click();
    await page.getByTestId('mic-mode-continuous').click();

    // Switch through mobile HUD sub-tabs without horizontal overflow
    for (const tab of ['anchors', 'timeline', 'snapshots', 'hud'] as const) {
      await page.locator(`.hud-mobile-tab[data-subtab="${tab}"]`).click();
      await expect(page.locator(`[data-section="${tab}"]`)).toBeVisible();
      await assertNoHorizontalOverflow(page);
    }

    // Atlas search + Summon ("Atom") on mobile Web Mode
    await page.getByTestId('tab-atlas').click();
    await expect(page.getByTestId('atlas-search')).toBeVisible();
    await page.getByTestId('atlas-search').fill('atom');
    await assertNoHorizontalOverflow(page);

    await page.getByRole('button', { name: /summon to mirror/i }).first().click();
    await expect(page.getByTestId('mirror-stage')).toBeVisible();
    await expect(page.getByTestId('hud-concept')).toContainText(/atom/i);
    await expect(page.locator('[data-testid="mirror-stage"] .opportunity-box')).toBeHidden();
    await expect(page.locator('[data-testid="mirror-stage"] .opportunity-box')).toHaveClass(/is-hidden/);
    await expect(page.getByTestId('opportunity-badge')).toHaveCount(1);
    await expect(page.getByTestId('opportunity-badge')).toBeVisible();
    await expect(page.getByTestId('opportunity-badge')).toContainText(/atom/i);

    await page.getByTestId('mirror-snapshot-btn').click();
    await expect(page.getByTestId('snapshot-count')).toHaveText('1');

    await assertWithinHorizontalViewport(page.getByTestId('mirror-stage'), 'web-mobile-mirror-stage');
    await assertWithinHorizontalViewport(page.getByTestId('mirror-camera-btn'), 'web-mobile-camera-btn');
    await assertWithinHorizontalViewport(page.getByTestId('voice-sim-btn'), 'web-mobile-voice-btn');
    await assertNoHorizontalOverflow(page);

    gate.assertZeroErrors();
  });

  test('Public Web Mode Voice Pipeline (Offline): WebAudioVad -> BrowserWebBridge -> HUD, Timeline, Opportunity & 3D', async ({
    page,
  }) => {
    await page.setViewportSize({ width: 1280, height: 800 });
    const gate = attachZeroErrorGate(page);

    await page.route('**/api/health', async (route) => {
      await route.fulfill({
        status: 200,
        contentType: 'text/html; charset=utf-8',
        body: '<!doctype html><html><body>SPA Fallback</body></html>',
      });
    });

    await page.goto('/');

    await expect(page.getByTestId('runtime-mode-badge')).toHaveText(/Web Edge Engine/i, { timeout: 10_000 });
    await expect(page.locator('.app-shell')).toHaveClass(/is-web-mode/);
    const canvas3d = page.locator('[data-testid="mirror-stage"] canvas.mirror-3d-canvas');
    await expect(canvas3d).toBeVisible();

    await page.waitForFunction(() => {
      const w = window as unknown as {
        __mirrorBridge?: {
          getAudioVad?: () => unknown;
          pipeline?: { semanticExtractor?: { getCatalog?: () => unknown[] } };
        };
      };
      const vad = w.__mirrorBridge?.getAudioVad?.();
      const catalogLen = w.__mirrorBridge?.pipeline?.semanticExtractor?.getCatalog?.()?.length ?? 0;
      return Boolean(vad) && catalogLen >= 220;
    });

    // Install offline deterministic transcribeFn seam on WebAudioVad (zero HuggingFace network requests)
    await page.evaluate(() => {
      const w = window as unknown as {
        __queuedTranscripts?: string[];
        __mirrorBridge: {
          getAudioVad: () => {
            setTranscribeFn: (fn: (audio: Float32Array) => Promise<string>) => void;
          };
        };
      };
      w.__queuedTranscripts = [];
      w.__mirrorBridge.getAudioVad().setTranscribeFn(async () => {
        return w.__queuedTranscripts?.shift() ?? '';
      });
    });

    const speakViaVad = async (text: string, useExplicitFlush = false): Promise<void> => {
      await page.evaluate(
        async ({ utterance, explicitFlush }) => {
          const w = window as unknown as {
            __queuedTranscripts: string[];
            __vadNowMs?: number;
            __mirrorBridge: {
              getAudioVad: () => {
                processAudioFrame: (frame: Float32Array, sampleRate?: number, nowMs?: number) => void;
                flushUtterance: (nowMs?: number) => Promise<string | null>;
              };
            };
          };
          w.__queuedTranscripts.push(utterance);
          const vad = w.__mirrorBridge.getAudioVad();
          const makeSine = (amp: number): Float32Array => {
            const frame = new Float32Array(512);
            for (let i = 0; i < frame.length; i += 1) {
              frame[i] = amp * Math.sin((2 * Math.PI * 220 * i) / 16000);
            }
            return frame;
          };
          let t = w.__vadNowMs ?? 10_000;
          const speech = makeSine(0.24);
          const silence = makeSine(0.002);
          for (let i = 0; i < 5; i += 1) {
            vad.processAudioFrame(speech, 16000, t);
            t += 32;
          }
          if (explicitFlush) {
            await vad.flushUtterance(t);
            t += 500;
          } else {
            for (let i = 0; i < 20; i += 1) {
              vad.processAudioFrame(silence, 16000, t);
              t += 32;
            }
          }
          w.__vadNowMs = t + 500;
        },
        { utterance: text, explicitFlush: useExplicitFlush }
      );
    };

    const oppBox = page.locator('[data-testid="mirror-stage"] .opportunity-box');
    const oppBadge = page.getByTestId('opportunity-badge');

    // 1. "Show me a red apple."
    await speakViaVad('Show me a red apple.');
    await expect(page.getByTestId('hud-transcript')).toHaveText('Show me a red apple.', { timeout: 10_000 });
    await expect(page.getByTestId('hud-action')).toHaveText(/CREATE/i);
    await expect(page.getByTestId('hud-concept')).toContainText(/apple/i);
    await expect(page.getByTestId('hud-intent')).toContainText(/demonstrating/i);
    await expect(oppBox).toBeHidden();
    await expect(oppBox).toHaveClass(/is-hidden/);
    await expect(oppBadge).toBeVisible();
    await expect(oppBadge).toContainText(/apple/i);
    await expect(page.locator('[data-role="timeline-list"]')).toContainText(/Show me a red apple/i);

    // Verify 3D stage canvas and bridge snapshot state
    const canvasBox = await canvas3d.boundingBox();
    expect(canvasBox).not.toBeNull();
    expect((canvasBox?.width ?? 0) > 100 && (canvasBox?.height ?? 0) > 100).toBe(true);

    // 2. "Make it spin."
    await speakViaVad('Make it spin.');
    await expect(page.getByTestId('hud-transcript')).toHaveText('Make it spin.', { timeout: 10_000 });
    await expect(page.getByTestId('hud-action')).toHaveText(/ANIMATE/i);
    await expect(page.getByTestId('hud-concept')).toContainText(/apple/i);
    await expect(page.getByTestId('hud-intent')).toContainText(/instructing/i);
    const spinAnim = await page.evaluate(() => {
      const w = window as unknown as {
        __mirrorBridge: { getLatestSnapshot: () => { plan?: { animation?: { type?: string } } } };
      };
      return w.__mirrorBridge.getLatestSnapshot()?.plan?.animation?.type ?? null;
    });
    expect(spinAnim).toBe('spin');

    // 3. "Okay, pause the animation." (must pause active apple, NOT summon Earth)
    await speakViaVad('Okay, pause the animation.');
    await expect(page.getByTestId('hud-transcript')).toHaveText('Okay, pause the animation.', { timeout: 10_000 });
    await expect(page.getByTestId('hud-action')).toHaveText(/ANIMATE/i);
    await expect(page.getByTestId('hud-concept')).toContainText(/apple/i);
    const pauseAnim = await page.evaluate(() => {
      const w = window as unknown as {
        __mirrorBridge: {
          getLatestSnapshot: () => { plan?: { animation?: { type?: string; state?: string } } };
        };
      };
      return w.__mirrorBridge.getLatestSnapshot()?.plan?.animation ?? null;
    });
    expect(pauseAnim?.type).toBe('pause');
    expect(pauseAnim?.state).toBe('paused');

    // 4. "Steel Ball" via explicit flushUtterance (must NOT be dropped as prompt echo)
    await speakViaVad('Steel Ball', true);
    await expect(page.getByTestId('hud-transcript')).toHaveText('Steel Ball', { timeout: 10_000 });
    await expect(page.getByTestId('hud-action')).toHaveText(/CREATE/i);
    await expect(page.getByTestId('hud-concept')).toContainText(/steel ball/i);
    await expect(page.getByTestId('hud-anchor')).toHaveText('hand');
    await expect(oppBadge).toContainText(/steel ball/i);
    await expect(page.locator('[data-role="timeline-list"]')).toContainText(/Steel Ball/i);

    gate.assertZeroErrors();
  });
});
