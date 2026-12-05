import { defineConfig } from '@playwright/test';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

function findLocalChromiumExecutable(): string | undefined {
  const localAppData = process.env.LOCALAPPDATA;
  if (!localAppData) return undefined;

  const msPlaywrightDir = path.join(localAppData, 'ms-playwright');
  if (!fs.existsSync(msPlaywrightDir)) return undefined;

  const chromiumDirs = fs
    .readdirSync(msPlaywrightDir, { withFileTypes: true })
    .filter((d) => d.isDirectory() && /^chromium-\d+$/.test(d.name))
    .sort((a, b) => {
      const revA = Number.parseInt(a.name.replace('chromium-', ''), 10);
      const revB = Number.parseInt(b.name.replace('chromium-', ''), 10);
      return revB - revA;
    });

  for (const dir of chromiumDirs) {
    const winExe = path.join(msPlaywrightDir, dir.name, 'chrome-win64', 'chrome.exe');
    if (fs.existsSync(winExe)) {
      return winExe;
    }
    const linuxExe = path.join(msPlaywrightDir, dir.name, 'chrome-linux', 'chrome');
    if (fs.existsSync(linuxExe)) {
      return linuxExe;
    }
  }

  return undefined;
}

function resolveBrowserUseConfig(): Record<string, unknown> {
  const executablePath = findLocalChromiumExecutable();
  if (executablePath) {
    return {
      launchOptions: {
        executablePath,
        args: ['--use-gl=angle', '--use-angle=swiftshader'],
      },
    };
  }

  if (process.platform === 'win32') {
    const edgePaths = [
      'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe',
      'C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe',
    ];
    if (edgePaths.some((p) => fs.existsSync(p))) {
      return { channel: 'msedge' };
    }
    const chromePaths = [
      'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
      'C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe',
    ];
    if (chromePaths.some((p) => fs.existsSync(p))) {
      return { channel: 'chrome' };
    }
  }

  return {};
}

const REPO_ROOT = path.resolve(__dirname, '..');
const VENV_PYTHON = path.join(REPO_ROOT, '.venv', 'Scripts', 'python.exe');
const PYTHON_BIN = fs.existsSync(VENV_PYTHON) ? VENV_PYTHON : 'python';
const HARNESS_PATH = path.join(REPO_ROOT, 'integration', 'tests', 'e2e_harness.py');

export default defineConfig({
  testDir: './tests/e2e',
  outputDir: './test-results/artifacts',
  fullyParallel: false,
  workers: 1,
  retries: process.env.CI ? 1 : 0,
  timeout: 45_000,
  expect: {
    timeout: 10_000,
  },
  reporter: [['list'], ['html', { outputFolder: 'playwright-report', open: 'never' }]],
  use: {
    baseURL: 'http://127.0.0.1:4173',
    headless: true,
    acceptDownloads: true,
    trace: 'on-first-retry',
    ...resolveBrowserUseConfig(),
  },
  webServer: {
    command: `"${PYTHON_BIN}" "${HARNESS_PATH}" --host 127.0.0.1 --port 4173`,
    cwd: REPO_ROOT,
    url: 'http://127.0.0.1:4173/api/health',
    reuseExistingServer: false,
    timeout: 60_000,
  },
});
