import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const EXPECTED_MODEL_COUNT = 220;
const MAX_CLOUDFLARE_FILE_BYTES = 26214400; // 25 MiB (25 * 1024 * 1024)

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const frontendDir = path.resolve(__dirname, '..');
const repoRoot = path.resolve(frontendDir, '..');

const sourceAssetsDir = path.join(repoRoot, 'assets');
const sourceManifest = path.join(sourceAssetsDir, 'manifest.json');
const sourceModelsDir = path.join(sourceAssetsDir, 'models');
const sourceMediaPipeTask = path.join(sourceAssetsDir, 'mediapipe', 'hand_landmarker.task');
const sourceMediaPipeWasmDir = path.join(
  frontendDir,
  'node_modules',
  '@mediapipe',
  'tasks-vision',
  'wasm'
);

const targetAssetsDir = path.join(frontendDir, 'public', 'assets');
const targetManifest = path.join(targetAssetsDir, 'manifest.json');
const targetModelsDir = path.join(targetAssetsDir, 'models');
const targetMediaPipeDir = path.join(targetAssetsDir, 'mediapipe');
const targetMediaPipeTask = path.join(targetMediaPipeDir, 'hand_landmarker.task');
const targetMediaPipeWasmDir = path.join(targetMediaPipeDir, 'wasm');

function copyGlbFiles(srcDir, dstDir) {
  let count = 0;
  let bytes = 0;
  fs.mkdirSync(dstDir, { recursive: true });
  const entries = fs.readdirSync(srcDir, { withFileTypes: true });
  for (const entry of entries) {
    const srcPath = path.join(srcDir, entry.name);
    const dstPath = path.join(dstDir, entry.name);
    if (entry.isDirectory()) {
      const sub = copyGlbFiles(srcPath, dstPath);
      count += sub.count;
      bytes += sub.bytes;
    } else if (entry.isFile() && entry.name.toLowerCase().endsWith('.glb')) {
      fs.copyFileSync(srcPath, dstPath);
      count += 1;
      bytes += fs.statSync(dstPath).size;
    }
  }
  return { count, bytes };
}

function validateGlbHeader(glbPath) {
  const fd = fs.openSync(glbPath, 'r');
  try {
    const header = Buffer.alloc(12);
    const bytesRead = fs.readSync(fd, header, 0, 12, 0);
    if (bytesRead < 12) {
      throw new Error(`Truncated GLB header (< 12 bytes): ${glbPath}`);
    }
    const magic = header.subarray(0, 4).toString('ascii');
    const version = header.readUInt32LE(4);
    const declaredLen = header.readUInt32LE(8);
    if (magic !== 'glTF') {
      throw new Error(`Invalid GLB magic "${magic}" (expected "glTF") in ${glbPath}`);
    }
    if (version !== 2) {
      throw new Error(`Unsupported glTF version ${version} (expected 2) in ${glbPath}`);
    }
    const actualLen = fs.statSync(glbPath).size;
    if (declaredLen !== actualLen) {
      throw new Error(
        `GLB length mismatch (${declaredLen} header vs ${actualLen} bytes) in ${glbPath}`
      );
    }
  } finally {
    fs.closeSync(fd);
  }
}

function validateSyncedAssets(manifestPath, modelsDir) {
  const manifest = JSON.parse(fs.readFileSync(manifestPath, 'utf8'));
  if (!Array.isArray(manifest.models)) {
    throw new Error(`Manifest missing "models" array: ${manifestPath}`);
  }
  if (manifest.models.length !== EXPECTED_MODEL_COUNT) {
    throw new Error(
      `Expected ${EXPECTED_MODEL_COUNT} models in manifest, found ${manifest.models.length}`
    );
  }

  const resolvedRoot = path.resolve(modelsDir);
  const seenFiles = new Set();

  for (const entry of manifest.models) {
    if (!entry || typeof entry.file !== 'string' || !entry.file.trim()) {
      throw new Error(`Manifest model entry missing "file": ${JSON.stringify(entry)}`);
    }
    const rel = entry.file.trim();
    const resolvedFile = path.resolve(resolvedRoot, rel);
    if (
      resolvedFile !== resolvedRoot &&
      !resolvedFile.startsWith(`${resolvedRoot}${path.sep}`)
    ) {
      throw new Error(`Unsafe model path traversal detected: ${rel}`);
    }
    if (!fs.existsSync(resolvedFile)) {
      throw new Error(`Missing synced GLB file for "${entry.name ?? entry.uid}": ${resolvedFile}`);
    }
    validateGlbHeader(resolvedFile);
    seenFiles.add(resolvedFile);
  }

  return {
    manifestCount: manifest.models.length,
    validatedCount: seenFiles.size,
  };
}

function syncMediaPipeAssets() {
  if (!fs.existsSync(sourceMediaPipeTask)) {
    throw new Error(`Missing MediaPipe HandLandmarker model: ${sourceMediaPipeTask}`);
  }
  const taskSize = fs.statSync(sourceMediaPipeTask).size;
  if (taskSize <= 0 || taskSize >= MAX_CLOUDFLARE_FILE_BYTES) {
    throw new Error(
      `Invalid hand_landmarker.task size (${taskSize} bytes; must be > 0 and < ${MAX_CLOUDFLARE_FILE_BYTES})`
    );
  }

  if (!fs.existsSync(sourceMediaPipeWasmDir)) {
    throw new Error(`Missing @mediapipe/tasks-vision wasm directory: ${sourceMediaPipeWasmDir}`);
  }

  fs.mkdirSync(targetMediaPipeWasmDir, { recursive: true });
  fs.copyFileSync(sourceMediaPipeTask, targetMediaPipeTask);

  let wasmFiles = 0;
  let totalBytes = taskSize;
  const entries = fs.readdirSync(sourceMediaPipeWasmDir, { withFileTypes: true });
  for (const entry of entries) {
    if (!entry.isFile()) continue;
    const srcPath = path.join(sourceMediaPipeWasmDir, entry.name);
    const dstPath = path.join(targetMediaPipeWasmDir, entry.name);
    const size = fs.statSync(srcPath).size;
    if (size >= MAX_CLOUDFLARE_FILE_BYTES) {
      throw new Error(
        `MediaPipe asset exceeds Cloudflare 25 MiB limit (${size} bytes): ${srcPath}`
      );
    }
    fs.copyFileSync(srcPath, dstPath);
    totalBytes += size;
    if (entry.name.toLowerCase().endsWith('.wasm')) {
      wasmFiles += 1;
    }
  }

  if (wasmFiles === 0) {
    throw new Error(`No .wasm files found in ${sourceMediaPipeWasmDir}`);
  }

  return {
    wasmFiles,
    taskBytes: taskSize,
    totalBytes,
  };
}

function main() {
  if (!fs.existsSync(sourceManifest)) {
    throw new Error(`Missing source manifest: ${sourceManifest}`);
  }
  if (!fs.existsSync(sourceModelsDir)) {
    throw new Error(`Missing source models directory: ${sourceModelsDir}`);
  }

  fs.rmSync(targetAssetsDir, { recursive: true, force: true });
  fs.mkdirSync(targetAssetsDir, { recursive: true });
  fs.copyFileSync(sourceManifest, targetManifest);

  const { count, bytes } = copyGlbFiles(sourceModelsDir, targetModelsDir);
  const { manifestCount, validatedCount } = validateSyncedAssets(
    targetManifest,
    targetModelsDir
  );
  const mp = syncMediaPipeAssets();

  console.log(
    `[sync-assets] Synced & validated manifest (${manifestCount} entries, ${validatedCount} glTF v2 verified), ${count} .glb models (${(
      bytes /
      (1024 * 1024)
    ).toFixed(2)} MB), and MediaPipe (${mp.wasmFiles} .wasm + hand_landmarker.task ${(
      mp.totalBytes /
      (1024 * 1024)
    ).toFixed(2)} MB) -> ${path.relative(frontendDir, targetAssetsDir)}`
  );
}

try {
  main();
} catch (err) {
  console.error(`[sync-assets] Validation failed: ${err instanceof Error ? err.message : String(err)}`);
  process.exit(1);
}
