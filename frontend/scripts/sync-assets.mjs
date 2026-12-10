import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const EXPECTED_MODEL_COUNT = 220;

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const frontendDir = path.resolve(__dirname, '..');
const repoRoot = path.resolve(frontendDir, '..');

const sourceAssetsDir = path.join(repoRoot, 'assets');
const sourceManifest = path.join(sourceAssetsDir, 'manifest.json');
const sourceModelsDir = path.join(sourceAssetsDir, 'models');

const targetAssetsDir = path.join(frontendDir, 'public', 'assets');
const targetManifest = path.join(targetAssetsDir, 'manifest.json');
const targetModelsDir = path.join(targetAssetsDir, 'models');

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

  console.log(
    `[sync-assets] Synced & validated manifest (${manifestCount} entries, ${validatedCount} glTF v2 verified) and ${count} .glb models (${(
      bytes /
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
