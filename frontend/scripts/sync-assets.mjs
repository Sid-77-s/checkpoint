import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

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
  const manifest = JSON.parse(fs.readFileSync(targetManifest, 'utf8'));
  const expectedModels = Array.isArray(manifest.models) ? manifest.models.length : 0;

  console.log(
    `[sync-assets] Synced manifest (${expectedModels} entries) and ${count} .glb models (${(
      bytes /
      (1024 * 1024)
    ).toFixed(2)} MB) -> ${path.relative(frontendDir, targetAssetsDir)}`
  );
}

main();
