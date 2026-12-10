import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';
import { defineConfig, type Plugin } from 'vite';

const FALLBACK_ORT_WEB_VERSION = '1.31.0-dev.20260914-8d85527a0';

function resolveOnnxRuntimeWebVersion(): string {
  const require = createRequire(import.meta.url);
  try {
    const pkgPath = require.resolve('onnxruntime-web/package.json');
    const pkg = JSON.parse(readFileSync(pkgPath, 'utf8')) as { version?: string };
    if (pkg.version) return pkg.version;
  } catch {
    // Package exports may omit ./package.json; walk up from resolved entry point.
  }

  try {
    let dir = path.dirname(require.resolve('onnxruntime-web'));
    for (let i = 0; i < 6; i += 1) {
      const candidate = path.join(dir, 'package.json');
      try {
        const pkg = JSON.parse(readFileSync(candidate, 'utf8')) as {
          name?: string;
          version?: string;
        };
        if (pkg.name === 'onnxruntime-web' && pkg.version) {
          return pkg.version;
        }
      } catch {
        // Keep walking up
      }
      const parent = path.dirname(dir);
      if (parent === dir) break;
      dir = parent;
    }
  } catch {
    // Fall back to known installed version
  }

  return FALLBACK_ORT_WEB_VERSION;
}

function excludeOversizedOnnxWasm(): Plugin {
  const ortVersion = resolveOnnxRuntimeWebVersion();
  const ortWasmUrlRe =
    /new\s+URL\(\s*(['"])ort-wasm[^'"]*\.wasm\1\s*,\s*import\.meta\.url\s*\)/g;

  return {
    name: 'exclude-oversized-onnx-wasm',
    enforce: 'pre',
    transform(code, id) {
      const normalizedId = id.replace(/\\/g, '/');
      if (
        !normalizedId.includes('@huggingface/transformers') &&
        !normalizedId.includes('onnxruntime-web')
      ) {
        return null;
      }
      if (!code.includes('ort-wasm')) return null;
      const rewritten = code.replace(
        ortWasmUrlRe,
        `new URL("https://cdn.jsdelivr.net/npm/onnxruntime-web@${ortVersion}/dist/ort-wasm-simd-threaded.asyncify.wasm")`
      );
      if (rewritten === code) return null;
      return { code: rewritten, map: null };
    },
    generateBundle(_options, bundle) {
      for (const fileName of Object.keys(bundle)) {
        if (fileName.endsWith('.wasm') && fileName.includes('ort-wasm')) {
          delete bundle[fileName];
        }
      }
    },
  };
}

export default defineConfig({
  base: './',
  plugins: [excludeOversizedOnnxWasm()],
  optimizeDeps: {
    exclude: ['@huggingface/transformers', 'onnxruntime-web'],
  },
  build: {
    outDir: 'dist',
    emptyOutDir: true,
    sourcemap: false,
    assetsInlineLimit: 0,
    rollupOptions: {
      output: {
        manualChunks: (id) => {
          if (id.includes('three')) return 'three-vendor';
          return undefined;
        },
      },
    },
  },
  server: {
    port: 5173,
    strictPort: true,
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:8765',
        changeOrigin: true,
        ws: false,
        timeout: 0,
        proxyTimeout: 0,
      },
    },
  },
  preview: {
    port: 4173,
    strictPort: true,
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:8765',
        changeOrigin: true,
        ws: false,
        timeout: 0,
        proxyTimeout: 0,
      },
    },
  },
});
