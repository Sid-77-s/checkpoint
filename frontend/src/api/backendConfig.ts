import type { BackendHealthStatus } from '../types/mirror.js';

export const BACKEND_URL_STORAGE_KEY = 'magic_mirror_backend_url';
export const DEFAULT_HEALTH_TIMEOUT_MS = 1500;

export interface StorageLike {
  getItem(key: string): string | null;
  setItem?(key: string, value: string): void;
  removeItem?(key: string): void;
}

export interface ResolvedBackendConnection {
  origin: string;
  source: 'query' | 'storage' | 'same-origin' | 'runtime-config' | 'none';
  health: BackendHealthStatus | null;
  configuredOrigin: string | null;
}

export interface ResolveBackendOptions {
  timeoutMs?: number;
  search?: string;
  hostname?: string;
  currentOrigin?: string;
  storage?: StorageLike | null;
  allowRuntimeConfigOnLocalhost?: boolean;
}

export function normalizeBackendOrigin(raw: string | null | undefined): string | null {
  if (typeof raw !== 'string') return null;
  const trimmed = raw.trim();
  if (!trimmed) return null;
  try {
    const parsed = new URL(trimmed);
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
      return null;
    }
    return parsed.origin.replace(/\/+$/, '');
  } catch {
    return null;
  }
}

export function isLoopbackHostname(hostname: string | null | undefined): boolean {
  const h = (hostname ?? '').trim().toLowerCase();
  return h === '127.0.0.1' || h === 'localhost' || h === '[::1]' || h === '::1';
}

function getDefaultStorage(): StorageLike | null {
  try {
    if (typeof window !== 'undefined' && window.localStorage) {
      return window.localStorage;
    }
    if (typeof localStorage !== 'undefined') {
      return localStorage;
    }
  } catch {
    // Ignore restricted storage access
  }
  return null;
}

export function readStoredBackendOrigin(storage: StorageLike | null = getDefaultStorage()): string | null {
  if (!storage) return null;
  try {
    return normalizeBackendOrigin(storage.getItem(BACKEND_URL_STORAGE_KEY));
  } catch {
    return null;
  }
}

export function saveStoredBackendOrigin(
  rawUrl: string,
  storage: StorageLike | null = getDefaultStorage()
): string | null {
  const normalized = normalizeBackendOrigin(rawUrl);
  if (!normalized) return null;
  if (storage && typeof storage.setItem === 'function') {
    try {
      storage.setItem(BACKEND_URL_STORAGE_KEY, normalized);
    } catch {
      // Ignore storage quota/security errors
    }
  }
  return normalized;
}

export function clearStoredBackendOrigin(storage: StorageLike | null = getDefaultStorage()): void {
  if (storage && typeof storage.removeItem === 'function') {
    try {
      storage.removeItem(BACKEND_URL_STORAGE_KEY);
    } catch {
      // Ignore storage errors
    }
  }
}

export function resolveApiUrl(path: string, backendOrigin = ''): string {
  const cleanPath = path.startsWith('/') ? path : `/${path}`;
  const normalized = normalizeBackendOrigin(backendOrigin);
  return normalized ? `${normalized}${cleanPath}` : cleanPath;
}

export function isCrossOriginBackend(backendOrigin = '', currentOrigin?: string): boolean {
  const normalized = normalizeBackendOrigin(backendOrigin);
  if (!normalized) return false;
  const curr =
    currentOrigin ??
    (typeof window !== 'undefined' && window.location ? window.location.origin : '');
  if (!curr) return false;
  return normalized !== curr.replace(/\/+$/, '');
}

function createTimeoutAbort(timeoutMs: number): {
  signal: AbortSignal | undefined;
  cleanup: () => void;
} {
  if (timeoutMs <= 0) {
    return { signal: undefined, cleanup: () => {} };
  }
  if (typeof AbortSignal !== 'undefined' && typeof AbortSignal.timeout === 'function') {
    return { signal: AbortSignal.timeout(timeoutMs), cleanup: () => {} };
  }
  if (typeof AbortController !== 'undefined') {
    const controller = new AbortController();
    const timer = setTimeout(() => {
      try {
        controller.abort();
      } catch {
        // Ignore abort errors
      }
    }, timeoutMs);
    return {
      signal: controller.signal,
      cleanup: () => clearTimeout(timer),
    };
  }
  return { signal: undefined, cleanup: () => {} };
}

export function isValidHealthPayload(data: unknown): data is BackendHealthStatus {
  if (!data || typeof data !== 'object') return false;
  const rec = data as Record<string, unknown>;
  if (rec.ok !== true) return false;
  if (typeof rec.camera !== 'object' || rec.camera === null) return false;
  if (typeof rec.mic !== 'object' || rec.mic === null) return false;
  return true;
}

export async function probeBackend(
  origin = '',
  timeoutMs = DEFAULT_HEALTH_TIMEOUT_MS
): Promise<BackendHealthStatus | null> {
  if (typeof fetch !== 'function') {
    return null;
  }

  const normalizedOrigin = origin ? normalizeBackendOrigin(origin) : '';
  if (origin && !normalizedOrigin) {
    return null;
  }

  const { signal, cleanup } = createTimeoutAbort(timeoutMs);
  try {
    const url = resolveApiUrl('/api/health', normalizedOrigin ?? '');
    const res = await fetch(url, {
      method: 'GET',
      cache: 'no-store',
      headers: { Accept: 'application/json' },
      signal,
    });
    if (!res.ok) {
      return null;
    }
    const contentType = (res.headers?.get('content-type') ?? '').toLowerCase();
    if (!contentType.includes('application/json')) {
      return null;
    }
    const data = (await res.json()) as unknown;
    if (!isValidHealthPayload(data)) {
      return null;
    }
    return data;
  } catch {
    return null;
  } finally {
    cleanup();
  }
}

export async function fetchRuntimeConfig(
  timeoutMs = DEFAULT_HEALTH_TIMEOUT_MS,
  configPath = '/runtime-config.json'
): Promise<string | null> {
  if (typeof fetch !== 'function') {
    return null;
  }

  const { signal, cleanup } = createTimeoutAbort(timeoutMs);
  try {
    const res = await fetch(configPath, {
      method: 'GET',
      cache: 'no-store',
      headers: { Accept: 'application/json' },
      signal,
    });
    if (!res.ok) {
      return null;
    }
    const contentType = (res.headers?.get('content-type') ?? '').toLowerCase();
    if (!contentType.includes('application/json')) {
      return null;
    }
    const data = (await res.json()) as { backendUrl?: unknown } | null;
    if (!data || typeof data !== 'object') {
      return null;
    }
    return normalizeBackendOrigin(typeof data.backendUrl === 'string' ? data.backendUrl : null);
  } catch {
    return null;
  } finally {
    cleanup();
  }
}

export async function resolveBackendConnection(
  options: ResolveBackendOptions = {}
): Promise<ResolvedBackendConnection> {
  const timeoutMs = options.timeoutMs ?? DEFAULT_HEALTH_TIMEOUT_MS;
  const search =
    options.search ??
    (typeof window !== 'undefined' && window.location ? window.location.search : '');
  const hostname =
    options.hostname ??
    (typeof window !== 'undefined' && window.location ? window.location.hostname : '');
  const currentOrigin =
    options.currentOrigin ??
    (typeof window !== 'undefined' && window.location ? window.location.origin : '');
  const storage = options.storage !== undefined ? options.storage : getDefaultStorage();

  const params = new URLSearchParams(search);
  const queryParam = params.get('backend')?.trim() ?? '';
  let clearedByQuery = false;

  if (queryParam) {
    const lower = queryParam.toLowerCase();
    if (lower === 'local' || lower === 'clear') {
      clearStoredBackendOrigin(storage);
      clearedByQuery = true;
    } else {
      const normalizedQuery = normalizeBackendOrigin(queryParam);
      if (normalizedQuery) {
        saveStoredBackendOrigin(normalizedQuery, storage);
        const health = await probeBackend(normalizedQuery, timeoutMs);
        return {
          origin: normalizedQuery,
          source: 'query',
          health,
          configuredOrigin: normalizedQuery,
        };
      }
    }
  }

  const storedOrigin = clearedByQuery ? null : readStoredBackendOrigin(storage);
  if (storedOrigin) {
    const health = await probeBackend(storedOrigin, timeoutMs);
    if (health) {
      return {
        origin: storedOrigin,
        source: 'storage',
        health,
        configuredOrigin: storedOrigin,
      };
    }
    clearStoredBackendOrigin(storage);
  }

  const sameOriginHealth = await probeBackend('', timeoutMs);
  if (sameOriginHealth) {
    return {
      origin: '',
      source: 'same-origin',
      health: sameOriginHealth,
      configuredOrigin: currentOrigin || '',
    };
  }

  const shouldCheckRuntimeConfig =
    Boolean(options.allowRuntimeConfigOnLocalhost) || !isLoopbackHostname(hostname);
  if (shouldCheckRuntimeConfig) {
    const runtimeOrigin = await fetchRuntimeConfig(timeoutMs);
    if (runtimeOrigin) {
      const runtimeHealth = await probeBackend(runtimeOrigin, timeoutMs);
      return {
        origin: runtimeOrigin,
        source: 'runtime-config',
        health: runtimeHealth,
        configuredOrigin: runtimeOrigin,
      };
    }
  }

  return {
    origin: '',
    source: 'none',
    health: null,
    configuredOrigin: null,
  };
}
