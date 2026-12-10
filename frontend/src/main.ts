/// <reference types="vite/client" />
import '@fontsource/fredoka/400.css';
import '@fontsource/fredoka/600.css';
import '@fontsource/patrick-hand/400.css';
import '@fontsource/jetbrains-mono/400.css';
import './styles/doodle-theme.css';

import {
  createRuntimeBridge,
  type MirrorRuntimeBridge,
} from './api/runtimeBridge.js';
import { formatConceptBadgeText, type MirrorAnchorMode } from './mirror/mirrorFeed.js';
import { VoiceInputController } from './nlp/voiceInput.js';
import type {
  AssetManifest,
  AudioGateTelemetry,
  BackendHardwareState,
  BackendStateSnapshot,
  CatalogModelEntry,
  ListeningMode,
  MirrorTheme,
  RuntimeEngineMode,
} from './types/mirror.js';
import { AppShell } from './ui/appShell.js';
import { AtlasView } from './ui/atlasView.js';
import { HudPanel } from './ui/hudPanel.js';

async function bootstrap(): Promise<void> {
  const mountEl = document.getElementById('app');
  if (!mountEl) return;

  let currentTheme: MirrorTheme =
    document.body.dataset.theme === 'chalkboard' ? 'chalkboard' : 'daylight';
  let snapshotCount = 0;
  let cameraActive = false;
  let micActive = false;
  let listeningMode: ListeningMode = 'continuous';
  let pttActive = false;
  let engineMode: RuntimeEngineMode = 'local';
  let cameraLabel = 'Connecting to Mirror…';
  let activeConcept: string | null = null;
  let connected = false;
  let loadedCatalog: CatalogModelEntry[] = [];

  let runtimeBridge: MirrorRuntimeBridge | null = null;
  let hudPanel: HudPanel | null = null;
  let atlasView: AtlasView | null = null;

  const updateStageStatusPill = () => {
    if (!connected) {
      appShell.setStageStatus('Connecting to Mirror…');
      return;
    }
    const camTag = cameraActive ? cameraLabel : engineMode === 'web' ? 'Camera Standby' : 'Camera Paused';
    const micTag = micActive
      ? listeningMode === 'wake_word'
        ? 'Wake "Mirror" On'
        : listeningMode === 'push_to_talk'
          ? 'PTT Mic Ready'
          : 'Whisper Mic On'
      : 'Mic Paused';
    appShell.setStageStatus(`${camTag} · ${micTag}`);
    appShell.setCameraStatus(cameraActive);
  };

  const applyHardwareState = (hardware: BackendHardwareState) => {
    cameraActive = Boolean(hardware.camera_active);
    micActive = Boolean(hardware.mic_active);
    if (hardware.mic_mode) {
      listeningMode = hardware.mic_mode;
      appShell.setListeningMode(listeningMode);
    }
    if (hardware.ptt_active !== undefined) {
      pttActive = Boolean(hardware.ptt_active);
    }
    cameraLabel =
      hardware.camera_label ||
      (cameraActive ? 'Live Camera' : engineMode === 'web' ? 'Camera Standby' : 'Camera Paused');
    appShell.setCameraStatus(cameraActive);
    voiceController.setBackendState(micActive, hardware.mic_label, listeningMode, pttActive);
    updateStageStatusPill();
  };

  const applyAudioTelemetry = (telemetry: AudioGateTelemetry) => {
    listeningMode = telemetry.mode;
    appShell.updateAudioTelemetry(telemetry);
    hudPanel?.updateAudioTelemetry(telemetry);
  };

  const applySnapshot = (snapshot: BackendStateSnapshot) => {
    connected = true;
    activeConcept = snapshot.active_concept ?? null;
    applyHardwareState(snapshot.hardware);
    hudPanel?.updateFromBackendSnapshot(snapshot);
    updateStageStatusPill();
  };

  const voiceController = new VoiceInputController({
    onToggleRequested: (nextEnabled) => {
      void runtimeBridge?.setMic(nextEnabled, listeningMode).catch(() => {
        updateStageStatusPill();
      });
    },
    onStatusChange: (status) => {
      appShell.setVoiceStatus(status.listening, status.supported, status.label, status.mode);
    },
  });

  const takeSnapshot = async (): Promise<void> => {
    if (!runtimeBridge || !hudPanel) return;
    const rect = appShell.mirrorStageEl.getBoundingClientRect();
    const width = Math.max(640, Math.round(rect.width || 640));
    const height = Math.max(400, Math.round(rect.height || 400));

    const composite = document.createElement('canvas');
    composite.width = width;
    composite.height = height;
    const ctx = composite.getContext('2d');
    if (!ctx) return;

    await runtimeBridge.drawCompositeTo(ctx, width, height);

    const dataUrl = composite.toDataURL('image/png');
    snapshotCount += 1;
    appShell.setSnapshotCount(snapshotCount);

    const latestConcept = runtimeBridge.getLatestSnapshot()?.active_concept ?? activeConcept;
    const caption = latestConcept ? formatConceptBadgeText(latestConcept) : 'Magic Mirror';
    const now = new Date();
    const timestampLabel = now.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });

    hudPanel.addSnapshot({
      id: `snap-${snapshotCount}`,
      dataUrl,
      caption,
      timestampLabel,
    });

    const link = document.createElement('a');
    link.href = dataUrl;
    link.download = `magic-mirror-snapshot-${snapshotCount}.png`;
    link.style.display = 'none';
    document.body.appendChild(link);
    link.click();
    link.remove();
  };

  const appShell = new AppShell(mountEl, {
    onSwitchView: (view) => {
      appShell.setView(view);
      atlasView?.setVisible(view === 'atlas');
      if (view === 'mirror') {
        requestAnimationFrame(() => {
          runtimeBridge?.resize();
          runtimeBridge?.ensureStreaming?.();
        });
      }
    },
    onToggleTheme: () => {
      currentTheme = currentTheme === 'daylight' ? 'chalkboard' : 'daylight';
      appShell.setTheme(currentTheme);
      runtimeBridge?.setTheme(currentTheme);
    },
    onVoiceClick: () => {
      voiceController.toggle();
    },
    onSelectListeningMode: (mode) => {
      listeningMode = mode;
      pttActive = false;
      void runtimeBridge?.setListeningMode(mode).catch(() => {
        updateStageStatusPill();
      });
      updateStageStatusPill();
    },
    onPushToTalkChange: (active) => {
      pttActive = active;
      runtimeBridge?.setPushToTalkActive(active);
    },
    onOpenDeviceSettings: async () => {
      if (!runtimeBridge) return [];
      return runtimeBridge.listDevices();
    },
    onSelectDevices: (devices) => {
      void runtimeBridge?.selectDevices(devices).catch((err) => {
        const msg = err instanceof Error ? err.message : 'Unable to switch device.';
        appShell.showToast(msg, 'warn');
      });
    },
    onToggleCamera: () => {
      void runtimeBridge?.setCamera(!cameraActive).catch(() => {
        updateStageStatusPill();
      });
    },
    onPointMode: () => {
      void runtimeBridge?.setAnchor('pointing').catch(() => {
        updateStageStatusPill();
      });
    },
    onReset3D: () => {
      void runtimeBridge?.resetVisual().catch(() => {
        updateStageStatusPill();
      });
    },
    onClear3D: () => {
      void runtimeBridge?.clearVisual().catch(() => {
        updateStageStatusPill();
      });
    },
    onSnapshot: () => {
      void takeSnapshot();
    },
    onConnectBackend: (backendUrl) => {
      const url = new URL(window.location.href);
      url.searchParams.set('backend', backendUrl);
      window.location.assign(url.toString());
    },
    onResetBackend: () => {
      const url = new URL(window.location.href);
      url.searchParams.set('backend', 'local');
      window.location.assign(url.toString());
    },
  });
  appShell.setTheme(currentTheme);

  hudPanel = new HudPanel({
    onSelectAnchor: (mode: MirrorAnchorMode) => {
      void runtimeBridge?.setAnchor(mode).catch(() => {
        updateStageStatusPill();
      });
    },
    onQuickCommand: (cmd: string) => {
      void runtimeBridge?.sendCommand(cmd).catch(() => {
        updateStageStatusPill();
      });
    },
    onToggleWebcam: () => {
      void runtimeBridge?.setCamera(!cameraActive).catch(() => {
        updateStageStatusPill();
      });
    },
    onEnterPointMode: () => {
      void runtimeBridge?.setAnchor('pointing').catch(() => {
        updateStageStatusPill();
      });
    },
  });
  appShell.mainGridEl.appendChild(hudPanel.element);

  atlasView = new AtlasView({
    onSummon: (entry: CatalogModelEntry) => {
      appShell.setView('mirror');
      atlasView?.setVisible(false);
      requestAnimationFrame(() => {
        runtimeBridge?.resize();
        runtimeBridge?.ensureStreaming?.();
        void runtimeBridge?.summonConcept(entry.name, entry.uid).catch(() => {
          updateStageStatusPill();
        });
      });
    },
  });
  appShell.getMainContainer().appendChild(atlasView.element);

  const initialVoiceStatus = voiceController.getStatus();
  appShell.setVoiceStatus(
    initialVoiceStatus.listening,
    initialVoiceStatus.supported,
    initialVoiceStatus.label,
    initialVoiceStatus.mode
  );
  updateStageStatusPill();

  const manifestPromise = fetch('./assets/manifest.json')
    .then((res) => {
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      return res.json() as Promise<AssetManifest>;
    })
    .then((manifest) => {
      const models = Array.isArray(manifest.models) ? manifest.models : [];
      loadedCatalog = models;
      atlasView?.setManifest(manifest);
      appShell.setAtlasCount(models.length);
      runtimeBridge?.setCatalog(models);
      return models;
    })
    .catch(() => [] as CatalogModelEntry[]);

  let resolvedBackendOrigin = '';
  let resolvedConfiguredOrigin: string | null = null;

  runtimeBridge = await createRuntimeBridge({
    stageEl: appShell.mirrorStageEl,
    catalog: loadedCatalog,
    theme: currentTheme,
    callbacks: {
      onBackendResolved: (resolved) => {
        resolvedBackendOrigin = resolved.origin;
        resolvedConfiguredOrigin = resolved.configuredOrigin;
      },
      onModeDetected: (mode) => {
        engineMode = mode;
        appShell.setRuntimeMode(mode);
        appShell.setBackendConnectionInfo(
          mode,
          runtimeBridge?.getBackendOrigin?.() ?? resolvedBackendOrigin,
          resolvedConfiguredOrigin
        );
        updateStageStatusPill();
      },
      onSnapshot: (snapshot) => {
        applySnapshot(snapshot);
      },
      onTranscript: (event) => {
        hudPanel?.updateTranscript(event);
      },
      onPipeline: (event) => {
        if (event.active_concept !== undefined) {
          activeConcept = event.active_concept?.trim() || null;
        } else if (event.plan.action === 'REMOVE') {
          activeConcept = null;
        } else if (event.plan.action !== 'NONE') {
          activeConcept = event.plan.concept ?? activeConcept;
        }
        hudPanel?.updateFromBackendPipeline(event);
      },
      onVision: (vision) => {
        hudPanel?.updateVisionFromBackend(
          vision,
          runtimeBridge?.getLatestSnapshot()?.hardware
        );
      },
      onHardware: (hardware) => {
        applyHardwareState(hardware);
        const latestVision = runtimeBridge?.getLatestSnapshot()?.vision;
        if (latestVision) {
          hudPanel?.updateVisionFromBackend(latestVision, hardware);
        } else {
          hudPanel?.updateVisionFromBackend(
            {
              frame_id: 0,
              left_hand_gesture: 'none',
              right_hand_gesture: 'none',
              anchor_mode: 'auto',
              anchor_locked: false,
              pointing_spot: [0.68, 0.44],
              visual_opportunity: { available: false },
            },
            hardware
          );
        }
      },
      onAudioTelemetry: (telemetry) => {
        applyAudioTelemetry(telemetry);
      },
      onConnectionChange: (isConnected) => {
        connected = isConnected;
        updateStageStatusPill();
      },
      onToast: (message, level) => {
        appShell.showToast(message, level);
      },
    },
  });

  if (loadedCatalog.length > 0) {
    runtimeBridge.setCatalog(loadedCatalog);
  } else {
    void manifestPromise;
  }

  (window as unknown as { __mirrorBridge?: MirrorRuntimeBridge }).__mirrorBridge = runtimeBridge;
  await runtimeBridge.start();

  const handleResize = () => {
    runtimeBridge?.resize();
  };
  const handleBeforeUnload = () => {
    window.removeEventListener('resize', handleResize);
    delete (window as unknown as { __mirrorBridge?: MirrorRuntimeBridge }).__mirrorBridge;
    runtimeBridge?.destroy();
    appShell.destroy();
  };

  window.addEventListener('resize', handleResize);
  window.addEventListener('beforeunload', handleBeforeUnload, { once: true });
}

if (document.readyState === 'loading') {
  document.addEventListener(
    'DOMContentLoaded',
    () => {
      void bootstrap();
    },
    { once: true }
  );
} else {
  void bootstrap();
}
