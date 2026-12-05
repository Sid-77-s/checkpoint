/// <reference types="vite/client" />
import '@fontsource/fredoka/400.css';
import '@fontsource/fredoka/600.css';
import '@fontsource/patrick-hand/400.css';
import '@fontsource/jetbrains-mono/400.css';
import './styles/doodle-theme.css';

import { MirrorClient } from './api/mirrorClient.js';
import {
  formatConceptBadgeText,
  MirrorFeed,
  type MirrorAnchorMode,
} from './mirror/mirrorFeed.js';
import { VoiceInputController } from './nlp/voiceInput.js';
import type {
  AssetManifest,
  BackendHardwareState,
  BackendStateSnapshot,
  CatalogModelEntry,
  MirrorTheme,
} from './types/mirror.js';
import { AppShell } from './ui/appShell.js';
import { AtlasView } from './ui/atlasView.js';
import { HudPanel } from './ui/hudPanel.js';

function bootstrap(): void {
  const mountEl = document.getElementById('app');
  if (!mountEl) return;

  let currentTheme: MirrorTheme =
    document.body.dataset.theme === 'chalkboard' ? 'chalkboard' : 'daylight';
  let snapshotCount = 0;
  let cameraActive = true;
  let micActive = true;
  let cameraLabel = 'Connecting to Mirror…';
  let activeConcept: string | null = null;
  let connected = false;

  let mirrorFeed: MirrorFeed | null = null;
  let hudPanel: HudPanel | null = null;
  let atlasView: AtlasView | null = null;

  const updateStageStatusPill = () => {
    if (!connected) {
      appShell.setStageStatus('Connecting to Mirror…');
      return;
    }
    const camTag = cameraActive ? cameraLabel : 'Camera Paused';
    const micTag = micActive ? 'Whisper Mic On' : 'Mic Paused';
    appShell.setStageStatus(`${camTag} · ${micTag}`);
    appShell.setCameraStatus(cameraActive);
  };

  const applyHardwareState = (hardware: BackendHardwareState) => {
    cameraActive = Boolean(hardware.camera_active);
    micActive = Boolean(hardware.mic_active);
    cameraLabel = hardware.camera_label || (cameraActive ? 'Live Camera' : 'Camera Paused');
    appShell.setCameraStatus(cameraActive);
    voiceController.setBackendState(micActive, hardware.mic_label);
    mirrorFeed?.updateFromBackend(undefined, hardware);
    updateStageStatusPill();
  };

  const applySnapshot = (snapshot: BackendStateSnapshot) => {
    connected = true;
    activeConcept = snapshot.active_concept ?? null;
    applyHardwareState(snapshot.hardware);
    mirrorFeed?.updateFromBackend(snapshot.vision, snapshot.hardware);
    mirrorFeed?.setActiveConcept(activeConcept);
    hudPanel?.updateFromBackendSnapshot(snapshot);
    updateStageStatusPill();
  };

  const voiceController = new VoiceInputController({
    onToggleRequested: (nextEnabled) => {
      void mirrorClient.setMic(nextEnabled).catch(() => {
        updateStageStatusPill();
      });
    },
    onStatusChange: (status) => {
      appShell.setVoiceStatus(status.listening, status.supported, status.label);
    },
  });

  const mirrorClient = new MirrorClient({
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
      mirrorFeed?.setActiveConcept(activeConcept);
      hudPanel?.updateFromBackendPipeline(event);
    },
    onVision: (vision) => {
      mirrorFeed?.updateFromBackend(vision, undefined);
      hudPanel?.updateVisionFromBackend(vision, mirrorClient.getLatestState()?.hardware);
    },
    onHardware: (hardware) => {
      applyHardwareState(hardware);
      const latestVision = mirrorClient.getLatestState()?.vision;
      if (latestVision) {
        hudPanel?.updateVisionFromBackend(latestVision, hardware);
      } else {
        hudPanel?.updateVisionFromBackend(
          {
            frame_id: 0,
            left_hand_gesture: 'none',
            right_hand_gesture: 'none',
            anchor_mode: mirrorFeed?.getAnchorMode() ?? 'auto',
            anchor_locked: false,
            pointing_spot: [0.68, 0.44],
            visual_opportunity: { available: false },
          },
          hardware
        );
      }
    },
    onConnectionChange: (isConnected) => {
      connected = isConnected;
      updateStageStatusPill();
    },
  });

  const takeSnapshot = async (): Promise<void> => {
    if (!mirrorFeed || !hudPanel) return;
    const rect = appShell.mirrorStageEl.getBoundingClientRect();
    const width = Math.max(640, Math.round(rect.width || 640));
    const height = Math.max(400, Math.round(rect.height || 400));

    const composite = document.createElement('canvas');
    composite.width = width;
    composite.height = height;
    const ctx = composite.getContext('2d');
    if (!ctx) return;

    await mirrorFeed.drawCompositeTo(ctx, width, height);

    const dataUrl = composite.toDataURL('image/png');
    snapshotCount += 1;
    appShell.setSnapshotCount(snapshotCount);

    const latestConcept = mirrorClient.getLatestState()?.active_concept ?? activeConcept;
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
          mirrorFeed?.resize();
          mirrorFeed?.ensureStreaming();
        });
      }
    },
    onToggleTheme: () => {
      currentTheme = currentTheme === 'daylight' ? 'chalkboard' : 'daylight';
      appShell.setTheme(currentTheme);
      mirrorFeed?.setTheme(currentTheme);
    },
    onVoiceClick: () => {
      voiceController.toggle();
    },
    onToggleCamera: () => {
      void mirrorClient.setCamera(!cameraActive).catch(() => {
        updateStageStatusPill();
      });
    },
    onPointMode: () => {
      mirrorFeed?.setAnchorMode('pointing');
      void mirrorClient.setAnchor('pointing').catch(() => {
        updateStageStatusPill();
      });
    },
    onReset3D: () => {
      void mirrorClient.resetVisual().catch(() => {
        updateStageStatusPill();
      });
    },
    onClear3D: () => {
      void mirrorClient.clearVisual().catch(() => {
        updateStageStatusPill();
      });
    },
    onSnapshot: () => {
      void takeSnapshot();
    },
  });
  appShell.setTheme(currentTheme);

  mirrorFeed = new MirrorFeed(appShell.mirrorStageEl, {
    onPointSelect: (nx, ny) => {
      void mirrorClient.setAnchor('pointing', nx, ny).catch(() => {
        updateStageStatusPill();
      });
    },
    onStatusChange: () => {
      updateStageStatusPill();
    },
  });

  hudPanel = new HudPanel({
    onSelectAnchor: (mode: MirrorAnchorMode) => {
      mirrorFeed?.setAnchorMode(mode);
      void mirrorClient.setAnchor(mode).catch(() => {
        updateStageStatusPill();
      });
    },
    onQuickCommand: (cmd: string) => {
      void mirrorClient.sendCommand(cmd).catch(() => {
        updateStageStatusPill();
      });
    },
    onToggleWebcam: () => {
      void mirrorClient.setCamera(!cameraActive).catch(() => {
        updateStageStatusPill();
      });
    },
    onEnterPointMode: () => {
      mirrorFeed?.setAnchorMode('pointing');
      void mirrorClient.setAnchor('pointing').catch(() => {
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
        mirrorFeed?.resize();
        mirrorFeed?.ensureStreaming();
        void mirrorClient.summonConcept(entry.name, entry.uid).catch(() => {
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
    initialVoiceStatus.label
  );
  updateStageStatusPill();

  mirrorClient.connect();

  fetch('./assets/manifest.json')
    .then((res) => {
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      return res.json() as Promise<AssetManifest>;
    })
    .then((manifest) => {
      const models = Array.isArray(manifest.models) ? manifest.models : [];
      atlasView?.setManifest(manifest);
      appShell.setAtlasCount(models.length);
    })
    .catch(() => {
      // Keep running even if manifest is unavailable
    });
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', bootstrap, { once: true });
} else {
  bootstrap();
}
