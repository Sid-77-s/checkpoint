import * as THREE from 'three';
import type { AnimationInfo } from '../types/mirror.js';

export type AnimationTrackState = 'running' | 'paused' | 'stopped';

export interface ActiveAnimationTrack {
  visualId: string;
  config: AnimationInfo;
  state: AnimationTrackState;
  startTimeSec: number;
  lastT: number;
  pausedT: number | null;
  accelerate: boolean;
}

const ANIM_ALIASES: Record<string, string> = {
  rotating: 'rotate',
  spinning: 'spin',
  orbiting: 'orbit',
  bouncing: 'bounce',
  pulsing: 'pulse',
  oscillating: 'oscillate',
  hovering: 'hover',
  falling: 'fall',
  swinging: 'swing',
  shaking: 'shake',
  flipping: 'flip',
  scaling: 'scale',
  moving: 'move',
  stopped: 'stop',
  paused: 'pause',
  resumed: 'resume',
};

export function normalizeAnimType(raw?: string | null): string {
  if (!raw) return 'none';
  const lower = raw.trim().toLowerCase();
  return ANIM_ALIASES[lower] ?? lower;
}

export class AnimationEngine {
  private tracks = new Map<string, ActiveAnimationTrack>();
  private basePoses = new Map<
    string,
    { pos: THREE.Vector3; rot: THREE.Euler; scale: THREE.Vector3 }
  >();

  registerBasePose(visualId: string, obj: THREE.Object3D): void {
    this.basePoses.set(visualId, {
      pos: obj.position.clone(),
      rot: obj.rotation.clone(),
      scale: obj.scale.clone(),
    });
  }

  rebase(visualId: string, obj: THREE.Object3D): void {
    this.registerBasePose(visualId, obj);
  }

  unregister(visualId: string): void {
    this.tracks.delete(visualId);
    this.basePoses.delete(visualId);
  }

  clear(): void {
    this.tracks.clear();
    this.basePoses.clear();
  }

  getTrack(visualId: string): ActiveAnimationTrack | null {
    return this.tracks.get(visualId) ?? null;
  }

  start(
    visualId: string,
    info: AnimationInfo,
    options: { accelerate?: boolean; nowSec?: number } = {}
  ): void {
    const nowSec = options.nowSec ?? performance.now() / 1000;
    const type = normalizeAnimType(info.type ?? info.state);

    if (type === 'pause') {
      this.pause(visualId);
      return;
    }
    if (type === 'resume') {
      this.resume(visualId, nowSec);
      return;
    }
    if (type === 'stop' || type === 'none') {
      this.stop(visualId);
      return;
    }

    const prev = this.tracks.get(visualId);
    const speed = Math.max(0.25, Math.min(4.0, info.speed || 1.0));
    this.tracks.set(visualId, {
      visualId,
      config: { ...info, type, speed },
      state: 'running',
      startTimeSec: prev && prev.config.type === type ? prev.startTimeSec : nowSec,
      lastT: prev?.lastT ?? 0,
      pausedT: null,
      accelerate: Boolean(options.accelerate),
    });
  }

  pause(visualId: string): void {
    const track = this.tracks.get(visualId);
    if (!track) return;
    track.state = 'paused';
    track.pausedT = track.lastT;
  }

  resume(visualId: string, nowSec = performance.now() / 1000): void {
    const track = this.tracks.get(visualId);
    if (!track) return;
    if (track.state === 'paused' && track.pausedT !== null) {
      track.startTimeSec = nowSec - track.pausedT;
    }
    track.state = 'running';
    track.pausedT = null;
  }

  stop(visualId: string, obj?: THREE.Object3D | null): void {
    const existing = this.tracks.get(visualId);
    if (existing) {
      existing.state = 'stopped';
      existing.config = { ...existing.config, type: 'stop', state: 'stopped' };
    }
    if (obj) {
      this.restoreBasePose(visualId, obj);
    }
  }

  restoreBasePose(visualId: string, obj: THREE.Object3D): void {
    const base = this.basePoses.get(visualId);
    if (!base) return;
    obj.position.copy(base.pos);
    obj.rotation.copy(base.rot);
    obj.scale.copy(base.scale);
  }

  apply(visualId: string, obj: THREE.Object3D, nowSec = performance.now() / 1000): number {
    const base = this.basePoses.get(visualId);
    if (base) {
      obj.position.copy(base.pos);
      obj.rotation.copy(base.rot);
      obj.scale.copy(base.scale);
    }

    const track = this.tracks.get(visualId);
    if (!track) {
      // Gentle default turntable showcase
      const t = nowSec * 0.55;
      obj.rotation.y += t;
      return nowSec;
    }

    if (track.state === 'stopped' || track.config.type === 'stop' || track.config.type === 'none') {
      return track.pausedT ?? 0;
    }

    let effT: number;
    if (track.state === 'paused') {
      if (track.pausedT === null) {
        track.pausedT = track.lastT;
      }
      effT = track.pausedT;
    } else {
      effT = Math.max(0, nowSec - track.startTimeSec);
      track.lastT = effT;
    }

    const cfg = track.config;
    const spd = Math.max(0.25, Math.min(4.0, cfg.speed || 1.0));
    const sgn = cfg.direction < 0 ? -1 : 1;
    const inten = Math.max(0.1, cfg.intensity || 1.0);
    const axis = (cfg.axis || 'y').toLowerCase();
    const atype = normalizeAnimType(cfg.type);

    switch (atype) {
      case 'rotate': {
        const angle = sgn * spd * 1.6 * effT;
        if (axis === 'x') obj.rotation.x += angle;
        else if (axis === 'z') obj.rotation.z += angle;
        else obj.rotation.y += angle;
        break;
      }
      case 'spin': {
        if (track.accelerate) {
          const rampS = 5.5;
          const w0 = 1.4;
          const wMax = 18.0;
          let spinPhase: number;
          if (effT <= rampS) {
            const u = effT / rampS;
            spinPhase = (w0 * effT + (wMax - w0) * rampS * (u ** 3 - 0.5 * u ** 4)) * spd * sgn;
          } else {
            const thetaRamp = w0 * rampS + (wMax - w0) * rampS * 0.5;
            spinPhase = (thetaRamp + wMax * (effT - rampS)) * spd * sgn;
          }
          obj.rotation.y += spinPhase;
          obj.rotation.x += 0.3 * Math.sin(effT * 1.4);
        } else {
          obj.rotation.y += sgn * spd * 3.1 * effT;
        }
        break;
      }
      case 'orbit': {
        const ang = sgn * spd * 1.8 * effT;
        const rad = Math.max(0.25, cfg.distance || 0.45) * inten;
        obj.position.x += rad * (Math.cos(ang) - 1);
        obj.position.z += rad * Math.sin(ang);
        obj.rotation.y += ang;
        break;
      }
      case 'bounce': {
        const dy = Math.abs(Math.sin(effT * spd * 2.5)) * 0.35 * inten;
        obj.position.y += dy;
        break;
      }
      case 'hover':
      case 'oscillate': {
        obj.position.y += Math.sin(effT * spd * 2.4) * 0.22 * inten;
        obj.rotation.z += 0.08 * inten * Math.sin(effT * spd * 1.7);
        break;
      }
      case 'fall': {
        const span = 1.1 * inten;
        const travel = (effT * spd * 0.85) % span;
        obj.position.y -= travel - span * 0.4;
        break;
      }
      case 'pulse':
      case 'scale': {
        const factor = Math.max(0.35, 1.0 + 0.24 * inten * Math.sin(effT * spd * 2.5));
        obj.scale.multiplyScalar(factor);
        break;
      }
      case 'swing': {
        obj.rotation.z += sgn * 0.48 * inten * Math.sin(effT * spd * 2.4);
        break;
      }
      case 'shake': {
        obj.position.x += 0.1 * inten * Math.sin(effT * spd * 11.3);
        obj.position.y += 0.05 * inten * Math.sin(effT * spd * 14.7);
        break;
      }
      case 'flip': {
        obj.rotation.x += sgn * spd * 2.4 * effT;
        break;
      }
      case 'move': {
        const dist = Math.max(0.2, cfg.distance || 0.4) * inten;
        obj.position.x += sgn * dist * Math.sin(effT * spd * 2.2);
        break;
      }
      default: {
        obj.rotation.y += effT * 0.55;
        break;
      }
    }

    return effT;
  }
}
