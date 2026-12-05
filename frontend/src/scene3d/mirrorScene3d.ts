import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import type {
  AnimationInfo,
  CatalogModelEntry,
  InteractionMode,
  MirrorTheme,
  SpatialInfo,
  VisualPlan,
} from '../types/mirror.js';
import { AnimationEngine, normalizeAnimType } from './animationEngine.js';
import { buildProceduralModel } from './proceduralModels.js';

const COLOR_HEX_MAP: Record<string, number> = {
  red: 0xef4444,
  blue: 0x3b82f6,
  green: 0x22c55e,
  yellow: 0xfacc15,
  black: 0x1e293b,
  white: 0xf8fafc,
  orange: 0xf97316,
  purple: 0xa855f7,
  pink: 0xec4899,
  brown: 0x92400e,
  gray: 0x64748b,
  grey: 0x64748b,
};

const COLOR_CSS_MAP: Record<string, string> = {
  red: '#ef4444',
  blue: '#3b82f6',
  green: '#22c55e',
  yellow: '#facc15',
  black: '#1e293b',
  white: '#f8fafc',
  orange: '#f97316',
  purple: '#a855f7',
  pink: '#ec4899',
  brown: '#92400e',
  gray: '#64748b',
  grey: '#64748b',
};

export function formatConceptBadgeText(concept: string): string {
  const cleaned = concept.trim();
  if (!cleaned) return 'Concept';
  return cleaned
    .split(/\s+/)
    .map((w) => w.charAt(0).toUpperCase() + w.slice(1))
    .join(' ');
}

function normalizeLookupKey(value: string): string {
  return value
    .toLowerCase()
    .replace(/[^\w\s-]/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

export class MirrorScene3D {
  private container: HTMLElement;
  readonly canvas: HTMLCanvasElement;
  private opportunityBoxEl: HTMLDivElement;
  private opportunityBadgeEl: HTMLDivElement;

  private renderer: THREE.WebGLRenderer | null = null;
  private scene: THREE.Scene | null = null;
  private camera: THREE.PerspectiveCamera | null = null;
  private controls: OrbitControls | null = null;
  private gltfLoader: GLTFLoader | null = null;
  private fallbackCtx: CanvasRenderingContext2D | null = null;
  private isWebGL = false;

  private catalog: CatalogModelEntry[] = [];
  private exactCatalog = new Map<string, CatalogModelEntry>();
  private aliasCatalog = new Map<string, CatalogModelEntry>();

  private animationEngine = new AnimationEngine();
  private activeObjectWrapper: THREE.Group | null = null;
  private internalAnimFn: ((t: number) => void) | null = null;

  private loadSeq = 0;
  private activeVisualId: string | null = null;
  private activeConcept: string | null = null;
  private activeColor: string | null = null;
  private activeSpatial: SpatialInfo | null = null;
  private activeAnimation: AnimationInfo | null = null;
  private activeIsSteelBall = false;
  private theme: MirrorTheme = 'daylight';
  private interactionMode: InteractionMode = 'interact3d';

  private cssWidth = 640;
  private cssHeight = 400;
  private rafId: number | null = null;
  private resizeObserver: ResizeObserver | null = null;
  private startPerfMs = performance.now();

  private onPointingSpotSelected?: (nx: number, ny: number) => void;
  private pointerDownPos: { x: number; y: number } | null = null;

  constructor(
    container: HTMLElement,
    options: {
      catalog?: CatalogModelEntry[];
      onPointingSpotSelected?: (nx: number, ny: number) => void;
    } = {}
  ) {
    this.container = container;
    this.onPointingSpotSelected = options.onPointingSpotSelected;

    this.canvas = document.createElement('canvas');
    this.canvas.className = 'mirror-3d-canvas';
    this.canvas.setAttribute('aria-label', '3D Concept Viewport');
    this.canvas.style.pointerEvents = 'auto';

    // Visual Opportunity dashed bounding box & concept badge (matching integration_live_demo.py)
    this.opportunityBoxEl = document.createElement('div');
    this.opportunityBoxEl.className = 'opportunity-box is-hidden';
    this.opportunityBoxEl.setAttribute('aria-hidden', 'true');

    this.opportunityBadgeEl = document.createElement('div');
    this.opportunityBadgeEl.className = 'opportunity-badge';
    this.opportunityBadgeEl.setAttribute('data-testid', 'opportunity-badge');
    this.opportunityBadgeEl.textContent = '';

    this.opportunityBoxEl.appendChild(this.opportunityBadgeEl);
    this.container.appendChild(this.canvas);
    this.container.appendChild(this.opportunityBoxEl);

    if (options.catalog) {
      this.setCatalog(options.catalog);
    }

    this.initRenderer();
    this.bindStagePointerEvents();
    this.resize();

    if (typeof ResizeObserver !== 'undefined') {
      this.resizeObserver = new ResizeObserver(() => this.resize());
      this.resizeObserver.observe(this.container);
    }

    this.startLoop();
  }

  private initRenderer(): void {
    const glOpts: WebGLContextAttributes = {
      alpha: true,
      antialias: true,
      preserveDrawingBuffer: true,
    };

    let gl: WebGLRenderingContext | WebGL2RenderingContext | null = null;
    try {
      gl =
        (this.canvas.getContext('webgl2', glOpts) as WebGL2RenderingContext | null) ||
        (this.canvas.getContext('webgl', glOpts) as WebGLRenderingContext | null);
    } catch {
      gl = null;
    }

    if (gl) {
      try {
        this.renderer = new THREE.WebGLRenderer({
          canvas: this.canvas,
          context: gl,
          alpha: true,
          antialias: true,
          preserveDrawingBuffer: true,
        });
        this.renderer.setClearColor(0x000000, 0);
        this.renderer.outputColorSpace = THREE.SRGBColorSpace;
        this.isWebGL = true;

        this.scene = new THREE.Scene();
        this.camera = new THREE.PerspectiveCamera(42, 16 / 10, 0.1, 100);
        this.camera.position.set(0, 0.35, 4.6);

        // Key + Rim + Ambient lighting
        const ambient = new THREE.AmbientLight(0xffffff, 1.05);
        const keyLight = new THREE.DirectionalLight(0xfffbeb, 1.65);
        keyLight.position.set(3.2, 4.5, 4.2);
        const rimLight = new THREE.DirectionalLight(0x7dd3fc, 0.95);
        rimLight.position.set(-3.5, 2.2, -3.0);
        const fillLight = new THREE.HemisphereLight(0xf8fafc, 0x334155, 0.55);
        this.scene.add(ambient, keyLight, rimLight, fillLight);

        this.controls = new OrbitControls(this.camera, this.canvas);
        this.controls.enableDamping = true;
        this.controls.dampingFactor = 0.08;
        this.controls.enablePan = false;
        this.controls.minDistance = 2.2;
        this.controls.maxDistance = 8.5;
        this.controls.enabled = this.interactionMode === 'interact3d';

        this.gltfLoader = new GLTFLoader();
        return;
      } catch {
        this.renderer = null;
        this.isWebGL = false;
      }
    }

    // 2D Canvas Isometric/Sketch Fallback when WebGL is unavailable (zero console errors)
    this.isWebGL = false;
    this.fallbackCtx = this.canvas.getContext('2d');
  }

  private bindStagePointerEvents(): void {
    this.canvas.addEventListener('pointerdown', (ev) => {
      this.pointerDownPos = { x: ev.clientX, y: ev.clientY };
    });
    this.canvas.addEventListener('pointerup', (ev) => {
      if (this.interactionMode !== 'interact3d' || !this.pointerDownPos) return;
      const dx = ev.clientX - this.pointerDownPos.x;
      const dy = ev.clientY - this.pointerDownPos.y;
      this.pointerDownPos = null;
      // Treat short click (not orbit drag) as pointing target reposition
      if (Math.hypot(dx, dy) < 6 && this.onPointingSpotSelected) {
        const rect = this.canvas.getBoundingClientRect();
        if (rect.width > 0 && rect.height > 0) {
          const nx = (ev.clientX - rect.left) / rect.width;
          const ny = (ev.clientY - rect.top) / rect.height;
          this.onPointingSpotSelected(nx, ny);
        }
      }
    });
  }

  setCatalog(catalog: CatalogModelEntry[]): void {
    this.catalog = catalog;
    this.exactCatalog.clear();
    this.aliasCatalog.clear();
    for (const entry of catalog) {
      const k = normalizeLookupKey(entry.name);
      if (k) this.exactCatalog.set(k, entry);
      for (const alias of entry.aliases ?? []) {
        const ak = normalizeLookupKey(alias);
        if (ak && !this.aliasCatalog.has(ak)) {
          this.aliasCatalog.set(ak, entry);
        }
      }
    }
  }

  setTheme(theme: MirrorTheme): void {
    this.theme = theme;
  }

  setInteractionMode(mode: InteractionMode): void {
    this.interactionMode = mode;
    this.canvas.style.pointerEvents = mode === 'interact3d' ? 'auto' : 'none';
    if (this.controls) {
      this.controls.enabled = mode === 'interact3d';
    }
  }

  resetView(): void {
    if (this.camera) {
      this.camera.position.set(0, 0.3, 4.4);
      this.camera.lookAt(0, 0, 0);
    }
    if (this.controls) {
      this.controls.reset();
    }
  }

  isUsingWebGL(): boolean {
    return this.isWebGL;
  }

  getActiveVisualState(): {
    visualId: string | null;
    concept: string | null;
    color: string | null;
    animation: AnimationInfo | null;
  } {
    return {
      visualId: this.activeVisualId,
      concept: this.activeConcept,
      color: this.activeColor,
      animation: this.activeAnimation,
    };
  }

  applyVisualPlan(plan: VisualPlan): void {
    if (!plan || plan.action === 'NONE') return;

    if (plan.action === 'REMOVE') {
      this.clearActiveVisual();
      return;
    }

    const colorProp = plan.semantic_state?.properties.find((p) => p.startsWith('color:'));
    const nextColor = colorProp ? colorProp.split(':')[1].toLowerCase() : null;

    if (plan.action === 'CREATE') {
      const visualId = plan.visual_id ?? `vis_${Date.now()}`;
      const concept = (plan.concept ?? 'concept').trim();
      this.activeVisualId = visualId;
      this.activeConcept = concept;
      this.activeColor = nextColor;
      this.activeSpatial = plan.spatial ?? null;
      this.activeAnimation = plan.animation ?? null;
      this.activeIsSteelBall = concept.toLowerCase().includes('steel ball');

      this.updateOpportunityOverlay();
      this.loadConceptModel(visualId, concept);
      return;
    }

    // UPDATE / MOVE / ANIMATE preserve existing visual
    if (plan.visual_id) {
      this.activeVisualId = plan.visual_id;
    }
    if (plan.concept && plan.concept !== 'unknown') {
      this.activeConcept = plan.concept;
    }
    if (nextColor) {
      this.activeColor = nextColor;
      if (this.activeObjectWrapper) {
        this.applyColorTint(this.activeObjectWrapper, nextColor);
      }
    }
    if (plan.spatial) {
      this.activeSpatial = plan.spatial;
      this.updateOpportunityOverlay();
      this.applySpatialTransform();
    }
    if (plan.action === 'ANIMATE' && plan.animation && this.activeVisualId) {
      this.activeAnimation = plan.animation;
      this.applyAnimationConfig(this.activeVisualId, plan.animation);
    } else if (plan.animation && this.activeVisualId) {
      this.activeAnimation = plan.animation;
    }
  }

  clearActiveVisual(): void {
    this.loadSeq += 1;
    if (this.activeVisualId) {
      this.animationEngine.unregister(this.activeVisualId);
    }
    this.clearCurrentObject();
    this.activeVisualId = null;
    this.activeConcept = null;
    this.activeColor = null;
    this.activeSpatial = null;
    this.activeAnimation = null;
    this.activeIsSteelBall = false;
    this.opportunityBoxEl.classList.add('is-hidden');
    this.opportunityBadgeEl.textContent = '';
  }

  private clearCurrentObject(): void {
    this.internalAnimFn = null;
    if (this.activeObjectWrapper && this.scene) {
      this.scene.remove(this.activeObjectWrapper);
      this.disposeObject3D(this.activeObjectWrapper);
    }
    this.activeObjectWrapper = null;
  }

  private disposeObject3D(root: THREE.Object3D): void {
    root.traverse((obj) => {
      const mesh = obj as THREE.Mesh;
      if (mesh.geometry) {
        mesh.geometry.dispose();
      }
      if (mesh.material) {
        if (Array.isArray(mesh.material)) {
          mesh.material.forEach((m) => m.dispose());
        } else {
          mesh.material.dispose();
        }
      }
    });
  }

  private resolveCatalogEntry(concept: string): CatalogModelEntry | null {
    const key = normalizeLookupKey(concept);
    if (!key) return null;
    const direct = this.exactCatalog.get(key) ?? this.aliasCatalog.get(key);
    if (direct) return direct;

    // Fallback check against catalog entries
    for (const entry of this.catalog) {
      const ek = normalizeLookupKey(entry.name);
      if (ek === key) return entry;
      if (entry.aliases.some((a) => normalizeLookupKey(a) === key)) return entry;
    }
    return null;
  }

  private loadConceptModel(visualId: string, concept: string): void {
    const seq = ++this.loadSeq;
    this.clearCurrentObject();

    // If 2D fallback mode, we don't load Three.js GLB meshes; 2D renderer draws directly from activeConcept/activeColor/activeAnimation
    if (!this.isWebGL || !this.scene) {
      if (this.activeAnimation) {
        this.applyAnimationConfig(visualId, this.activeAnimation);
      }
      return;
    }

    const catalogEntry = this.resolveCatalogEntry(concept);
    if (catalogEntry && this.gltfLoader) {
      const url = `./assets/models/${catalogEntry.file}`;
      this.gltfLoader.load(
        url,
        (gltf) => {
          // Race condition guard: discard stale loads
          if (seq !== this.loadSeq || visualId !== this.activeVisualId) {
            this.disposeObject3D(gltf.scene);
            return;
          }
          this.mountNormalizedModel(visualId, gltf.scene, false, null);
        },
        undefined,
        () => {
          if (seq !== this.loadSeq || visualId !== this.activeVisualId) return;
          const proc = buildProceduralModel(concept);
          this.mountNormalizedModel(visualId, proc.group, proc.isSteelBall, proc.updateInternalAnimation ?? null);
        }
      );
      return;
    }

    const proc = buildProceduralModel(concept);
    this.mountNormalizedModel(visualId, proc.group, proc.isSteelBall, proc.updateInternalAnimation ?? null);
  }

  private mountNormalizedModel(
    visualId: string,
    rawModel: THREE.Object3D,
    isSteelBall: boolean,
    internalAnim: ((t: number) => void) | null
  ): void {
    if (!this.scene) return;
    this.clearCurrentObject();

    // Normalize bounding box to target size (~1.55 world units)
    const box = new THREE.Box3().setFromObject(rawModel);
    const size = new THREE.Vector3();
    const center = new THREE.Vector3();
    box.getSize(size);
    box.getCenter(center);

    const maxDim = Math.max(size.x, size.y, size.z, 0.001);
    const targetSize = 1.45;
    const scale = targetSize / maxDim;

    const pivot = new THREE.Group();
    rawModel.position.sub(center);
    pivot.add(rawModel);
    pivot.scale.setScalar(scale);

    const wrapper = new THREE.Group();
    wrapper.name = `visual:${visualId}`;
    wrapper.add(pivot);

    this.activeIsSteelBall = this.activeIsSteelBall || isSteelBall;
    this.internalAnimFn = internalAnim;
    this.activeObjectWrapper = wrapper;
    this.scene.add(wrapper);

    // Reconcile pending spatial position, color tint, and animation received while loading
    this.applySpatialTransform();
    if (this.activeColor) {
      this.applyColorTint(wrapper, this.activeColor);
    }
    if (this.activeAnimation) {
      this.applyAnimationConfig(visualId, this.activeAnimation);
    }
  }

  private getAnchorNormalizedPos(): [number, number] {
    const pos = this.activeSpatial?.position;
    if (pos && pos.length >= 2) {
      return [
        Math.max(0.18, Math.min(0.82, pos[0])),
        Math.max(0.22, Math.min(0.78, pos[1])),
      ];
    }
    return [0.5, 0.48];
  }

  private normalizedToWorld(nx: number, ny: number): THREE.Vector3 {
    const aspect = this.cssWidth / Math.max(1, this.cssHeight);
    const fovRad = THREE.MathUtils.degToRad(42);
    const dist = 4.6;
    const halfH = Math.tan(fovRad / 2) * dist;
    const halfW = halfH * aspect;
    const wx = (nx - 0.5) * 2 * halfW * 0.78;
    const wy = (0.5 - ny) * 2 * halfH * 0.72 + 0.15;
    return new THREE.Vector3(wx, wy, 0);
  }

  private applySpatialTransform(): void {
    const [nx, ny] = this.getAnchorNormalizedPos();
    const worldPos = this.normalizedToWorld(nx, ny);
    const s = this.activeSpatial?.scale ?? 1.0;

    if (this.activeObjectWrapper && this.activeVisualId) {
      this.activeObjectWrapper.position.copy(worldPos);
      this.activeObjectWrapper.scale.setScalar(Math.max(0.4, Math.min(2.0, s)));
      this.animationEngine.registerBasePose(this.activeVisualId, this.activeObjectWrapper);
    }
    if (this.controls) {
      this.controls.target.copy(worldPos);
      this.controls.update();
    }
  }

  private applyColorTint(root: THREE.Object3D, colorName: string): void {
    const hex = COLOR_HEX_MAP[colorName.toLowerCase()];
    if (hex === undefined) return;
    const targetColor = new THREE.Color(hex);

    root.traverse((obj) => {
      const mesh = obj as THREE.Mesh;
      if (!mesh.isMesh || !mesh.material) return;
      const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
      const cloned = mats.map((m) => {
        const copy = m.clone();
        const std = copy as THREE.MeshStandardMaterial;
        if (std.color) {
          std.color.lerp(targetColor, 0.85);
        }
        return copy;
      });
      mesh.material = Array.isArray(mesh.material) ? cloned : cloned[0];
    });
  }

  private applyAnimationConfig(visualId: string, anim: AnimationInfo): void {
    const normType = normalizeAnimType(anim.type ?? anim.state);
    if (normType === 'pause') {
      this.animationEngine.pause(visualId);
      return;
    }
    if (normType === 'resume') {
      this.animationEngine.resume(visualId);
      return;
    }
    if (normType === 'stop') {
      this.animationEngine.stop(visualId, this.activeObjectWrapper);
      return;
    }
    this.animationEngine.start(visualId, anim, {
      accelerate: this.activeIsSteelBall && normType === 'spin',
    });
  }

  private getOpportunityBoxRect(): { x: number; y: number; w: number; h: number } {
    const [nx, ny] = this.getAnchorNormalizedPos();
    const boxW = Math.round(Math.min(250, Math.max(138, this.cssWidth * 0.34)));
    const boxH = Math.round(Math.min(220, Math.max(122, this.cssHeight * 0.44)));
    const x = Math.round(Math.max(10, Math.min(this.cssWidth - boxW - 10, nx * this.cssWidth - boxW / 2)));
    const y = Math.round(Math.max(30, Math.min(this.cssHeight - boxH - 10, ny * this.cssHeight - boxH / 2)));
    return { x, y, w: boxW, h: boxH };
  }

  private updateOpportunityOverlay(): void {
    if (!this.activeConcept) {
      this.opportunityBoxEl.classList.add('is-hidden');
      this.opportunityBadgeEl.textContent = '';
      return;
    }

    const { x, y, w, h } = this.getOpportunityBoxRect();
    this.opportunityBoxEl.classList.remove('is-hidden');
    this.opportunityBoxEl.style.left = `${x}px`;
    this.opportunityBoxEl.style.top = `${y}px`;
    this.opportunityBoxEl.style.width = `${w}px`;
    this.opportunityBoxEl.style.height = `${h}px`;

    this.opportunityBadgeEl.textContent = formatConceptBadgeText(this.activeConcept);
  }

  resize(): void {
    const rect = this.container.getBoundingClientRect();
    const w = Math.max(240, Math.round(rect.width || 640));
    const h = Math.max(180, Math.round(rect.height || 400));
    const dpr = Math.min(2, window.devicePixelRatio || 1);

    this.cssWidth = w;
    this.cssHeight = h;

    if (this.isWebGL && this.renderer && this.camera) {
      this.renderer.setPixelRatio(dpr);
      this.renderer.setSize(w, h, false);
      this.camera.aspect = w / h;
      this.camera.updateProjectionMatrix();
      this.applySpatialTransform();
    } else if (this.fallbackCtx) {
      this.canvas.width = Math.round(w * dpr);
      this.canvas.height = Math.round(h * dpr);
      this.fallbackCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }

    this.updateOpportunityOverlay();
  }

  drawCompositeTo(targetCtx: CanvasRenderingContext2D, width: number, height: number): void {
    if (this.isWebGL && this.renderer && this.scene && this.camera) {
      this.renderer.render(this.scene, this.camera);
    }
    targetCtx.drawImage(this.canvas, 0, 0, width, height);

    // Draw dashed Visual Opportunity box + badge onto snapshot composite
    if (this.activeConcept) {
      const { x, y, w, h } = this.getOpportunityBoxRect();
      const sx = (x / Math.max(1, this.cssWidth)) * width;
      const sy = (y / Math.max(1, this.cssHeight)) * height;
      const sw = (w / Math.max(1, this.cssWidth)) * width;
      const sh = (h / Math.max(1, this.cssHeight)) * height;

      targetCtx.save();
      targetCtx.setLineDash([10, 6]);
      targetCtx.strokeStyle = this.theme === 'chalkboard' ? '#fde047' : '#f59e0b';
      targetCtx.lineWidth = 2.5;
      targetCtx.strokeRect(sx, sy, sw, sh);

      const label = formatConceptBadgeText(this.activeConcept);
      targetCtx.font = '600 13px "Patrick Hand", sans-serif';
      const tw = targetCtx.measureText(label).width;
      const bx = sx + 4;
      const by = Math.max(4, sy - 24);
      targetCtx.fillStyle = '#1e1b2e';
      targetCtx.fillRect(bx, by, tw + 14, 22);
      targetCtx.strokeStyle = '#f59e0b';
      targetCtx.setLineDash([]);
      targetCtx.lineWidth = 1.5;
      targetCtx.strokeRect(bx, by, tw + 14, 22);
      targetCtx.fillStyle = '#fde047';
      targetCtx.fillText(label, bx + 7, by + 15);
      targetCtx.restore();
    }
  }

  private startLoop(): void {
    const tick = () => {
      const nowSec = (performance.now() - this.startPerfMs) / 1000;
      if (this.isWebGL && this.renderer && this.scene && this.camera) {
        if (this.activeObjectWrapper && this.activeVisualId) {
          const track = this.animationEngine.getTrack(this.activeVisualId);
          const animT = this.animationEngine.apply(this.activeVisualId, this.activeObjectWrapper, nowSec);
          if (this.internalAnimFn && (!track || track.state === 'running')) {
            this.internalAnimFn(track ? animT : nowSec);
          }
        }
        this.controls?.update();
        this.renderer.render(this.scene, this.camera);
      } else if (this.fallbackCtx) {
        this.render2DFallback(nowSec);
      }
      this.rafId = requestAnimationFrame(tick);
    };
    this.rafId = requestAnimationFrame(tick);
  }

  private render2DFallback(nowSec: number): void {
    const ctx = this.fallbackCtx;
    if (!ctx) return;
    ctx.clearRect(0, 0, this.cssWidth, this.cssHeight);
    if (!this.activeConcept) return;

    const { x, y, w, h } = this.getOpportunityBoxRect();
    const cx = x + w / 2;
    const cy = y + h / 2;
    const baseColor =
      (this.activeColor && COLOR_CSS_MAP[this.activeColor]) ||
      (this.activeIsSteelBall ? '#22c55e' : this.theme === 'chalkboard' ? '#38bdf8' : '#2563eb');
    const ink = this.theme === 'chalkboard' ? '#f8f5eb' : '#1e1b2e';

    // Compute animation transform for 2D isometric fallback
    const track = this.activeVisualId ? this.animationEngine.getTrack(this.activeVisualId) : null;
    let t = nowSec;
    let animType = 'rotate';
    let speed = 1;
    if (track) {
      if (track.state === 'stopped') {
        t = 0;
        animType = 'stop';
      } else if (track.state === 'paused') {
        t = track.pausedT ?? track.lastT;
        animType = normalizeAnimType(track.config.type);
        speed = track.config.speed || 1;
      } else {
        t = Math.max(0, nowSec - track.startTimeSec);
        track.lastT = t;
        animType = normalizeAnimType(track.config.type);
        speed = track.config.speed || 1;
      }
    }

    let dx = 0;
    let dy = 0;
    let rot = t * 0.7;
    let scl = 1;
    if (animType === 'spin') rot = t * speed * (this.activeIsSteelBall ? 4.5 : 2.6);
    else if (animType === 'rotate') rot = t * speed * 1.5;
    else if (animType === 'bounce') dy = -Math.abs(Math.sin(t * speed * 2.5)) * 22;
    else if (animType === 'hover' || animType === 'oscillate') dy = Math.sin(t * speed * 2.4) * 14;
    else if (animType === 'pulse' || animType === 'scale') scl = 1 + 0.2 * Math.sin(t * speed * 2.5);
    else if (animType === 'swing') rot = Math.sin(t * speed * 2.4) * 0.45;
    else if (animType === 'shake') {
      dx = Math.sin(t * speed * 11.3) * 8;
      dy = Math.sin(t * speed * 14.7) * 4;
    } else if (animType === 'orbit') {
      dx = Math.cos(t * speed * 1.8) * 26;
      dy = Math.sin(t * speed * 1.8) * 12;
    } else if (animType === 'stop') {
      rot = 0;
    }

    const r = Math.min(w, h) * 0.27 * scl;
    const conceptLower = this.activeConcept.toLowerCase();

    ctx.save();
    ctx.translate(cx + dx, cy + dy);
    ctx.strokeStyle = ink;
    ctx.lineWidth = 2.2;
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';

    if (conceptLower.includes('atom')) {
      ctx.fillStyle = '#ef4444';
      ctx.beginPath();
      ctx.arc(0, 0, r * 0.24, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      for (let i = 0; i < 3; i += 1) {
        ctx.save();
        ctx.rotate((i * Math.PI) / 3 + rot * 0.25);
        ctx.strokeStyle = baseColor;
        ctx.beginPath();
        ctx.ellipse(0, 0, r, r * 0.36, 0, 0, Math.PI * 2);
        ctx.stroke();
        const ex = r * Math.cos(t * 2.6 + i * 2);
        const ey = r * 0.36 * Math.sin(t * 2.6 + i * 2);
        ctx.fillStyle = '#fde047';
        ctx.beginPath();
        ctx.arc(ex, ey, 5, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
        ctx.restore();
      }
    } else if (conceptLower.includes('water') || conceptLower.includes('h2o') || conceptLower.includes('molecule')) {
      ctx.rotate(Math.sin(rot * 0.6) * 0.35);
      ctx.strokeStyle = ink;
      ctx.lineWidth = 4;
      ctx.beginPath();
      ctx.moveTo(0, -r * 0.2);
      ctx.lineTo(-r * 0.68, r * 0.45);
      ctx.moveTo(0, -r * 0.2);
      ctx.lineTo(r * 0.68, r * 0.45);
      ctx.stroke();

      ctx.lineWidth = 2;
      ctx.fillStyle = this.activeColor ? baseColor : '#ef4444';
      ctx.beginPath();
      ctx.arc(0, -r * 0.2, r * 0.36, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = '#f8fafc';
      for (const hx of [-r * 0.68, r * 0.68]) {
        ctx.beginPath();
        ctx.arc(hx, r * 0.45, r * 0.22, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      }
    } else if (conceptLower.includes('saturn') || conceptLower.includes('solar')) {
      ctx.fillStyle = this.activeColor ? baseColor : '#f59e0b';
      ctx.beginPath();
      ctx.arc(0, 0, r * 0.52, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      ctx.save();
      ctx.rotate(-0.35 + Math.sin(rot * 0.5) * 0.15);
      ctx.strokeStyle = '#fde68a';
      ctx.lineWidth = 4;
      ctx.beginPath();
      ctx.ellipse(0, 0, r * 1.15, r * 0.32, 0, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    } else if (this.activeIsSteelBall) {
      ctx.fillStyle = this.activeColor ? baseColor : '#22c55e';
      ctx.beginPath();
      ctx.arc(0, 0, r * 0.72, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.save();
      ctx.rotate(rot);
      ctx.strokeStyle = '#14532d';
      ctx.beginPath();
      ctx.ellipse(0, 0, r * 0.72, r * 0.24, 0, 0, Math.PI * 2);
      ctx.ellipse(0, 0, r * 0.24, r * 0.72, 0, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    } else {
      // Isometric wireframe + shaded polyhedron sketch
      ctx.rotate(rot * 0.6);
      const pts: Array<[number, number]> = [];
      for (let i = 0; i < 6; i += 1) {
        const a = (i / 6) * Math.PI * 2;
        pts.push([Math.cos(a) * r * 0.78, Math.sin(a) * r * 0.78]);
      }
      ctx.fillStyle = baseColor;
      ctx.globalAlpha = 0.85;
      ctx.beginPath();
      pts.forEach(([px, py], i) => (i === 0 ? ctx.moveTo(px, py) : ctx.lineTo(px, py)));
      ctx.closePath();
      ctx.fill();
      ctx.globalAlpha = 1;
      ctx.stroke();

      // Inner isometric facets
      ctx.beginPath();
      for (let i = 0; i < 6; i += 2) {
        ctx.moveTo(0, 0);
        ctx.lineTo(pts[i][0], pts[i][1]);
      }
      ctx.stroke();
    }

    ctx.restore();
  }

  destroy(): void {
    if (this.rafId !== null) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
    this.resizeObserver?.disconnect();
    this.clearCurrentObject();
    this.controls?.dispose();
    this.renderer?.dispose();
    this.canvas.remove();
    this.opportunityBoxEl.remove();
  }
}
