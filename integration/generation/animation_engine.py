"""
integration/generation/animation_engine.py — Animation Engine for 3D Representations.
"""
from __future__ import annotations

import math
import threading
import time
from enum import Enum
from typing import Any, Callable, Dict, Optional, Tuple, Union

import numpy as np

from integration.generation.model3d import Model3D, ModelNode3D


class AnimationType(str, Enum):
    NONE = "none"
    ROTATE = "rotate"
    SPIN = "spin"
    ORBIT = "orbit"
    BOUNCE = "bounce"
    PULSE = "pulse"
    OSCILLATE = "oscillate"
    HOVER = "hover"
    FALL = "fall"
    SWING = "swing"
    SHAKE = "shake"
    FLIP = "flip"
    SCALE = "scale"
    MOVE = "move"
    STOP = "stop"
    CUSTOM = "custom"

    @classmethod
    def _missing_(cls, value: object) -> Optional["AnimationType"]:
        if isinstance(value, str):
            norm = value.strip().lower()
            aliases = {
                "rotating": "rotate",
                "spinning": "spin",
                "orbiting": "orbit",
                "bouncing": "bounce",
                "pulsing": "pulse",
                "oscillating": "oscillate",
                "hovering": "hover",
                "falling": "fall",
                "swinging": "swing",
                "shaking": "shake",
                "flipping": "flip",
                "scaling": "scale",
                "moving": "move",
                "stopped": "stop",
            }
            norm = aliases.get(norm, norm)
            for member in cls:
                if member.value == norm:
                    return member
        return None


def _coerce_axis(axis: Any) -> Tuple[float, float, float]:
    if axis is None:
        return (0.0, 1.0, 0.0)
    if isinstance(axis, str):
        a = axis.strip().lower()
        if a in ("x", "+x"):
            return (1.0, 0.0, 0.0)
        if a == "-x":
            return (-1.0, 0.0, 0.0)
        if a in ("y", "+y", "up", "vertical"):
            return (0.0, 1.0, 0.0)
        if a == "-y":
            return (0.0, -1.0, 0.0)
        if a in ("z", "+z", "depth"):
            return (0.0, 0.0, 1.0)
        if a == "-z":
            return (0.0, 0.0, -1.0)
        return (0.0, 1.0, 0.0)
    if isinstance(axis, (list, tuple, np.ndarray)) and len(axis) >= 3:
        vec = np.array([float(axis[0]), float(axis[1]), float(axis[2])], dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        if norm > 1e-6:
            vec = vec / norm
            return (float(vec[0]), float(vec[1]), float(vec[2]))
    return (0.0, 1.0, 0.0)


def _coerce_direction(direction: Any) -> float:
    if direction is None:
        return 1.0
    if isinstance(direction, (int, float)):
        return -1.0 if float(direction) < 0.0 else 1.0
    if isinstance(direction, str):
        d = direction.strip().lower()
        if d in ("-1", "ccw", "counterclockwise", "anticlockwise", "left", "down", "reverse", "backward"):
            return -1.0
    return 1.0


class AnimationConfig:
    """Configuration for animated 3D behaviors."""

    def __init__(
        self,
        animation_type: Union[AnimationType, str, None] = None,
        *,
        type: Union[AnimationType, str, None] = None,  # noqa: A002 — contract alias
        speed: Optional[float] = 1.0,
        axis: Any = (0.0, 1.0, 0.0),
        amplitude: Optional[float] = 1.0,
        frequency: Optional[float] = 1.0,
        duration: Optional[float] = 0.0,
        loop: Optional[bool] = True,
        parameters: Optional[Dict[str, Any]] = None,
        direction: Any = 1.0,
        intensity: Optional[float] = 1.0,
        transition_seconds: Optional[float] = 0.0,
        distance: Optional[float] = 0.35,
        target_node: Optional[str] = None,
        pivot_node: Optional[str] = None,
        accelerate: bool = False,
    ) -> None:
        chosen = type if type is not None else (animation_type if animation_type is not None else AnimationType.NONE)
        self.animation_type: AnimationType = (
            chosen if isinstance(chosen, AnimationType) else AnimationType(str(chosen))
        )
        self.speed: float = float(speed) if speed is not None else 1.0
        self.axis: Tuple[float, float, float] = _coerce_axis(axis)
        self.amplitude: float = float(amplitude) if amplitude is not None else 1.0
        self.frequency: float = float(frequency) if frequency is not None else 1.0
        self.duration: float = float(duration) if duration is not None else 0.0
        self.loop: bool = bool(loop) if loop is not None else True
        self.parameters: Dict[str, Any] = dict(parameters) if parameters else {}
        self.direction: float = _coerce_direction(direction)
        self.intensity: float = float(intensity) if intensity is not None else 1.0
        self.transition_seconds: float = float(transition_seconds) if transition_seconds is not None else 0.0
        self.distance: float = float(distance) if distance is not None else 0.35
        self.target_node: Optional[str] = target_node
        self.pivot_node: Optional[str] = pivot_node
        self.accelerate: bool = bool(accelerate)

    @property
    def type(self) -> AnimationType:
        return self.animation_type


class AnimationEngine:
    """Manages active animation tracks and time-varying transforms for Model3D instances."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._visuals: Dict[str, Model3D] = {}
        self._base_poses: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._base_anim_fns: Dict[str, Optional[Callable[[Model3D, float], None]]] = {}
        self._active_tracks: Dict[str, Dict[str, Any]] = {}
        self._diagnostic_sink: Optional[Callable[[Dict[str, Any]], None]] = None

    def _emit(self, stage: str, **fields: Any) -> None:
        sink = self._diagnostic_sink
        if sink is not None:
            try:
                payload = {"stage": stage, **fields}
                sink(payload)
            except Exception:
                pass

    def register(self, visual_id: str, model: Model3D) -> None:
        with self._lock:
            existing = self._visuals.get(visual_id)
            self._visuals[visual_id] = model
            if existing is not model or visual_id not in self._base_poses:
                self._base_poses[visual_id] = (
                    model.root.position.copy(),
                    model.root.rotation.copy(),
                    model.root.scale.copy(),
                )
                curr_fn = model.animation_fn
                if not getattr(curr_fn, "_is_animation_engine_wrapper", False):
                    self._base_anim_fns[visual_id] = curr_fn

    def unregister(self, visual_id: str) -> None:
        with self._lock:
            model = self._visuals.pop(visual_id, None)
            base_pose = self._base_poses.pop(visual_id, None)
            base_fn = self._base_anim_fns.pop(visual_id, None)
            self._active_tracks.pop(visual_id, None)
            if model is not None:
                with model._lock:
                    if base_pose is not None:
                        model.root.position[:] = base_pose[0]
                        model.root.rotation[:] = base_pose[1]
                        model.root.scale[:] = base_pose[2]
                    model.animation_fn = base_fn

    def rebase(self, visual_id: str) -> None:
        """Captures updated root TRS (after MOVE/UPDATE) as the new animation baseline."""
        with self._lock:
            model = self._visuals.get(visual_id)
            if model is not None:
                self._base_poses[visual_id] = (
                    model.root.position.copy(),
                    model.root.rotation.copy(),
                    model.root.scale.copy(),
                )

    def _resolve_target_node(self, model: Model3D, config: AnimationConfig) -> ModelNode3D:
        if config.target_node and config.target_node != "root":
            found = model.find_node(config.target_node)
            if found is not None:
                return found
        return model.root

    def start(
        self,
        visual_id: str,
        config: AnimationConfig,
        model_3d: Optional[Model3D] = None,
        request_id: Optional[str] = None,
    ) -> str:
        with self._lock:
            if model_3d is not None:
                self.register(visual_id, model_3d)
            model = self._visuals.get(visual_id)
            track_id = f"track_{visual_id}_{int(time.time() * 1000)}"

            if config.animation_type in (AnimationType.STOP, AnimationType.NONE):
                self._restore_base_pose(visual_id)
                self._active_tracks[visual_id] = {
                    "track_id": track_id,
                    "config": config,
                    "request_id": request_id,
                    "state": "stopped",
                    "start_time": time.monotonic(),
                    "last_t": 0.0,
                    "paused_t": 0.0,
                }
                if model is not None:
                    self._bind_wrapper(visual_id, model)
                self._emit("animation_stopped", visual_id=visual_id, track_id=track_id, request_id=request_id)
                return track_id

            self._active_tracks[visual_id] = {
                "track_id": track_id,
                "config": config,
                "request_id": request_id,
                "state": "running",
                "start_time": time.monotonic(),
                "last_t": 0.0,
                "paused_t": None,
            }
            if model is not None:
                self._bind_wrapper(visual_id, model)
            self._emit(
                "animation_started",
                visual_id=visual_id,
                track_id=track_id,
                animation_type=config.animation_type.value,
                request_id=request_id,
            )
            return track_id

    def _restore_base_pose(self, visual_id: str) -> None:
        model = self._visuals.get(visual_id)
        base_pose = self._base_poses.get(visual_id)
        if model is not None and base_pose is not None:
            model.root.position[:] = base_pose[0]
            model.root.rotation[:] = base_pose[1]
            model.root.scale[:] = base_pose[2]

    def _bind_wrapper(self, visual_id: str, model: Model3D) -> None:
        base_fn = self._base_anim_fns.get(visual_id)
        engine_ref = self

        def _anim_wrapper(m: Model3D, t: float) -> None:
            track = engine_ref._active_tracks.get(visual_id)
            if track is not None and track.get("state") == "paused":
                eval_t = float(track["paused_t"] if track.get("paused_t") is not None else track.get("last_t", 0.0))
                if base_fn is not None:
                    base_fn(m, eval_t)
                engine_ref.apply(visual_id, eval_t, model_3d=m)
                return
            if base_fn is not None:
                base_fn(m, t)
            engine_ref.apply(visual_id, t, model_3d=m)

        setattr(_anim_wrapper, "_is_animation_engine_wrapper", True)
        model.animation_fn = _anim_wrapper

    def apply(self, visual_id: str, t: float, model_3d: Optional[Model3D] = None) -> bool:
        """Applies the active animation track transform at parameter `t` onto the Model3D."""
        with self._lock:
            track = self._active_tracks.get(visual_id)
            model = model_3d or self._visuals.get(visual_id)
            if model is None:
                return False

            base_pose = self._base_poses.get(visual_id)
            if base_pose is not None:
                model.root.position[:] = base_pose[0]
                model.root.rotation[:] = base_pose[1]
                model.root.scale[:] = base_pose[2]

            if track is None:
                return False

            state = track.get("state", "running")
            cfg: AnimationConfig = track["config"]
            if state == "stopped" or cfg.animation_type in (AnimationType.NONE, AnimationType.STOP):
                return False

            if state == "paused":
                if track.get("paused_t") is None:
                    track["paused_t"] = float(track.get("last_t", 0.0))
                eff_t = float(track["paused_t"])
            else:
                eff_t = float(t)
                track["last_t"] = eff_t

            if cfg.duration > 0.0 and not cfg.loop:
                eff_t = min(eff_t, cfg.duration)

            target = self._resolve_target_node(model, cfg)
            spd = max(0.05, abs(cfg.speed))
            sgn = cfg.direction
            inten = max(0.05, cfg.intensity * cfg.amplitude)
            axis_arr = np.array(cfg.axis, dtype=np.float32)
            atype = cfg.animation_type

            if atype == AnimationType.ROTATE:
                target.rotation += axis_arr * (sgn * spd * 1.6 * eff_t)
            elif atype == AnimationType.SPIN:
                if getattr(cfg, "accelerate", False):
                    ramp_s = 6.0
                    w0, w_max = 1.0, 26.0
                    if eff_t <= ramp_s:
                        u = eff_t / ramp_s
                        spin_phase = (w0 * eff_t + (w_max - w0) * ramp_s * (u ** 3 - 0.5 * (u ** 4))) * spd * sgn
                    else:
                        theta_ramp = w0 * ramp_s + (w_max - w0) * ramp_s * 0.5
                        spin_phase = (theta_ramp + w_max * (eff_t - ramp_s)) * spd * sgn
                    target.rotation += axis_arr * spin_phase
                    target.rotation[0] += 0.35 * math.sin(eff_t * 1.4)
                else:
                    target.rotation += axis_arr * (sgn * spd * 2.8 * eff_t)
            elif atype == AnimationType.ORBIT:
                ang = sgn * spd * 1.8 * eff_t
                rad = max(0.15, cfg.distance) * inten
                target.position[0] += rad * (math.cos(ang) - 1.0)
                target.position[2] += rad * math.sin(ang)
                target.rotation[1] += ang
            elif atype == AnimationType.BOUNCE:
                # Non-pi multiple ensures t=0.5, speed=2.0 has strong displacement
                dy = abs(math.sin(eff_t * spd * 2.4)) * 0.28 * inten
                target.position[1] += dy
            elif atype in (AnimationType.HOVER, AnimationType.OSCILLATE):
                dy = math.sin(eff_t * spd * 2.4) * 0.20 * inten
                target.position[1] += dy
                target.rotation[2] += 0.08 * inten * math.sin(eff_t * spd * 1.7)
            elif atype == AnimationType.FALL:
                span = max(0.4, cfg.distance * 2.0) * inten
                travel = (eff_t * spd * 0.75) % span if cfg.loop else min(span, eff_t * spd * 0.75)
                target.position[1] -= travel
            elif atype in (AnimationType.PULSE, AnimationType.SCALE):
                factor = max(0.25, 1.0 + 0.24 * inten * math.sin(eff_t * spd * 2.4))
                target.scale *= factor
            elif atype == AnimationType.SWING:
                target.rotation[2] += sgn * 0.45 * inten * math.sin(eff_t * spd * 2.4)
            elif atype == AnimationType.SHAKE:
                target.position[0] += 0.09 * inten * math.sin(eff_t * spd * 11.3)
                target.position[1] += 0.04 * inten * math.sin(eff_t * spd * 14.7)
            elif atype == AnimationType.FLIP:
                target.rotation[0] += sgn * spd * 2.4 * eff_t
            elif atype == AnimationType.MOVE:
                dist = max(0.15, cfg.distance) * inten
                target.position[0] += sgn * dist * math.sin(eff_t * spd * 2.2)

            return True

    def pause(self, visual_id: str, track_id: Optional[str] = None) -> bool:
        with self._lock:
            track = self._active_tracks.get(visual_id)
            if track is not None:
                track["state"] = "paused"
                track["paused_t"] = float(track.get("last_t", 0.0))
                self._emit("animation_paused", visual_id=visual_id, track_id=track.get("track_id"))
                return True
            return False

    def resume(self, visual_id: str, track_id: Optional[str] = None) -> bool:
        with self._lock:
            track = self._active_tracks.get(visual_id)
            if track is not None:
                track["state"] = "running"
                track["paused_t"] = None
                self._emit("animation_resumed", visual_id=visual_id, track_id=track.get("track_id"))
                return True
            return False

    def stop(self, visual_id: str, track_id: Optional[str] = None) -> bool:
        with self._lock:
            track = self._active_tracks.pop(visual_id, None)
            self._restore_base_pose(visual_id)
            model = self._visuals.get(visual_id)
            if model is not None:
                base_fn = self._base_anim_fns.get(visual_id)
                model.animation_fn = base_fn
            if track is not None:
                self._emit("animation_stopped", visual_id=visual_id, track_id=track.get("track_id"))
                return True
            return False

    def compatible(self, visual_id: str, config: AnimationConfig) -> bool:
        return True

    def set_diagnostic_sink(self, sink: Callable[[Dict[str, Any]], None]) -> None:
        self._diagnostic_sink = sink

    def shutdown(self) -> None:
        with self._lock:
            for vid in list(self._visuals.keys()):
                self.unregister(vid)
            self._visuals.clear()
            self._base_poses.clear()
            self._base_anim_fns.clear()
            self._active_tracks.clear()
