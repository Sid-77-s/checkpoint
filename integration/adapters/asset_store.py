"""
integration/adapters/asset_store.py — Root adapter wrapping MagicMirror_Visualisation's
ConceptAssetStore with thread-safety, negative caching, 3D model registration,
and 2D grayscale image support.

Preserves full compatibility with both MagicMirror_Visualisation commit 67a1e32
and newer submodule revisions without requiring submodule edits.
"""

from __future__ import annotations

import logging
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Set, Tuple, Union

import cv2
import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
_VIS_DIR = _ROOT / "MagicMirror_Visualisation"
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
if str(_VIS_DIR) not in sys.path:
    sys.path.insert(0, str(_VIS_DIR))

try:
    from MagicMirror_Visualisation.src.perception.assets import (  # type: ignore
        ConceptAsset as _BaseConceptAsset,
        ConceptAssetStore as _BaseConceptAssetStore,
        clip_text_to_width,
        format_concept_label,
    )
except ImportError:
    from src.perception.assets import (  # type: ignore
        ConceptAsset as _BaseConceptAsset,
        ConceptAssetStore as _BaseConceptAssetStore,
        clip_text_to_width,
        format_concept_label,
    )

logger = logging.getLogger(__name__)

_C_BORDER = (0, 220, 220)
_C_LABEL = (0, 220, 220)
_C_LABEL_NEUTRAL = (240, 240, 240)
_C_SHADOW = (10, 10, 10)
_FONT = cv2.FONT_HERSHEY_SIMPLEX
_FS_LABEL = 0.52
_FT = 1
_LT = cv2.LINE_AA

_SHARED_3D_RENDERER: Optional[Any] = None


@dataclass
class ConceptAsset(_BaseConceptAsset):
    """Concept asset supporting both 2D images and structured 3D models."""

    model_3d: Optional[Any] = None
    version: int = 1

    @property
    def is_valid_image(self) -> bool:
        return self.image is not None and isinstance(self.image, np.ndarray) and self.image.size > 0

    @property
    def is_3d(self) -> bool:
        return self.model_3d is not None


class ConceptAssetStore(_BaseConceptAssetStore):
    """Thread-safe ConceptAssetStore with negative caching, 3D support, and asset_dir lookup."""

    def __init__(self, asset_dir: Optional[Union[str, Path]] = None) -> None:
        super().__init__(asset_dir=asset_dir)
        self._asset_dir: Optional[Path] = Path(asset_dir) if asset_dir else None
        self._store: Dict[str, ConceptAsset] = {}
        self._negative_cache: Set[str] = set()
        self._lock = threading.RLock()

    def register_asset(
        self,
        concept: str,
        image_or_path: Optional[Union[np.ndarray, str, Path]] = None,
        source_uri: Optional[str] = None,
        status: str = "ready",
        model_3d: Optional[Any] = None,
        version: int = 1,
    ) -> ConceptAsset:
        """Register an in-memory image, image file path, or 3D model for a concept."""
        key = self.normalize_key(concept)
        if not key:
            raise ValueError(f"Invalid concept name for registration: '{concept}'")

        image: Optional[np.ndarray] = None
        uri_str = source_uri

        if isinstance(image_or_path, np.ndarray):
            image = image_or_path
        elif isinstance(image_or_path, (str, Path)) and str(image_or_path).strip():
            p = Path(image_or_path)
            uri_str = str(p)
            if p.is_file():
                try:
                    loaded = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
                    if loaded is not None and loaded.size > 0:
                        image = loaded
                        status = "ready"
                    else:
                        status = "error"
                except Exception:
                    status = "error"
            else:
                status = "missing"

        if model_3d is not None:
            status = "ready"

        asset = ConceptAsset(
            concept=concept.strip(),
            image=image,
            source_uri=uri_str,
            status=status,
            model_3d=model_3d,
            version=version,
        )
        with self._lock:
            self._negative_cache.discard(key)
            self._store[key] = asset
        return asset

    def register_3d_model(
        self,
        concept: str,
        model_3d: Any,
        source_uri: Optional[str] = None,
        version: int = 1,
    ) -> ConceptAsset:
        """Registers a structured 3D model for a concept."""
        return self.register_asset(
            concept=concept,
            image_or_path=None,
            source_uri=source_uri,
            status="ready",
            model_3d=model_3d,
            version=version,
        )

    def get_asset(self, concept: Optional[str]) -> Optional[ConceptAsset]:
        """Retrieve the asset for the concept, or check filesystem if asset_dir configured."""
        key = self.normalize_key(concept)
        if not key:
            return None

        clean_concept = concept.strip() if concept else key
        with self._lock:
            if key in self._store:
                return self._store[key]
            if key in self._negative_cache:
                return ConceptAsset(concept=clean_concept, image=None, status="missing")

        if self._asset_dir and self._asset_dir.is_dir():
            for ext in (".png", ".jpg", ".jpeg", ".webp"):
                cand_path = self._asset_dir / f"{key}{ext}"
                if cand_path.is_file():
                    try:
                        loaded = cv2.imread(str(cand_path), cv2.IMREAD_UNCHANGED)
                    except Exception:
                        loaded = None
                    if loaded is not None and loaded.size > 0:
                        asset = ConceptAsset(
                            concept=clean_concept,
                            image=loaded,
                            source_uri=str(cand_path),
                            status="ready",
                        )
                        with self._lock:
                            self._negative_cache.discard(key)
                            self._store[key] = asset
                        return asset

        with self._lock:
            self._negative_cache.add(key)
        return ConceptAsset(concept=clean_concept, image=None, status="missing")

    def has_valid_asset(self, concept: Optional[str]) -> bool:
        asset = self.get_asset(concept)
        return asset is not None and (asset.is_valid_image or getattr(asset, "is_3d", False))

    def remove_visual(self, visual_id: str) -> None:
        """Removes an asset by visual_id or concept key."""
        with self._lock:
            key = self.normalize_key(visual_id)
            if key and key in self._store:
                del self._store[key]
            to_remove = [
                k for k, v in list(self._store.items())
                if getattr(getattr(v, "model_3d", None), "visual_id", None) == visual_id
            ]
            for k in to_remove:
                self._store.pop(k, None)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()
            self._negative_cache.clear()


_GLOBAL_ASSET_STORE = ConceptAssetStore()


def get_global_asset_store() -> ConceptAssetStore:
    return _GLOBAL_ASSET_STORE


def _draw_dashed_rect(
    img: np.ndarray,
    pt1: Tuple[int, int],
    pt2: Tuple[int, int],
    color: Tuple[int, int, int],
    thickness: int = 2,
    dash_length: int = 15,
) -> None:
    x1, y1 = pt1
    x2, y2 = pt2
    lines = [
        ((x1, y1), (x2, y1)),
        ((x2, y1), (x2, y2)),
        ((x2, y2), (x1, y2)),
        ((x1, y2), (x1, y1)),
    ]
    for start, end in lines:
        length = ((end[0] - start[0]) ** 2 + (end[1] - start[1]) ** 2) ** 0.5
        dashes = max(1, int(length / dash_length))
        dx = (end[0] - start[0]) / dashes
        dy = (end[1] - start[1]) / dashes
        for i in range(0, dashes, 2):
            p1 = (int(start[0] + i * dx), int(start[1] + i * dy))
            p2_x = start[0] + (i + 1) * dx
            p2_y = start[1] + (i + 1) * dy
            if i + 1 >= dashes:
                p2_x, p2_y = end[0], end[1]
            cv2.line(img, p1, (int(p2_x), int(p2_y)), color, thickness, _LT)


def render_box_and_asset(
    frame: np.ndarray,
    bbox: Tuple[float, float, float, float],
    concept_label: Optional[str] = None,
    asset: Optional[Any] = None,
    border_color: Tuple[int, int, int] = _C_BORDER,
    thickness: int = 2,
    dash_length: int = 15,
    show_box: bool = False,
) -> None:
    """
    Renders the visual opportunity with 3D model or proportional 2D image
    (supporting 2D grayscale, 1-channel, BGR, and BGRA), concept badge, and
    optional dashed border (when show_box=True).
    """
    if frame is None or frame.size == 0:
        return

    h, w = frame.shape[:2]
    x1 = max(0, min(w - 1, int(round(bbox[0] * w))))
    y1 = max(0, min(h - 1, int(round(bbox[1] * h))))
    x2 = max(x1 + 10, min(w, int(round(bbox[2] * w))))
    y2 = max(y1 + 10, min(h, int(round(bbox[3] * h))))
    box_w = x2 - x1

    model_3d = getattr(asset, "model_3d", None) if asset else None
    if model_3d is not None:
        try:
            global _SHARED_3D_RENDERER
            if _SHARED_3D_RENDERER is None:
                from integration.generation.renderer3d import SoftwareRenderer3D
                _SHARED_3D_RENDERER = SoftwareRenderer3D()
            _SHARED_3D_RENDERER.render(frame, model_3d, bbox=bbox, t=time.monotonic())
        except Exception as exc:
            logger.debug("3D render inside box failed, falling back to 2D image: %s", exc)
    elif asset is not None and getattr(asset, "is_valid_image", False):
        img = asset.image
        pad = thickness + 2
        ix1, iy1 = x1 + pad, y1 + pad
        ix2, iy2 = x2 - pad, y2 - pad
        max_iw, max_ih = ix2 - ix1, iy2 - iy1

        if max_iw > 4 and max_ih > 4 and img is not None:
            src_h, src_w = img.shape[:2]
            if src_w > 0 and src_h > 0:
                scale = min(max_iw / src_w, max_ih / src_h)
                scaled_w = max(1, int(round(src_w * scale)))
                scaled_h = max(1, int(round(src_h * scale)))

                interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
                scaled_img = cv2.resize(img, (scaled_w, scaled_h), interpolation=interp)

                dest_x = ix1 + (max_iw - scaled_w) // 2
                dest_y = iy1 + (max_ih - scaled_h) // 2
                rx1 = max(0, dest_x)
                ry1 = max(0, dest_y)
                rx2 = min(w, dest_x + scaled_w)
                ry2 = min(h, dest_y + scaled_h)

                crop_x1 = rx1 - dest_x
                crop_y1 = ry1 - dest_y
                crop_w = rx2 - rx1
                crop_h = ry2 - ry1

                if crop_w > 0 and crop_h > 0:
                    roi = scaled_img[crop_y1 : crop_y1 + crop_h, crop_x1 : crop_x1 + crop_w]
                    if roi.ndim == 2:
                        frame[ry1:ry2, rx1:rx2] = cv2.cvtColor(roi, cv2.COLOR_GRAY2BGR)
                    elif roi.shape[2] == 1:
                        frame[ry1:ry2, rx1:rx2] = np.repeat(roi, 3, axis=2)
                    elif roi.shape[2] == 4:
                        alpha = roi[:, :, 3:4].astype(np.float32) / 255.0
                        bgr = roi[:, :, :3].astype(np.float32)
                        bg = frame[ry1:ry2, rx1:rx2].astype(np.float32)
                        frame[ry1:ry2, rx1:rx2] = (bgr * alpha + bg * (1.0 - alpha)).astype(np.uint8)
                    else:
                        frame[ry1:ry2, rx1:rx2] = roi[:, :, :3]

    if show_box:
        _draw_dashed_rect(frame, (x1, y1), (x2, y2), border_color, thickness=thickness, dash_length=dash_length)

    display_concept = format_concept_label(concept_label)
    clipped_label = clip_text_to_width(display_concept, max(30, box_w - 12), scale=_FS_LABEL, thickness=_FT)
    (tw, th), baseline = cv2.getTextSize(clipped_label, _FONT, _FS_LABEL, _FT)

    badge_pad_x, badge_pad_y = 6, 3
    badge_w = tw + badge_pad_x * 2
    badge_h = th + badge_pad_y * 2 + baseline
    badge_x1 = x1 + 4
    badge_x2 = min(w - 2, badge_x1 + badge_w)
    if y1 >= badge_h + 4:
        badge_y1, badge_y2 = y1 - badge_h, y1
    else:
        badge_y1, badge_y2 = y1, min(h, y1 + badge_h)

    if badge_y2 > badge_y1 and badge_x2 > badge_x1:
        if show_box:
            bg_sub = frame[badge_y1:badge_y2, badge_x1:badge_x2]
            frame[badge_y1:badge_y2, badge_x1:badge_x2] = (bg_sub * 0.25).astype(frame.dtype)
        else:
            cv2.rectangle(frame, (badge_x1, badge_y1), (badge_x2, badge_y2), (20, 20, 20), -1)
        cv2.rectangle(frame, (badge_x1, badge_y1), (badge_x2, badge_y2), (60, 60, 60), 1)

    text_x = badge_x1 + badge_pad_x
    text_y = badge_y2 - badge_pad_y - baseline // 2
    label_color = _C_LABEL if show_box else _C_LABEL_NEUTRAL
    cv2.putText(frame, clipped_label, (text_x + 1, text_y + 1), _FONT, _FS_LABEL, _C_SHADOW, _FT + 1, _LT)
    cv2.putText(frame, clipped_label, (text_x, text_y), _FONT, _FS_LABEL, label_color, _FT, _LT)


__all__ = [
    "ConceptAsset",
    "ConceptAssetStore",
    "clip_text_to_width",
    "format_concept_label",
    "get_global_asset_store",
    "render_box_and_asset",
]
