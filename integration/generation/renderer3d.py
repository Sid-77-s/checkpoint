"""
integration/generation/renderer3d.py — Real-time 3D Software Rasterizer & Viewport Renderer.

Provides:
- Native, zero-dependency vectorized 3D mesh rasterization into OpenCV image buffers.
- Perspective projection, viewport transformation inside VisualOpportunity bounding boxes.
- Dual-light key + fill shading with Blinn-Phong specular highlights.
- Analytical vertex-normal backface culling + cached convex quad/hex merging + vectorized depth sort (< 10 ms at 720p).
"""

from __future__ import annotations

import inspect
from typing import List, Optional, Tuple
import cv2
import numpy as np

from integration.generation.model3d import (
    Mesh3D,
    Model3D,
    make_look_at_matrix,
    make_perspective_matrix,
    make_rotation_matrix,
)


def _build_shadow_kernel(size: int = 64, max_darkening: float = 0.28) -> np.ndarray:
    """Precomputes a smooth radial Gaussian shadow attenuation LUT in [0..256] integer scale."""
    lin = np.linspace(-2.0, 2.0, size, dtype=np.float32)
    gx, gy = np.meshgrid(lin, lin)
    r2 = gx * gx + gy * gy
    gauss = np.exp(-1.15 * r2)
    rim = np.clip((4.0 - r2) / 1.5, 0.0, 1.0)
    alpha = gauss * rim * max_darkening
    return np.round((1.0 - alpha) * 256.0).astype(np.uint16)


_SHADOW_LUT_64 = _build_shadow_kernel(64, 0.28)


def _merge_convex_pair(p0: List[int], p1: List[int]) -> Optional[List[int]]:
    """
    If two ordered convex polygons p0, p1 share exactly 2 vertices forming an adjacent
    boundary edge in both, returns the merged perimeter vertex ring (deduping padded repeats).
    """
    # Strip trailing padding duplicates
    r0: List[int] = []
    for v in p0:
        if not r0 or r0[-1] != v:
            r0.append(v)
    r1: List[int] = []
    for v in p1:
        if not r1 or r1[-1] != v:
            r1.append(v)

    s1 = set(r1)
    shared = [v for v in r0 if v in s1]
    if len(shared) != 2:
        return None

    n0, n1 = len(r0), len(r1)
    # Find directed edge (u -> v) in r0 and matching edge (v -> u) or (u -> v) in r1
    for idx0 in range(n0):
        u = r0[idx0]
        v = r0[(idx0 + 1) % n0]
        if u in shared and v in shared:
            for idx1 in range(n1):
                a = r1[idx1]
                b = r1[(idx1 + 1) % n1]
                if a == v and b == u:
                    # Standard consistent winding: r0 from v..u, then r1 from (u+1)..v
                    chain0 = [r0[(idx0 + 1 + k) % n0] for k in range(n0 - 1)]
                    chain1 = [r1[(idx1 + 1 + k) % n1] for k in range(1, n1 - 1)]
                    return chain0 + [u] + chain1
    return None


def _greedy_edge_merge(
    rings: List[List[int]],
    norms: List[np.ndarray],
    min_dot: float = 0.78,
    max_verts: int = 6,
) -> Tuple[List[List[int]], List[np.ndarray]]:
    """Greedily pairs edge-adjacent convex polygons preferring the smoothest (highest normal dot) neighbor."""
    n = len(rings)
    if n < 4:
        return rings, norms

    edge_to_polys: dict[Tuple[int, int], List[int]] = {}
    for idx, r in enumerate(rings):
        nr = len(r)
        for k in range(nr):
            u, v = r[k], r[(k + 1) % nr]
            if u != v:
                key = (u, v) if u < v else (v, u)
                edge_to_polys.setdefault(key, []).append(idx)

    used = [False] * n
    out_rings: List[List[int]] = []
    out_norms: List[np.ndarray] = []

    for i in range(n):
        if used[i]:
            continue
        r_i = rings[i]
        if len(r_i) >= max_verts:
            used[i] = True
            out_rings.append(r_i)
            out_norms.append(norms[i])
            continue

        best_j = -1
        best_dot = min_dot
        best_merged: Optional[List[int]] = None
        ni = norms[i]
        nr = len(r_i)
        seen_candidates: set[int] = set()
        for k in range(nr):
            u, v = r_i[k], r_i[(k + 1) % nr]
            if u == v:
                continue
            key = (u, v) if u < v else (v, u)
            for j in edge_to_polys.get(key, ()):
                if j <= i or used[j] or j in seen_candidates:
                    continue
                seen_candidates.add(j)
                if len(r_i) + len(rings[j]) - 2 > max_verts:
                    continue
                d = float(np.dot(ni, norms[j]))
                if d > best_dot:
                    m = _merge_convex_pair(r_i, rings[j])
                    if m is not None and len(m) <= max_verts:
                        best_dot = d
                        best_j = j
                        best_merged = m

        used[i] = True
        if best_j >= 0 and best_merged is not None:
            used[best_j] = True
            out_rings.append(best_merged)
            nn = ni + norms[best_j]
            nl = float(np.linalg.norm(nn))
            out_norms.append(nn / (nl if nl > 1e-8 else 1.0))
        else:
            out_rings.append(r_i)
            out_norms.append(ni)

    return out_rings, out_norms


def _prepare_mesh_primitives(mesh: Mesh3D) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], bool]:
    """
    Caches unified (K, 6) polygon indices, outward-aligned unit face normals (K, 3),
    local polygon centroids (K, 3), optional face colors (K, 3), and `can_backface_cull` bool.
    """
    n_verts = len(mesh.vertices)
    n_faces = len(mesh.faces)
    has_face_colors = mesh.colors is not None and len(mesh.colors) == n_faces
    has_vert_normals = mesh.normals is not None and len(mesh.normals) == n_verts
    cache_sig = (n_verts, n_faces, has_face_colors, has_vert_normals, round(float(mesh.material.opacity), 3), "v3")
    cached = getattr(mesh, "_prim_cache_v2", None)
    if cached is not None and cached[0] == cache_sig:
        return cached[1], cached[2], cached[3], cached[4], cached[5]

    faces = mesh.faces
    v0 = mesh.vertices[faces[:, 0]]
    v1 = mesh.vertices[faces[:, 1]]
    v2 = mesh.vertices[faces[:, 2]]

    if has_vert_normals:
        # glTF analytical vertex normals are guaranteed outward even on helices/tori/tubes
        vn = mesh.normals
        raw_fn = vn[faces[:, 0]] + vn[faces[:, 1]] + vn[faces[:, 2]]
        n_len = np.linalg.norm(raw_fn, axis=1, keepdims=True)
        n_len[n_len < 1e-8] = 1.0
        fn = (raw_fn / n_len).astype(np.float32)
        can_cull = (n_faces >= 12) and (mesh.material.opacity >= 0.99)
    else:
        cross = np.cross(v1 - v0, v2 - v0)
        norm = np.linalg.norm(cross, axis=1, keepdims=True)
        norm[norm == 0.0] = 1.0
        fn = (cross / norm).astype(np.float32)
        can_cull = False
        if n_faces >= 12 and mesh.material.opacity >= 0.99:
            centroid = mesh.vertices.mean(axis=0)
            f_centers = (v0 + v1 + v2) * (1.0 / 3.0) - centroid
            radial_dots = np.sum(fn * f_centers, axis=1)
            if float(np.mean(radial_dots < -1e-4)) >= 0.85:
                fn = -fn
                can_cull = True
            elif float(np.mean(radial_dots > 1e-4)) >= 0.85:
                can_cull = True
            elif not mesh.material.double_sided:
                can_cull = True

    # Stage 1: merge smooth adjacent triangle pairs into 4-vertex convex quads
    if not has_face_colors and n_faces >= 24:
        rings: List[List[int]] = []
        r_norms: List[np.ndarray] = []
        i = 0
        while i < n_faces:
            if i + 1 < n_faces and float(np.dot(fn[i], fn[i + 1])) > 0.82:
                merged = _merge_convex_pair(
                    [int(faces[i, 0]), int(faces[i, 1]), int(faces[i, 2])],
                    [int(faces[i + 1, 0]), int(faces[i + 1, 1]), int(faces[i + 1, 2])],
                )
                if merged is not None:
                    rings.append(merged)
                    nn = fn[i] + fn[i + 1]
                    nl = float(np.linalg.norm(nn))
                    r_norms.append(nn / (nl if nl > 1e-8 else 1.0))
                    i += 2
                    continue
            rings.append([int(faces[i, 0]), int(faces[i, 1]), int(faces[i, 2])])
            r_norms.append(fn[i])
            i += 1

        # Stage 2: merge smooth edge-adjacent quads across rings/tubes into <= 6-gons
        if len(rings) >= 32:
            rings, r_norms = _greedy_edge_merge(rings, r_norms, min_dot=0.78, max_verts=6)

        # Stage 3: on small sub-meshes (local extent < 0.35) or high-tessellation spheres (>= 140 rings), merge further smooth levels
        b_span = float((mesh.vertices.max(axis=0) - mesh.vertices.min(axis=0)).max())
        if len(rings) >= 140:
            rings, r_norms = _greedy_edge_merge(rings, r_norms, min_dot=0.68, max_verts=10)
        if b_span < 0.35 and len(rings) >= 40:
            rings, r_norms = _greedy_edge_merge(rings, r_norms, min_dot=0.45, max_verts=12)

        # Pad variable 3..12 rings to uniform width 12 by repeating last vertex
        padded = [r + [r[-1]] * (12 - len(r)) for r in rings]
        prim_idx = np.asarray(padded, dtype=np.int32)
        prim_normals = np.asarray(r_norms, dtype=np.float32)
        prim_colors = None
    else:
        last_col = faces[:, 2:3]
        prim_idx = np.hstack([faces] + [last_col] * 9).astype(np.int32)
        prim_normals = fn
        prim_colors = mesh.colors if has_face_colors else None

    prim_centers = mesh.vertices[prim_idx[:, :3]].mean(axis=1).astype(np.float32)
    setattr(mesh, "_prim_cache_v2", (cache_sig, prim_idx, prim_normals, prim_centers, prim_colors, can_cull))
    return prim_idx, prim_normals, prim_centers, prim_colors, can_cull


class SoftwareRenderer3D:
    """High-performance vectorized 3D software rasterizer rendering into 2D camera frames."""

    def __init__(
        self,
        fov_deg: float = 45.0,
        light_dir: Optional[np.ndarray] = None,
        ambient_intensity: float = 0.48,
        diffuse_intensity: float = 0.82,
    ) -> None:
        self.fov_deg = fov_deg
        ld = light_dir if light_dir is not None else np.array([0.4, 0.7, 0.8], dtype=np.float32)
        self.light_dir = ld / (np.linalg.norm(ld) + 1e-8)
        self.ambient_intensity = ambient_intensity
        self.diffuse_intensity = diffuse_intensity

        self.eye = np.array([0.0, 0.0, 3.2], dtype=np.float32)
        self.target = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        self.up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        self.view_matrix = make_look_at_matrix(self.eye, self.target, self.up)

        view_dir = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        self._view_dir = view_dir
        hv = self.light_dir + view_dir
        self._half_vector = hv / (np.linalg.norm(hv) + 1e-8)

    def render(
        self,
        canvas: np.ndarray,
        model: Model3D,
        bbox: Tuple[float, float, float, float],
        t: float = 0.0,
        manual_rotation: Optional[Tuple[float, float, float]] = None,
        pad: int = 4,
    ) -> bool:
        """
        Renders the 3D model directly into the canvas within the normalized bbox.
        Maintains aspect ratio inside box interior.
        """
        if canvas is None or canvas.size == 0 or model is None:
            return False

        h, w = canvas.shape[:2]
        if h < 12 or w < 12:
            return False

        raw_x1 = int(round(bbox[0] * w))
        raw_y1 = int(round(bbox[1] * h))
        raw_x2 = int(round(bbox[2] * w))
        raw_y2 = int(round(bbox[3] * h))

        x1 = max(0, min(w - 1, raw_x1))
        y1 = max(0, min(h - 1, raw_y1))
        x2 = max(x1, min(w, raw_x2))
        y2 = max(y1, min(h, raw_y2))

        vx1 = x1 + pad
        vy1 = y1 + pad
        vx2 = x2 - pad
        vy2 = y2 - pad
        vw = vx2 - vx1
        vh = vy2 - vy1

        if vw <= 8 or vh <= 8:
            return False

        aspect = float(vw) / float(vh)
        proj_matrix = make_perspective_matrix(self.fov_deg, aspect, near=0.1, far=50.0)
        vp_matrix = proj_matrix @ self.view_matrix

        base_rot_arr = np.array([0.25, t * 0.8, 0.0], dtype=np.float32)
        if manual_rotation is not None:
            base_rot_arr += np.array(manual_rotation, dtype=np.float32)
        base_model_rot = make_rotation_matrix(base_rot_arr)

        screen_offset: Optional[np.ndarray] = None
        if isinstance(model.metadata, dict) and "screen_position" in model.metadata:
            sp = model.metadata.get("screen_position")
            if sp is not None and len(sp) >= 3:
                screen_offset = np.array([float(sp[0]), float(sp[1]), float(sp[2])], dtype=np.float32)
        elif getattr(model.animation_fn, "_is_animation_engine_wrapper", False):
            try:
                nonlocals = inspect.getclosurevars(model.animation_fn).nonlocals
                eng = nonlocals.get("engine_ref")
                vid = nonlocals.get("visual_id")
                if eng is not None and vid is not None:
                    base_pose = getattr(eng, "_base_poses", {}).get(vid)
                    if base_pose is not None:
                        bp = base_pose[0]
                        if (
                            bp is not None
                            and len(bp) >= 3
                            and abs(float(bp[2])) < 1e-4
                            and 0.0 <= float(bp[0]) <= 1.0
                            and 0.0 <= float(bp[1]) <= 1.0
                            and (abs(float(bp[0])) > 1e-6 or abs(float(bp[1])) > 1e-6)
                        ):
                            screen_offset = np.array([float(bp[0]), float(bp[1]), float(bp[2])], dtype=np.float32)
            except Exception:
                pass
        else:
            rp = getattr(model.root, "position", None)
            if (
                rp is not None
                and len(rp) >= 3
                and abs(float(rp[2])) < 1e-4
                and 0.0 <= float(rp[0]) <= 1.0
                and 0.0 <= float(rp[1]) <= 1.0
                and (abs(float(rp[0])) > 1e-6 or abs(float(rp[1])) > 1e-6)
            ):
                screen_offset = np.array([float(rp[0]), float(rp[1]), float(rp[2])], dtype=np.float32)

        mesh_instances = model.get_all_meshes_with_transforms(t=t)
        if not mesh_instances:
            return False

        polys_batches: List[np.ndarray] = []
        colors_batches: List[np.ndarray] = []
        depths_batches: List[np.ndarray] = []
        alphas_batches: List[np.ndarray] = []

        half_vw = 0.5 * vw
        half_vh = 0.5 * vh
        offset_x = vx1 + half_vw
        offset_y = vy1 + half_vh
        eye = self.eye

        for mesh, local_world_mat in mesh_instances:
            if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
                continue

            prim_idx, prim_normals, prim_centers, prim_colors, can_cull = _prepare_mesh_primitives(mesh)
            if len(prim_idx) == 0:
                continue

            if screen_offset is not None:
                local_world_mat = local_world_mat.copy()
                local_world_mat[:3, 3] = local_world_mat[:3, 3] - screen_offset

            full_world = base_model_rot @ local_world_mat
            rot_scale = full_world[:3, :3]
            world_trans = full_world[:3, 3]

            # 1. Analytical 3D camera-ray backface culling BEFORE vertex projection/shading
            world_normals = prim_normals @ rot_scale.T
            if can_cull:
                world_centers = prim_centers @ rot_scale.T + world_trans
                to_eye = eye - world_centers
                facing = np.sum(world_normals * to_eye, axis=1) > 0.0
                vis_idx = np.nonzero(facing)[0]
                if vis_idx.size == 0:
                    continue
                p_idx = prim_idx[vis_idx]
                w_norms = world_normals[vis_idx]
            else:
                vis_idx = None
                p_idx = prim_idx
                w_norms = world_normals

            # 2. Project vertices to screen space
            mvp = vp_matrix @ full_world
            verts = mesh.vertices
            clip_pts = verts @ mvp[:, :3].T + mvp[:, 3]
            w_clip = clip_pts[:, 3]
            inv_w = 1.0 / np.where(np.abs(w_clip) < 1e-6, 1e-6, w_clip)
            sx = offset_x + (clip_pts[:, 0] * inv_w) * half_vw
            sy = offset_y - (clip_pts[:, 1] * inv_w) * half_vh

            # Depth + frustum check using first 3 vertices of each polygon
            z_depths = (w_clip[p_idx[:, 0]] + w_clip[p_idx[:, 1]] + w_clip[p_idx[:, 2]]) * (1.0 / 3.0)
            px = sx[p_idx]
            py = sy[p_idx]

            min_x = px.min(axis=1)
            max_x = px.max(axis=1)
            min_y = py.min(axis=1)
            max_y = py.max(axis=1)

            in_bounds = (
                (z_depths > 0.1)
                & (z_depths < 50.0)
                & (max_x >= vx1)
                & (min_x < vx2)
                & (max_y >= vy1)
                & (min_y < vy2)
                & ((max_x - min_x) >= 0.75)
                & ((max_y - min_y) >= 0.75)
            )
            if not np.any(in_bounds):
                continue

            if not np.all(in_bounds):
                px = px[in_bounds]
                py = py[in_bounds]
                z_depths = z_depths[in_bounds]
                w_norms = w_norms[in_bounds]
                if vis_idx is not None:
                    vis_idx = vis_idx[in_bounds]
                else:
                    vis_idx = np.nonzero(in_bounds)[0]

            # Normalize transformed normals
            norm_lengths = np.linalg.norm(w_norms, axis=1, keepdims=True)
            norm_lengths[norm_lengths < 1e-8] = 1.0
            w_norms = w_norms * (1.0 / norm_lengths)

            if not can_cull and mesh.material.double_sided:
                flip_sign = np.where(w_norms[:, 2:3] < 0.0, -1.0, 1.0).astype(np.float32)
                w_norms *= flip_sign

            key_dots = np.clip(w_norms @ self.light_dir, 0.0, 1.0)
            fill_dots = np.clip(w_norms[:, 2], 0.0, 1.0)
            spec_dot = np.clip(w_norms @ self._half_vector, 0.0, 1.0)

            mat = mesh.material
            ambient_fill = max(0.52, mat.ambient_coeff * self.ambient_intensity)
            diffuse_fill = (self.diffuse_intensity * mat.diffuse_coeff) * key_dots
            fill_light = 0.35 * fill_dots

            roughness = float(np.clip(mat.roughness, 0.04, 1.0))
            spec_power = max(4.0, min(float(mat.shininess), 96.0) * (1.0 - 0.55 * roughness))
            spec = np.power(spec_dot, spec_power) * (mat.specular_coeff * (1.0 - 0.55 * roughness))
            intensities = np.clip(ambient_fill + diffuse_fill + fill_light + spec, 0.52, 1.35)

            if prim_colors is not None:
                base_c = (prim_colors[vis_idx] if vis_idx is not None else prim_colors).astype(np.float32)
            else:
                base_c = np.array(mat.diffuse_color, dtype=np.float32)

            lit_colors = np.clip(base_c * intensities[:, None], 0.0, 255.0).astype(np.uint8)

            polys_local = np.empty((len(px), 12, 2), dtype=np.int32)
            polys_local[:, :, 0] = np.rint(px - vx1)
            polys_local[:, :, 1] = np.rint(py - vy1)

            polys_batches.append(polys_local)
            colors_batches.append(lit_colors)
            depths_batches.append(z_depths)
            alphas_batches.append(np.full(len(px), float(mat.opacity), dtype=np.float32))

        if not polys_batches:
            return False

        if len(polys_batches) == 1:
            all_polys = polys_batches[0]
            all_colors = colors_batches[0]
            all_depths = depths_batches[0]
            all_alphas = alphas_batches[0]
        else:
            all_polys = np.concatenate(polys_batches, axis=0)
            all_colors = np.concatenate(colors_batches, axis=0)
            all_depths = np.concatenate(depths_batches, axis=0)
            all_alphas = np.concatenate(alphas_batches, axis=0)

        order = np.argsort(all_depths)[::-1]
        sorted_polys = np.ascontiguousarray(all_polys[order])
        sorted_colors = all_colors[order]
        sorted_alphas = all_alphas[order]
        sorted_depths = all_depths[order]

        pts_x = sorted_polys[:, :, 0]
        pts_y = sorted_polys[:, :, 1]
        obj_left = int(np.clip(pts_x.min(), 0, vw - 1))
        obj_right = int(np.clip(pts_x.max(), 0, vw - 1))
        obj_bottom = int(np.clip(pts_y.max(), 0, vh - 1))

        scx = vx1 + (obj_left + obj_right) // 2
        scy = min(vy2 - 1, vy1 + obj_bottom + max(2, vh // 36))
        sax = max(4, (obj_right - obj_left) // 3)
        say = max(2, vh // 32)

        sy1 = max(vy1, scy - say * 2)
        sy2 = min(vy2, scy + say * 2 + 1)
        sx1 = max(vx1, scx - sax * 2)
        sx2 = min(vx2, scx + sax * 2 + 1)
        if sy2 > sy1 and sx2 > sx1:
            scale_map = cv2.resize(_SHADOW_LUT_64, (sx2 - sx1, sy2 - sy1), interpolation=cv2.INTER_LINEAR)
            patch = canvas[sy1:sy2, sx1:sx2]
            canvas[sy1:sy2, sx1:sx2] = ((patch.astype(np.uint16) * scale_map[..., None]) >> 8).astype(np.uint8)

        roi = canvas[vy1:vy2, vx1:vx2]
        colors_list = sorted_colors.tolist()
        n_prims_total = len(sorted_polys)
        fill_poly = cv2.fillConvexPoly
        line_mode = cv2.LINE_8

        if float(sorted_alphas.min()) >= 0.99:
            for i in range(n_prims_total):
                fill_poly(roi, sorted_polys[i], colors_list[i], line_mode)
        else:
            # Fast 3-pass back-shell / opaque-core / front-shell compositing (at most 2 SIMD addWeighted calls)
            opaque_mask = sorted_alphas >= 0.99
            trans_mask = ~opaque_mask
            mid_z = float(np.median(sorted_depths[opaque_mask])) if np.any(opaque_mask) else float(np.median(sorted_depths))
            back_trans = np.nonzero(trans_mask & (sorted_depths > mid_z))[0]
            opaque_idx = np.nonzero(opaque_mask)[0]
            front_trans = np.nonzero(trans_mask & (sorted_depths <= mid_z))[0]

            def _blend_pass(indices: np.ndarray) -> None:
                if indices.size == 0:
                    return
                p_sub = sorted_polys[indices]
                bx1 = max(0, int(p_sub[:, :, 0].min()))
                by1 = max(0, int(p_sub[:, :, 1].min()))
                bx2 = min(vw, int(p_sub[:, :, 0].max()) + 1)
                by2 = min(vh, int(p_sub[:, :, 1].max()) + 1)
                if bx2 <= bx1 or by2 <= by1:
                    return
                a_mean = float(np.mean(sorted_alphas[indices]))
                sub_roi = roi[by1:by2, bx1:bx2]
                overlay = sub_roi.copy()
                shifted = p_sub - np.array([bx1, by1], dtype=np.int32)
                idx_list = indices.tolist()
                for k in range(len(idx_list)):
                    fill_poly(overlay, shifted[k], colors_list[idx_list[k]], line_mode)
                cv2.addWeighted(overlay, a_mean, sub_roi, 1.0 - a_mean, 0.0, dst=sub_roi)

            _blend_pass(back_trans)
            for idx in opaque_idx.tolist():
                fill_poly(roi, sorted_polys[idx], colors_list[idx], line_mode)
            _blend_pass(front_trans)

        return True
