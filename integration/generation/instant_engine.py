"""
integration/generation/instant_engine.py — Instant, Zero-Cost, Local-First 3D Representation Engine.

Enforces:
1. Strict provider order: Active Visuals -> In-Memory Cache -> Local Library -> Procedural 3D -> Async Refinement.
2. Ultra-low latency: Immediate synchronous construction (< 50 ms cold, < 1 ms warm), zero neural stalls.
3. Zero-cost offline operation: Strictly forbids paid APIs, cloud services, and external subscriptions.
4. Persistent Visual ID across CREATE, MOVE, UPDATE, ANIMATE.
5. Version checks for stale asynchronous refinement task rejection.
"""

from __future__ import annotations

import concurrent.futures
import logging
import threading
import time
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple, Union

from integration.generation.animation_engine import AnimationConfig, AnimationEngine, AnimationType
from integration.generation.asset_catalogue import LocalAssetPackResolver
from integration.generation.asset_retrieval import Local3DAssetRetriever
from integration.generation.model3d import Material3D, Mesh3D, Model3D, ModelNode3D
from integration.generation.models_ordinary import OrdinaryObject3DBuilder
from integration.generation.models_scientific import (
    build_atom_model,
    build_circuit_model,
    build_heart_model,
    build_mechanical_assembly_model,
    build_molecule_model,
    build_solar_system_model,
    build_wave_model,
)
from integration.generation.representation_planner import (
    FidelityLevel,
    RepresentationCategory,
    RepresentationPlanner,
    validate_concept,
)
from integration.generation.visual_quality import enhance_and_validate
from integration.multimodal_fusion.schemas import VisualPlan

logger = logging.getLogger(__name__)


class RepresentationUnavailableError(ValueError):
    """A concept has no verified exact asset or faithful local template."""

    def __init__(self, eligibility):
        self.eligibility = eligibility
        super().__init__(
            f"Representation unavailable for '{eligibility.concept}': "
            + "; ".join(eligibility.validation_reasons)
        )


class RepresentationQualityError(ValueError):
    """A verified identity did not meet its visual quality requirements."""

    def __init__(self, concept: str, result):
        self.result = result
        super().__init__(f"Visual quality rejected '{concept}': " + "; ".join(result.reasons))


def _clone_model_sharing_geometry(template: Model3D, concept: str, visual_id: str, version: int) -> Model3D:
    """Clones node hierarchy and materials while sharing immutable vertex/face numpy buffers zero-copy."""
    def _clone_node(src: ModelNode3D) -> ModelNode3D:
        cloned_mesh = None
        if src.mesh is not None:
            m = src.mesh
            mat = Material3D(
                diffuse_color=tuple(m.material.diffuse_color),
                ambient_coeff=m.material.ambient_coeff,
                diffuse_coeff=m.material.diffuse_coeff,
                specular_coeff=m.material.specular_coeff,
                shininess=m.material.shininess,
                roughness=m.material.roughness,
                metallic=m.material.metallic,
                opacity=m.material.opacity,
                wireframe=m.material.wireframe,
                double_sided=m.material.double_sided,
            )
            cloned_mesh = Mesh3D(
                vertices=m.vertices,
                faces=m.faces,
                normals=m.normals,
                colors=m.colors,
                material=mat,
                name=m.name,
            )
            if hasattr(m, "_prim_cache_v2"):
                setattr(cloned_mesh, "_prim_cache_v2", getattr(m, "_prim_cache_v2"))
        dst = ModelNode3D(
            name=src.name,
            mesh=cloned_mesh,
            position=src.position.copy(),
            rotation=src.rotation.copy(),
            scale=src.scale.copy(),
            visible=src.visible,
            metadata=dict(src.metadata),
        )
        for ch in src.children:
            dst.add_child(_clone_node(ch))
        return dst

    base_fn = template.animation_fn
    if getattr(base_fn, "_is_animation_engine_wrapper", False):
        base_fn = None

    return Model3D(
        concept=concept,
        root=_clone_node(template.root),
        visual_id=visual_id,
        version=version,
        animation_fn=base_fn,
        category=template.category,
        description=template.description,
        metadata=dict(template.metadata),
    )


class InstantRepresentationEngine:
    """Instant local 3D representation engine providing immediate visual models."""

    def __init__(
        self,
        library_dir: Union[str, Path] = "assets/models",
        on_refinement_complete: Optional[Callable[[Model3D], None]] = None,
        asset_pack_dir: Optional[Union[str, Path]] = None,
        allowed_asset_licenses=None,
        allow_unknown_asset_licenses: bool = False,
        asset_retriever: Optional[Local3DAssetRetriever] = None,
        catalogue_db: Optional[Union[str, Path]] = None,
        synonyms: Optional[Dict[str, list[str]]] = None,
    ) -> None:
        self.library_dir = Path(library_dir)
        self.library_dir.mkdir(parents=True, exist_ok=True)
        self.ordinary_builder = OrdinaryObject3DBuilder(
            model_library_dir=self.library_dir,
            allowed_licenses=allowed_asset_licenses,
            allow_unknown_license=allow_unknown_asset_licenses,
        )
        self.asset_resolver = LocalAssetPackResolver(
            asset_pack_dir or self.library_dir,
            allowed_licenses=allowed_asset_licenses,
            allow_unknown_license=allow_unknown_asset_licenses,
        )
        if asset_retriever is not None:
            self.asset_retriever: Optional[Local3DAssetRetriever] = asset_retriever
        elif catalogue_db is not None:
            self.asset_retriever = Local3DAssetRetriever(
                database_path=catalogue_db,
                models_dir=asset_pack_dir or self.library_dir,
                allowed_licenses=allowed_asset_licenses,
                allow_unknown_license=allow_unknown_asset_licenses,
                synonyms=synonyms,
            )
        else:
            self.asset_retriever = None
        self.on_refinement_complete = on_refinement_complete
        self.animation_engine = AnimationEngine()

        self._lock = threading.RLock()
        self._cache: Dict[str, Model3D] = {}
        self._active_visuals: Dict[str, Model3D] = {}
        self._visual_versions: Dict[str, int] = {}

        self._refine_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="3DRefineWorker",
        )

    def normalize_key(self, concept: Optional[str]) -> Optional[str]:
        if not concept:
            return None
        cleaned = concept.strip().lower()
        if not cleaned or cleaned in ("—", "unknown", "none"):
            return None
        return cleaned

    def get_or_create_representation(
        self,
        concept: str,
        visual_id: Optional[str] = None,
        plan: Optional[VisualPlan] = None,
    ) -> Tuple[Model3D, float]:
        """
        Retrieves or constructs a 3D model instantly.
        Order: 1. _active_visuals -> 2. _cache -> 3. Local Curated GLB -> 4. Procedural 3D.
        """
        t0 = time.perf_counter()
        key = self.normalize_key(concept)
        if not key:
            raise ValueError(f"Invalid concept: '{concept}'")
        v_id = visual_id or f"vis_{key}"

        with self._lock:
            # 1. Existing Active Representation check FIRST (same visual_id persistence)
            if v_id in self._active_visuals:
                existing = self._active_visuals[v_id]
                if self.normalize_key(existing.concept) == key:
                    self.animation_engine.register(v_id, existing)
                    return existing, (time.perf_counter() - t0) * 1000.0

            # 2. Warm In-Memory Cache check SECOND (avoids disk GLB reload on repeat/fresh visual_id)
            if key in self._cache:
                template = self._cache[key]
                version = self._visual_versions.get(v_id, 0) + 1
                self._visual_versions[v_id] = version
                # If no active visual holds `template`, reuse directly; otherwise zero-copy clone
                in_use = any(m is template for m in self._active_visuals.values())
                if not in_use:
                    template.visual_id = v_id
                    template.version = version
                    model_hit = template
                else:
                    model_hit = _clone_model_sharing_geometry(template, concept, v_id, version)
                self._active_visuals[v_id] = model_hit
                self.animation_engine.register(v_id, model_hit)
                return model_hit, (time.perf_counter() - t0) * 1000.0

        # 3. Validate concept & check local curated catalogue / GLB assets
        eligibility = validate_concept(concept)
        asset_required_concepts = {"planet.jupiter", "planet.earth", "atom.oxygen", "molecule.oxygen"}

        lookup_terms = [concept]
        if eligibility.identity is not None and eligibility.identity.canonical_id == "object.animal":
            lookup_terms.append(eligibility.identity.subtype)

        indexed_exact = None
        if self.asset_retriever is not None:
            for term in lookup_terms:
                try:
                    candidate = self.asset_retriever.resolve(term)
                    if candidate is not None and int(candidate[1].get("match_rank", 99)) <= 1:
                        indexed_exact = candidate
                        break
                except Exception:
                    indexed_exact = None
            if indexed_exact is not None and (
                not eligibility.available or eligibility.identity.canonical_id in asset_required_concepts
            ):
                from integration.generation.representation_planner import ConceptIdentity, RepresentationEligibility
                identity = ConceptIdentity(
                    "asset." + "_".join(key.split()),
                    "curated_asset",
                    key,
                    (key,),
                    ("exact catalogue name or alias match",),
                )
                eligibility = RepresentationEligibility(
                    concept, identity, FidelityLevel.EXACT, 0.95, ("matched exact catalogue metadata",), True
                )

        curated_exact = None
        if indexed_exact is None and self.asset_resolver is not None:
            for term in lookup_terms:
                try:
                    curated = self.asset_resolver.resolve(term)
                    if curated is not None:
                        curated_exact = curated
                        break
                except Exception:
                    curated_exact = None
            if curated_exact is not None and (
                not eligibility.available or eligibility.identity.canonical_id in asset_required_concepts
            ):
                from integration.generation.representation_planner import ConceptIdentity, RepresentationEligibility
                identity = ConceptIdentity(
                    "asset." + "_".join(key.split()),
                    "curated_asset",
                    key,
                    (key,),
                    ("curated asset metadata name or alias matches the requested concept",),
                )
                eligibility = RepresentationEligibility(
                    concept, identity, FidelityLevel.EXACT, 0.95, ("matched exact curated asset metadata",), True
                )

        if not eligibility.available:
            raise RepresentationUnavailableError(eligibility)

        canonical = eligibility.identity.canonical_id
        if indexed_exact is None and curated_exact is None and canonical in asset_required_concepts:
            raise RepresentationUnavailableError(
                type(eligibility)(
                    eligibility.concept,
                    eligibility.identity,
                    FidelityLevel.UNAVAILABLE,
                    0.0,
                    ("no exact single-entity template is available",),
                    False,
                )
            )

        if indexed_exact is not None or curated_exact is not None:
            model, _metadata = indexed_exact or curated_exact
            model.concept = concept
            self._apply_visual_quality(model, canonical, eligibility)
            with self._lock:
                model.visual_id = v_id
                model.version = self._visual_versions.get(v_id, 0) + 1
                model.metadata.update({
                    "canonical_concept_id": canonical,
                    "entity_type": eligibility.identity.entity_type,
                    "entity_subtype": eligibility.identity.subtype,
                    "aliases": list(eligibility.identity.aliases),
                    "required_features": list(eligibility.identity.distinguishing_features),
                    "representation_fidelity": eligibility.fidelity.value,
                    "representation_confidence": eligibility.confidence,
                    "validation_reasons": list(eligibility.validation_reasons),
                })
                self._visual_versions[v_id] = model.version
                self._cache[key] = _clone_model_sharing_geometry(model, concept, f"cache_{key}", 1)
                self._active_visuals[v_id] = model
                self.animation_engine.register(v_id, model)
            return model, (time.perf_counter() - t0) * 1000.0

        local_disk_asset = self.ordinary_builder.find_local_asset(key)
        if local_disk_asset is not None:
            local_disk_asset.concept = concept
            self._apply_visual_quality(local_disk_asset, canonical, eligibility)
            with self._lock:
                local_disk_asset.visual_id = v_id
                local_disk_asset.version = self._visual_versions.get(v_id, 0) + 1
                self._visual_versions[v_id] = local_disk_asset.version
                self._cache[key] = _clone_model_sharing_geometry(local_disk_asset, concept, f"cache_{key}", 1)
                self._active_visuals[v_id] = local_disk_asset
                self.animation_engine.register(v_id, local_disk_asset)
            return local_disk_asset, (time.perf_counter() - t0) * 1000.0

        # 4. Procedural 3D / Domain Template construction
        cat = RepresentationPlanner.select_category(concept, plan)
        model: Optional[Model3D] = None
        canonical_concept = eligibility.identity.subtype

        if cat in (RepresentationCategory.SCIENTIFIC_MODEL, RepresentationCategory.TECHNICAL_ASSEMBLY):
            model = self._build_scientific_or_technical(canonical_concept, canonical_concept)

        if model is None:
            model = self.ordinary_builder.build_or_retrieve(canonical_concept)

        model.concept = concept
        self._apply_visual_quality(model, canonical, eligibility)

        with self._lock:
            model.metadata.update({
                "canonical_concept_id": canonical,
                "entity_type": eligibility.identity.entity_type,
                "entity_subtype": eligibility.identity.subtype,
                "aliases": list(eligibility.identity.aliases),
                "required_features": list(eligibility.identity.distinguishing_features),
                "representation_fidelity": eligibility.fidelity.value,
                "representation_confidence": eligibility.confidence,
                "validation_reasons": list(eligibility.validation_reasons),
            })
            model.visual_id = v_id
            current_version = self._visual_versions.get(v_id, 0) + 1
            model.version = current_version
            self._visual_versions[v_id] = current_version
            self._cache[key] = _clone_model_sharing_geometry(model, concept, f"cache_{key}", 1)
            self._active_visuals[v_id] = model
            self.animation_engine.register(v_id, model)
            if canonical == "object.steel_ball":
                self.animation_engine.start(
                    v_id,
                    AnimationConfig(type=AnimationType.SPIN, axis="y", speed=1.0, accelerate=True),
                )

        latency = (time.perf_counter() - t0) * 1000.0
        logger.info("Constructed instant 3D model for '%s' [%s] in %.2f ms", key, cat.value, latency)

        try:
            self._refine_executor.submit(self._run_async_refinement, v_id, key, current_version)
        except RuntimeError:
            pass

        return model, latency

    @staticmethod
    def _apply_visual_quality(model: Model3D, canonical_id: str, eligibility=None) -> None:
        result = enhance_and_validate(model, canonical_id)
        if eligibility is not None and eligibility.identity is not None:
            model.metadata.update({
                "canonical_concept_id": eligibility.identity.canonical_id,
                "entity_type": eligibility.identity.entity_type,
                "entity_subtype": eligibility.identity.subtype,
                "aliases": list(eligibility.identity.aliases),
                "required_features": list(eligibility.identity.distinguishing_features),
                "representation_fidelity": eligibility.fidelity.value,
                "representation_confidence": eligibility.confidence,
                "validation_reasons": list(eligibility.validation_reasons),
            })
        model.metadata["visual_quality"] = {
            "passed": result.passed,
            "score": result.score,
            "reasons": list(result.reasons),
            "mesh_count": result.mesh_count,
            "triangle_count": result.triangle_count,
        }
        if not result.passed:
            raise RepresentationQualityError(model.concept, result)

    def _build_scientific_or_technical(self, concept: str, key: str) -> Optional[Model3D]:
        """Routes to domain-specific scientific and technical templates."""
        if any(w in key for w in ("atom", "bohr", "electron", "proton", "nucleus", "quantum")):
            return build_atom_model(concept)
        elif any(w in key for w in ("molecule", "water", "h2o", "co2", "methane", "ch4", "salt", "nacl", "chemical", "bond")):
            return build_molecule_model(concept)
        elif any(w in key for w in ("solar system", "planet", "sun", "orbit", "earth", "mars", "jupiter", "saturn")):
            return build_solar_system_model(concept)
        elif any(w in key for w in ("wave", "frequency", "sinusoid", "oscillation")):
            return build_wave_model(concept)
        elif any(w in key for w in ("heart", "cardiac")):
            return build_heart_model(concept)
        elif any(w in key for w in ("gear", "mechanical", "piston", "engine", "assembly")):
            return build_mechanical_assembly_model(concept)
        elif any(w in key for w in ("circuit", "resistor", "battery", "electrical")):
            return build_circuit_model(concept)
        return None

    def update_representation(self, visual_id: str, updates: dict) -> Optional[Model3D]:
        """Updates an existing active 3D representation in-place."""
        with self._lock:
            model = self._active_visuals.get(visual_id)
            if model is None:
                return None

            with model._lock:
                new_version = model.version + 1
                model.version = new_version
                self._visual_versions[visual_id] = new_version

                if "scale" in updates and updates["scale"] is not None:
                    s = float(updates["scale"])
                    model.root.scale[:] = [s, s, s]
                if "position" in updates and updates["position"] is not None:
                    pos = updates["position"]
                    pos_3 = [float(pos[0]), float(pos[1]), float(pos[2]) if len(pos) >= 3 else 0.0]
                    model.root.position[:] = pos_3
                    model.metadata["screen_position"] = pos_3
                if "color" in updates and updates["color"] is not None:
                    for mesh in model.get_meshes():
                        mesh.material.diffuse_color = updates["color"]
                        mesh.colors = None

            self.animation_engine.rebase(visual_id)
            return model

    def animate_representation(self, visual_id: str, config: AnimationConfig, request_id: Optional[str] = None) -> str:
        with self._lock:
            model = self._active_visuals.get(visual_id)
            if model is None:
                raise ValueError(f"No active representation for visual_id '{visual_id}'")
            self.animation_engine.register(visual_id, model)
            return self.animation_engine.start(visual_id, config, model_3d=model, request_id=request_id)

    def pause_animation(self, visual_id: str, track_id: Optional[str] = None) -> bool:
        return self.animation_engine.pause(visual_id, track_id)

    def resume_animation(self, visual_id: str, track_id: Optional[str] = None) -> bool:
        return self.animation_engine.resume(visual_id, track_id)

    def stop_animation(self, visual_id: str, track_id: Optional[str] = None) -> bool:
        return self.animation_engine.stop(visual_id, track_id)

    def adjust_animation_speed(self, visual_id: str, factor: float) -> bool:
        return self.animation_engine.adjust_speed(visual_id, factor)

    def set_animation_diagnostic_sink(self, sink) -> None:
        self.animation_engine.set_diagnostic_sink(sink)

    def animation_compatibility(self, visual_id: str, config: AnimationConfig):
        return self.animation_engine.compatible(visual_id, config)

    def remove_representation(self, visual_id: str) -> None:
        """Removes a visual from active scene tracking."""
        with self._lock:
            self.animation_engine.unregister(visual_id)
            self._active_visuals.pop(visual_id, None)

    def _run_async_refinement(self, visual_id: str, key: str, task_version: int) -> None:
        """Background thread refining model materials and geometry without blocking main loop."""
        time.sleep(0.08)
        with self._lock:
            current_version = self._visual_versions.get(visual_id)
            if current_version != task_version:
                return
            model = self._active_visuals.get(visual_id)
            if model is None:
                return

        with model._lock:
            for mesh in model.get_meshes():
                mesh.material.specular_coeff = min(0.6, mesh.material.specular_coeff + 0.15)
                mesh.material.shininess = 32.0

        if self.on_refinement_complete:
            try:
                self.on_refinement_complete(model)
            except Exception:
                pass

    def shutdown(self) -> None:
        with self._lock:
            self.animation_engine.shutdown()
            self._refine_executor.shutdown(wait=False)
