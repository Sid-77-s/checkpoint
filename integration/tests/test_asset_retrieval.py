"""
integration/tests/test_asset_retrieval.py — Focused tests for Local 3D Asset Retrieval Layer.

Covers:
1. Exact concept lookup succeeds.
2. Synonym and alias lookup succeeds.
3. Permitted licence is accepted.
4. Unknown, missing, or unapproved licence is rejected.
5. Missing GLB file triggers procedural fallback without crashing.
6. Malformed GLB triggers procedural fallback without crashing.
7. Valid GLB loads through existing importer and reaches renderer.
8. Repeated retrieval uses in-memory cache.
9. Existing procedural representations remain intact.
10. GLB importer and GenerationEngine lifecycle preservation.
"""

import json
from pathlib import Path
import numpy as np
import pytest

from integration.generation.asset_catalogue import build_catalogue
from integration.generation.asset_retrieval import (
    LicensePolicy,
    Local3DAssetRetriever,
    RetrievalResult,
)
from integration.generation.engine import GenerationEngine
from integration.generation.instant_engine import InstantRepresentationEngine
from integration.generation.model3d import Model3D, load_glb
from integration.generation.renderer3d import SoftwareRenderer3D
from integration.generation.schemas import GenerationRequest, JobState
from MagicMirror_Visualisation.src.perception.assets import ConceptAssetStore

FIXTURE_PATH = Path("integration/tests/fixtures/glb_real_world/BoxTextured.glb")


def _setup_fixture_model(dest_path: Path) -> Path:
    """Copies real GLB fixture to dest_path."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    dest_path.write_bytes(FIXTURE_PATH.read_bytes())
    return dest_path


def _create_test_catalogue(tmp_path: Path, records: dict) -> Path:
    """Builds a SQLite catalogue from dictionary records."""
    meta_file = tmp_path / "metadata.json"
    meta_file.write_text(json.dumps(records), encoding="utf-8")
    db_file = tmp_path / "catalogue.sqlite"
    build_catalogue(meta_file, db_file)
    return db_file


# ---------------------------------------------------------------------------
# Test Cases 1 & 2: Exact and Synonym / Alias Lookups
# ---------------------------------------------------------------------------

def test_exact_concept_lookup_succeeds(tmp_path):
    """Case 1: Exact concept name match in catalogue succeeds."""
    models_dir = tmp_path / "models"
    _setup_fixture_model(models_dir / "red_apple.glb")

    db_path = _create_test_catalogue(tmp_path, {
        "apple-001": {
            "name": "Red Apple",
            "license": "CC0",
            "path": "red_apple.glb",
            "author": "Botanical Studio",
            "attribution": "Red Apple by Botanical Studio under CC0",
        }
    })

    retriever = Local3DAssetRetriever(database_path=db_path, models_dir=models_dir)
    res = retriever.retrieve("Red Apple")

    assert res.success is True
    assert res.model is not None
    assert res.model.concept == "Red Apple"
    assert res.metadata["author"] == "Botanical Studio"
    assert res.metadata["license"] == "CC0"
    assert res.metadata["match_rank"] == 0


def test_synonym_and_alias_lookup_succeeds(tmp_path):
    """Case 2: Lookup via alias or synonym resolves correctly."""
    models_dir = tmp_path / "models"
    _setup_fixture_model(models_dir / "wooden_chair.glb")

    db_path = _create_test_catalogue(tmp_path, {
        "chair-001": {
            "name": "Wooden Armchair",
            "aliases": ["wooden chair", "reading seat"],
            "synonyms": ["lounge chair"],
            "license": "CC-BY-4.0",
            "path": "wooden_chair.glb",
            "author": "WoodCraft",
            "attribution": "Armchair by WoodCraft",
        }
    })

    # Test alias in record
    retriever = Local3DAssetRetriever(
        database_path=db_path,
        models_dir=models_dir,
        allowed_licenses=["CC-BY-4.0"],
    )
    alias_res = retriever.retrieve("wooden chair")
    assert alias_res.success is True
    assert alias_res.model is not None
    assert alias_res.metadata["match_rank"] == 1

    # Test configured external synonyms
    configured_retriever = Local3DAssetRetriever(
        database_path=db_path,
        models_dir=models_dir,
        allowed_licenses=["CC-BY-4.0"],
        synonyms={"office seat": ["wooden armchair"]},
    )
    syn_res = configured_retriever.retrieve("office seat")
    assert syn_res.success is True
    assert syn_res.model is not None


# ---------------------------------------------------------------------------
# Test Cases 3 & 4: Licence Verification
# ---------------------------------------------------------------------------

def test_permitted_license_accepted(tmp_path):
    """Case 3: Explicitly permitted licence in allowlist is accepted."""
    models_dir = tmp_path / "models"
    _setup_fixture_model(models_dir / "vintage_lamp.glb")

    db_path = _create_test_catalogue(tmp_path, {
        "lamp-001": {
            "name": "Vintage Lamp",
            "license": "MIT",
            "path": "vintage_lamp.glb",
            "author": "LightHouse",
            "source": "https://example.com/lamp",
        }
    })

    retriever = Local3DAssetRetriever(
        database_path=db_path,
        models_dir=models_dir,
        allowed_licenses=["mit", "apache-2.0"],
    )
    res = retriever.retrieve("Vintage Lamp")
    assert res.success is True
    assert res.model is not None
    assert res.metadata["license"] == "MIT"
    assert res.metadata["source"] == "https://example.com/lamp"


def test_unknown_or_missing_or_unapproved_license_rejected(tmp_path):
    """Case 4: Missing, unknown, or unapproved licences are rejected."""
    models_dir = tmp_path / "models"
    _setup_fixture_model(models_dir / "asset_a.glb")
    _setup_fixture_model(models_dir / "asset_b.glb")
    _setup_fixture_model(models_dir / "asset_c.glb")

    db_path = _create_test_catalogue(tmp_path, {
        "no-lic": {
            "name": "Unlicensed Asset",
            "license": None,
            "path": "asset_a.glb",
        },
        "unknown-lic": {
            "name": "Unknown License Asset",
            "license": "unknown",
            "path": "asset_b.glb",
        },
        "proprietary-lic": {
            "name": "Proprietary Asset",
            "license": "NC-ND-NonCommercial",
            "path": "asset_c.glb",
        },
    })

    # Strict default policy
    retriever = Local3DAssetRetriever(
        database_path=db_path,
        models_dir=models_dir,
        allowed_licenses=["CC0", "MIT"],
    )

    # Missing license rejected
    res_none = retriever.retrieve("Unlicensed Asset")
    assert res_none.success is False
    assert "missing" in res_none.diagnostic

    # Unknown license rejected
    res_unk = retriever.retrieve("Unknown License Asset")
    assert res_unk.success is False
    assert "unknown" in res_unk.diagnostic

    # Unapproved license rejected
    res_prop = retriever.retrieve("Proprietary Asset")
    assert res_prop.success is False
    assert "not_permitted" in res_prop.diagnostic

    # Permissive mode test
    permissive_retriever = Local3DAssetRetriever(
        database_path=db_path,
        models_dir=models_dir,
        allow_unknown_license=True,
    )
    res_permissive = permissive_retriever.retrieve("Unlicensed Asset")
    assert res_permissive.success is True


# ---------------------------------------------------------------------------
# Test Cases 5 & 6: Missing and Malformed Assets Fall Back to Procedural
# ---------------------------------------------------------------------------

def test_missing_glb_file_triggers_procedural_fallback(tmp_path):
    """Case 5: Missing GLB file on disk triggers procedural fallback without error."""
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    # Note: missing_chair.glb is intentionally NOT created on disk

    db_path = _create_test_catalogue(tmp_path, {
        "missing-chair": {
            "name": "Modern Chair",
            "aliases": ["chair"],
            "license": "CC0",
            "path": "missing_chair.glb",
        }
    })

    retriever = Local3DAssetRetriever(database_path=db_path, models_dir=models_dir)
    res = retriever.retrieve("chair")
    assert res.success is False
    assert "does not exist locally" in res.diagnostic

    # Test integration pipeline fallback
    engine = InstantRepresentationEngine(
        catalogue_db=db_path,
        library_dir=models_dir,
        asset_retriever=retriever,
    )
    try:
        model, latency = engine.get_or_create_representation("chair", "test-chair-id")
        # Successfully constructed procedural chair
        assert model is not None
        assert model.visual_id == "test-chair-id"
        assert model.category == "3D_OBJECT"
        assert "asset_source" not in model.metadata  # Confirms it is procedural
    finally:
        engine.shutdown()


def test_malformed_glb_triggers_procedural_fallback(tmp_path):
    """Case 6: Corrupt GLB file triggers procedural fallback safely."""
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    bad_glb = models_dir / "corrupt_apple.glb"
    bad_glb.write_bytes(b"NOT_A_VALID_GLB_BINARY_DATA_CORRUPT")

    db_path = _create_test_catalogue(tmp_path, {
        "bad-apple": {
            "name": "Corrupt Apple",
            "aliases": ["apple"],
            "license": "CC0",
            "path": "corrupt_apple.glb",
        }
    })

    retriever = Local3DAssetRetriever(database_path=db_path, models_dir=models_dir)
    res = retriever.retrieve("apple")
    assert res.success is False
    assert "rejected" in res.diagnostic or "GLB" in res.diagnostic

    # Test integration pipeline fallback
    engine = InstantRepresentationEngine(
        catalogue_db=db_path,
        library_dir=models_dir,
        asset_retriever=retriever,
    )
    try:
        model, _ = engine.get_or_create_representation("apple", "test-bad-apple-id")
        assert model is not None
        assert model.visual_id == "test-bad-apple-id"
        assert model.category == "3D_OBJECT"
        # Procedural apple has body and stem meshes
        all_meshes = model.get_all_meshes_with_transforms()
        assert len(all_meshes) >= 2
    finally:
        engine.shutdown()


# ---------------------------------------------------------------------------
# Test Cases 7 & 8: GLB Importer, Renderer Compatibility, and Cache
# ---------------------------------------------------------------------------

def test_valid_glb_loads_through_existing_importer_and_renders(tmp_path):
    """Case 7: Valid GLB imports with geometry/materials and renders onto canvas."""
    models_dir = tmp_path / "models"
    _setup_fixture_model(models_dir / "cube_artifact.glb")

    db_path = _create_test_catalogue(tmp_path, {
        "cube-001": {
            "name": "Textured Box",
            "license": "CC0",
            "path": "cube_artifact.glb",
            "author": "Khronos Group",
            "attribution": "Sample model by Khronos Group",
        }
    })

    retriever = Local3DAssetRetriever(database_path=db_path, models_dir=models_dir)
    res = retriever.retrieve("Textured Box")

    assert res.success is True
    model = res.model
    assert model is not None
    assert len(model.get_all_meshes_with_transforms()) >= 1
    assert res.metadata["author"] == "Khronos Group"

    # Test rendering through software 3D renderer
    canvas = np.zeros((256, 256, 3), dtype=np.uint8)
    renderer = SoftwareRenderer3D()
    rendered = renderer.render(canvas, model, bbox=(0.0, 0.0, 1.0, 1.0), t=0.0)
    assert rendered is True
    assert np.count_nonzero(canvas) > 0


def test_repeated_retrieval_uses_cache(tmp_path):
    """Case 8: Repeated retrieval retrieves the cached instance."""
    models_dir = tmp_path / "models"
    _setup_fixture_model(models_dir / "cached_box.glb")

    db_path = _create_test_catalogue(tmp_path, {
        "box-cache": {
            "name": "Cached Box",
            "license": "CC0",
            "path": "cached_box.glb",
        }
    })

    retriever = Local3DAssetRetriever(database_path=db_path, models_dir=models_dir)
    res1 = retriever.retrieve("Cached Box")
    assert res1.success is True

    # Second retrieval
    res2 = retriever.retrieve("Cached Box")
    assert res2.success is True
    assert res2.model is res1.model
    assert "cached" in res2.diagnostic.lower()


# ---------------------------------------------------------------------------
# Test Cases 9 & 10: Regression Tests & GenerationEngine Lifecycle
# ---------------------------------------------------------------------------

def test_existing_procedural_fallback_preservation(tmp_path):
    """Case 9: Procedural representations remain functional without catalogue hits."""
    engine = InstantRepresentationEngine(library_dir=tmp_path / "models")
    try:
        # Physical objects
        for concept in ["apple", "chair", "car", "tree", "dog"]:
            model, _ = engine.get_or_create_representation(concept, f"vis_{concept}")
            assert model.category == "3D_OBJECT"
            assert len(model.get_all_meshes_with_transforms()) > 0

        # Scientific models
        for concept in ["atom", "water molecule", "solar system", "wave"]:
            model, _ = engine.get_or_create_representation(concept, f"vis_{concept}")
            assert model.category == "SCIENTIFIC_MODEL"
            assert len(model.get_all_meshes_with_transforms()) > 0
    finally:
        engine.shutdown()


def test_generation_engine_lifecycle_and_move_preservation(tmp_path):
    """Case 10: GenerationEngine integration with asset store, MOVE preserves visual_id."""
    models_dir = tmp_path / "models"
    _setup_fixture_model(models_dir / "showcase_box.glb")

    db_path = _create_test_catalogue(tmp_path, {
        "box-showcase": {
            "name": "Showcase Box",
            "license": "CC0",
            "path": "showcase_box.glb",
            "author": "Studio",
        }
    })

    store = ConceptAssetStore()
    retriever = Local3DAssetRetriever(database_path=db_path, models_dir=models_dir)
    engine = GenerationEngine(
        asset_store=store,
        asset_dir=tmp_path / "assets",
        asset_retriever=retriever,
        catalogue_db=db_path,
    )
    try:
        req = GenerationRequest(
            concept="Showcase Box",
            visual_id="stable_vis_42",
            prefer_3d=True,
        )
        job = engine.request_generation(req)
        assert job.status == JobState.READY
        assert job.result is not None
        assert job.result.model_3d is not None
        assert job.result.model_3d.visual_id == "stable_vis_42"

        # Asset store registration check
        asset = store.get_asset("Showcase Box")
        assert asset is not None
        assert asset.is_3d is True
        assert asset.model_3d.metadata["author"] == "Studio"

        # MOVE / update representation preserves model and visual_id
        updated = engine.update_representation("stable_vis_42", {"position": [0.5, 0.2, 0.0]})
        assert updated is not None
        assert updated.visual_id == "stable_vis_42"
        assert updated.root.position[0] == pytest.approx(0.5)
    finally:
        engine.shutdown()

