import json
import shutil

from integration.generation.asset_pack import build_pack_catalogue, validate_manifest
from integration.generation.asset_catalogue import search_catalogue
from integration.generation.asset_retrieval import Local3DAssetRetriever


FIXTURE = "integration/tests/fixtures/glb_real_world/BoxTextured.glb"


def _manifest(tmp_path, entries):
    pack = tmp_path / "pack"
    pack.mkdir()
    (pack / "models").mkdir()
    path = pack / "manifest.json"
    path.write_text(json.dumps({"schema_version": 1, "assets": entries}), encoding="utf-8")
    return pack, path


def _entry(file="models/box.glb", **overrides):
    item = {
        "id": "fixture-box", "name": "Fixture Box", "category": "geometry",
        "file": file, "license": "CC0", "source_url": "https://example.org/box",
        "author": "Fixture Author", "attribution": "Fixture Box by Fixture Author",
        "aliases": ["test cube"],
    }
    item.update(overrides)
    return item


def test_starter_manifest_retains_37_targets_and_validates_populated_models():
    path = "assets/starter_pack/manifest.json"
    with open(path, encoding="utf-8") as fh:
        payload = json.load(fh)
    assert payload.get("manifest_version") == "2.0.0"
    models = payload["models"]
    assert len(models) == 220
    report = validate_manifest(path)
    assert report["total"] == 220
    assert report["valid_count"] == 220
    assert report["excluded_count"] == 0
    assert {item["id"] for item in report["valid"]} == {item["uid"] for item in models}
    assert all(
        all(item.get(key) for key in ("uid", "name", "file", "license", "category"))
        for item in models
    )
    assert {
        "Astronomy and Space",
        "Chemistry and the Periodic Table",
        "Physics and Mathematics",
        "Biology and Human Anatomy",
        "Animals and Wildlife",
        "Everyday Objects and Furniture",
    } <= {item["category"] for item in models}


def test_root_manifest_validates_all_220_models():
    report = validate_manifest("assets/manifest.json")
    assert report["total"] == 220
    assert report["valid_count"] == 220
    assert report["excluded_count"] == 0

def test_manifest_rejects_unknown_license_missing_file_and_malformed_glb(tmp_path):
    pack, manifest = _manifest(tmp_path, [
        _entry(id="unknown", license=None),
        _entry(id="missing", name="Missing", file="models/missing.glb"),
        _entry(id="bad", name="Bad", file="models/bad.glb"),
    ])
    (pack / "models/bad.glb").write_bytes(b"not glb")
    report = validate_manifest(manifest)
    assert report["valid_count"] == 0
    reasons = {x["id"]: x["reason"] for x in report["excluded"]}
    assert reasons["unknown"] == "missing or non-allowlisted license"
    assert reasons["missing"] == "model file missing"
    assert "GLB" in reasons["bad"]


def test_successful_manifest_validation_indexing_and_retrieval(tmp_path):
    pack, manifest = _manifest(tmp_path, [_entry()])
    shutil.copyfile(FIXTURE, pack / "models/box.glb")
    report = validate_manifest(manifest)
    assert report["valid_count"] == 1
    db = tmp_path / "catalogue.sqlite"
    indexed = build_pack_catalogue(manifest, db)
    assert indexed["indexed_records"] == 1
    row = search_catalogue(db, "Fixture Box")[0]
    assert row["license"] == "CC0"
    retriever = Local3DAssetRetriever(database_path=db, models_dir=pack)
    result = retriever.retrieve("Fixture Box")
    assert result.success
    assert result.asset_path == pack / "models/box.glb"
    assert result.metadata["attribution"] == "Fixture Box by Fixture Author"


def test_non_allowlisted_license_and_path_escape_are_rejected(tmp_path):
    pack, manifest = _manifest(tmp_path, [
        _entry(id="nc", license="CC-BY-NC-4.0"),
        _entry(id="escape", file="../outside.glb"),
    ])
    shutil.copyfile(FIXTURE, pack / "models/box.glb")
    report = validate_manifest(manifest)
    reasons = {x["id"]: x["reason"] for x in report["excluded"]}
    assert reasons["nc"] == "missing or non-allowlisted license"
    assert reasons["escape"] == "file must be pack-relative"

    # Also verify v2.0.0 "models" manifest rejects path traversal outside models/
    v2_pack = tmp_path / "v2pack"
    v2_pack.mkdir()
    (v2_pack / "models").mkdir()
    shutil.copyfile(FIXTURE, v2_pack / "outside.glb")
    v2_manifest = v2_pack / "manifest.json"
    v2_manifest.write_text(
        json.dumps({
            "manifest_version": "2.0.0",
            "models": [
                {"uid": "v2-escape", "name": "Escape", "file": "../outside.glb", "license": "CC0-1.0"},
            ],
        }),
        encoding="utf-8",
    )
    v2_report = validate_manifest(v2_manifest)
    assert v2_report["valid_count"] == 0
    assert v2_report["excluded"][0]["reason"] == "file must be pack-relative"
