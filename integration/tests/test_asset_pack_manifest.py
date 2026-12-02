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
    payload = json.loads(open(path, encoding="utf-8").read())
    planned = [item for item in payload["assets"] if item["id"].startswith("planned-")]
    populated = [item for item in payload["assets"] if item["id"].startswith("starter-")]
    report = validate_manifest(path)
    assert len(planned) == 37
    assert report["total"] == len(payload["assets"])
    assert report["valid_count"] == len(populated)
    assert report["excluded_count"] == len(planned)
    assert {item["id"] for item in report["valid"]} == {item["id"] for item in populated}
    assert all(all(item.get(key) for key in ("license", "source_url", "author", "attribution", "required_notice")) for item in populated)
    assert {"everyday objects", "animals and nature", "anatomy and science", "space", "vehicles and machinery", "geometry and education"} <= {
        item["category"] for item in planned
    }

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
