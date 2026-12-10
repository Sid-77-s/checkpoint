"""Manifest validation and offline catalogue export for curated GLB packs."""
from __future__ import annotations

import argparse
import json
import math
import sqlite3
import struct
import tempfile
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np

from integration.generation.asset_retrieval import DEFAULT_ALLOWED_LICENSES
from integration.generation.asset_catalogue import build_catalogue
from integration.generation.model3d import load_glb


def _valid_glb(path: Path) -> tuple[bool, str]:
    """Check GLB container and importer output for usable finite geometry."""
    try:
        raw = path.read_bytes()
        if len(raw) < 20:
            return False, "truncated GLB"
        magic, version, declared = struct.unpack_from("<4sII", raw)
        if magic != b"glTF" or version != 2 or declared != len(raw):
            return False, "invalid GLB header or length"
        model = load_glb(path)
        meshes = model.get_all_meshes_with_transforms()
        if not meshes:
            return False, "no mesh geometry"
        for mesh, transform in meshes:
            if mesh.vertices.size == 0 or mesh.faces.size == 0:
                return False, "empty mesh geometry"
            if not all(np.isfinite(x).all() for x in (mesh.vertices, transform)):
                return False, "non-finite vertex or transform"
            if not math.isfinite(float(mesh.vertices.min())) or not math.isfinite(float(mesh.vertices.max())):
                return False, "non-finite bounds"
            if (mesh.faces < 0).any() or (mesh.faces >= len(mesh.vertices)).any():
                return False, "face index outside vertex bounds"
        return True, "ok"
    except Exception as exc:
        return False, f"GLB parse failed: {exc}"


def validate_manifest(manifest_path: str | Path, allowed_licenses=None) -> dict[str, Any]:
    """Validate a manifest, returning report and eligible catalogue records.

    Supports both legacy ``"assets"`` packs (resolving ``path.parent / file``)
    and v2.0.0 ``"models"`` packs (resolving ``path.parent / "models" / file``).
    Unverified/planned entries are excluded, and path traversal is rejected.
    """
    path = Path(manifest_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("manifest must be an object with an assets or models list")

    if isinstance(payload.get("assets"), list):
        is_v2_models = False
        entries = payload["assets"]
    elif isinstance(payload.get("models"), list):
        is_v2_models = True
        entries = payload["models"]
    else:
        raise ValueError("manifest must be an object with an assets or models list")

    allow = {str(x).strip().casefold() for x in (allowed_licenses or DEFAULT_ALLOWED_LICENSES)}
    pack_root = path.parent.resolve()
    models_root = (path.parent / "models").resolve()
    report: dict[str, Any] = {
        "manifest": str(path),
        "manifest_version": str(payload.get("manifest_version") or payload.get("schema_version") or "1"),
        "total": len(entries),
        "valid": [],
        "excluded": [],
    }
    seen: set[str] = set()
    records: dict[str, Any] = {}

    for index, entry in enumerate(entries):
        reason = None
        if not isinstance(entry, dict):
            entry = {}
            reason = "entry must be an object"

        uid_raw = (entry.get("uid") or entry.get("id")) if is_v2_models else entry.get("id")
        uid = str(uid_raw or "").strip()
        name = str(entry.get("name") or "").strip()
        if reason is None and (not uid or not name):
            reason = "id and name are required"
        if reason is None and uid in seen:
            reason = "duplicate id"
        seen.add(uid)

        license_value = str(entry.get("license") or "").strip()
        if reason is None and license_value.casefold() not in allow:
            reason = "missing or non-allowlisted license"

        if is_v2_models:
            source_url = str(entry.get("source_url") or "").strip()
            if reason is None and source_url:
                parsed_source = urlparse(source_url)
                if parsed_source.scheme not in {"http", "https"} or not parsed_source.netloc:
                    reason = "source URL must be an absolute HTTP(S) URL"
            author = str(entry.get("author") or payload.get("author") or "Magic Mirror Spatial AI Team").strip()
            attribution = str(entry.get("attribution") or f"{name} ({license_value})").strip()
            relative = str(entry.get("file") or "").strip()
            candidate = (models_root / relative).resolve() if relative else None
            if reason is None and (
                not relative
                or candidate is None
                or not candidate.is_relative_to(models_root)
                or not candidate.is_relative_to(pack_root)
                or candidate == models_root
            ):
                reason = "file must be pack-relative"
            record_path = relative if relative.startswith("models/") else f"models/{relative}"
        else:
            source_url = str(entry.get("source_url") or "").strip()
            author = str(entry.get("author") or "").strip()
            attribution = str(entry.get("attribution") or "").strip()
            if reason is None and not all((source_url, author, attribution)):
                reason = "source URL, author, and attribution are required"
            if reason is None:
                parsed_source = urlparse(source_url)
                if parsed_source.scheme not in {"http", "https"} or not parsed_source.netloc:
                    reason = "source URL must be an absolute HTTP(S) URL"
            relative = str(entry.get("file") or "").strip()
            candidate = (path.parent / relative).resolve() if relative else None
            if reason is None and (
                not relative
                or candidate is None
                or not candidate.is_relative_to(pack_root)
                or candidate == pack_root
            ):
                reason = "file must be pack-relative"
            record_path = relative

        if reason is None and (candidate is None or not candidate.is_file() or candidate.suffix.casefold() != ".glb"):
            reason = "model file missing"
        if reason is None and candidate is not None:
            ok, detail = _valid_glb(candidate)
            if not ok:
                reason = detail

        if reason:
            report["excluded"].append({
                "index": index,
                "id": uid_raw,
                "name": entry.get("name"),
                "reason": reason,
            })
            continue

        report["valid"].append({"id": uid, "name": name, "file": relative})
        records[uid] = {
            "name": name,
            "path": record_path,
            "license": license_value,
            "source_url": source_url,
            "source": source_url or "local_pack",
            "author": author,
            "attribution": attribution,
            "category": entry.get("category", ""),
            "subcategory": entry.get("subcategory", ""),
            "aliases": entry.get("aliases", []),
            "description": entry.get("description", ""),
            "fileType": "glb",
        }

    report["valid_count"] = len(report["valid"])
    report["excluded_count"] = len(report["excluded"])
    report["_records"] = records
    return report


def build_pack_catalogue(
    manifest_path: str | Path,
    database_path: str | Path,
    allowed_licenses=None,
) -> dict[str, Any]:
    """Validate and index only eligible local files using existing SQLite schema."""
    report = validate_manifest(manifest_path, allowed_licenses)
    records = report.pop("_records")
    if records:
        with tempfile.TemporaryDirectory() as tmpdir:
            metadata = Path(tmpdir) / "validated.json"
            metadata.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
            report["indexed_records"] = build_catalogue(metadata, database_path)
    else:
        # Create the existing catalogue schema even when no entries qualify.
        with sqlite3.connect(str(database_path)) as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS assets ("
                "asset_key TEXT PRIMARY KEY, uid TEXT NOT NULL, name TEXT NOT NULL, "
                "description TEXT NOT NULL, tags TEXT NOT NULL, license TEXT, author TEXT, "
                "source_url TEXT, source TEXT, file_type TEXT, search_text TEXT NOT NULL, "
                "raw_json TEXT NOT NULL)"
            )
            db.commit()
        report["indexed_records"] = 0
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Validate and index a curated local GLB pack")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--database", type=Path, help="SQLite catalogue path; omit for validation only")
    args = parser.parse_args(argv)
    report = build_pack_catalogue(args.manifest, args.database) if args.database else validate_manifest(args.manifest)
    report.pop("_records", None)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["excluded_count"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
