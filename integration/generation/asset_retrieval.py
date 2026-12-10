"""
integration/generation/asset_retrieval.py — Local 3D Asset Retrieval & License Enforcement.
"""
from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple, Union

from integration.generation.asset_catalogue import LocalAssetPackResolver
from integration.generation.model3d import Model3D, load_glb


DEFAULT_ALLOWED_LICENSES: frozenset[str] = frozenset({
    "cc0",
    "cc0-1.0",
    "cc-by",
    "cc-by-4.0",
    "mit",
    "apache-2.0",
})

_UNKNOWN_LICENSE_TOKENS: frozenset[str] = frozenset({
    "unknown",
    "unspecified",
    "none",
    "n/a",
})

DEFAULT_SYNONYMS: Dict[str, List[str]] = {
    "dog": ["puppy", "puppies", "doggy", "doggie", "pup", "pooch", "hound", "canine"],
    "cat": ["kitten", "kittens", "kitty", "kitty cat", "tabby", "feline"],
    "sports car": ["ferrari", "lamborghini", "porsche", "corvette", "mustang", "racecar", "race car", "supercar"],
    "car": ["automobile", "sedan", "vehicle", "suv", "coupe", "tesla", "bmw", "audi", "truck"],
    "coffee mug": ["mug", "coffee cup", "tea cup", "teacup", "cup"],
    "solar system": ["planetary system", "solar system model"],
    "tree": ["trees", "oak", "pine"],
    "plant pot": ["plant", "potted plant", "flower pot", "flowerpot", "houseplant"],
    "dna double helix": ["dna", "dna helix", "genetic code", "double helix"],
    "human heart": ["heart", "cardiac"],
    "human brain": ["brain", "cerebrum"],
    "water molecule": ["water", "h2o"],
    "chair": ["seat", "armchair", "stool"],
    "book": ["manual", "notebook", "textbook", "novel"],
}


def _norm_key(value: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", str(value or "").casefold()))


@dataclass
class LicensePolicy:
    allowed_licenses: Optional[Iterable[str]] = None
    allow_unknown_license: bool = False

    def diagnose(self, license_name: Optional[str]) -> str:
        """Return 'ok', 'missing', 'unknown', or 'not_permitted'."""
        if license_name is None or not str(license_name).strip():
            return "ok" if self.allow_unknown_license else "missing"
        lic_cf = str(license_name).strip().casefold()
        if lic_cf in _UNKNOWN_LICENSE_TOKENS:
            return "ok" if self.allow_unknown_license else "unknown"
        if self.allowed_licenses is None:
            return "ok"
        allowed_set = {str(lic).strip().casefold() for lic in self.allowed_licenses}
        return "ok" if lic_cf in allowed_set else "not_permitted"

    def is_permitted(self, license_name: Optional[str]) -> bool:
        return self.diagnose(license_name) == "ok"


@dataclass
class RetrievalResult:
    concept: str
    success: bool = False
    model: Optional[Model3D] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    asset_path: Optional[Path] = None
    diagnostic: str = ""
    matched: bool = False
    rank: int = 99


class Local3DAssetRetriever:
    """Retrieves 3D models from local database/directory while enforcing license compliance."""

    def __init__(
        self,
        database_path: Optional[Union[str, Path]] = None,
        models_dir: Optional[Union[str, Path]] = None,
        allowed_licenses: Optional[Iterable[str]] = None,
        allow_unknown_license: bool = False,
        synonyms: Optional[Dict[str, List[str]]] = None,
    ) -> None:
        self.database_path = Path(database_path) if database_path else None
        self.models_dir = Path(models_dir) if models_dir else Path("assets/models")
        allowed_set: Optional[Set[str]] = (
            {str(x) for x in allowed_licenses} if allowed_licenses is not None else None
        )
        self.policy = LicensePolicy(allowed_set, allow_unknown_license)
        merged_synonyms: Dict[str, List[str]] = {k: list(v) for k, v in DEFAULT_SYNONYMS.items()}
        if synonyms:
            for canon, syn_list in synonyms.items():
                existing = merged_synonyms.get(canon, [])
                merged_synonyms[canon] = list(dict.fromkeys([*existing, *(syn_list or [])]))
        self.synonyms = merged_synonyms
        self.pack_resolver = LocalAssetPackResolver(
            self.models_dir,
            allowed_licenses=allowed_set,
            allow_unknown_license=allow_unknown_license,
        )
        self._cache: Dict[str, RetrievalResult] = {}

    def _expand_synonym_terms(self, concept: str) -> List[str]:
        norm_concept = _norm_key(concept)
        terms: List[str] = []
        seen: Set[str] = {norm_concept}
        for canon, syn_list in self.synonyms.items():
            canon_norm = _norm_key(canon)
            syn_norms = [_norm_key(s) for s in (syn_list or [])]
            if norm_concept == canon_norm:
                for s in (syn_list or []):
                    sn = _norm_key(s)
                    if sn and sn not in seen:
                        seen.add(sn)
                        terms.append(s)
            elif norm_concept in syn_norms:
                if canon_norm and canon_norm not in seen:
                    seen.add(canon_norm)
                    terms.append(canon)
        return terms

    def _resolve_pack(self, term: str, concept: str, rank: int) -> Optional[RetrievalResult]:
        try:
            resolved = self.pack_resolver.resolve(term)
        except Exception as exc:
            return RetrievalResult(
                concept=concept,
                success=False,
                diagnostic=f"Malformed GLB rejected: {exc}",
                matched=True,
                rank=rank,
            )
        if resolved is None:
            return None
        model, meta = resolved
        model.concept = concept
        meta_copy = dict(meta)
        meta_copy["match_rank"] = rank
        model.metadata.update(meta_copy)
        asset_src = meta_copy.get("asset_source")
        asset_path = Path(asset_src) if asset_src else None
        return RetrievalResult(
            concept=concept,
            success=True,
            model=model,
            metadata=meta_copy,
            asset_path=asset_path,
            diagnostic="Loaded from local curated pack",
            matched=True,
            rank=rank,
        )

    def _query_database(self, concept: str) -> RetrievalResult:
        if not self.database_path or not self.database_path.is_file():
            return RetrievalResult(
                concept=concept,
                success=False,
                diagnostic=f"No local asset matched '{concept}'",
                matched=False,
                rank=99,
            )

        syn_terms = self._expand_synonym_terms(concept)
        search_terms: List[Tuple[str, int]] = [(concept, 0)] + [(t, 1) for t in syn_terms]

        with sqlite3.connect(str(self.database_path)) as db:
            db.row_factory = sqlite3.Row
            rows = db.execute(
                "SELECT uid, name, description, tags, license, author, source_url, source, file_type, raw_json FROM assets"
            ).fetchall()

        scored_matches: List[Tuple[int, str, str, Dict[str, Any]]] = []
        for row in rows:
            raw: Dict[str, Any] = {}
            raw_json = row["raw_json"]
            if raw_json:
                try:
                    parsed = json.loads(raw_json)
                    if isinstance(parsed, dict):
                        raw = parsed
                except (TypeError, json.JSONDecodeError):
                    raw = {}

            meta: Dict[str, Any] = dict(raw)
            for col in ("uid", "name", "description", "tags", "license", "author", "source_url", "source", "file_type"):
                if col not in meta or meta[col] is None:
                    meta[col] = row[col]
            if raw.get("license") is None and row["license"] is None:
                meta["license"] = None

            name = str(meta.get("name") or "")
            uid = str(meta.get("uid") or "")
            aliases = meta.get("aliases") or []
            if isinstance(aliases, str):
                aliases = [aliases]
            if not isinstance(aliases, list):
                aliases = []
            synonyms_list = meta.get("synonyms") or []
            if isinstance(synonyms_list, str):
                synonyms_list = [synonyms_list]
            if not isinstance(synonyms_list, list):
                synonyms_list = []

            name_norm = _norm_key(name)
            alias_norms = {_norm_key(a) for a in [*aliases, *synonyms_list] if str(a).strip()}
            haystack = " ".join(
                str(x)
                for x in (
                    uid,
                    name,
                    meta.get("description") or "",
                    meta.get("tags") or "",
                    " ".join(str(a) for a in aliases),
                    " ".join(str(s) for s in synonyms_list),
                )
            ).casefold()

            best_row_rank: Optional[int] = None
            for term, base_offset in search_terms:
                term_norm = _norm_key(term)
                if not term_norm:
                    continue
                if name_norm == term_norm:
                    cand_rank = base_offset
                elif term_norm in alias_norms:
                    cand_rank = 1
                else:
                    tokens = term_norm.split()
                    if tokens and all(tok in haystack for tok in tokens):
                        cand_rank = 2 + base_offset
                    else:
                        continue
                if best_row_rank is None or cand_rank < best_row_rank:
                    best_row_rank = cand_rank

            if best_row_rank is not None:
                scored_matches.append((best_row_rank, name.casefold(), uid, meta))

        if not scored_matches:
            return RetrievalResult(
                concept=concept,
                success=False,
                diagnostic=f"No local asset matched '{concept}'",
                matched=False,
                rank=99,
            )

        scored_matches.sort(key=lambda item: (item[0], item[1], item[2]))
        models_root = self.models_dir.resolve()
        first_failure: Optional[RetrievalResult] = None

        for match_rank, _, uid, meta in scored_matches:
            lic = meta.get("license")
            lic_diag = self.policy.diagnose(lic)
            if lic_diag != "ok":
                fail = RetrievalResult(
                    concept=concept,
                    success=False,
                    metadata=meta,
                    diagnostic=f"License rejected ({lic_diag}): {lic!r}",
                    matched=True,
                    rank=match_rank,
                )
                if first_failure is None:
                    first_failure = fail
                continue

            name = str(meta.get("name") or "")
            rel_candidates: List[str] = []
            for key in ("path", "file"):
                val = meta.get(key)
                if isinstance(val, str) and val.strip():
                    rel_candidates.append(val.strip())
            source_url = meta.get("source_url")
            if isinstance(source_url, str) and source_url.strip() and not source_url.startswith(("http://", "https://")):
                rel_candidates.append(source_url.strip())
            if uid:
                rel_candidates.append(f"{uid}.glb")
            if name:
                rel_candidates.append(f"{name}.glb")

            candidate_paths: List[Path] = []
            for rel in rel_candidates:
                for base in (self.models_dir, self.models_dir / "models"):
                    cand = (base / rel).resolve()
                    if cand.is_relative_to(models_root) and cand not in candidate_paths:
                        candidate_paths.append(cand)

            existing_file = next((p for p in candidate_paths if p.is_file()), None)
            if existing_file is None:
                fail = RetrievalResult(
                    concept=concept,
                    success=False,
                    metadata=meta,
                    diagnostic=f"Asset file does not exist locally for '{name or uid}'",
                    matched=True,
                    rank=match_rank,
                )
                if first_failure is None:
                    first_failure = fail
                continue

            try:
                model = load_glb(existing_file)
                if not model.get_all_meshes_with_transforms():
                    raise ValueError("GLB contains no mesh geometry")
            except Exception as exc:
                fail = RetrievalResult(
                    concept=concept,
                    success=False,
                    metadata=meta,
                    asset_path=existing_file,
                    diagnostic=f"Malformed GLB rejected ({existing_file}): {exc}",
                    matched=True,
                    rank=match_rank,
                )
                if first_failure is None:
                    first_failure = fail
                continue

            model.concept = concept
            out_meta = dict(meta)
            out_meta["asset_source"] = str(existing_file)
            out_meta["match_rank"] = match_rank
            model.metadata.update(out_meta)
            return RetrievalResult(
                concept=concept,
                success=True,
                model=model,
                metadata=out_meta,
                asset_path=existing_file,
                diagnostic="Loaded from local catalogue",
                matched=True,
                rank=match_rank,
            )

        return first_failure or RetrievalResult(
            concept=concept,
            success=False,
            diagnostic=f"No local asset matched '{concept}'",
            matched=False,
            rank=99,
        )

    def retrieve(self, concept: str) -> RetrievalResult:
        """Retrieve a local 3D asset with structured diagnostics and caching."""
        if not isinstance(concept, str) or not concept.strip():
            return RetrievalResult(
                concept=str(concept or ""),
                success=False,
                diagnostic="Concept must be a non-empty string",
                matched=False,
                rank=99,
            )

        norm_key = _norm_key(concept)
        cached = self._cache.get(norm_key)
        if cached is not None and cached.success and cached.model is not None:
            return RetrievalResult(
                concept=concept,
                success=True,
                model=cached.model,
                metadata=dict(cached.metadata),
                asset_path=cached.asset_path,
                diagnostic="Retrieved from cached in-memory entry",
                matched=True,
                rank=cached.rank,
            )

        # 1. Curated sidecar / folder search
        pack_res = self._resolve_pack(concept, concept, rank=0)
        if pack_res is not None:
            if pack_res.success:
                self._cache[norm_key] = pack_res
                return pack_res
            pack_failure = pack_res
        else:
            pack_failure = None

        # 2. Synonym expansion against curated folder
        for syn_term in self._expand_synonym_terms(concept):
            syn_res = self._resolve_pack(syn_term, concept, rank=1)
            if syn_res is not None and syn_res.success:
                self._cache[norm_key] = syn_res
                return syn_res

        # 3. SQLite catalogue lookup
        db_res = self._query_database(concept)
        if db_res.success:
            self._cache[norm_key] = db_res
            return db_res

        if pack_failure is not None and not db_res.matched:
            return pack_failure
        return db_res

    def resolve(self, concept: str) -> Optional[Tuple[Model3D, Dict[str, Any]]]:
        """Resolves a concept to a (Model3D, metadata) pair or None."""
        res = self.retrieve(concept)
        if res.success and res.model is not None:
            return res.model, res.metadata
        return None
