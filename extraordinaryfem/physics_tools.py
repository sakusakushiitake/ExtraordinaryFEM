"""Shared helpers of the physics database CLI, REST API and MCP tools.

Every value returned here is path-free: revisions only carry file names and
hashes, and error texts are scrubbed of local absolute paths."""

from __future__ import annotations

import json
import re
from pathlib import Path

from .physics_db import PhysicsDB, export_citations, inspect_lxcat, provenance_report

FORMATS = ("json", "markdown", "bibtex")
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
_LOCAL = re.compile(r"(?i)(?:[a-z]:[\\/]|\\\\|/(?:users|home|tmp|var|mnt|private)/)[^\s'\"]*")


def scrub(text):
    """Error text without local absolute paths."""
    return _LOCAL.sub("<local path>", str(text))[:2000]


def safe_name(name, default="upload.txt"):
    """Plain file name (no directories) for a manifest record."""
    base = re.split(r"[\\/]", str(name or ""))[-1].strip()
    return base if _NAME.fullmatch(base) and ".." not in base else default


def summary(rev):
    """Compact, JSON-safe listing row of a DatasetRevision (no block table)."""
    return {
        "key": rev.key,
        "dataset_id": rev.dataset_id,
        "version": rev.version,
        "category": rev.category,
        "targets": list(rev.targets),
        "storage": rev.storage,
        "readonly": rev.readonly,
        "archived": rev.archived,
        "incomplete": rev.incomplete,
        "effective_policy": rev.effective_policy,
        "raw_sha256": rev.raw_sha256,
        "normalized_sha256": rev.normalized_sha256,
        "blocks": len(rev.blocks),
        "bindings": sorted(rev.semantic_bindings),
        "sources": [
            {k: v for k, v in s.model_dump(mode="json").items() if k in ("id", "title", "doi", "url", "license", "origin", "year")
             and v is not None}
            for s in rev.sources
        ],
        "notes": rev.notes,
    }


def detail(rev):
    """Full revision record plus its key."""
    return {"key": rev.key} | rev.model_dump(mode="json")


def listing(db=None, *, category=None, target=None, include_archived=False):
    db = db or PhysicsDB()
    return [summary(r) for r in db.list(category=category, target=target, include_archived=include_archived)]


def parse_bindings(value):
    """Bindings from a JSON string, a JSON file path or an already parsed value."""
    if value is None or isinstance(value, (dict, list)):
        return value
    text = str(value).strip()
    if not text.startswith(("{", "[")):
        text = Path(text).read_text(encoding="utf-8-sig")
    data = json.loads(text)
    if not isinstance(data, (dict, list)):
        raise ValueError("Bindings must be a JSON object or array")
    return data


def register(db, raw, *, dataset_id=None, version, source, license_name, target=None, filename="upload.txt",
             rotation=None, rotation_filename=None, doi=None, bindings=None, effective_policy="reject",
             allow_incomplete=False, notes=None, old_key=None):
    """Inspect bytes and store an immutable revision (or a replacement of old_key).

    Returns (revision, diff or None). bindings=None leaves the draft unconfirmed,
    so ambiguous files need explicit bindings or allow_incomplete."""
    if old_key is not None:
        target = target or db.get(old_key).targets[0]
    name = safe_name(filename)
    rot_name = safe_name(rotation_filename, "rotation.txt") if rotation is not None else None
    draft = inspect_lxcat(raw, target=target, rotation_file_or_bytes=rotation, filename=name,
                          rotation_filename=rot_name)
    files = [raw] + ([rotation] if rotation is not None else [])
    src = {"title": source} | ({"doi": doi} if doi else {})
    kw = dict(license=license_name, confirm_bindings=parse_bindings(bindings), effective_policy=effective_policy,
              notes=notes, allow_incomplete=allow_incomplete)
    if old_key is not None:
        rev, diff = db.replace(old_key, draft, files, source=src, new_version=version, **kw)
        return rev, diff
    return db.add(draft, files, source=src, dataset_id=dataset_id, version=version, **kw), None


def citations(target, fmt="json", db=None):
    """{format, content, provenance} for a project, result, model dict or None (catalog)."""
    if fmt not in FORMATS:
        raise ValueError("Unsupported citation format")
    report = provenance_report(target, db=db)
    return {"format": fmt, "content": export_citations(report, fmt, db=db), "provenance": report}


def model_target(model):
    """Project for a full model dict; other dicts (mixture studies, stored reports) pass through."""
    if model is None:
        return None
    if isinstance(model, dict) and "parameters" in model:
        from .project import Project

        return Project(model)
    return model
