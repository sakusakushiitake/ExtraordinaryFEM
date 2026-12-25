"""Immutable PhysicsDB revisions and private, local external references."""
from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
import re
import tempfile
from threading import Lock

import numpy as np

from ..primitives import REPO_ROOT
from .catalog import _builtin_rows, _bytes, _catalog, _hash, _normalized, _raw, _read, inspect_lxcat
from .models import DEFAULT, ChannelBinding, DatasetRevision, SourceRecord, _key

LOCK = Lock()


def physics_db_root():
    return (
        Path(
            os.getenv("EFEM_PHYSICS_DB") or Path(os.getenv("EFEM_HOME") or REPO_ROOT / "runs") / "physics_db"
        )
        .expanduser()
        .resolve()
    )


def _atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        tmp.write_bytes(
            data
            if isinstance(data, bytes)
            else json.dumps(data, ensure_ascii=False, sort_keys=True).encode()
        )
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _validate(rows, policy):
    for g in {b.target for b in rows}:
        gas = [b for b in rows if b.target == g]
        mt = [b for b in gas if b.kind in ("ELASTIC", "EFFECTIVE")]
        if len(mt) != 1:
            raise ValueError("Expected one momentum channel")
        if mt[0].kind == "EFFECTIVE" and policy == "reject":
            from ..collision_data import populations

            weights = populations(gas, 300.0)
            u = np.unique(np.concatenate([b.energy for b in gas]))
            total = np.interp(u, mt[0].energy, mt[0].sigma)
            for b in gas:
                if b is mt[0]:
                    continue
                total -= np.where(
                    u >= b.threshold, np.interp(u, b.energy, b.sigma, left=0, right=0), 0
                ) * (weights[b.levels[0][0]] if b.levels else 1)
            if np.min(total) < -1e-32:
                raise ValueError("negative elastic reconstruction")


def _products(counts):
    if any(n < 1 or n > 100 for n in counts.values()):
        raise ValueError("Invalid product stoichiometry")
    return tuple(k for k, n in counts.items() for _ in range(n) if k != "e")


class PhysicsDB:
    def __init__(self, root=None):
        self.root = physics_db_root() if root is None else Path(root).resolve()
        self.refs = self.root / "local_refs.json"

    def _path(self, key):
        return self.root / "manifests" / (_key(key) + ".json")

    def _refs(self):
        return json.loads(self.refs.read_bytes()) if self.refs.exists() else {}

    def get(self, key):
        if key in _catalog():
            return _catalog()[key].model_copy(deep=True)
        path = self._path(key)
        if not path.exists():
            raise KeyError(key)
        rev = DatasetRevision.model_validate_json(path.read_bytes())
        if rev.key != key:
            raise ValueError("Manifest key mismatch")
        return rev

    def list(self, category=None, target=None, include_archived=False):
        keys = set(_catalog()) | {p.stem for p in (self.root / "manifests").glob("*.json")}
        return [
            r
            for k in sorted(keys)
            if ((r := self.get(k)).category == category or category is None)
            and (target is None or target in r.targets)
            and (include_archived or not r.archived)
        ]

    def register_silane(self, manifest, file, **options):
        """Register an immutable, reference-only multi-target R1 revision."""
        from ..silane_collisions import compile_library, external_input

        key = _key(f"{manifest.dataset_id}@{manifest.version}")
        info = external_input(manifest, file, **options)
        pin, _, meta, _ = compile_library(info)
        info["normalized_sha256"] = pin.normalized_sha256
        source = SourceRecord(id=key, title=manifest.source, version=manifest.version,
                              origin="synthetic" if meta["synthetic"] else "user_registered",
                              license=manifest.license, doi=manifest.doi, retrieved=info["retrieved"])
        revision = DatasetRevision(
            dataset_id=pin.dataset_id, version=pin.version, category="electron_collisions",
            targets=["SiH4"], parser_version="r1-1", storage="external_ref", sources=[source],
            files=[dict(filename="R1.txt", role="main", units="manifest",
                        sha256=pin.raw_sha256, size_bytes=Path(info["file"]).stat().st_size)],
            raw_sha256=pin.raw_sha256, normalized_sha256=pin.normalized_sha256,
            blocks=[dict(target=c.target, index=c.block, kind=c.kind, threshold_ev=c.threshold_ev)
                    for c in manifest.channels], semantic_bindings={},
        )
        with LOCK:
            if key in _catalog() or self._path(key).exists():
                raise ValueError("Immutable revision already exists")
            refs = self._refs()
            _atomic(self.refs, refs | {key: info})
            try:
                _atomic(self._path(key), revision.model_dump())
            except Exception:
                _atomic(self.refs, refs)
                raise
        return pin

    def silane_pin(self, dataset_id, version):
        from ..silane_collisions import Pin

        try:
            revision = self.get(_key(f"{dataset_id}@{version}"))
        except KeyError:
            raise ValueError("Pinned collision dataset unavailable") from None
        if revision.parser_version != "r1-1" or revision.storage != "external_ref":
            raise ValueError("Expected an R1 collision revision")
        return Pin(revision.dataset_id, revision.version, revision.raw_sha256, revision.normalized_sha256)

    def silane_input(self, pin):
        if self.silane_pin(pin.dataset_id, pin.version) != pin:
            raise ValueError("Collision dataset pin mismatch")
        info = self._refs().get(f"{pin.dataset_id}@{pin.version}")
        if not isinstance(info, dict):
            raise ValueError("Pinned collision dataset unavailable")
        return info

    def add(
        self,
        manifest_or_draft,
        files,
        *,
        source,
        dataset_id,
        version,
        license=None,
        storage="local_copy",
        confirm_bindings=None,
        effective_policy="reject",
        notes=None,
        allow_incomplete=False,
    ):
        key = _key(dataset_id + "@" + version)
        if storage not in ("local_copy", "external_ref") or key in _catalog():
            raise ValueError("Read-only or invalid storage")
        d = manifest_or_draft
        if isinstance(d, DatasetRevision):
            d = d.model_dump()
        g = d.get("target") or d["targets"][0]
        names = [f["filename"] for f in d["files"]]
        if isinstance(files, dict):
            if set(names) == files.keys():
                paths = [files[n] for n in names]
            elif set(files) == {f["role"] for f in d["files"]}:
                paths = [files[f["role"]] for f in d["files"]]
            else:
                paths = list(files.values())
        else:
            paths = list(files) if isinstance(files, (tuple, list)) else [files]
        if storage == "external_ref" and any(
            not isinstance(p, (str, Path)) or "\n" in str(p) or not Path(p).is_file() for p in paths
        ):
            raise ValueError("External references require existing files")
        data = list(map(_bytes, paths))
        if not data or len(data) != len(names) or len(data) > 2:
            raise ValueError("Expected main and optional rotation")
        fresh = inspect_lxcat(
            data[0],
            target=g,
            filename=names[0],
            rotation_file_or_bytes=next(iter(data[1:]), None),
            rotation_filename=names[-1],
        )
        if _raw(fresh["files"]) != _raw(d["files"]):
            raise ValueError("Draft hash mismatch")
        rows = _read(data[0], g, *data[1:])
        _validate(rows, effective_policy)
        bindings = confirm_bindings if isinstance(confirm_bindings, dict) else d["semantic_bindings"]
        if isinstance(confirm_bindings, (list, tuple)):
            confirmed = [ChannelBinding.model_validate(b) for b in confirm_bindings]
            bindings = {b.key: b for b in confirmed}
        mapping = {}
        blocks = fresh["blocks"]
        assigned = set()
        for k, v in bindings.items():
            if isinstance(v, dict):
                v = ChannelBinding.model_validate({"key": k, **v})
            ids = v.blocks if isinstance(v, ChannelBinding) else v
            if (
                not k.startswith(g + ":")
                or not ids
                or not set(ids) <= set(range(len(rows)))
                or assigned.intersection(ids)
                or len(set(ids)) != len(ids)
            ):
                raise ValueError("Invalid binding " + k)
            assigned.update(ids)
            mapping[k] = list(ids)
            for i in ids:
                b = rows[i]
                kind = k.split(":")[1]
                if not (
                    b.kind in ("ELASTIC", "EFFECTIVE")
                    if kind == "momentum"
                    else b.kind
                    == (
                        "IONIZATION"
                        if kind.endswith("ionization")
                        else "ATTACHMENT"
                        if kind == "attachment"
                        else "EXCITATION"
                    )
                ):
                    raise ValueError("Incompatible binding " + k)
                blocks[i]["process"] = kind
                if isinstance(v, ChannelBinding):
                    products = (v.per_block_products or {}).get(i, v.products)
                    if products:
                        blocks[i]["products"] = list(_products(products))
        ions = [b for b in rows if b.kind == "IONIZATION"]
        if len(ions) > 1 and any(re.search("total|gross", b.label, re.IGNORECASE) for b in ions):
            raise ValueError("Overlapping ionization")
        if len(ions) > 1 and any(
            isinstance(v, ChannelBinding) and v.inclusion == "total" and k.endswith("ionization")
            for k, v in bindings.items()
        ):
            raise ValueError("Overlapping total and partial ionization")
        incomplete = (
            bool(fresh["ambiguities"] and not confirm_bindings)
            or any(g + ":" + name not in mapping for name in ("momentum", "ionization"))
            or any(b.index not in assigned for b in ions)
        )
        if len(ions) > 1:
            separated = g == "H2" and len(ions) == 2 and "H2:dissociative_ionization" in mapping
            if not separated and any(not blocks[b.index]["products"] for b in ions):
                # Recover only individually matched, pinned NH3 product branches.
                pinned = {
                    (b["label"], b["threshold_ev"], b["curve_sha256"]): b["products"]
                    for b in self.get(DEFAULT[g]).blocks
                    if b["target"] == g
                }
                for b in ions:
                    info = blocks[b.index]
                    if not info["products"]:
                        info["products"] = pinned.get((b.label, b.threshold, info["curve_sha256"]), [])
                    if not info["products"]:
                        incomplete = True
        if any(b.kind == "ATTACHMENT" and b.index not in assigned for b in rows):
            incomplete = True
        from ..mixtures import _check_products

        for b, info in zip(rows, blocks):
            if info["products"] and g != "SiH4":
                _check_products(replace(b, products=tuple(info["products"])))
        if incomplete and not allow_incomplete:
            raise ValueError("Confirm ambiguities, products and missing mandatory bindings")
        if isinstance(source, str):
            source = {"title": source}
        if isinstance(source, dict):
            source = {
                "id": key,
                "version": version,
                "license": license or "unspecified",
                "origin": "user_registered",
            } | source
        rev = DatasetRevision(
            dataset_id=dataset_id,
            version=version,
            targets=[g],
            category="electron_collisions",
            files=fresh["files"],
            sources=[source],
            blocks=blocks,
            semantic_bindings=mapping,
            raw_sha256=_raw(fresh["files"]),
            normalized_sha256=_normalized(blocks, mapping, effective_policy),
            storage=storage,
            effective_policy=effective_policy,
            notes=notes,
            incomplete=incomplete,
        )
        with LOCK:
            if self._path(key).exists() and self.get(key) != rev:
                raise ValueError("Immutable revision already exists")
            if storage == "local_copy":
                for f, raw in zip(rev.files, data):
                    _atomic(self.root / "blobs" / f["sha256"], raw)
            else:
                _atomic(self.refs, self._refs() | {key: [str(Path(p).resolve()) for p in paths]})
            _atomic(self._path(key), rev.model_dump())
        return rev

    def load_blocks(self, key, *, target=None):
        r = self.get(key)
        if target and target not in r.targets:
            raise ValueError("Wrong dataset target")
        if r.category != "electron_collisions":
            raise ValueError("Not collision data")
        if r.parser_version == "r1-1":
            raise ValueError("Use the R1 multi-target resolver")
        if r.readonly:
            rows = tuple(b for g in ([target] if target else r.targets) for b in _builtin_rows(g))
        else:
            paths = (
                [self.root / "blobs" / f["sha256"] for f in r.files]
                if r.storage == "local_copy"
                else map(Path, self._refs()[key])
            )
            try:
                data = [p.read_bytes() for p in paths]
            except OSError:
                raise ValueError("Missing or unreadable physics data") from None
            if (
                [_hash(x) for x in data] != [f["sha256"] for f in r.files]
                or _raw(r.files) != r.raw_sha256
                or _normalized(r.blocks, r.semantic_bindings, r.effective_policy) != r.normalized_sha256
            ):
                raise ValueError("Physics hash mismatch")
            rows = tuple(
                replace(b, products=tuple(info["products"]), process=info["process"])
                for b, info in zip(_read(data[0], r.targets[0], *data[1:]), r.blocks, strict=True)
            )
        return (
            rows,
            {k: v for k, v in r.semantic_bindings.items() if not target or k.startswith(target + ":")},
            r,
        )

    def replace(self, old_key, manifest_or_draft, files, *, source, new_version, **kw):
        old = self.get(old_key)
        if old.version == new_version:
            raise ValueError("Specify a new version")
        new = self.add(
            manifest_or_draft, files, source=source, dataset_id=old.dataset_id, version=new_version, **kw
        )
        return new, dict(
            raw_sha256_changed=old.raw_sha256 != new.raw_sha256,
            block_counts=[len(x.blocks) for x in (old, new)],
            binding_diffs={
                k: [old.semantic_bindings.get(k), new.semantic_bindings.get(k)]
                for k in old.semantic_bindings.keys() | new.semantic_bindings.keys()
                if old.semantic_bindings.get(k) != new.semantic_bindings.get(k)
            },
            **{
                k: [[b[k] for b in x.blocks] for x in (old, new)]
                for k in ("threshold_ev", "energy_range_ev")
            },
        )

    def remove(self, key, *, purge=False, force=False):
        with LOCK:
            r = self.get(key)
            if r.readonly:
                raise ValueError("Read-only bundled revision")
            if not purge:
                _atomic(self._path(key), r.model_dump() | {"archived": True})
                return
            used = {
                f["sha256"] for x in self.list(include_archived=True) if x.key != key for f in x.files
            }
            hashes = {f["sha256"] for f in r.files}
            if not force:
                raise ValueError("Existing project pins may depend on this revision. Use force=True")
            self._path(key).unlink()
            for h in hashes - used:
                (self.root / "blobs" / h).unlink(missing_ok=True)
            if r.storage == "external_ref":
                refs = self._refs()
                refs.pop(key, None)
                _atomic(self.refs, refs)

    def restore(self, key):
        with LOCK:
            r = self.get(key)
            if r.parser_version == "r1-1":
                from .resolve import resolve_silane
                resolve_silane(self.silane_pin(r.dataset_id, r.version), db=self)
            else:
                self.load_blocks(key)
            if r.readonly:
                raise ValueError("Read-only bundled revision")
            r.archived = False
            _atomic(self._path(key), r.model_dump())
            return r
