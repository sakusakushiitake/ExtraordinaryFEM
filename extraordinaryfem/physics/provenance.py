"""Portable provenance, physical identity and citation export."""
from __future__ import annotations

import json
import re

from .catalog import _hash
from .models import DEFAULT, IAA, ORIGINS, PhysicsSelection, SourceRecord, _public
from .store import PhysicsDB


def _origin(origins):
    return min(origins, key=ORIGINS.index, default="missing")


def data_source(report):
    """Trust data_source of the effective electron collision data, or None."""
    if any(report.get("overrides", {}).values()):
        return "user_supplied"
    origins = set()
    for d in report.get("effective_datasets", []):
        if d.get("category") == "electron_collisions":
            origins.add(d.get("origin"))
    if origins & {"user_registered", "externally_computed", "proxy"}:
        return "user_supplied"
    if "synthetic" in origins:
        return "synthetic_demo"
    if origins - {"external_pinned", "bundled_literature"}:
        return None
    if "external_pinned" in origins:
        return "external_pinned"
    return "verified_literature" if origins else None


def _sources(records):
    seen = set()
    result = []
    for s in records:
        tokens = {s[k].lower() for k in ("id", "doi", "url") if s.get(k)}
        if not seen.intersection(tokens):
            result.append(s)
        seen.update(tokens)
    return result


def provenance_report(target=None, *, db=None):
    db = db or PhysicsDB()
    meta = getattr(target, "metadata", {})
    if isinstance(target, dict):
        if target.get("schema") == "physics-provenance-v1":
            return _public(target)
        meta = target
    if "physics_provenance" in meta:
        return _public(meta["physics_provenance"])
    model = getattr(target, "model", target)
    selection = getattr(model, "physics", None) or PhysicsSelection()
    legacy = hasattr(target, "metadata")
    assumptions = []
    content = {}
    historical = []
    if target is None:
        driver = "catalog"
        revisions = db.list()
    else:
        mixture = isinstance(target, dict) or hasattr(model, "gas")
        if isinstance(target, dict):
            params = target.get("input", target)
            gases = set(params.get("gas", target.get("sources", {})))
            selection = PhysicsSelection.model_validate(params.get("physics") or {})
        else:
            gases = set((model if mixture else model.parameters).gas)
        if mixture and (
            getattr(model, "mode", None) == "ammonia" or meta.get("schema") == "ammonia-reactor-v1"
        ):
            gases.update(("H2", "NH3", "N2"))
        driver = (
            "MixtureStudy"
            if mixture
            else "CoupledDriver"
            if "SiH4" in gases
            else "GeneralPlasma"
            if gases & {"H2", "He", "O2"}
            else "Ar/N2"
        )
        family = (
            "sih4"
            if "SiH4" in gases
            else "nh3"
            if "NH3" in gases
            else ("he" if "He" in gases else "ar")
            + "-"
            + ("h2" if "H2" in gases else "o2" if "O2" in gases else "n2")
        )
        if not mixture:
            gases.update(db.get(family + "-heavy_reactions@v1").targets)
            content["mechanism"] = model.mechanism.model_dump()
            for r in content["mechanism"]["reactions"]:
                r.pop("source", None)
            content["chemistry"] = model.chemistry
            if driver == "GeneralPlasma":
                from .. import general_plasma, helium_nitrogen, helium_oxygen, hydrogen, oxygen

                module = {
                    "he-n2": helium_nitrogen,
                    "he-o2": helium_oxygen,
                    "he-h2": hydrogen,
                    "ar-h2": hydrogen,
                }.get(family)
                assumptions.extend(module.OMISSIONS if module else oxygen.EXCLUDED)
                if model.parameters.mode in ("swp", "icp", "ccp"):
                    content["general"] = general_plasma.general_chemistry(model.parameters)[0].model_dump(
                        exclude={"reactions": {"__all__": {"source"}}}
                    )
            elif driver == "Ar/N2":
                assumptions.append(
                    "Built-in mass-action reactions include estimated pooling and lifetime parameters"
                )
                content["kinetics"] = model.kinetic_options()
        elif getattr(model, "mode", None) == "ammonia":
            assumptions.extend(
                [
                    "Frozen electron distribution",
                    "Closed isothermal reactor",
                    "Unvalidated NHx reaction rates",
                ]
            )
        active = {g: selection.datasets.get(g, DEFAULT[g]) for g in gases if g in DEFAULT}
        keys = set(active.values())
        if (
            not mixture
            or getattr(model, "mode", None) in ("ammonia", "helium_balance")
            or meta.get("schema") in ("ammonia-reactor-v1", "helium-global-v1")
        ):
            keys.update(
                [family + "-heavy_reactions@v1", family + "-surface_reactions@v1", "transport-thermo@v1"]
            )
        if not mixture and model.chemistry != "iaa-2023":
            assumptions.append("Legacy chemistry selection may omit or replace IAA channels")
            from .. import chemistry

            base, _, drop = model.chemistry.partition("~")
            if drop:
                try:
                    base, omit = chemistry.selection(model.chemistry)
                except (ValueError, OSError):
                    omit = [int(i) for i in drop.split(",")]
                assumptions.append(
                    "Excluded duplicate collision indices " + ",".join(map(str, omit))
                )
            if base != chemistry.BUILTIN:
                keys.discard(IAA)
                try:
                    info = dict(meta.get("chemistry") or chemistry.metadata(base))
                except (ValueError, OSError):
                    info = {}
                if drop:
                    # Cite the registered base dataset; the selection stays in the digest.
                    info["dataset_id"] = base
                    normalized = _hash([base, sorted(omit)])
                else:
                    normalized = model.chemistry
                historical.append(("legacy", info, base, normalized))
        if driver == "CoupledDriver":
            assumptions.append("R1 includes synthetic rates and wall inputs")
            p = model.parameters
            from .resolve import silane_library
            from .. import silane, silane_physics

            _, library = silane_library(model, db=db)
            physical, _, _ = silane_physics.physical_mechanism(
                silane.mechanism(), library["products"], p, library
            )
            content["r1"] = physical.model_dump(mode="json", exclude={"reactions": {"__all__": {"source"}}})
            content["collision_manifest"] = library["manifest_digest"]
            content["deposition_wall"] = p.deposition_wall
            raw = library["sha256"]
            if p.collision_dataset_id:
                keys.discard(DEFAULT["SiH4"])
                if library["Ar_sha256"] == raw:
                    keys.discard(IAA)
                active["SiH4"] = f"{p.collision_dataset_id}@{p.collision_dataset_version}"
                keys.add(active["SiH4"])
                assumptions.append("Pinned external R1 collision manifest")
        if (
            not mixture
            and model.parameters.mode == "pic"
            and model.parameters.pic_cross_sections == "becker"
        ):
            keys.discard(IAA)
            keys.update(("becker-2017-ar@v1", "phelps-1999-ar@v1"))
        if any(o.target not in gases for o in selection.channel_overrides):
            raise ValueError("Inactive channel target")
        revisions = [db.get(k) for k in sorted(keys)]
        hashes = {r.key: r.normalized_sha256 for r in revisions}
        content["pins"] = {g: hashes[k] for g, k in active.items() if k in hashes}
        for g, k in selection.datasets.items():
            if g not in gases or g not in db.get(k).targets:
                raise ValueError("Incompatible dataset target " + g)
    if any(r.incomplete for r in revisions):
        assumptions.append("Includes incomplete collision data, unusable for solves")
    if legacy:
        assumptions.append(
            "Reconstructed from legacy metadata, exact historical inputs may be unavailable"
        )
    overrides = selection.model_dump(exclude={"datasets"})
    citations = [s.model_dump(mode="json", exclude_none=True) for r in revisions for s in r.sources]
    for group in overrides.values():
        for o in group:
            citation = o["source"]
            citations.append(
                {
                    "id": "override-" + _hash(citation)[:12],
                    "title": citation,
                    "origin": "user_registered",
                    "version": "1",
                    "license": "unspecified",
                    "bibtex_type": "misc",
                }
            )
    sources = _sources(citations)
    effective = [
        {
            "key": r.key,
            "category": r.category,
            "targets": r.targets,
            "raw_sha256": r.raw_sha256,
            "normalized_sha256": r.normalized_sha256,
            "effective_policy": r.effective_policy,
            # Local store revisions are user supplied whatever their cited origin.
            "origin": _origin(
                [s.origin for s in r.sources]
                + ([] if r.readonly else ["user_registered"])
            ),
        }
        for r in revisions
    ]
    for name, info, raw, normalized in historical:
        # Archived free text predates the portability checks. Keep only safe fields.
        def safe(k, default=None, info=info):
            try:
                return _public(info.get(k) or default)
            except ValueError:
                return default

        version = safe("version", "local")
        key = safe("dataset_id", name) + "@" + version
        origin = (
            "synthetic" if str(info.get("origin", "")).startswith("synthetic") else "user_registered"
        )
        effective.append(
            {
                "key": key,
                "category": "electron_collisions",
                "raw_sha256": raw,
                "normalized_sha256": normalized,
                "origin": origin,
            }
        )
        sources.append(
            SourceRecord(
                id=key,
                title=safe("source", "Archived electron collisions"),
                version=version,
                doi=safe("doi"),
                origin=origin,
                license=safe("license", "unspecified"),
            ).model_dump(exclude_none=True)
        )
    sources = _sources(sources)
    content.update(
        datasets=sorted(r["normalized_sha256"] for r in effective),
        overrides=[
            [{k: v for k, v in o.items() if k not in ("source", "rationale")} for o in group]
            for group in overrides.values()
        ],
    )
    return _public(
        {
            "schema": "physics-provenance-v1",
            "driver": driver,
            "effective_datasets": effective,
            "datasets": dict(selection.datasets),
            "sources": sources,
            "overrides": overrides,
            "assumptions_and_omissions": assumptions,
            "data_fidelity": meta.get(
                "data_fidelity", "synthetic" if driver == "CoupledDriver" else "mixed_unvalidated"
            ),
            "physics_digest": _hash(content),
            "bibliographic_digest": _hash(
                [sources, [o["source"] for group in overrides.values() for o in group]]
            ),
            "experimentally_validated": False,
            "reconstructed_from_legacy_metadata": legacy,
        }
    )


def export_citations(report_or_target, fmt="json", *, db=None):
    report = provenance_report(report_or_target, db=db)
    sources = _sources(report["sources"])
    if fmt == "json":
        return json.dumps(sources, sort_keys=True, indent=2, ensure_ascii=False)
    if fmt not in ("markdown", "bibtex"):
        raise ValueError("Unsupported citation format")
    lines = []
    for s in sources:
        author = s.get("authors", [])
        fields = dict(
            author=" and ".join(author) if isinstance(author, list) else author,
            **{k: s.get(k) for k in ("title", "year", "version", "doi", "url", "license")},
        )
        if fmt == "markdown":
            lines.append("- " + " · ".join(str(v) for v in fields.values() if v))
        else:
            key = re.sub(r"[^\w.-]", "_", s["id"])
            lines.append(
                "@"
                + s.get("bibtex_type", "misc")
                + "{"
                + key
                + ",\n"
                + ",\n".join(
                    "  " + k + " = {" + str(v).replace("{", "").replace("}", "") + "}"
                    for k, v in fields.items()
                    if v
                )
                + "\n}"
            )
    return "\n".join(lines)
