"""Built-in revisions, LXCat inspection and normalized channel metadata."""
from __future__ import annotations

from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np

from ..primitives import DATA_DIR, REPO_ROOT
from .models import DEFAULT, IAA, DatasetRevision, SourceRecord, _public

# Indices here are ABI slots, never inferred from upload order.
SLOTS = {
    "Ar": {"momentum": [0], "metastable": [8, 9], "ionization": [31]},
    "N2": {"momentum": [0], "ionization": [1], "dissociation": [17], "A": [27], "B": [23], "C": [19]},
    "N": {"momentum": [0], "ionization": [11]},
    "O2": {
        "momentum": [0],
        "ionization": [1],
        "dissociation": [43],
        "attachment": [52],
        "O2_a": [48],
        "sr1": [44],
        "sr2": [45],
    },
    "O": {"momentum": [0], "ionization": [17], "O_D": [4]},
    "NO": {"momentum": [0], "ionization": [1], "attachment": [75]},
    "He": {
        "momentum": [0],
        "metastable_2S3": [1],
        "metastable_2S1": [2],
        "resonance_2P1": [4],
        "ionization": [43],
    },
    "H2": {
        "momentum": [0],
        "v1": [1],
        "v2": [2],
        "dissociation": [4, 15, 16, 17, 18, 19],
        "ionization": [20],
        "dissociative_ionization": [21],
        "attachment": [26],
    },
    "H": {"momentum": [0], "ionization": [5]},
    "NH3": {
        "momentum": [17],
        "ionization": [11, 12, 13, 14, 15, 20],
        "dissociation": list(range(3, 11)),
        "attachment": [0, 16],
    },
    "SiH4": {"momentum": [0], "dissociation": [3, 4], "ionization": [1, 2], "attachment": [5]},
}
# Heavy products (electrons excluded) compiled by the coupled drivers for each
# canonical slot. Declared block products must agree; the drivers ignore them.
COUPLED_PRODUCTS = {
    "Ar:ionization": ("Ar_plus",),
    "He:ionization": ("He_plus",),
    "N2:ionization": ("N2_plus",),
    "N:ionization": ("N_plus",),
    "O2:ionization": ("O2_plus",),
    "O:ionization": ("O_plus",),
    "H2:ionization": ("H2_plus",),
    "H2:dissociative_ionization": ("H", "H_plus"),
    "H:ionization": ("H_plus",),
    "N2:dissociation": ("N", "N"),
    "O2:dissociation": ("O", "O"),
    "H2:dissociation": ("H", "H"),
    "O2:attachment": ("O", "O_minus"),
    "H2:attachment": ("H", "H_minus"),
}


def _hash(data):
    return sha256(
        data if isinstance(data, bytes) else json.dumps(data, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def _bytes(x):
    if isinstance(x, bytes):
        return x
    if isinstance(x, str) and "\n" in x:
        return x.encode()
    return Path(x).read_bytes()


def _file(name, data, role="main", units="eV,m2"):
    return {
        "filename": name,
        "sha256": _hash(data),
        "size_bytes": len(data),
        "role": role,
        "units": units,
    }


def _levels(b):
    """Level metadata as [target, manifold, level, energy_ev, statistical_weight]."""
    return [[*key, float(energy), float(g)] for key, energy, g in b.levels]


def _info(b, levels=True):
    info = {
        "target": b.target,
        "index": b.index,
        "kind": b.kind,
        "process": "electronic_lumped" if b.process in ("unclassified", "electronic") else b.process,
        "label": b.label,
        "threshold_ev": b.threshold,
        "points": len(b.energy),
        "energy_range_ev": [float(b.energy[0]), float(b.energy[-1])],
        "products": list(b.products),
        "curve_sha256": _hash(np.array([b.energy, b.sigma], dtype="<f8").tobytes()),
    }
    # Populations depend on level energies and weights, not only on the curve.
    # Omitted when empty so that level-free manifests keep their digests.
    if levels and b.levels:
        info["levels"] = _levels(b)
    return info


def _read(data, g, rot=None):
    from ..mixtures import parse_external, rotation_blocks

    rows = parse_external(data.decode("utf-8-sig"), g)
    if rot:
        rows += tuple(rotation_blocks(rot.decode("utf-8-sig"), g, len(rows)))
    return rows


def _binding(b):
    g = b.target
    if b.kind in ("EFFECTIVE", "ELASTIC"):
        return "momentum"
    if b.kind == "IONIZATION":
        return (
            "dissociative_ionization"
            if g == "H2" and re.search(r"->\s*H\s*\+", b.label)
            else "ionization"
        )
    if b.kind == "ATTACHMENT":
        return "attachment"
    if b.kind == "ROTATION":
        return None
    if g == "Ar" and "meta" in b.label.lower():
        return "metastable"
    for label, key in {
        "2S3": "metastable_2S3",
        "2S1": "metastable_2S1",
        "2P1": "resonance_2P1",
        "v=1)": "v1",
        "v=2)": "v2",
        "3P2": "metastable",
        "3P0": "metastable",
        "A3": "A",
        "B3": "B",
        "C3": "C",
    }.items():
        if label in b.label and key in SLOTS[g]:
            return key
    if re.search(r"diss|b3Su|H\(1s\)\+|N \+ N|\{E[1-8]\}", b.label, re.IGNORECASE):
        return "dissociation"


def inspect_lxcat(
    file_or_bytes,
    *,
    target=None,
    rotation_file_or_bytes=None,
    filename="upload.txt",
    rotation_filename=None,
):
    data = _bytes(file_or_bytes)
    text = data.decode("utf-8-sig")
    if not target:
        gases = set(
            re.findall(
                r"(?m)^(?:EFFECTIVE|ELASTIC|IONIZATION|EXCITATION|ATTACHMENT|DISSOCIATIVE)\s*\n([A-Za-z0-9]+)",
                text,
            )
        )
        if len(gases) != 1:
            raise ValueError("Specify one target")
        target = gases.pop()
    if target not in DEFAULT:
        raise ValueError("Unknown gas")
    rot = _bytes(rotation_file_or_bytes) if rotation_file_or_bytes is not None else None
    rows = _read(data, target, rot)
    files = [_file(filename, data)]
    if rot:
        files.append(_file(rotation_filename or "rotation.txt", rot, "rotation"))
    bindings = {}
    issues = []

    def flag(code, i=None):
        issues.append({"code": code, "block_index": i})

    if "DISSOCIATIVE" in text:
        flag("NH3_DISSOCIATIVE_attachment_or_ionization")
    if rot:
        flag("rotation_J_ortho_para_weights" if target == "H2" else "rotation_levels")
    seen = set()
    blocks = []
    for b in rows:
        key = _binding(b)
        if key:
            bindings.setdefault(target + ":" + key, []).append(b.index)
        info = _info(b)
        if key:
            info["process"] = key
        elif b.kind == "ROTATION":
            info["process"] = "rotation"
        elif "(v=" in b.label or "{V" in b.label:
            info["process"] = "vibration"
        blocks.append(info)
        if b.kind == "EFFECTIVE":
            flag("EFFECTIVE_inclusion", b.index)
        if b.kind == "ATTACHMENT":
            flag("attachment_products_threshold_energy_removal", b.index)
        if b.kind == "EXCITATION" and (
            key
            or target == "He"
            or "+" in b.label
            or re.search(r"meta|resonan|dissoc|->\s*2", b.label, re.IGNORECASE)
        ):
            flag("excitation_dissociation_metastable_resonance", b.index)
        if b.threshold < 0:
            raise ValueError("Negative threshold")
        if b.label in seen or b.threshold in seen:
            flag("duplicate_label_or_threshold", b.index)
        seen.update([b.label, b.threshold])
    if sum(b.kind == "IONIZATION" for b in rows) > 1:
        flag("ionization_overlap_or_products")
    for k in SLOTS[target]:
        if (
            k not in ("sr1", "sr2")
            and not (target == "H2" and k == "attachment")
            and target + ":" + k not in bindings
        ):
            flag("missing_binding_" + k)
    return _public(
        {
            "target": target,
            "targets": [target],
            "files": files,
            "blocks": blocks,
            "semantic_bindings": bindings,
            "ambiguities": issues,
        }
    )


draft_manifest = inspect_lxcat


def _builtin_rows(g, directory=None):
    from .. import collision_data as cd
    from .. import hydrogen, silane
    from .. import mixtures as m

    if g in cd.MAP:
        return cd.builtin((g,))
    if g == "H":
        return hydrogen.atom_blocks()
    if g == "SiH4":
        _, raw = silane.synthetic_dataset()
        classes = {(g, i): name for name, indices in SLOTS[g].items() for i in indices}
        return cd.parse(raw.decode(), [g], classes)
    rows = tuple(m._external(directory or m.data_directory(), g))
    return rows + (hydrogen.ground_attachment(),) if g == "H2" else rows


def _bindings(gases):
    return {g + ":" + k: v for g in gases for k, v in SLOTS[g].items()}


def _raw(files):
    hashes = [f["sha256"] for f in files]
    return hashes[0] if len(hashes) == 1 else _hash(hashes)


def _normalized(blocks, bindings, policy):
    return _hash([blocks, bindings, policy])


@lru_cache(maxsize=1)
def _catalog():
    from .. import ammonia, arn, network, oxygen, silane
    from .. import helium_nitrogen as hn
    from .. import helium_oxygen as ho
    from .. import hydrogen as h
    from .. import mixtures as m
    from .. import transport_data as td
    from ..config import Model
    from ..pic import phelps_ar

    out = {}

    def record(
        key,
        gases,
        title,
        urls=(),
        *,
        category="electron_collisions",
        origin="bundled_literature",
        files=(),
        rows=(),
        bindings=None,
        content=None,
        **kw,
    ):
        name, v = key.split("@")
        sources = []
        for i, link in enumerate(urls or [None]):
            url = link.split()[0] if link else None
            doi = url[16:] if url and url.startswith("https://doi.org/") else None
            sources.append(
                SourceRecord(
                    id=name if not i else name + "-" + str(i),
                    title=title,
                    version=v,
                    origin=origin,
                    url=url,
                    doi=doi,
                    license=kw.get("license", "See original terms"),
                    **{k: w for k, w in kw.items() if k != "license"},
                )
            )
        # Bundled identities already include the raw bytes (and with them all
        # level weights). Keep their published digests unchanged.
        blocks = [_info(b, levels=False) for b in rows]
        raw = _raw(files) if files else _hash(content or blocks or key)
        out[key] = DatasetRevision(
            dataset_id=name,
            version=v,
            category=category,
            targets=gases,
            readonly=True,
            storage="bundled",
            files=files,
            sources=sources,
            raw_sha256=raw,
            # External files can be offline while reconstructing an old result.
            # Their pinned hashes and the assignments are independent of availability.
            normalized_sha256=_hash([raw, bindings])
            if origin == "external_pinned"
            else _hash([raw, blocks, bindings]),
            blocks=blocks,
            semantic_bindings=bindings or {},
        )

    import gzip

    path = DATA_DIR
    gases = [g for g in DEFAULT if DEFAULT[g] == IAA]
    record(
        IAA,
        gases,
        "Bolsig+ format cross section of e-N2, O2, NO, Ar, O, N",
        [m.REFERENCE],
        authors="Anthony Schmalzried",
        year=2023,
        license="CC BY 4.0",
        retrieved="2026-12-15",
        files=[_file("iaa-2023.txt", gzip.decompress((path / "iaa-2023.txt.gz").read_bytes()))],
        rows=m.builtin(),
        bindings=_bindings(gases),
    )
    for g in m.PROVENANCE:
        files = []
        for name, digest in m.PINS.items():
            if name.startswith(g + "_"):
                p = m.data_directory() / name
                files.append(
                    {
                        "filename": name,
                        "role": "rotation" if "_rot_" in name else "main",
                        "sha256": digest,
                        "size_bytes": p.stat().st_size if p.is_file() else None,
                        "units": "eV,m2",
                    }
                )
        try:
            rows = _builtin_rows(g)
        except (ValueError, OSError):
            rows = ()
        record(
            DEFAULT[g],
            [g],
            g + " LoKI-GM electron collisions",
            [m.PROVENANCE[g]] + ([h.JANEV] if g == "H2" else []),
            database=m.DATABASES[g],
            origin="external_pinned",
            files=files,
            rows=rows,
            bindings=_bindings([g]),
        )
    record(
        DEFAULT["H"],
        ["H"],
        "Janev report 4105 and H elastic fit",
        [h.JANEV, h.ELASTIC],
        rows=h.atom_blocks(),
        bindings=_bindings(["H"]),
        bibtex_type="techreport",
    )
    from ..silane_collisions import builtin_input, normalized_digest

    manifest, raw, info = builtin_input()
    _, verified = manifest.verify(raw, with_levels=True)
    record(
        DEFAULT["SiH4"],
        ["SiH4"],
        silane.SOURCE,
        origin="synthetic",
        rows=_builtin_rows("SiH4"),
        bindings=_bindings(["SiH4"]),
        files=[_file("R1.txt", raw)],
    )
    out[DEFAULT["SiH4"]].normalized_sha256 = normalized_digest(info, verified)
    record(
        "becker-2017-ar@v1",
        ["Ar"],
        "Becker et al. low-pressure ccrf discharges",
        ["https://doi.org/10.1088/1361-6595/aa5cce"],
        year=2017,
        category="swarms_tables",
        files=[
            _file(
                "argon-becker-2017.csv", (path / "argon-becker-2017.csv").read_bytes(), units="see CSV"
            )
        ],
    )
    record(
        "phelps-1999-ar@v1",
        ["Ar"],
        "Phelps & Petrović Appendix B, fits B5–B7",
        year=1999,
        content=phelps_ar(np.linspace(0, 200, 2001)).tolist(),
        category="swarms_tables",
    )
    # Fingerprint the default physical coefficients independently of source text.
    # Active project controls and overrides are included in provenance_report.
    exposure = ammonia.AmmoniaExposure(area_per_volume=1, sites_m2=1e19)
    mechanisms = {
        "ar-o2": oxygen.mechanism(),
        "he-n2": hn.mechanism(Model.template("swp_he_n2").parameters),
        "he-o2": ho.mechanism(Model.template("swp_he_o2").parameters),
        "ar-h2": h.mechanism(Model.template("swp_ar_h2").parameters),
        "he-h2": h.mechanism(Model.template("swp_he_h2").parameters),
        "nh3": ammonia.mechanism(None, None, exposure),
        "sih4": silane.mechanism(),
    }
    for family, gases, links in [
        (
            "ar-n2",
            ["Ar", "N2", "N"],
            [
                network.PAPER,
                arn.TUE,
                arn.EXCIMER,
                arn.ARGON_LIGHT,
                arn.NITROGEN_LIGHT,
                arn.FLESCH,
                arn.QMS,
            ],
        ),
        (
            "ar-o2",
            ["Ar", "O2", "O"],
            [oxygen.PLANAR, oxygen.GREVE, oxygen.TRANSFER, oxygen.WALL, oxygen.SR_SOURCE],
        ),
        ("he-n2", list(hn.GASES), [hn.TABLE, hn.KELLY, hn.PENNING, network.PAPER]),
        ("he-o2", list(ho.GASES), [ho.TABLE, oxygen.WALL, oxygen.PLANAR]),
        ("ar-h2", ["Ar", "H2", "H"], [h.JANEV, h.ION, h.MUTUAL, h.DETACH, h.AR_QUENCH]),
        ("he-h2", ["He", "H2", "H"], [h.JANEV, h.ION, h.MUTUAL, h.DETACH, h.HE_QUENCH]),
        ("nh3", ["NH3"], [ammonia.BAGHEL, ammonia.SODE, ammonia.VAN_T_VEER]),
        ("sih4", ["SiH4"], []),
    ]:
        for cat in ("heavy_reactions", "surface_reactions"):
            surface = cat == "surface_reactions"
            if family == "ar-n2":
                content = (
                    network.Surfaces().model_dump()
                    if surface
                    else [
                        [r.model_dump(exclude={"source"}) for r in network.BUILTINS],
                        [row[:-1] for row in arn.REACTIONS],
                        arn.ArNRates().model_dump(),
                    ]
                )
            else:
                content = [
                    r.model_dump(exclude={"source"})
                    for r in mechanisms[family].reactions
                    if not r.moment and (r.location == "surface") == surface
                ]
            record(
                family + "-" + cat + "@v1",
                gases,
                family + " " + cat.replace("_", " ") + " model references",
                links,
                category=cat,
                origin="synthetic" if family == "sih4" else "assumed",
                content=content,
            )
    record(
        "transport-thermo@v1",
        list(DEFAULT),
        "Transport and thermochemistry (NIST, LJ, NASA, WMS)",
        [td.NIST, td.LJ, td.LJ2, td.NASA, td.WMS],
        content=td.r1_properties(mechanisms["sih4"].compile()).table.tolist(),
        category="transport_thermo",
    )
    for name, gases, title, url in [
        (
            "phase7_afterglow",
            ["Ar"],
            "Carbone et al. argon afterglow",
            "https://doi.org/10.1088/0963-0252/24/1/015015",
        ),
        ("phase8_swarm", ["H2", "NH3"], "Baghel, Marques and Alves, figures 6 and 12", ammonia.BAGHEL),
    ]:
        path = REPO_ROOT / "validation" / (name + "_reference.csv")
        record(
            name + "@v1",
            gases,
            title,
            [url],
            category="experimental_reference",
            files=[_file(path.name, path.read_bytes(), units="see CSV")] if path.exists() else [],
        )
    return out
