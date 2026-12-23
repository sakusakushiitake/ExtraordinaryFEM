"""Portable physics pins. Only the store knows local filenames."""

from __future__ import annotations

import json
import os
import re
import tempfile
from dataclasses import replace
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from threading import Lock
from typing import Literal

import numpy as np
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, model_validator

ROOT = Path(__file__).resolve().parents[1]
LOCK = Lock()
IAA = "iaa-2023@v1"
DEFAULT = dict.fromkeys(["Ar", "N2", "N", "O2", "O", "NO"], IAA) | {
    "He": "loki-ist-he@789b2fb",
    "H2": "loki-alves-h2@789b2fb",
    "NH3": "loki-ist-nh3@789b2fb",
    "H": "janev-h-analytic@report-4105",
    "SiH4": "synthetic-sih4-r1@1",
}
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


def physics_db_root():
    return (
        Path(
            os.getenv("EFEM_PHYSICS_DB") or Path(os.getenv("EFEM_HOME") or ROOT / "runs") / "physics_db"
        )
        .expanduser()
        .resolve()
    )


def _key(s):
    if not re.fullmatch(r"[a-zA-Z0-9][\w-]{0,63}@[a-zA-Z0-9][\w.-]{0,63}", s, re.ASCII) or ".." in s:
        raise ValueError("Invalid dataset_id@version")
    return s


def _public(value):
    if isinstance(value, str):
        if not value.strip() or re.search(
            r"(?i)[\\\n\r]|file:|(?:^|\s)/|/users/|/home/|(?<!\w)[a-z]:/|\.\./", value
        ):
            raise ValueError("Empty text or local path in public record")
    elif isinstance(value, dict):
        for k, v in value.items():
            _public(k)
            _public(v)
    elif isinstance(value, list):
        for v in value:
            _public(v)
    return value


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    @model_validator(mode="after")
    def portable(self):
        _public(self.model_dump(mode="json"))
        return self


class SourceRecord(Strict):
    id: str
    title: str
    authors: list[str] | str | None = None
    year: int | None = None
    doi: str | None = None
    url: str | None = None
    database: str | None = None
    version: str
    license: str
    retrieved: str | None = None
    origin: Literal[
        "bundled_literature",
        "external_pinned",
        "user_registered",
        "externally_computed",
        "assumed",
        "proxy",
        "synthetic",
        "missing",
    ]
    notes: str | None = None
    bibtex_type: Literal["article", "misc", "dataset", "phdthesis", "techreport"] = "misc"


class ChannelBinding(Strict):
    key: str = Field(validation_alias=AliasChoices("key", "binding", "semantic_key"))
    blocks: list[int] = Field(min_length=1)
    products: dict[str, int] | None = None
    per_block_products: dict[int, dict[str, int]] | None = None
    inclusion: str | None = None
    notes: str | None = None


class DatasetRevision(Strict):
    dataset_id: str
    version: str
    category: Literal[
        "electron_collisions",
        "heavy_reactions",
        "surface_reactions",
        "transport_thermo",
        "swarms_tables",
        "experimental_reference",
    ]
    targets: list[str]
    sources: list[SourceRecord]
    files: list[dict]
    raw_sha256: str = Field(pattern="^[a-f0-9]{64}$")
    normalized_sha256: str = Field(pattern="^[a-f0-9]{64}$")
    parser_version: str = "pdb-1"
    effective_policy: Literal["reject", "raise_total"] = "reject"
    blocks: list[dict]
    semantic_bindings: dict[str, list[int]]
    archived: bool = False
    readonly: bool = False
    storage: Literal["bundled", "local_copy", "external_ref"] = "local_copy"
    notes: str | None = None
    incomplete: bool = False

    @property
    def key(self):
        return _key(f"{self.dataset_id}@{self.version}")

    @model_validator(mode="after")
    def valid(self):
        _key(self.key)
        if set(self.targets) - DEFAULT.keys():
            raise ValueError("Unknown target")
        for f in self.files:
            if (
                not {"filename", "sha256", "role", "units", "size_bytes"} <= f.keys()
                or "/" in f["filename"]
                or not re.fullmatch("[a-f0-9]{64}", f["sha256"])
                or f["role"] not in ("main", "rotation", "supplement")
            ):
                raise ValueError("Invalid file")
        return self


class Override(Strict):
    op: Literal["disable", "scale", "replace", "add"]
    scale: float | None = Field(None, ge=0, le=1e6)
    products: dict[str, int] | None = None
    source: str = Field(min_length=1)
    rationale: str = Field(min_length=1)

    @model_validator(mode="after")
    def scaling(self):
        if (self.op == "scale") != (self.scale is not None):
            raise ValueError("Specify scale only for scale")
        return self


class ChannelOverride(Override):
    target: str
    binding: str | None = None
    block_index: int | None = Field(None, ge=0)
    energy_ev: list[float] | None = None
    sigma_m2: list[float] | None = None
    threshold_ev: float | None = Field(None, ge=0)
    kind: str | None = None

    @model_validator(mode="after")
    def valid(self):
        if self.target not in DEFAULT or (self.binding is None and self.block_index is None):
            raise ValueError("Specify gas and binding or block_index")
        if self.binding and ":" in self.binding and not self.binding.startswith(self.target + ":"):
            raise ValueError("Wrong binding target")
        if self.op in ("disable", "scale") and any(
            x is not None
            for x in (self.energy_ev, self.sigma_m2, self.threshold_ev, self.kind, self.products)
        ):
            raise ValueError("Unexpected curve parameters")
        if self.op in ("replace", "add"):
            if (
                not self.energy_ev
                or len(self.energy_ev) < 2
                or len(self.energy_ev) != len(self.sigma_m2 or [])
                or min(self.energy_ev + self.sigma_m2) < 0
                or min(np.diff(self.energy_ev)) <= 0
            ):
                raise ValueError("Invalid cross section")
            if self.op == "add" and (not self.kind or self.threshold_ev is None or not self.binding):
                raise ValueError("Add requires binding, kind and threshold")
        return self


class ReactionOverride(Override):
    reaction_id: str = Field(min_length=1)
    prefactor: float | None = Field(None, ge=0)
    exponent: float | None = None
    activation_ev: float | None = None
    reference: float | None = Field(None, gt=0)
    reactants: dict[str, int] | None = None
    temperature: Literal["gas", "electron"] | None = None

    @model_validator(mode="after")
    def valid(self):
        if self.op in ("disable", "scale") and any(
            x is not None
            for x in (
                self.prefactor,
                self.exponent,
                self.activation_ev,
                self.reference,
                self.reactants,
                self.products,
                self.temperature,
            )
        ):
            raise ValueError("Unexpected rate parameters")
        if self.op in ("replace", "add") and self.prefactor is None:
            raise ValueError("Missing prefactor")
        if self.op == "add" and (not self.reactants or not self.products):
            raise ValueError("Missing stoichiometry")
        return self


class PhysicsSelection(Strict):
    datasets: dict[str, str] = Field(default_factory=dict)
    channel_overrides: list[ChannelOverride] = Field(default_factory=list)
    reaction_overrides: list[ReactionOverride] = Field(default_factory=list)

    @model_validator(mode="after")
    def pins(self):
        for g, k in self.datasets.items():
            if g not in DEFAULT:
                raise ValueError("Unknown gas")
            _key(k)
        return self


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
    from .mixtures import parse_external, rotation_blocks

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
    from . import collision_data as cd
    from . import hydrogen, silane
    from . import mixtures as m

    if g in cd.MAP:
        return cd.builtin((g,))
    if g == "H":
        return hydrogen.atom_blocks()
    if g == "SiH4":
        classes = {(g, i): name for name, indices in SLOTS[g].items() for i in indices}
        return cd.parse(silane.synthetic_dataset()[1].decode(), [g], classes)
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
    from . import ammonia, arn, network, oxygen, silane
    from . import helium_nitrogen as hn
    from . import helium_oxygen as ho
    from . import hydrogen as h
    from . import mixtures as m
    from . import transport_data as td
    from .config import Model
    from .pic import phelps_ar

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

    path = Path(__file__).parent / "data"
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
    record(
        DEFAULT["SiH4"],
        ["SiH4"],
        silane.SOURCE,
        origin="synthetic",
        rows=_builtin_rows("SiH4"),
        bindings=_bindings(["SiH4"]),
        files=[_file("R1.txt", silane.synthetic_dataset()[1])],
    )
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
        path = ROOT / "validation" / (name + "_reference.csv")
        record(
            name + "@v1",
            gases,
            title,
            [url],
            category="experimental_reference",
            files=[_file(path.name, path.read_bytes(), units="see CSV")] if path.exists() else [],
        )
    return out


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
            from .collision_data import populations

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
        from .mixtures import _check_products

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
            r = self.load_blocks(key)[2]
            if r.readonly:
                raise ValueError("Read-only bundled revision")
            r.archived = False
            _atomic(self._path(key), r.model_dump())
            return r


def apply_channel_overrides(blocks, semantic_bindings, overrides, effective_policy="reject"):
    from .collision_data import Block

    rows = list(blocks)
    bindings = {k: list(v) for k, v in semantic_bindings.items()}
    for o in overrides:
        o = ChannelOverride.model_validate(o)
        g = o.target
        key = o.binding or ""
        if ":" not in key:
            key = g + ":" + key
        ids = bindings.get(key, []) if o.binding else [o.block_index]
        if o.op == "add":
            index = max(b.index for b in rows if b.target == g) + 1
            kind = o.kind.upper()
            name = key.split(":")[1]
            if kind not in ("EXCITATION", "ATTACHMENT", "IONIZATION"):
                raise ValueError("Invalid added kind")
            if (
                kind
                != (
                    "IONIZATION"
                    if name.endswith("ionization")
                    else "ATTACHMENT"
                    if name == "attachment"
                    else "EXCITATION"
                )
                or name == "momentum"
            ):
                raise ValueError("Incompatible added binding")
            if (
                kind == "IONIZATION"
                and any(b.target == g and b.kind == kind for b in rows)
                and not o.products
            ):
                raise ValueError("Additional ionization requires an explicit product assignment")
            rows.append(
                Block(
                    g,
                    index,
                    kind,
                    key.split(":")[1],
                    key,
                    o.threshold_ev,
                    np.array(o.energy_ev),
                    np.array(o.sigma_m2),
                    {"IONIZATION": 2, "ATTACHMENT": 0}.get(kind, 1),
                    _products(o.products or {}),
                )
            )
            bindings.setdefault(key, []).append(index)
            continue
        found = False
        for j, b in enumerate(rows):
            if b.target != g or b.index not in ids or o.block_index not in (None, b.index):
                continue
            found = True
            if o.op == "replace":
                if o.kind and o.kind.upper() != b.kind:
                    raise ValueError("Cannot change collision kind")
                rows[j] = replace(
                    b,
                    energy=np.array(o.energy_ev),
                    sigma=np.array(o.sigma_m2),
                    threshold=b.threshold if o.threshold_ev is None else o.threshold_ev,
                    products=_products(o.products) if o.products else b.products,
                )
            else:
                rows[j] = replace(b, sigma=b.sigma * (o.scale or 0.0))
        if not found:
            raise ValueError("Unknown collision binding " + key)
    _validate(rows, effective_policy)
    return tuple(rows), bindings


def selected(physics, g):
    return physics and (g in physics.datasets or any(o.target == g for o in physics.channel_overrides))


def resolve(physics, g, *, coupled=False, directory=None):
    """Assign canonical slots, retaining extra curves for separate quadrature."""
    from .hydrogen import ground_attachment
    from .mixtures import _check_products

    key = physics.datasets.get(g, DEFAULT[g])
    rows, bindings, r = PhysicsDB().load_blocks(key, target=g)
    if r.incomplete:
        raise ValueError("Incomplete revision, missing mandatory bindings")
    if g == "H2" and "H2:attachment" not in bindings:
        i = max(26, len(rows))
        rows += (replace(ground_attachment(), index=i),)
        bindings["H2:attachment"] = [i]
    changes = [o for o in physics.channel_overrides if o.target == g]
    if changes:
        # IAA contains a narrow N2 deficit near 0.8 eV. As in CollisionSet,
        # audit bundled tables on the actual solver grid, including populations.
        rows, bindings = apply_channel_overrides(
            rows, bindings, changes, "raise_total" if r.readonly else r.effective_policy
        )
    slots = SLOTS[g]
    if coupled:
        missing = [k for k in slots if k not in ("sr1", "sr2") and g + ":" + k not in bindings]
        if missing:
            raise ValueError("Missing mandatory bindings " + str(missing))
    templates = {}
    if not r.readonly:
        try:
            templates = {b.index: b for b in _builtin_rows(g, directory)}
        except (ValueError, OSError):
            pass
    original = {(b.label, b.threshold): b for b in templates.values()}
    reserved = {i for ids in slots.values() for i in ids}
    assigned = {}
    sums = {}
    for k, indices in bindings.items():
        name = k.split(":")[1]
        if name not in slots:
            continue
        dest = slots[name]
        if len(indices) > 1 and templates:
            by_index = {b.index: b for b in rows}

            def ordering(i, by_index=by_index):
                b = by_index[i]
                return original.get((b.label, b.threshold), b).index

            indices = sorted(indices, key=ordering)
        for j, i in enumerate(indices):
            slot = dest[j] if j < len(dest) else 1000 + i
            assigned[i] = (slot, name)
            if j >= len(dest):
                sums.setdefault(f"{g}/{dest[0]}", []).append(f"{g}/{slot}")
    result = []
    used = set()
    for b in rows:
        old = original.get((b.label, b.threshold))
        index, name = assigned.get(b.index, (old.index if old else b.index, None))
        want = COUPLED_PRODUCTS.get(f"{g}:{name}") if coupled and name else None
        if want is not None and b.products and sorted(b.products) != sorted(want):
            raise ValueError(
                f"Declared products {sorted(b.products)} of {g}:{name} (block {b.label}) conflict "
                f"with the coupled solver slot {g}/{index}, which produces {list(want)}"
            )
        if not name and (index in reserved or index in used):
            index = 2000 + b.index
        used.add(index)
        ref = templates.get(index)
        if ref is None and name and name in slots:
            ref = templates.get(slots[name][0])
        process = ref.process if ref and (name or old) else b.process
        if name == "metastable" or name and name.startswith("metastable_"):
            process = "metastable"
        if name == "dissociation":
            process = "dissociation"
        if name == "attachment":
            process = "dissociative_attachment"
        if name == "dissociative_ionization":
            process = "ionization"
        products = b.products or (ref.products if ref and name else ())
        if not products and g == "NH3" and name == "dissociation":
            products = ("NH2", "H") if index <= 8 else ("NH", "H2")
        if not products and g == "H2":
            products = {
                "ionization": ("H2_plus",),
                "dissociative_ionization": ("H", "H_plus"),
                "dissociation": ("H", "H"),
                "attachment": ("H_minus", "H"),
            }.get(name, ())
        if g == "H2" and name == "attachment":
            b = replace(b, integrate_attachment=True)
        if name in ("v1", "v2") and g == "H2":
            process = "vibration"
        b = replace(b, index=index, products=products, process=process)
        if g != "SiH4":
            _check_products(b)
        result.append(b)
    if coupled:
        for name, ids in slots.items():
            for i in ids:
                if i not in used and name not in ("sr1", "sr2"):
                    base = next(b for b in result if b.index == ids[0])
                    result.append(replace(base, index=i, sigma=np.zeros_like(base.sigma)))
    return tuple(sorted(result, key=lambda b: b.index)), sums, r


def apply_reaction_overrides(model, overrides):
    from .chem_model import Chemistry
    from .network import Mechanism

    legacy = isinstance(model, Mechanism)
    if not overrides:
        return model
    if legacy and not model.enabled:
        raise ValueError("Disabled reaction network")
    field = "name" if legacy else "id"
    rows = {getattr(r, field): r.model_dump() for r in (model.processes if legacy else model.reactions)}
    for o in overrides:
        o = ReactionOverride.model_validate(o)
        k = o.reaction_id
        if o.op == "add":
            if k in rows:
                raise ValueError("Duplicate reaction " + k)
            rows[k] = {field: k}
        if k not in rows:
            raise ValueError("Unknown or native-only reaction " + k)
        row = rows[k]
        if o.op in ("disable", "scale"):
            row["prefactor"] *= o.scale or 0.0
        else:
            fields = o.model_dump(exclude_none=True, exclude={"op", "reaction_id", "rationale"})
            if legacy and "reference" in fields:
                fields["reference_temperature"] = fields.pop("reference")
            row.update(fields)
    if legacy:
        from .network import ResolvedMechanism

        return ResolvedMechanism.model_validate(model.model_dump() | {"reactions": list(rows.values())})
    return Chemistry.model_validate(model.model_dump() | {"reactions": list(rows.values())})


def mechanism(model):
    return (
        apply_reaction_overrides(model.mechanism, model.physics.reaction_overrides)
        if model.physics
        else model.mechanism
    )


class RateKey(str):
    """Content identity plus the resolved channels retained by the LRU."""

    def __new__(cls, digest, rows, policies, iaa=frozenset(("N2", "Ar", "N")), di_rows=None):
        obj = super().__new__(cls, digest)
        obj.rows = rows
        obj.policies = policies
        # Targets backed by the bundled IAA revision, whose target-local block
        # order the IAA-specific product moments read.
        obj.iaa = frozenset(iaa)
        # Row positions that receive the IAA N2 dissociative ionization split.
        obj.di_rows = (
            frozenset(i for i, b in enumerate(rows) if b.target == "N2" and b.kind == "IONIZATION")
            if di_rows is None
            else frozenset(di_rows)
        )
        return obj


def rate_key(model):
    from . import chemistry

    p = model.physics
    if not p or not (p.datasets or p.channel_overrides):
        return model.chemistry
    if model.chemistry != chemistry.BUILTIN:
        raise ValueError("Conflicting legacy chemistry selection")
    gases = set(p.datasets) | {o.target for o in p.channel_overrides}
    if gases - {"Ar", "N", "N2"}:
        raise ValueError("Unsupported Ar/N2 target")
    rows = []
    policies = {}
    from .collision_data import builtin

    base = builtin(("N2", "Ar", "N"))
    iaa = {g for g in ("N2", "Ar", "N") if p.datasets.get(g, DEFAULT[g]) == IAA}
    for g in ("N2", "Ar", "N"):
        if g in gases:
            blocks, _, r = resolve(p, g, coupled=True)
            if any(b.kind == "ATTACHMENT" for b in blocks):
                raise ValueError("Unsupported electron attachment")
            rows.extend(blocks)
            policies[g] = r.effective_policy
        else:
            rows.extend(b for b in base if b.target == g)
    # The bundled dissociative fraction belongs to the IAA N2 ionization block
    # only: not to custom datasets, added channels or explicit product branches.
    di_rows = [
        i
        for i, b in enumerate(rows)
        if b.target == "N2"
        and b.kind == "IONIZATION"
        and "N2" in iaa
        and b.index in SLOTS["N2"]["ionization"]
        and not b.products
    ]
    levels = [[b.target, b.index, _levels(b)] for b in rows if b.levels]
    digest = provenance_report(model)["physics_digest"]
    return RateKey(
        _hash([digest, levels, sorted(iaa), di_rows]), tuple(rows), policies, iaa, di_rows
    )


# Least verified first: a revision is as trustworthy as its weakest source.
ORIGINS = (
    "user_registered",
    "externally_computed",
    "proxy",
    "synthetic",
    "missing",
    "assumed",
    "external_pinned",
    "bundled_literature",
)


def _origin(origins):
    return min(origins, key=ORIGINS.index, default="missing")


def data_source(report):
    """Trust data_source of the effective electron collision data, or None."""
    if any(report.get("overrides", {}).values()):
        return "user_supplied"
    origins = set()
    for d in report.get("effective_datasets", []):
        if d.get("category") == "electron_collisions":
            if "origin" not in d:
                # Reports from before the per-dataset origin field.
                key = d.get("key", "")
                found = [
                    s.get("origin")
                    for s in report.get("sources", [])
                    if s.get("id") in (key, key.partition("@")[0])
                ]
                if not found:
                    return None
                d = {"origin": _origin(found)}
            origins.add(d["origin"])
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
                from . import helium_nitrogen, helium_oxygen, hydrogen, oxygen
                from .species_catalog import _mechanism

                module = {
                    "he-n2": helium_nitrogen,
                    "he-o2": helium_oxygen,
                    "he-h2": hydrogen,
                    "ar-h2": hydrogen,
                }.get(family)
                assumptions.extend(module.OMISSIONS if module else oxygen.EXCLUDED)
                if model.parameters.mode in ("swp", "icp", "ccp"):
                    content["general"] = _mechanism(model)[0].model_dump(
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
            from . import chemistry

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
            library = meta.get("collision_library", {})
            local = getattr(target, "_local_collisions", None)
            if local:
                library = local[0].model_dump()
            raw = library.get("sha256") or p.collision_raw_sha256
            normalized = library.get("manifest_digest") or p.collision_normalized_sha256 or raw
            content["profile"] = [p.collision_profile, p.h2_plus_model]
            if raw and raw != db.get(DEFAULT["SiH4"]).raw_sha256:
                keys.discard(DEFAULT["SiH4"])
                if library.get("Ar_sha256") == raw:
                    keys.discard(IAA)
                historical.append((p.collision_dataset_id or "R1", library, raw, normalized))
                assumptions.append("Collision library differs from the base synthetic fixture")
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
            "recommendation_eligible": False,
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
