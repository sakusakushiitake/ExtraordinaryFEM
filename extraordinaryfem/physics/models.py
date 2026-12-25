"""Portable dataset pins and overrides, independent of project configuration."""
from __future__ import annotations

import re
from typing import Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, model_validator

IAA = "iaa-2023@v1"
DEFAULT = dict.fromkeys(["Ar", "N2", "N", "O2", "O", "NO"], IAA) | {
    "He": "loki-ist-he@789b2fb",
    "H2": "loki-alves-h2@789b2fb",
    "NH3": "loki-ist-nh3@789b2fb",
    "H": "janev-h-analytic@report-4105",
    "SiH4": "synthetic-sih4-r1@1",
}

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
                or any(a >= b for a, b in zip(self.energy_ev, self.energy_ev[1:]))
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
