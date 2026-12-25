"""Effective channels, reaction overrides and rate-table inputs."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Mapping

import numpy as np

from .catalog import COUPLED_PRODUCTS, SLOTS, _builtin_rows, _hash, _info
from .models import DEFAULT, IAA, ChannelOverride, ReactionOverride
from .store import PhysicsDB, _products, _validate


def apply_channel_overrides(blocks, semantic_bindings, overrides, effective_policy="reject"):
    from ..collision_data import Block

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
    from ..hydrogen import ground_attachment
    from ..mixtures import _check_products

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
    from ..chem_model import Chemistry
    from ..network import Mechanism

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
        from ..network import ResolvedMechanism

        return ResolvedMechanism.model_validate(model.model_dump() | {"reactions": list(rows.values())})
    return Chemistry.model_validate(model.model_dump() | {"reactions": list(rows.values())})


def mechanism(model):
    return (
        apply_reaction_overrides(model.mechanism, model.physics.reaction_overrides)
        if model.physics
        else model.mechanism
    )


@dataclass(frozen=True)
class ResolvedRates:
    """Cache identity is derived from the frozen physical inputs alone."""
    rows: tuple = field(compare=False, repr=False)
    policies: Mapping[str, str] = field(compare=False)
    iaa: frozenset[str] = field(compare=False)
    di_rows: frozenset[int] = field(compare=False)
    digest: str = field(init=False)

    def __hash__(self):
        return int(self.digest[:15], 16)

    def __post_init__(self):
        def frozen(array):
            return np.frombuffer(np.asarray(array, dtype="<f8").tobytes(), dtype="<f8")

        rows = tuple(
            replace(b, energy=frozen(b.energy), sigma=frozen(b.sigma), products=tuple(b.products),
                    levels=tuple((tuple(key), energy, weight) for key, energy, weight in b.levels))
            for b in self.rows
        )
        policies = dict(self.policies)
        object.__setattr__(self, "rows", rows)
        object.__setattr__(self, "policies", MappingProxyType(policies))
        object.__setattr__(self, "iaa", frozenset(self.iaa))
        object.__setattr__(self, "di_rows", frozenset(self.di_rows))
        physical = [dict(_info(b), process=b.process, multiplicity=b.multiplicity,
                         integrate_attachment=b.integrate_attachment) for b in rows]
        object.__setattr__(self, "digest", _hash([physical, policies, sorted(self.iaa), sorted(self.di_rows)]))


def rate_key(model):
    from .. import chemistry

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
    from ..collision_data import builtin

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
    return ResolvedRates(tuple(rows), policies, frozenset(iaa), frozenset(di_rows))


def resolve_silane(pin, *, bins=480, db=None):
    """Recheck both identities against the current external bytes on every use."""
    from ..silane_collisions import compile_library

    db = db or PhysicsDB()
    found, blocks, library, net = compile_library(db.silane_input(pin), bins=bins)
    if found != pin:
        raise ValueError("Collision dataset pin mismatch")
    return blocks, library, net


def silane_library(model, *, db=None):
    """Resolve the R1 collision inputs without running an operating-point scan."""
    from ..silane import mechanism
    from ..silane_collisions import Pin, collision_library

    p = model.parameters
    if p.collision_dataset_id:
        blocks, library, _ = resolve_silane(Pin.from_model(p), bins=p.energy_cells, db=db)
        return blocks, library
    return collision_library(mechanism().compile(), bins=p.energy_cells)
