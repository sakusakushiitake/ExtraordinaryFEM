"""Driver selection and a per-request snapshot of the effective chemistry."""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Callable, Mapping, NamedTuple

if TYPE_CHECKING:
    from .chem_model import Chemistry
    from .config import Model


def gas_family(gas):
    """Use configured partners even at the zero-fraction ends of a sweep."""
    if "SiH4" in gas:
        return "sih4"
    noble = "he" if "He" in gas else "ar"
    partner = "h2" if "H2" in gas else "o2" if "O2" in gas else "n2"
    return f"{noble}-{partner}"


def driver_key(model: Model) -> str:
    p = model.parameters
    if not model.discharge:
        return "em"
    if p.mode in ("rf_fluid", "pic", "dc_glow"):
        return p.mode
    family = gas_family(p.gas)
    if family == "sih4":
        return "silane"
    return "plasma" if family == "ar-n2" else "general_plasma"


def _plasma(model):
    from .chem_model import legacy_network
    from .physics_db import mechanism

    chemistry = legacy_network(mechanism(model))
    sources = {"dataset": model.chemistry}
    if model.parameters.cluster_ions != "off":
        from .arn import cluster_inventory
        sources.update(cluster_inventory(chemistry, model.parameters))
    return chemistry, sources


def _general(model):
    from .oxygen import general_chemistry

    chemistry, sources = general_chemistry(model.parameters)
    if model.physics:
        from .physics_db import apply_reaction_overrides
        chemistry = apply_reaction_overrides(chemistry, model.physics.reaction_overrides)
    return chemistry, sources


def _silane(model):
    from . import silane, silane_physics

    p = model.parameters
    base = silane.mechanism()
    if p.collision_dataset_id:
        from .collision_registry import CollisionRegistry, Pin
        _, library, _ = CollisionRegistry().resolve(Pin.from_model(p), bins=p.energy_cells)
    else:
        _, library = silane.collision_library(base.compile(), bins=p.energy_cells)
    chemistry, _, _ = silane_physics.physical_mechanism(base, library["products"], p, library)
    return chemistry, {"source": library["source"], "sha256": library["sha256"]}


class Driver(NamedTuple):
    label: str
    scope: str
    chemistry: Callable | None = None


DRIVERS = {
    "plasma": Driver("Ar/N2", "mass_action_subset", _plasma),
    "general_plasma": Driver("GeneralPlasma", "compiled", _general),
    "silane": Driver("CoupledDriver", "compiled", _silane),
    "rf_fluid": Driver("RF fluid", "planar"),
    "pic": Driver("PIC/MCC", "planar"),
    "dc_glow": Driver("DC glow", "effective_cation"),
    "em": Driver("EM", "non_discharge"),
}


@dataclass(frozen=True)
class ResolvedModel:
    driver: str
    gas_family: str
    species: tuple[str, ...]
    kinetic_options: Mapping[str, str]
    mechanism: Chemistry | None
    sources: Mapping

    @property
    def descriptor(self):
        return DRIVERS[self.driver]


def resolve(model: Model) -> ResolvedModel:
    """Resolve fresh state. A Project may replace its model between calls."""
    p = model.parameters
    key = driver_key(model)
    build = DRIVERS[key].chemistry
    if key == "dc_glow" and p.dc_model == "bulk":
        build = _plasma
    mechanism, sources = build(model) if build else (None, {})
    if mechanism is not None:
        species = tuple(s.id for s in mechanism.species if s.phase == "gas")
    elif key == "dc_glow":
        fraction = p.gas.get("N2", 0.)
        species = ("e", "Ar_plus" if fraction == 0 else "N2_plus" if fraction == 1 else "ions")
    elif key in ("rf_fluid", "pic"):
        species = ("e", "Ar_plus")
    else:
        species = ()
    return ResolvedModel(key, gas_family(p.gas), species, MappingProxyType(model.kinetic_options()),
                         mechanism, MappingProxyType(dict(sources)))
