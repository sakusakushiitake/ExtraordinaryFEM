"""Shared schema primitives, SI constants and package locations."""
from __future__ import annotations

import math
from pathlib import Path
import re
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

PACKAGE_DIR = Path(__file__).resolve().parent
DATA_DIR = PACKAGE_DIR / "data"
REPO_ROOT = PACKAGE_DIR.parent

EV=1.602176634e-19
ME=9.1093837139e-31
KB=1.380649e-23
# Same CODATA values and operation order as core/mesh.hpp.
EPS0=1./(1.25663706127e-6*299792458.*299792458.)
GAMMA=math.sqrt(2*EV/ME)
AMU = 1.66053906660e-27

KEY_PATTERN=r"^(iaa-2023|[0-9a-f]{64})(~[0-9]{1,4}(,[0-9]{1,4}){0,31})?$"


def cold_limit(first_center):
    """Minimum mean-energy temperature with margin for a nonnegative tail."""
    return first_center/1.5*1.001


Positive = Annotated[float, Field(gt=0)]
Fraction = Annotated[float, Field(ge=0, le=1)]
Nonnegative = Annotated[float, Field(ge=0)]
Pair = tuple[float, float]

class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, validate_default=True)


UNITS = {
    "frequency":{"Hz":1,"kHz":1e3,"MHz":1e6,"GHz":1e9},
    "power":{"W":1,"kW":1e3,"mW":1e-3},
    "voltage":{"V":1,"kV":1e3},
    "length":{"m":1,"cm":1e-2,"mm":1e-3,"um":1e-6,"µm":1e-6},
    "inductance":{"H":1,"mH":1e-3,"uH":1e-6,"µH":1e-6,"nH":1e-9},
    "capacitance":{"F":1,"nF":1e-9,"pF":1e-12,"uF":1e-6,"µF":1e-6},
    "resistance":{"ohm":1,"Ω":1,"kΩ":1e3,"kohm":1e3},
    "pressure":{"Pa":1,"kPa":1e3,"Torr":133.322368421,"mTorr":.133322368421},
    "temperature":{"K":1},
    "sccm":{"sccm":1,"slm":1000},
    "deg":{"deg":1,"°":1},
    "te_initial":{"eV":1},"rf_secondary_energy":{"eV":1},"electron_max_ev":{"eV":1},"h2_energy_max_ev":{"eV":1},
    "time":{"s":1.,"ms":.001,"us":1e-6,"µs":1e-6,"ns":1e-9,"ps":1e-12},
    "rf_current_density":{"A/m^2":1,"A/m²":1,"mA/cm^2":10},
    "rf_background_energy":{"eV":1},
    "rf_closure_energy":{"eV":1},
    "rf_closure_density":{"m^-3":1,"m⁻³":1,"1/m3":1},
    "rf_absolute_tolerance":{"A/m2":1,"A/m²":1},
    "ne_initial":{"m^-3":1,"cm^-3":1e6}
}

def quantity(key,value,*,length_keys=()):
    if not isinstance(value,str):return value
    m=re.fullmatch(r"\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*(.*?)\s*",value)
    if not m:return value
    num,unit=m.groups()
    if not unit:return float(num)
    dim="length" if key in length_keys or key in ("size","edge_exclusion","wafer_spacing","interface_spacing") else key
    if key=="electron_max_dt":dim="time"
    if key=="electron_smoothing":dim="length"
    if dim not in UNITS:dim=key.split("_")[-1]
    if unit not in UNITS.get(dim,{}):
        raise ValueError(f"Unexpected unit {unit!r} for {key}")
    return float(num)*UNITS[dim][unit]
