"""MCP error types, JSON-Schema subset validator, compact sanitizer, and cost estimator."""
from __future__ import annotations

import math
import re

from .mcp_diagnostics import (
    COUPLED_DRIVER_CALIBRATION,
    GENERAL_PLASMA_CALIBRATION,
    _interpolate,
)


class ToolError(Exception):
    """A tool ran but could not do what was asked (reported with isError)."""


class ParamsError(Exception):
    """Arguments violate the tool's input schema (JSON-RPC -32602)."""


class RpcError(Exception):
    def __init__(self,code,message,data=None):
        super().__init__(message);self.code=code;self.data=data


class FrameError(Exception):
    """A frame that cannot be read within the input limits."""


# Minimal JSON Schema subset validator (the keywords used by the tool schemas).
_TYPES={"object":dict,"array":list,"string":str,"boolean":bool,"null":type(None)}


def _is(value,kind):
    if kind=="integer":return isinstance(value,int) and not isinstance(value,bool)
    if kind=="number":return isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value)
    return isinstance(value,_TYPES[kind])


def validate(value,schema,path="arguments"):
    kinds=schema.get("type")
    if kinds is not None:
        kinds=[kinds] if isinstance(kinds,str) else kinds
        if not any(_is(value,k) for k in kinds):
            raise ParamsError(f"{path}: expected {' or '.join(kinds)}")
    if "enum" in schema and value not in schema["enum"]:
        raise ParamsError(f"{path}: must be one of {', '.join(map(str,schema['enum']))}")
    if isinstance(value,(int,float)) and not isinstance(value,bool):
        if "minimum" in schema and value<schema["minimum"]:raise ParamsError(f"{path}: minimum is {schema['minimum']}")
        if "maximum" in schema and value>schema["maximum"]:raise ParamsError(f"{path}: maximum is {schema['maximum']}")
    if isinstance(value,str):
        if len(value)>schema.get("maxLength",1<<20):raise ParamsError(f"{path}: too long")
        if "pattern" in schema and not re.fullmatch(schema["pattern"],value):raise ParamsError(f"{path}: invalid format")
    if isinstance(value,list):
        if len(value)<schema.get("minItems",0):raise ParamsError(f"{path}: at least {schema['minItems']} items")
        if len(value)>schema.get("maxItems",1<<20):raise ParamsError(f"{path}: at most {schema['maxItems']} items")
        if "items" in schema:
            for i,item in enumerate(value):validate(item,schema["items"],f"{path}[{i}]")
    if isinstance(value,dict):
        for key in schema.get("required",()):
            if key not in value:raise ParamsError(f"{path}: missing required property '{key}'")
        if len(value)>schema.get("maxProperties",1<<20):raise ParamsError(f"{path}: too many properties")
        if len(value)<schema.get("minProperties",0):raise ParamsError(f"{path}: at least {schema['minProperties']} properties")
        props=schema.get("properties",{})
        extra=schema.get("additionalProperties",True)
        for key,item in value.items():
            if key in props:validate(item,props[key],f"{path}.{key}")
            elif extra is False:raise ParamsError(f"{path}: unknown property '{key}'")
            elif isinstance(extra,dict):validate(item,extra,f"{path}.{key}")


def clean(value):
    """JSON-safe, compact: finite floats rounded to 6 significant digits."""
    if isinstance(value,bool) or value is None or isinstance(value,(str,int)):return value
    if isinstance(value,float):return float(f"{value:.6g}") if math.isfinite(value) else None
    if isinstance(value,dict):return {str(k):clean(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [clean(v) for v in value]
    if hasattr(value,"tolist"):return clean(value.tolist())
    if hasattr(value,"item"):return clean(value.item())
    return str(value)


def describe(exc):
    errors=getattr(exc,"errors",None)
    if callable(errors):
        try:
            items=errors()
            text="; ".join(f"{'.'.join(map(str,e.get('loc',())))}: {e.get('msg','')}".strip(": ") for e in items[:8])
            return (text or str(exc))[:2000]
        except Exception:pass
    return str(exc)[:2000]


def estimate(mode,nodes,parameters=None):
    """Rough single-worker cost. Calibrated on an AVX2 workstation (Phase 3A):
    coupled 2D SWP 1.7k-42k nodes took 1.9-34 s and 94-700 MB peak RSS.
    GeneralPlasma (O2 in the gas, icp_ar_o2): 4.1k / 15.4k / 38.7k nodes took
    about 5.4 / 30 / 100 s and 115 / 246 / 542 MiB (Phase 2B-3B host)."""
    p=parameters or {}
    general="O2" in (p.get("gas") or {}) and mode=="icp"
    general_tm=bool({"He","O2","H2"} & (p.get("gas") or {}).keys()) and mode=="swp"
    coupled="SiH4" in (p.get("gas") or {}) and mode in ("icp","swp")
    if coupled:
        seconds=_interpolate(nodes,COUPLED_DRIVER_CALIBRATION,1,True)
        ram=_interpolate(nodes,COUPLED_DRIVER_CALIBRATION,2,False)
    elif general:
        n0,s0,_=GENERAL_PLASMA_CALIBRATION[0]
        n2,s2,_=GENERAL_PLASMA_CALIBRATION[-1]
        exponent=math.log(s2/s0)/math.log(n2/n0)
        seconds=s0*(max(nodes,1)/n0)**exponent
        ram=64.+.01234*nodes
        if p.get("sheath_domain","fixed")!="fixed":seconds*=3
        if p.get("electron_samples"):seconds*=4
    elif general_tm:
        seconds,ram=9.+.009*nodes,140.+.03*nodes
    elif mode in ("swp","icp","ccp","dc_glow"):
        seconds,ram=1.5+8.e-4*nodes,80+.016*nodes
        if p.get("sheath_domain","fixed")!="fixed":seconds*=3
        seconds*=1+int(p.get("wave_refinements",0) or 0)
        if p.get("electron_samples"):seconds*=4
    elif mode=="rf_fluid":seconds,ram=10.+.05*nodes,120.
    elif mode=="pic":seconds,ram=60.,250.
    else:seconds,ram=.5+1.e-4*nodes,60+.004*nodes
    category=("seconds" if seconds<10 else "about_a_minute" if seconds<120 else
              "minutes" if seconds<900 else "tens_of_minutes" if seconds<3600 else "hours")
    memory=("low" if ram<500 else "moderate" if ram<2048 else "high" if ram<8192 else "very_high")
    out=dict(time_s_range=[round(seconds*.5,1),round(seconds*3,1)],time_category=category,
             ram_mb_estimate=round(ram),ram_category=memory,
             basis="heuristic for 1 worker on an AVX2 CPU; expect ±3x across machines and operating points")
    if coupled and mode=="swp":
        out.update(model="CoupledDriver (SiH4/Ar SWP research)",data_fidelity="synthetic",
                   basis="ICP mesh-cost proxy only. Microwave continuation and EEDF refinement can dominate.")
    elif coupled:
        out.update(model="CoupledDriver (self-consistent SiH4/Ar ICP PECVD)",time_s_estimate=round(seconds,1),
                   time_s_range=[round(seconds/3,1),round(seconds*3,1)],data_fidelity="synthetic",
                   calibration=[dict(nodes=n,seconds=t,peak_rss_mib=m) for n,t,m in COUPLED_DRIVER_CALIBRATION],
                   basis="rough ±3x estimate for 1 worker: log-log interpolation through measured CoupledDriver solves "
                         "(3460 nodes ~14.0 s / 133 MiB, 14768 ~46.2 s / 335 MiB, 39861 ~132.9 s / 823 MiB) on the "
                         "Phase 2B-4A2 host, including the C2 witness continuation (promotion) stage; extra continuation "
                         "stages or a non-default collision manifest take longer. The R1 chemistry is synthetic "
                         "(data_fidelity=synthetic): results are never design recommendations")
    elif general_tm:
        out.update(model="GeneralPlasma (SWP)",time_s_estimate=round(seconds,1),
                   basis="Rough TM estimate. Sensitive to composition, AC response and repeated rate checks.")
    elif general:
        out.update(model="GeneralPlasma (electronegative Ar/O2 ICP)",time_s_estimate=round(seconds,1),
                   calibration=[dict(nodes=n,seconds=t,peak_rss_mib=m) for n,t,m in GENERAL_PLASMA_CALIBRATION],
                   basis="rough ±3x estimate for 1 worker: power law through measured GeneralPlasma solves "
                         "(4.1k nodes ~5.4 s / 115 MiB, 15.4k ~30 s / 246 MiB, 38.7k ~100 s / 542 MiB) on the "
                         "Phase 2B-3B AVX2 host; continuation ladders and non-default chemistry can take longer")
    return out
