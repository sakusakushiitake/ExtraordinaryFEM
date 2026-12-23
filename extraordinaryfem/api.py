"""Loopback-only FastAPI service for desktop and headless clients."""
from __future__ import annotations
import asyncio
import base64
import binascii
import hashlib
import json
import math
import os
import re
import secrets
import socket
import struct
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock, Thread
import time
import webbrowser
from typing import Literal
from urllib.parse import quote

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from pydantic import Field
import uvicorn
from . import chemistry
from .config import Model, Strict
from .geometry import dxf_regions,fillet
from .jobs import Jobs,read_json
from .project import Project,VERSION,capabilities
from .result import Result, WARNING_CATEGORY
from .studies import Sweep,Optimization,VARIABLE_CLASSES
from .refinement import Refinement
from .network import Mechanism
from .microwave import FeedScan
from .spectra import Spectrum, WaveStudy
from .wave_study import WaveSensitivity
from .nonlinear import LayerStudy
from .arn import ArNRates
from .axis_harmonics import AxisStudy
from .vibration_tail import TailStudy
from .pulse import Pulse
from .mixtures import MixtureStudy
from .swarm import SwarmStudy
from .edge import EdgeStudy
from .launcher import LauncherOptions
from .pecvd import PATCH as SURFACE_PATCHES
from .mcp_server import registered_collisions,result_status

class LoadRef(Strict):
    id:str=Field(pattern=r"^[0-9a-f]{32}$")
    case:int|None=Field(default=None,ge=0,le=127)


class LauncherRequest(LauncherOptions):
    additional:list[LoadRef]=Field(default_factory=list,max_length=11)


class Match(Strict):
    fraction:float|None=Field(default=None,ge=0,le=1)
    phase_deg:float|None=None
    coherent:bool|None=None
    forward_limit:float=Field(default=2.,ge=1,le=1.e5)
    reflection_limit:float=Field(default=.95,gt=0,lt=1)

class Template(Strict):
    template:str="swp_300mm"
    parameters:dict[str,object]=Field(default_factory=dict)

class Submission(Strict):
    model:Model
    timeout:int|None=Field(default=None,ge=1,le=86400)
    memory_mb:int|None=Field(default=None,ge=64,le=262144)
    initial:LoadRef|None=None
    resume:str|None=Field(default=None,pattern=r"^[a-f0-9]{32}$")

class ChannelSelection(Strict):
    key: str=Field(pattern=chemistry.KEY_PATTERN)
    omit: list[int]=Field(max_length=32)


class CrossSectionUpload(Strict):
    source: str=Field(min_length=1,max_length=2048)
    license_name: str=Field(min_length=1,max_length=256)
    version: str=Field(min_length=1,max_length=96)
    retrieved: str|None=Field(default=None,max_length=10)
    content_base64: str=Field(min_length=1,max_length=9_800_000)


MAX_UPLOAD_B64=9_800_000      # same cap as CrossSectionUpload (~7.3 MB decoded)


class PhysicsUpload(Strict):
    content_base64: str=Field(min_length=1,max_length=MAX_UPLOAD_B64)
    filename: str=Field(default="upload.txt",max_length=256)
    target: str|None=Field(default=None,max_length=16)
    rotation_base64: str|None=Field(default=None,max_length=MAX_UPLOAD_B64)
    rotation_filename: str|None=Field(default=None,max_length=256)


class PhysicsRevision(PhysicsUpload):
    version: str=Field(min_length=1,max_length=64)
    source: str=Field(min_length=1,max_length=2048)
    license_name: str=Field(min_length=1,max_length=256)
    doi: str|None=Field(default=None,max_length=256)
    bindings: dict[str,object]|list[dict[str,object]]|None=None
    effective_policy: Literal["reject","raise_total"]="reject"
    allow_incomplete: bool=False
    notes: str|None=Field(default=None,max_length=4096)


class PhysicsAdd(PhysicsRevision):
    dataset_id: str=Field(min_length=1,max_length=64)


class PhysicsReplace(PhysicsRevision):
    old_key: str=Field(min_length=3,max_length=129)


class PhysicsKey(Strict):
    key: str=Field(min_length=3,max_length=129)


class CitationRequest(Strict):
    model: dict[str,object]|None=None
    format: Literal["json","markdown","bibtex"]="json"


def _b64(text,what="file"):
    try:return base64.b64decode(text,validate=True)
    except (binascii.Error,ValueError) as ex:raise HTTPException(400,f"Expected a base64 encoded UTF-8 {what}") from ex


def physics_call(fn,*args,**kw):
    """Physics DB call with clean, path-free HTTP errors."""
    from .physics_tools import scrub
    try:return fn(*args,**kw)
    except HTTPException:raise
    except KeyError as ex:
        raise HTTPException(404,"Unknown physics dataset: "+scrub(ex.args[0] if ex.args else "")[:160]) from None
    except (ValueError,UnicodeDecodeError) as ex:raise HTTPException(400,scrub(ex)) from None
    except OSError:raise HTTPException(500,"Physics data store is unavailable") from None


class LocalDistribution(Strict):
    r:float=Field(ge=0)
    z:float

class Probe(Strict):
    start:tuple[float,float]
    end:tuple[float,float]
    fields:list[str]=Field(min_length=1,max_length=24)
    count:int=Field(default=201,ge=2,le=5000)
    material:int|None=Field(default=None,ge=0,le=255)

class Fillet(Strict):
    points:list[tuple[float,float]]=Field(min_length=3,max_length=4096)
    index:int
    radius:float=Field(gt=0)


# Binary result streaming ------------------------------------------------------
# mesh.bin layout (all little-endian, every section 4-byte aligned so a client
# can create TypedArray views on the ArrayBuffer without copying):
#   0  char[8]  magic  "EFEMMSH1"
#   8  uint32   version (1)
#  12  uint32   n_points
#  16  uint32   n_triangles
#  20  uint32   n_boundary
#  24  uint32   boundary_cols (3: node a, node b, tag)
#  28  uint32   reserved (0)
#  32  float32  points[n_points*2]          (r0, z0, r1, z1, ...) in m
#   .  int32    triangles[n_triangles*3]    node indices
#   .  int32    material[n_triangles]
#   .  int32    boundary[n_boundary*boundary_cols]
MESH_MAGIC=b"EFEMMSH1"
MESH_HEADER=struct.Struct("<8s6I")
MESH_FORMAT="EFEMMSH1; header=32; points=f32x2; triangles=i32x3; material=i32; boundary=i32xcols; endian=little"
FIELD_NAME=re.compile(r"[A-Za-z0-9_]{1,96}")
REPORT_GLOB="ExtraordinaryFEM_technical_report_*.html"


# Upper bounds of a streamed mesh (the mesher itself is capped at 500k nodes).
MAX_MESH_NODES=4_000_000
MAX_MESH_ELEMENTS=8_000_000
MAX_MESH_BOUNDARY=2_000_000
INT32_MAX=2**31-1


def _indices(values,name,cols=None):
    """Integer array (exactly integral values) with an optional column count."""
    import numpy as np
    a=np.asarray(values)
    if a.dtype.kind not in "iu":
        if a.dtype.kind!="f" or not np.isfinite(a).all() or (a!=np.round(a)).any():
            raise ValueError(f"Invalid mesh: {name} must be integers")
    a=a.astype(np.int64)
    if cols is not None:
        if a.size==0:a=a.reshape(0,cols)
        if a.ndim!=2 or a.shape[1]!=cols:raise ValueError(f"Invalid mesh: {name} must have {cols} columns")
    return a


def mesh_binary(points,triangles,material,boundary):
    """Pack the mesh datasets into the documented EFEMMSH1 byte layout.

    Rejects what a client could not draw safely: non-finite or float32
    overflowing coordinates, node indices outside [0, n_points), negative or
    oversized material ids, boundary rows other than (node a, node b, tag)
    and sizes above the stream limits."""
    import numpy as np
    xy=np.asarray(points,dtype=np.float64)
    if xy.ndim!=2 or xy.shape[1]!=2:
        if xy.size%2:raise ValueError("Invalid mesh: points must be (r, z) pairs")
        xy=xy.reshape(-1,2)
    tri=_indices(triangles,"triangles",3)
    mat=_indices(material,"material").reshape(-1)
    bnd=_indices(boundary,"boundary",3)
    n,m,b=len(xy),len(tri),len(bnd)
    if n>MAX_MESH_NODES or m>MAX_MESH_ELEMENTS or b>MAX_MESH_BOUNDARY:
        raise ValueError("Invalid mesh: too large to stream")
    if not np.isfinite(xy).all() or (np.abs(xy)>np.finfo(np.float32).max).any():
        raise ValueError("Invalid mesh: non-finite coordinates or float32 overflow")
    if len(mat)!=m:raise ValueError("Inconsistent mesh material array")
    if m and (tri.min()<0 or tri.max()>=n):raise ValueError("Invalid mesh: triangle node index out of range")
    if b and (bnd[:,:2].min()<0 or bnd[:,:2].max()>=n):raise ValueError("Invalid mesh: boundary node index out of range")
    if m and (mat.min()<0 or mat.max()>INT32_MAX):raise ValueError("Invalid mesh: material index out of range")
    if b and (np.abs(bnd[:,2])>INT32_MAX).any():raise ValueError("Invalid mesh: boundary tag out of range")
    head=MESH_HEADER.pack(MESH_MAGIC,1,n,m,b,3,0)
    return b"".join((head,xy.astype("<f4").tobytes(),tri.astype("<i4").tobytes(),mat.astype("<i4").tobytes(),
                     bnd.astype("<i4").tobytes()))


def field_binary(data,count):
    """Float32 bytes of one field after checking length and representability."""
    import numpy as np
    data=np.asarray(data,dtype=np.float64).reshape(-1)
    if len(data)!=count:raise ValueError(f"Field has {len(data)} values, the mesh needs {count}")
    if not np.isfinite(data).all():raise ValueError("Field contains NaN or infinite values")
    if (np.abs(data)>np.finfo(np.float32).max).any():raise ValueError("Field values overflow float32")
    return data.astype("<f4").tobytes()


def read_mesh(file):
    """Read only the mesh group of a result file (no node/cell/series data)."""
    import h5py
    with h5py.File(file,"r") as h:
        if h.attrs.get("version")!=1:raise ValueError("Unsupported result version")
        group=h["mesh"]
        arrays={k:group[k][:] for k in ("points","triangles","material","boundary")}
    digest=hashlib.sha256(b"".join(a.tobytes() for a in arrays.values())).hexdigest()
    return arrays,digest


def read_field(file,location,name,with_count=False):
    """Read a single node or cell dataset. Returns (float64 array, unit) and,
    with with_count, the number of values the mesh requires (from its shape)."""
    import h5py
    import numpy as np
    with h5py.File(file,"r") as h:
        if h.attrs.get("version")!=1:raise ValueError("Unsupported result version")
        group=h.get(location)
        item=group.get(name) if group is not None else None
        if not isinstance(item,h5py.Dataset):raise KeyError("Unknown result field "+location+"/"+name)
        if item.size>MAX_MESH_ELEMENTS:raise ValueError("Field is too large to stream")
        data=np.asarray(item[:],dtype=np.float64).reshape(-1)
        unit=item.attrs.get("unit","")
        mesh=h.get("mesh")
        count=None
        if with_count and mesh is not None:
            ref=mesh.get("points" if location=="nodes" else "triangles")
            count=int(ref.shape[0]) if isinstance(ref,h5py.Dataset) and ref.ndim else None
    unit=unit.decode() if isinstance(unit,bytes) else str(unit)
    return (data,unit,count) if with_count else (data,unit)


def read_series(file,names=None):
    """Read the model and the series group (1D profiles, histories, spectra)."""
    import h5py
    with h5py.File(file,"r") as h:
        if h.attrs.get("version")!=1:raise ValueError("Unsupported result version")
        model=Model.model_validate_json(h.attrs["model"]).model_dump(mode="json")
        group=h["series"]
        series={k:group[k][:].tolist() for k in group if names is None or k in names}
    return model,series


# Boundary Gauss-quadrature data (C4a PECVD) -----------------------------------
# GET /v1/results/{id}/surface reads only the HDF5 "surface" group. Every member
# must be a hard-linked, contiguous/chunked 1D numeric dataset stored in the file
# itself: soft, external and virtual storage is refused before any data is read.
MAX_SURFACE_POINTS=1_000_000
MAX_SURFACE_FIELDS=128


class NoSurface(LookupError):
    """The result file has no surface group (not a PECVD/C4a result)."""


def _surface_group(h):
    import h5py
    link=h.get("surface",getlink=True)
    if link is None:raise NoSurface("This result has no surface quadrature data")
    if isinstance(link,h5py.ExternalLink):raise ValueError("Result files with HDF5 external links are not accepted")
    if isinstance(link,h5py.SoftLink):raise ValueError("Result files with HDF5 soft links are not accepted")
    if not isinstance(link,h5py.HardLink) or not isinstance(h["surface"],h5py.Group):
        raise ValueError("Unsupported HDF5 surface group")
    group=h["surface"]
    if len(group)>MAX_SURFACE_FIELDS:raise ValueError("Surface group has too many datasets")
    shape=None
    for name in group:
        if not FIELD_NAME.fullmatch(name):raise ValueError("Invalid surface dataset name")
        item=group.get(name,getlink=True)
        if isinstance(item,h5py.ExternalLink):raise ValueError("Result files with HDF5 external links are not accepted")
        if isinstance(item,h5py.SoftLink):raise ValueError("Result files with HDF5 soft links are not accepted")
        if not isinstance(item,h5py.HardLink):raise ValueError("Unsupported HDF5 link type")
        data=group[name]
        if not isinstance(data,h5py.Dataset):raise ValueError("Unexpected object in the surface group")
        if data.external or data.is_virtual:raise ValueError("Result files with external or virtual datasets are not accepted")
        if data.ndim!=1 or data.dtype.kind not in "iuf" or data.size>MAX_SURFACE_POINTS:
            raise ValueError("Surface datasets must be bounded 1D numeric arrays")
        if shape is not None and data.shape!=shape:raise ValueError("Inconsistent surface quadrature lengths")
        shape=data.shape
    return group


def _patch_codes(values):
    """Patch filter: names (wafer, side, window, ...) or integer codes."""
    by_name={v:k for k,v in SURFACE_PATCHES.items()}
    codes=set()
    for item in values:
        if item in by_name:codes.add(by_name[item])
        elif item.isdigit() and len(item)<4:codes.add(int(item))
        else:raise ValueError("Unknown surface patch "+repr(item[:32])+"; use "+", ".join(by_name)+" or a patch number")
    return codes


def read_surface(file,names=None,patches=None):
    """(surface arrays, units) of the boundary quadrature points. Non-finite
    values become None (JSON). patches filters the rows by patch code."""
    import h5py
    import numpy as np
    with h5py.File(file,"r") as h:
        if h.attrs.get("version")!=1:raise ValueError("Unsupported result version")
        group=_surface_group(h)
        keep=None
        if patches:
            if "patch" not in group:raise ValueError("This surface has no patch column")
            keep=np.isin(np.asarray(group["patch"][:]).astype(np.int64),sorted(patches))
        out,units={},{}
        for name in group:
            if names is not None and name not in names:continue
            data=np.asarray(group[name][:],dtype=np.float64)
            if keep is not None:data=data[keep]
            out[name]=[float(x) if math.isfinite(x) else None for x in data.tolist()]
            unit=group[name].attrs.get("unit","")
            unit=unit.decode() if isinstance(unit,bytes) else str(unit)
            units[name]=unit or _fallback_unit(name)
    return {k:out[k] for k in sorted(out)},{k:units[k] for k in sorted(units)}


# Field metadata ---------------------------------------------------------------
# Compact, deterministic description of every node, cell and wafer quantity of
# a result, derived from its actual keys and units (extraordinaryfem.result.UNITS
# via the summary "fields" block). Chemical species are recognised by name, so
# new mechanisms (Ar/O2, SiH4/PECVD, ...) need no change here or in result.py.
_SUB=str.maketrans("0123456789","₀₁₂₃₄₅₆₇₈₉")
_ELEMENT=r"(?:He|Ne|Ar|Kr|Xe|Si|Cl|Ge|Br|H|C|N|O|F|B|P|S|I)\d*"
_SPECIES=re.compile(rf"(?:{_ELEMENT})+(?:_(?:plus|minus|2plus|meta|[A-Za-z]))?")
_STATES={"plus":"⁺","minus":"⁻","2plus":"²⁺","meta":"*","D":"(¹D)","a":"(a¹Δg)","b":"(b¹Σg⁺)"}
# Internal continuation state of the C4a driver (species mass fractions Y6..Y14
# by solver index). Stored for restarts, never a display quantity.
INTERNAL_FIELD=re.compile(r"Y\d+")
INTERNAL_DIFFUSIVITY=re.compile(r"D\d+")
# Stored on nodes, but defined only on boundary nodes (interior values are 0).
# Interpolating them over triangles would draw fake interior gradients.
BOUNDARY_NODE_FIELDS=frozenset({"alpha_s","sheath_drop","window_drop","ground_drop"})
# Quantities solved only in the plasma gas (material 0), besides species densities.
GAS_FIELDS=frozenset("""Tv vibration_energy N2_vibrational q_vt q_ev q_ev_hi q_vibration_diss vibration_diss_rate drude_effective_Te k_Ar_charge eedf_extrapolation nu_ac ac_inertia
 wave_density_dc wave_density_h1 wave_density_h2 wave_density_h3 q_tm_carrier
 Tv_high vibration_energy_hi ev_hi ev_lo q_vv p14_24
 space_charge electron_divergence ion_divergence q_pressure ne Te Tg q_mw q_bias_bulk q_radiation N2_equivalent
 O2_equivalent H2_equivalent H2_v1 H2_v2 ground_N2_fraction element_divergence ionization_fraction nu_ei eedf_field_td nu_m mfp lambda_D q_rf
 q_loss q_gas q_energy_defect q_N2_rotation dissociation energy_relaxation pressure_delta velocity_r velocity_z alpha alpha_s ion_z2_density
 sheath_drop window_drop ground_drop Kn_gap rho mean_free_path mixture_conductivity mixture_viscosity
 Kn_inlet Kn_rho Kn_T Kn_SiH4 Kn_SiH3 Re_gap flow_inertia_ratio mass_residual mixture_total_density
 element_residual_Ar element_residual_Si element_residual_H H2_plus_qssa H2_plus_source""".split())
# C4b-2.1 signed nodal element residuals (atoms/s per control volume): never log, never clipped at zero.
SIGNED_FIELDS=frozenset({"element_residual_Ar","element_residual_Si","element_residual_H","mass_residual",
                         "wave_density_dc",
                         "q_ev_hi","q_ev","q_vv","q_vt","q_energy_defect","q_N2_rotation","Tv_high"})
_LABELS={
    "wave_density_dc":"電子密度の平均変化率","wave_density_h1":"電子密度変調・基本波",
    "wave_density_h2":"電子密度変調・第2高調波","wave_density_h3":"電子密度変調・第3高調波",
    "q_tm_carrier":"線形基本波での吸収電力密度",
    "q_energy_defect":"電子エネルギーの局所不均衡（正は損失超過）",
    "q_N2_rotation":"N₂ 回転の正味電子損失（負は電子加熱）",
    "Tv_high":"高準位の振動温度","ev_lo":"低準位の振動エネルギー","ev_hi":"高準位の振動エネルギー",
    "vibration_energy_hi":"高準位の振動エネルギー（再開用）","p14_24":"N₂(X) の v=14〜24 占有率",
    "vibration_diss_rate":"振動準位上限からの解離率","q_vibration_diss":"振動解離のエネルギー損失",
    "q_ev":"電子による正味振動励起","q_ev_hi":"電子による高準位の正味振動励起",
    "q_vv":"振動間交換による加熱","drude_effective_Te":"固定負荷の実効電子温度",
    "ne":"電子密度","Te":"電子温度","Tg":"ガス温度","potential":"電位","q_mw":"吸収電力密度","alpha":"電気陰性度 α = n₋/nₑ",
    "alpha_s":"壁面電気陰性度 αₛ（境界節点のみ）","sheath_drop":"シース電圧降下（境界節点のみ）",
    "window_drop":"誘電体窓シース電圧降下（境界節点のみ）","ground_drop":"接地壁シース電圧降下（境界節点のみ）",
    "ion_z2_density":"イオン ΣZ²n","O2_equivalent":"酸素の供給換算比","N2_equivalent":"窒素の供給換算比",
    "space_charge":"空間電荷密度","velocity_r":"ガス流速 r","velocity_z":"ガス流速 z","pressure_delta":"圧力変動",
    "E_rms":"電場強度 (RMS)","H_rms":"磁場強度 (RMS)","B":"磁束密度","Poynting":"電力流の大きさ",
    "Poynting_r":"半径方向の電力流","Poynting_z":"軸方向の電力流","ions":"陽イオン密度",
    "ion_flux":"総イオン束","ne_flux":"電子束","ion_heat_flux":"イオン熱流束","N_recombined":"N 壁面再結合",
    "deposition_rate":"堆積速度","etch_rate":"エッチング速度","growth_rate":"成長速度",
    # C4a SiH4/Ar PECVD (CoupledDriver): gas, wafer series and boundary quadrature.
    "Kn_gap":"クヌーセン数 Kn（ギャップ基準）","rho":"ガス質量密度","mean_free_path":"中性粒子の平均自由行程",
    "mixture_conductivity":"混合ガス熱伝導率","mixture_viscosity":"混合ガス粘性係数",
    "H":"H 原子密度","SiH3":"SiH₃ ラジカル密度","SiH2":"SiH₂ ラジカル密度","SiH":"SiH ラジカル密度",
    "Si2H6":"Si₂H₆（ジシラン）密度","H2":"H₂ 密度",
    "Si_atoms_m2_s":"Si 原子堆積束","theta_vacant":"空きサイト被覆率 θᵥ","theta_H_ads":"吸着 H 被覆率 θ_H",
    "stefan_velocity":"Stefan 流速（壁面法線）","ion_energy_eV":"イオン入射エネルギー","mass_flux":"壁面質量流束",
    "site_residual":"サイト収支残差","drop":"シース電圧降下","Tw":"壁温度","area":"求積点の面積",
    "patch":"境界パッチ番号","material":"材料番号","edge":"境界辺番号","electrode":"電極電荷移行束",
    "r":"半径位置 r","z":"軸位置 z",
    # C4b-2 / C4b-2.1 R1 gas diagnostics (CoupledDriver).
    "H2_plus":"H₂⁺ イオン密度","H2_plus_energy_eV":"H₂⁺ 入射エネルギー","H2_plus_qssa":"H₂⁺ 密度（局所 QSSA・非輸送）","H2_plus_source":"H₂⁺ 生成率",
    "Kn_inlet":"クヌーセン数 Kn（入口高さ基準）","Kn_rho":"クヌーセン数 Kn（密度勾配）",
    "Kn_T":"クヌーセン数 Kn（温度勾配）","Kn_SiH4":"クヌーセン数 Kn（SiH₄ モル分率勾配）",
    "Kn_SiH3":"クヌーセン数 Kn（SiH₃ モル分率勾配）","Re_gap":"レイノルズ数 Re（ギャップ基準）",
    "flow_inertia_ratio":"流れの慣性比（慣性 / 粘性）","mass_residual":"質量保存の局所残差（符号付き）",
    "mixture_total_density":"混合ガス全質量密度","element_residual_Ar":"Ar 元素の局所残差（符号付き）",
    "element_residual_Si":"Si 元素の局所残差（符号付き）","element_residual_H":"H 元素の局所残差（符号付き）",
    # C4c-2 film and passive-wall quantities: a-Si:H thickness rate of the PRESCRIBED film
    # H fraction (not a predicted stoichiometry), retained H atoms, SiH arrivals.
    "a_Si_H_rate":"a-Si:H 換算成膜速度","H_film_atoms_m2_s":"膜中 H 取り込み束","SiH_flux":"SiH ラジカル到達束"}
_QUANTITY={"m⁻³":"number_density","eV":"energy","K":"temperature","V":"potential","W/m³":"power_density",
           "m/s":"velocity","Pa":"pressure","C/m³":"charge_density","1":"ratio","V/m":"electric_field",
           "A/m":"magnetic_field","T":"magnetic_flux_density","T m":"vector_potential","W/m²":"energy_flux",
           "var/m²":"reactive_power_flux","m⁻² s⁻¹":"particle_flux","m⁻³ s⁻¹":"volumetric_rate","s⁻¹":"frequency",
           "m":"length","Td":"reduced_field","A/m²":"current_density","C/m²":"surface_charge_density",
           "rad/m":"wavenumber","m³/s":"rate_coefficient","m²":"area","kg/m³":"mass_density",
           "kg m⁻² s⁻¹":"mass_flux","W/(m K)":"thermal_conductivity","Pa s":"viscosity","m²/s":"diffusivity"}
_SPECIAL_QUANTITY={"Te":"electron_temperature","alpha":"electronegativity","alpha_s":"electronegativity",
                   "sheath_drop":"sheath_voltage","window_drop":"sheath_voltage","ground_drop":"sheath_voltage",
                   "ne":"number_density","Kn_gap":"knudsen_number","rho":"mass_density",
                   "theta_vacant":"surface_coverage","theta_H_ads":"surface_coverage","deposition_rate":"deposition_rate",
                   "site_residual":"residual","patch":"index","material":"index","edge":"index",
                   "electrode":"charge_transfer_flux","mass_flux":"mass_flux",
                   "drop":"sheath_voltage","ion_energy_eV":"energy","H2_plus_energy_eV":"energy",
                   "H2_plus_qssa":"number_density","H2_plus_source":"volumetric_rate",
                   "Kn_inlet":"knudsen_number","Kn_rho":"knudsen_number","Kn_T":"knudsen_number",
                   "Kn_SiH4":"knudsen_number","Kn_SiH3":"knudsen_number","Re_gap":"reynolds_number",
                   "flow_inertia_ratio":"ratio","mass_residual":"mass_residual","mixture_total_density":"mass_density",
                   "element_residual_Ar":"element_residual","element_residual_Si":"element_residual",
                   "element_residual_H":"element_residual","a_Si_H_rate":"deposition_rate",
                   "H_film_atoms_m2_s":"particle_flux","SiH_flux":"particle_flux"}
# Units for datasets stored without one (dimensionless ratios, coordinates).
_UNIT_FALLBACK={"z":"m","Tw":"K","theta_vacant":"1","theta_H_ads":"1","site_residual":"1","Kn_gap":"1",
                "rho":"kg/m³","electrode":"m⁻² s⁻¹","H2_plus_qssa":"m⁻³","H2_plus_source":"m⁻³ s⁻¹",
                "Re_gap":"1","flow_inertia_ratio":"1","mass_residual":"kg/s","mixture_total_density":"kg/m³",
                "element_residual_Ar":"atoms/s","element_residual_Si":"atoms/s","element_residual_H":"atoms/s",
                "a_Si_H_rate":"m/s","H_film_atoms_m2_s":"m⁻² s⁻¹"}
# Fixed (unit-independent) species of derived C4b-2 fields whose key is not a plain species name.
_FIELD_SPECIES={"H2_plus_qssa":"H2_plus","H2_plus_source":"H2_plus","H_film_atoms_m2_s":"H"}
# Boundary quantities whose primary description is the boundary Gauss quadrature
# (domain "boundary") even when a wafer subset is also stored as a radial series:
# film H uptake is defined on every depositing patch, SiH arrives at every wall.
SURFACE_PRIMARY=frozenset({"H_film_atoms_m2_s","SiH_flux"})
_NONNEGATIVE_QUANTITY=("number_density","electron_temperature","temperature","electronegativity","surface_coverage",
                       "knudsen_number","reynolds_number","mass_density","mass_fraction","area","thermal_conductivity",
                       "viscosity","diffusivity")
_NONNEGATIVE_NAMES=("E_rms","H_rms","B","Poynting","mfp","lambda_D","nu_m","nu_ei","ionization_fraction",
                    "flow_inertia_ratio","H2_plus_source")


def _fallback_unit(name):
    return _UNIT_FALLBACK.get(name) or ("1" if INTERNAL_FIELD.fullmatch(name) else "m²/s" if INTERNAL_DIFFUSIVITY.fullmatch(name) else "")
# Wafer series that are not particle fluxes (C4 deposition, etch, coverage ...).
_WAFER_SUFFIX=("_flux","_rate","_recombined","_thickness","_yield","_m2_s")
_WAFER_PREFIX=("theta_",)
# C4b-2.1 flow/port diagnostics (link_flux_*, link_mass, port_*, inlet_flow,
# exhaust_flow, ...) are transport-graph series, never wafer profiles.
_WAFER_SKIP=("ring_","electrode_","history_","wave_level_","rf_","pic_","mc_","sheath_","iedf","iadf",
             "link_","port_","inlet_","exhaust_")


def is_wafer_name(name):
    """Radial wafer series by name (fluxes, deposition_rate, Si_atoms_m2_s,
    theta_* coverages); never r/area, ring_ copies, histories or the C4b-2.1
    link_* / port_* / inlet_* / exhaust_* flow diagnostics."""
    return name not in ("r","area") and not name.startswith(_WAFER_SKIP) and \
        (name.endswith(_WAFER_SUFFIX) or name.startswith(_WAFER_PREFIX))


def species_label(name):
    """Readable formula of a species key (O2_plus -> O₂⁺), None if not a species."""
    if name=="ne":return "e⁻"
    if not _SPECIES.fullmatch(name):return None
    base,_,state=name.partition("_")
    return base.translate(_SUB)+(_STATES.get(state,f"({state})") if state else "")


def _density_label(name,formula):
    state=name.partition("_")[2]
    return formula+(" イオン密度" if state in ("plus","2plus") else " 負イオン密度" if state=="minus" else
                    " 準安定密度" if state=="meta" else " 密度")


def _describe(name,unit,location,nodes):
    formula=species_label(name)
    is_species=formula is not None and name!="ne" and location=="node" and unit in ("m⁻³","")
    if is_species and not unit:unit="m⁻³"
    internal=INTERNAL_FIELD.fullmatch(name) is not None
    internal_d=INTERNAL_DIFFUSIVITY.fullmatch(name) is not None
    unit=unit or _fallback_unit(name)
    # Kn_<x>_undefined: 0/1 mask of gas nodes where a C4b-2.1 Knudsen gradient is undefined.
    mask=name.startswith("Kn_") and name.endswith("_undefined")
    if mask:unit=unit or "1"
    quantity=_SPECIAL_QUANTITY.get(name) or ("indicator" if mask else "number_density" if is_species else
              "mass_fraction" if internal else "diffusivity" if internal_d else
              "velocity" if name.endswith(("_ur","_uz")) else _QUANTITY.get(unit,"scalar"))
    species=name if is_species or name=="ne" else _FIELD_SPECIES.get(name)
    if name.endswith(("_ur","_uz")) and species_label(name[:-3]):species=name[:-3]
    gas=(name=="potential" and "ne" in nodes) or name in GAS_FIELDS or name.endswith(("_ur","_uz")) or \
        name.startswith(("rate_","mc_","kin_","bias_","Kn_")) or is_species or internal or internal_d
    boundary=location=="node" and name in BOUNDARY_NODE_FIELDS
    label=_LABELS.get(name) or (_density_label(name,formula) if is_species else f"内部質量分率 {name}" if internal else
          f"内部拡散係数 {name}" if internal_d else
          f"{name[:-10]} 未定義フラグ（勾配評価不能な節点）" if mask else
          f"{species_label(name[:-3])} 速度 {name[-1]}" if species and quantity=="velocity" else name)
    nonnegative=name not in SIGNED_FIELDS and (quantity in _NONNEGATIVE_QUANTITY or name in _NONNEGATIVE_NAMES or mask)
    return dict(label=label,quantity=quantity,species=species,phase="gas" if gas else "all",
                location="boundary_node" if boundary else location,domain="plasma_gas" if gas else "all",
                unit=unit,nonnegative=nonnegative,
                preferred_scale="log" if quantity in ("number_density","volumetric_rate") and nonnegative else "linear",
                is_boundary=boundary)


def _wafer_entry(name,unit,location="wafer",growth=None):
    stem=name.removesuffix("_flux")
    formula=None if stem==name else species_label(stem)
    heat=name=="ion_heat_flux"
    special=_SPECIAL_QUANTITY.get(name)
    if not unit:unit="W/m²" if heat else _fallback_unit(name) or ("m⁻² s⁻¹" if name.endswith(("_flux","_recombined")) else "")
    # Explicit quantities first: mass_flux (kg m⁻² s⁻¹) is never a particle flux.
    quantity="heat_flux" if heat else special or ("particle_flux" if name.endswith(("_flux","_recombined")) else
             _QUANTITY.get(unit,"surface_rate" if name.endswith("_rate") else "scalar"))
    species=stem if formula else _FIELD_SPECIES.get(name)
    label=_LABELS.get(name) or (f"{formula} 束" if formula else name)
    # Solid growth channel growth_<k> of a CoupledDriver result: species from metadata.surface_growth_species.
    if growth and species_label(growth):
        label=f"{species_label(growth)} 固相成長束 ({name})";species=growth
    nonnegative=quantity in ("particle_flux","heat_flux",*_NONNEGATIVE_QUANTITY) and name not in ("electrode",)
    # The boundary Gauss points cover every patch (wafer, side wall, window, inlet,
    # exhaust): their domain is the whole boundary, not the wafer.
    return dict(label=label,quantity=quantity,species=species,phase="surface",location=location,
                domain="boundary" if location=="surface_quadrature" else "wafer",unit=unit,nonnegative=nonnegative,
                preferred_scale="linear",is_boundary=location!="wafer")


def _surface_entry(name,unit,growth=None):
    """Boundary Gauss-quadrature quantity (wafer, side wall, window, inlet and exhaust points)."""
    return _wafer_entry(name,unit,"surface_quadrature",growth)


def wafer_series_names(file):
    """Names of the radial wafer series stored in a result file (shape only)."""
    import h5py
    try:
        with h5py.File(file,"r") as h:
            group=h.get("series")
            if not isinstance(group,h5py.Group) or not isinstance(group.get("r"),h5py.Dataset):return []
            shape=group["r"].shape
            return sorted(name for name in group if is_wafer_name(name)
                          and isinstance(group.get(name,getlink=True),h5py.HardLink)
                          and isinstance(group.get(name),h5py.Dataset) and group[name].shape==shape)
    except (OSError,KeyError,ValueError):
        return []


def field_metadata(summary,wafer_names=()):
    """{name: metadata} for every node, cell, wafer and surface quantity of a summary.

    A name stored in several places is listed once with every location in
    "locations"; "location" is the one the GUI draws (the nodal field, except
    q_mw which is the exact cell average; the wafer series before the boundary
    quadrature). Surface quadrature fields (location "surface_quadrature") and
    internal mass fractions Y<n> (quantity "mass_fraction") are never volume maps."""
    from .result import units
    fields=summary.get("fields")
    if not isinstance(fields,dict):return {}
    nodes=fields.get("nodes") or {}
    cells=fields.get("cells") or {}
    out={}
    for location,block in (("node",nodes),("cell",cells)):
        for name in sorted(block):
            unit=block[name] if isinstance(block[name],str) else units(name)
            entry=_describe(name,unit,location,nodes)
            if name in out:
                out[name]["locations"].append(entry["location"])
                if location=="cell" and name=="q_mw":out[name]=entry|{"locations":out[name]["locations"]}
            else:
                out[name]=entry|{"locations":[entry["location"]]}
    wafer=sorted(set(summary.get("wafer") or {})|set(wafer_names))
    for name in wafer:
        entry=_wafer_entry(name,units(name))
        if name in out:out[name]["locations"].append("wafer")
        else:out[name]=entry|{"locations":["wafer"]}
    surface=fields.get("surface") or {}
    meta=summary.get("metadata") if isinstance(summary.get("metadata"),dict) else {}
    growth=meta.get("surface_growth_species") if isinstance(meta.get("surface_growth_species"),dict) else {}
    for name in sorted(surface if isinstance(surface,dict) else ()):
        species=growth.get(name) if isinstance(growth.get(name),str) else None
        entry=_surface_entry(name,surface[name] if isinstance(surface[name],str) else units(name),species)
        if name in out:
            out[name]["locations"].append("surface_quadrature")
            if name in SURFACE_PRIMARY:out[name]=entry|{"locations":out[name]["locations"]}
        else:out[name]=entry|{"locations":["surface_quadrature"]}
    return {k:out[k] for k in sorted(out)}


def with_field_metadata(data,file=None):
    """Attach field_metadata to a single-result summary or full result, and the
    compact path-free result_status (wafer discretization, five-stage decision,
    certification counts, film / thickness basis, public collision catalogue)."""
    if isinstance(data,dict) and isinstance(data.get("fields"),dict):
        names=wafer_series_names(file) if file is not None and Path(file).is_file() else ()
        data=dict(data,field_metadata=field_metadata(data,names))
        if isinstance(data.get("metadata"),dict):data["result_status"]=result_status(data)
    return data


def report_file():
    docs=Path(__file__).resolve().parents[1]/"docs"
    files=sorted(docs.glob(REPORT_GLOB)) if docs.is_dir() else []
    return files[-1] if files else None


_report_cache={}
_report_lock=Lock()
def report_response():
    """Serve the static technical report read-only with a hash-pinned CSP."""
    file=report_file()
    if file is None:raise HTTPException(404,"Technical report is not available")
    stamp=file.stat().st_mtime_ns
    with _report_lock:
        cached=_report_cache.get(file)
        if cached is None or cached[0]!=stamp:
            data=file.read_bytes()
            scripts=re.findall(rb"<script(?:\s[^>]*)?>(.*?)</script>",data,flags=re.S)
            hashes=" ".join("'sha256-"+base64.b64encode(hashlib.sha256(s).digest()).decode()+"'" for s in scripts)
            cached=_report_cache[file]=(stamp,data,hashes)
    _,data,hashes=cached
    policy=("default-src 'none'; style-src 'unsafe-inline'; font-src data:; img-src data:; "
            f"script-src {hashes or chr(39)+'none'+chr(39)}; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
    return Response(data,media_type="text/html; charset=utf-8",headers={
        "Content-Security-Policy":policy,"X-EFEM-Report":file.name,
        "Content-Disposition":f'inline; filename="{file.name}"'})

def create_app(root,token,workers=1,memory_mb=8192,timeout=3600):
    if not token or len(token)<24:raise ValueError("Use a random API token (24 characters minimum)")
    jobs=Jobs(root,workers,memory_mb,timeout)
    @asynccontextmanager
    async def lifespan(app):
        try:yield
        finally:jobs.close()
    app=FastAPI(title="ExtraordinaryFEM",version=VERSION,lifespan=lifespan,docs_url=None,redoc_url=None)
    app.state.jobs=jobs
    @app.middleware("http")
    async def protect(request:Request,call_next):
        if request.url.path.startswith(("/v1","/openapi")):
            auth=request.headers.get("authorization","")
            if not secrets.compare_digest(auth.encode(),("Bearer "+token).encode()):
                return JSONResponse({"detail":"Local bearer token required"},status_code=401)
            origin=request.headers.get("origin")
            if origin and origin!="http://"+request.headers.get("host",""):
                return JSONResponse({"detail":"Cross-origin request blocked"},status_code=403)
            if int(request.headers.get("content-length","0"))>10_000_000:
                return JSONResponse({"detail":"Request too large"},status_code=413)
        response=await call_next(request)
        response.headers["Cache-Control"]="no-store"
        response.headers["X-Content-Type-Options"]="nosniff"
        response.headers["Referrer-Policy"]="no-referrer"
        # Endpoints with a stricter, document-specific policy (the static report) keep it.
        response.headers.setdefault("Content-Security-Policy","default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'")
        return response
    app.add_middleware(TrustedHostMiddleware,allowed_hosts=["127.0.0.1","localhost","testserver"])
    @app.exception_handler(ValueError)
    async def invalid(req,exc):return JSONResponse({"detail":str(exc)},status_code=422)
    @app.exception_handler(KeyError)
    async def missing(req,exc):return JSONResponse({"detail":str(exc)},status_code=404)
    @app.exception_handler(OverflowError)
    async def busy(req,exc):return JSONResponse({"detail":str(exc)},status_code=429)
    @app.get("/v1/capabilities")
    def info():
        return capabilities()|dict(warning_categories=WARNING_CATEGORY,variable_classes=VARIABLE_CLASSES,
                                   limits=dict(workers=workers,memory_mb=memory_mb,timeout=timeout))
    @app.post("/v1/projects")
    def new(body:Template):return Project.from_template(body.template).set_parameters(**body.parameters).model
    @app.post("/v1/normalize")
    def normalize(model:Model):return model
    @app.post("/v1/validate")
    def validate(model:Model):return Project(model).validate()
    @app.post("/v1/mesh")
    def mesh(model:Model):
        result=Project(model).mesh()
        return result.json()
    @app.post("/v1/geometry/fillet")
    def round_corner(body:Fillet):return {"points":fillet(body.points,body.index,body.radius)}
    @app.post("/v1/geometry/dxf")
    async def dxf(request:Request,material:int=Query(1,ge=-1,le=255),scale:float|None=Query(None,gt=0)):
        data=await request.body()
        try:return await asyncio.to_thread(dxf_regions,data,material,scale)
        except Exception as ex:raise HTTPException(422,str(ex)) from ex
    @app.get("/v1/reactions")
    def default_reactions():return Mechanism().catalog()
    @app.post("/v1/reactions")
    def check_reactions(mechanism:Mechanism):return mechanism.catalog()
    @app.post("/v1/species")
    def species(model:Model):return Project(model).species_catalog()
    @app.post("/v1/chemistry/selection")
    def select_data(data:ChannelSelection):
        key=chemistry.select(data.key,data.omit)
        return {"key":key,"metadata":chemistry.metadata(key)}

    @app.get("/v1/chemistry/library")
    def library():
        return chemistry.library()

    @app.get("/v1/collisions/registered")
    def registered():
        """Read-only list of verified collision pins of EFEM_COLLISION_REGISTRY
        (never local paths). Registration needs a local file and is not offered here."""
        return registered_collisions()

    @app.post("/v1/chemistry",status_code=201)
    def register_data(upload:CrossSectionUpload):
        try:
            raw=base64.b64decode(upload.content_base64,validate=True)
        except binascii.Error as ex:
            raise ValueError("Expected a base64 encoded UTF-8 cross-section file") from ex
        key=chemistry.register_bytes(raw,**upload.model_dump(exclude={"content_base64"}))
        return {"key":key,"metadata":chemistry.metadata(key)}

    @app.get("/v1/chemistry")
    def chemistry_data(key:str=chemistry.BUILTIN,index:int|None=Query(None,ge=0)):
        channels=chemistry.load(key)
        if index is None:return {"metadata":chemistry.metadata(key),"channels":[c.info for c in channels],
            "duplicate_groups":chemistry.duplicate_groups(channels)}
        if index>=len(channels):raise HTTPException(404,"Unknown channel")
        x=channels[index]
        return x.info|{"energy":x.energy.tolist(),"sigma":x.sigma.tolist()}
    # Physics database (portable dataset pins, revisions and citations) -------
    from . import physics_tools
    from .physics_db import PhysicsDB, inspect_lxcat
    def store():return PhysicsDB()
    @app.get("/v1/physics-db")
    def physics_list(category:str|None=Query(None,max_length=64),target:str|None=Query(None,max_length=16),
                     include_archived:bool=False):
        return physics_call(physics_tools.listing,store(),category=category,target=target,include_archived=include_archived)
    @app.get("/v1/physics-db/entry")
    def physics_entry(key:str=Query(...,min_length=3,max_length=129)):
        return physics_call(lambda:physics_tools.detail(store().get(key)))
    @app.post("/v1/physics-db/inspect")
    def physics_inspect(body:PhysicsUpload):
        raw=_b64(body.content_base64)
        rot=_b64(body.rotation_base64,"rotation file") if body.rotation_base64 else None
        return physics_call(inspect_lxcat,raw,target=body.target or None,rotation_file_or_bytes=rot,
                            filename=physics_tools.safe_name(body.filename),
                            rotation_filename=physics_tools.safe_name(body.rotation_filename,"rotation.txt") if rot else None)
    def physics_register(body,old_key=None):
        raw=_b64(body.content_base64)
        rot=_b64(body.rotation_base64,"rotation file") if body.rotation_base64 else None
        return physics_call(physics_tools.register,store(),raw,dataset_id=getattr(body,"dataset_id",None),
            version=body.version,source=body.source,license_name=body.license_name,target=body.target or None,
            filename=body.filename,rotation=rot,rotation_filename=body.rotation_filename,doi=body.doi,
            bindings=body.bindings,effective_policy=body.effective_policy,allow_incomplete=body.allow_incomplete,
            notes=body.notes,old_key=old_key)
    @app.post("/v1/physics-db",status_code=201)
    def physics_add(body:PhysicsAdd):
        rev,_=physics_register(body)
        return physics_tools.summary(rev)
    @app.post("/v1/physics-db/replace",status_code=201)
    def physics_replace(body:PhysicsReplace):
        rev,diff=physics_register(body,body.old_key)
        return {"revision":physics_tools.summary(rev),"diff":diff}
    @app.post("/v1/physics-db/archive")
    def physics_archive(body:PhysicsKey):
        physics_call(store().remove,body.key,purge=False)
        return {"key":body.key,"archived":True,"purged":False}
    @app.post("/v1/physics-db/restore")
    def physics_restore(body:PhysicsKey):
        return physics_call(lambda:physics_tools.summary(store().restore(body.key)))
    @app.delete("/v1/physics-db/entry")
    def physics_delete(key:str=Query(...,min_length=3,max_length=129),purge:bool=False,force:bool=False):
        physics_call(store().remove,key,purge=purge,force=force)
        return {"key":key,"archived":not purge,"purged":purge}
    @app.post("/v1/physics-db/citations")
    def physics_citations(body:CitationRequest):
        return physics_call(lambda:physics_tools.citations(physics_tools.model_target(body.model),body.format))
    @app.post("/v1/swarms",status_code=202)
    def swarm(study:SwarmStudy):
        return jobs.status(jobs.submit(dict(kind="swarm",study=study.model_dump(mode="json"))))
    @app.post("/v1/jobs",status_code=202)
    def submit(s:Submission):
        Project(s.model).validate()
        spec={"kind":"solve","model":s.model.model_dump(mode="json")}
        if s.initial is not None:
            if s.resume:raise ValueError("Choose an initial solution or a checkpoint")
            if not getfile(s.initial.id,s.initial.case).is_file():raise HTTPException(404,"Missing initial result")
            spec["initial"]=s.initial.model_dump()
        key=jobs.submit(spec,s.timeout,s.memory_mb,s.resume)
        return jobs.status(key)
    @app.get("/v1/jobs")
    def history(limit:int=Query(30,ge=1,le=500)):return jobs.history(limit)
    @app.get("/v1/jobs/{key}")
    def status(key:str):return jobs.status(key)
    @app.get("/v1/jobs/{key}/request")
    def spec(key:str):return read_json(jobs.directory(key)/"request.json")
    @app.post("/v1/jobs/{key}/cancel")
    def cancel(key:str):return jobs.cancel(key)
    @app.post("/v1/sweeps",status_code=202)
    def sweep(body:Sweep):
        return jobs.status(jobs.submit({"kind":"sweep","study":body.model_dump(mode="json")}))
    @app.post("/v1/optimizations",status_code=202)
    def optimize(body:Optimization):
        return jobs.status(jobs.submit({"kind":"optimization","study":body.model_dump(mode="json")}))
    @app.post("/v1/refinements",status_code=202)
    def refine(body:Refinement):
        Project(body.model).validate()
        return jobs.status(jobs.submit({"kind":"refinement","study":body.model_dump(mode="json")}))
    def getfile(key,case):
        if jobs.status(key)["state"]!="completed":raise HTTPException(409,"Job has not completed")
        return jobs.directory(key)/("result.h5" if case is None else f"case-{case}.h5")
    @app.get("/v1/results/{key}")
    def results(key:str,case:int|None=Query(None,ge=0,le=127),summary:bool=False,fields:str|None=None):
        file=getfile(key,case)
        if case is None and not summary and (file.parent/"edge.json").exists():
            return FileResponse(file.parent/"edge.json",media_type="application/json")
        if case is None and (summary or not file.exists()):return with_field_metadata(read_json(file.parent/"summary.json"),file)
        if not file.is_file():raise HTTPException(404,"Missing case")
        result=Result.load(file)
        return with_field_metadata(result.summary() if summary else result.as_dict(fields.split(",") if fields else None),file)
    def resultfile(key,case):
        file=getfile(key,case)
        if not file.is_file():raise HTTPException(404,"No field result for this job or case")
        return file
    @app.get("/v1/results/{key}/mesh.bin")
    def mesh_stream(key:str,case:int|None=Query(None,ge=0,le=127)):
        """Mesh only, as EFEMMSH1 binary (see MESH_FORMAT). No field data is read."""
        arrays,digest=read_mesh(resultfile(key,case))
        body=mesh_binary(**arrays)
        return Response(body,media_type="application/octet-stream",headers={
            "X-EFEM-Mesh-Format":MESH_FORMAT,"X-EFEM-Mesh-Hash":digest,
            "X-EFEM-Nodes":str(len(arrays["points"])),"X-EFEM-Elements":str(len(arrays["triangles"]))})
    @app.get("/v1/results/{key}/field/{location}/{name}.bin")
    def field_stream(key:str,location:str,name:str,case:int|None=Query(None,ge=0,le=127)):
        """One nodal or cell dataset as raw little-endian float32 values."""
        if location not in ("nodes","cells"):raise HTTPException(400,"Location must be nodes or cells")
        if not FIELD_NAME.fullmatch(name):raise HTTPException(400,"Invalid field name")
        file=resultfile(key,case)
        try:data,unit,count=read_field(file,location,name,with_count=True)
        except KeyError as ex:raise HTTPException(404,"Unknown result field") from ex
        body=field_binary(data,len(data) if count is None else count)
        lo,hi=(float(data.min()),float(data.max())) if data.size else (math.nan,math.nan)
        return Response(body,media_type="application/octet-stream",headers={
            "X-EFEM-Count":str(len(data)),"X-EFEM-Dtype":"float32","X-EFEM-Location":location,
            "X-EFEM-Min":repr(lo),"X-EFEM-Max":repr(hi),
            # Units contain non-Latin-1 characters (m⁻³); RFC 3986 percent-encoded UTF-8.
            "X-EFEM-Unit":quote(unit,safe="")})
    @app.get("/v1/results/{key}/series")
    def series_data(key:str,case:int|None=Query(None,ge=0,le=127),names:str|None=Query(None,max_length=8192)):
        """Model and 1D series only (charts, wafer profiles, EEDF, RF waveforms)."""
        wanted=None
        if names:
            wanted={n for n in names.split(",") if n}
            if not all(FIELD_NAME.fullmatch(n) for n in wanted):raise HTTPException(400,"Invalid series name")
        project,series=read_series(resultfile(key,case),wanted)
        return {"project":project,"series":series}
    @app.get("/v1/results/{key}/surface")
    def surface_data(key:str,case:int|None=Query(None,ge=0,le=127),names:str|None=Query(None,max_length=8192),
                     patch:str|None=Query(None,max_length=256)):
        """Boundary Gauss-quadrature points of a PECVD result (HDF5 surface group only)."""
        wanted=None
        if names:
            wanted={n for n in names.split(",") if n}
            if not all(FIELD_NAME.fullmatch(n) for n in wanted):raise HTTPException(400,"Invalid surface name")
        patches=_patch_codes([x for x in patch.split(",") if x]) if patch else None
        try:surface,units=read_surface(resultfile(key,case),wanted,patches)
        except NoSurface as ex:raise HTTPException(404,str(ex)) from ex
        count=len(next(iter(surface.values()))) if surface else 0
        return {"surface":surface,"units":units,"count":count,
                "patches":{str(k):v for k,v in sorted(SURFACE_PATCHES.items())}}
    @app.get("/v1/results/{key}/citations")
    def result_citations(key:str,format:Literal["json","markdown","bibtex"]="json",case:int|None=Query(None,ge=0,le=127)):
        """Physics provenance and citations stored with (or reconstructed from) a result."""
        file=resultfile(key,case)
        return physics_call(lambda:physics_tools.citations(Result.load(file),format))
    @app.get("/v1/report")
    def technical_report():return report_response()
    def microwave_response(key,case):
        file=getfile(key,case)
        if not file.is_file():raise HTTPException(404,"Choose a completed case")
        from .microwave import MicrowaveResponse
        return MicrowaveResponse.load(file)
    @app.post("/v1/results/{key}/feed-scan")
    def feed(key:str,body:FeedScan,case:int|None=Query(None,ge=0,le=127)):
        mw=microwave_response(key,case)
        return mw.grid(body)|{"best":mw.best_drive(body.coherent,body.matching,body.rho)}
    @app.post("/v1/results/{key}/match")
    def match(key:str,body:Match,case:int|None=Query(None,ge=0,le=127)):
        return microwave_response(key,case).match(**body.model_dump())
    @app.post("/v1/results/{key}/wave",status_code=202)
    def frozen_wave(key:str,body:WaveStudy,case:int|None=Query(None,ge=0,le=127)):
        file=getfile(key,case)
        if not file.is_file():raise HTTPException(404,"Choose a completed case")
        return jobs.status(jobs.submit(dict(kind="wave",source=key,case=case,study=body.model_dump(exclude_none=True))))
    @app.post("/v1/results/{key}/wave-sensitivity",status_code=202)
    def wave_sensitivity(key:str,body:WaveSensitivity,case:int|None=Query(None,ge=0,le=127)):
        resultfile(key,case)
        return jobs.status(jobs.submit(dict(kind="wave_sensitivity",source=key,case=case,
                                            study=body.model_dump(mode="json"))))
    @app.post("/v1/results/{key}/mixture",status_code=202)
    def mixture(key:str,body:MixtureStudy,case:int|None=Query(None,ge=0,le=127)):
        resultfile(key,case)
        return jobs.status(jobs.submit(dict(kind="mixture",source=key,case=case,study=body.model_dump(mode="json"))))
    @app.post("/v1/results/{key}/pulse",status_code=202)
    def pulse(key:str,body:Pulse,case:int|None=Query(None,ge=0,le=127)):
        resultfile(key,case)
        return jobs.status(jobs.submit(dict(kind="pulse",source=key,case=case,
                                            study=body.model_dump(mode="json"))))
    @app.post("/v1/results/{key}/axis-harmonics",status_code=202)
    def axis_harmonics(key:str,body:AxisStudy,case:int|None=Query(None,ge=0,le=127)):
        resultfile(key,case)
        return jobs.status(jobs.submit(dict(kind="axis_harmonics",source=key,case=case,
                                            study=body.model_dump(mode="json"))))
    @app.post("/v1/results/{key}/vibration-tail",status_code=202)
    def vibration_tail(key:str,body:TailStudy,case:int|None=Query(None,ge=0,le=127)):
        resultfile(key,case)
        return jobs.status(jobs.submit(dict(kind="vibration_tail",source=key,case=case,
                                            study=body.model_dump(mode="json"))))
    @app.post("/v1/results/{key}/nonlinear-layer",status_code=202)
    def nonlinear_layer(key:str,body:LayerStudy,case:int|None=Query(None,ge=0,le=127)):
        resultfile(key,case)
        return jobs.status(jobs.submit(dict(kind="nonlinear_layer",source=key,case=case,
                                            study=body.model_dump(mode="json"))))
    @app.post("/v1/results/{key}/arn-screen",status_code=202)
    def arn_screen(key:str,body:ArNRates,case:int|None=Query(None,ge=0,le=127)):
        resultfile(key,case)
        return jobs.status(jobs.submit(dict(kind="arn_screen",source=key,case=case,
                                            study=body.model_dump(mode="json"))))
    @app.post("/v1/results/{key}/spectrum",status_code=202)
    def spectrum(key:str,body:Spectrum,case:int|None=Query(None,ge=0,le=127)):
        file=getfile(key,case)
        if not file.is_file():raise HTTPException(404,"Choose a completed case")
        return jobs.status(jobs.submit(dict(kind="spectrum",source=key,case=case,study=body.model_dump(mode="json"))))
    @app.post("/v1/results/{key}/launchers",status_code=202)
    def launchers(key:str,body:LauncherRequest,case:int|None=Query(None,ge=0,le=127)):
        for ident,index in [(key,case)]+[(v.id,v.case) for v in body.additional]:
            if not getfile(ident,index).is_file():raise HTTPException(404,"Choose completed SWP cases")
        return jobs.status(jobs.submit(dict(kind="launchers",source=key,case=case,study=body.model_dump(mode="json"))))
    @app.post("/v1/results/{key}/edge",status_code=202)
    def edge(key:str,body:EdgeStudy,case:int|None=Query(None,ge=0,le=127)):
        file=getfile(key,case)
        if not file.is_file():raise HTTPException(404,"Choose a completed case")
        return jobs.status(jobs.submit(dict(kind="edge",source=key,case=case,study=body.model_dump(mode="json",exclude_unset=True))))
    @app.get("/v1/results/{key}/iead")
    def iead(key:str,r_min:float=0.,r_max:float|None=None,ion:str="all",signed:bool=True,
             energy_bins:int=Query(80,ge=1,le=256),angle_bins:int=Query(90,ge=1,le=256)):
        from .edge import EdgeResult
        file=getfile(key,None).parent/"edge.h5"
        if not file.is_file():raise HTTPException(404,"An edge calculation is required")
        v=EdgeResult.load(file).iead(r_min,r_max,ion=ion,signed=signed,energy_bins=energy_bins,angle_bins=angle_bins)
        return {k:x.tolist() if hasattr(x,"tolist") else x for k,x in v.items()}
    @app.post("/v1/results/{key}/eedf")
    def local_distribution(key:str,body:LocalDistribution,case:int|None=Query(None,ge=0,le=127)):
        file=getfile(key,case)
        if not file.is_file():raise HTTPException(404,"Choose a completed case")
        value=Result.load(file).eedf_at(body.r,body.z)
        return {k:v.tolist() if hasattr(v,"tolist") else v for k,v in value.items()}
    @app.post("/v1/results/{key}/line")
    def line(key:str,body:Probe,case:int|None=Query(None,ge=0,le=127)):
        import math
        file=getfile(key,case)
        if not file.is_file():raise HTTPException(404,"Choose a completed case")
        values=Result.load(file).line(**body.model_dump())
        return {name:[x if math.isfinite(x) else None for x in y.tolist()] for name,y in values.items()}
    @app.get("/v1/results/{key}/download")
    def export(key:str,fmt:Literal["h5","csv","vtu","vtk","json","xdmf"]="h5",case:int|None=Query(None,ge=0,le=127)):
        file=getfile(key,case)
        if case is None and (file.parent/"edge.h5").is_file():
            edge=file.parent/("edge."+fmt)
            if not edge.is_file():raise HTTPException(404,"Use edge HDF5, JSON or CSV with nonzero samples")
            return FileResponse(edge,filename=edge.name)
        if not file.exists():raise HTTPException(404,"Choose a completed case")
        dest=file.with_suffix("."+fmt)
        if not dest.is_file():Result.load(file).export(dest)
        return FileResponse(dest,filename=dest.name)
    # Browser navigation cannot attach the Bearer header, so the GUI link opens
    # this read-only alias of /v1/report. It serves only the static public
    # report from docs/ (no job data, no user input) under a strict CSP.
    @app.get("/report",include_in_schema=False)
    def report_page():return report_response()
    web=Path(__file__).with_name("web")
    if not web.exists():web=Path(__file__).resolve().parents[1]/"gui"/"dist"
    if web.exists():app.mount("/",StaticFiles(directory=web,html=True),name="workbench")
    return app

def serve(home,port=8094,*,desktop=False,browser=False,workers=1,timeout=3600,memory_mb=8192):
    home=Path(home).resolve()
    os.environ["EFEM_HOME"]=str(home)
    token=secrets.token_urlsafe(32)
    app=create_app(home/"jobs",token,workers,memory_mb,timeout)
    sock=socket.socket(socket.AF_INET,socket.SOCK_STREAM)
    sock.bind(("127.0.0.1",port))
    sock.listen(128)
    url=f"http://127.0.0.1:{sock.getsockname()[1]}"
    config=uvicorn.Config(app,host="127.0.0.1",port=port,log_level="warning",access_log=False)
    server=uvicorn.Server(config)
    endpoint=home/f"endpoint-{sock.getsockname()[1]}.json"
    try:
        with endpoint.open("x",encoding="utf8") if not endpoint.exists() else endpoint.open("w",encoding="utf8") as f:
            json.dump({"url":url,"token":token,"pid":os.getpid()},f)
        if os.name!="nt":endpoint.chmod(0o600)
        print(f"{url}   Local connection details: {endpoint}",flush=True)
        if not desktop and not browser:
            server.run(sockets=[sock]);return
        thread=Thread(target=server.run,kwargs={"sockets":[sock]},daemon=True)
        thread.start()
        for _ in range(150):
            if server.started:break
            if not thread.is_alive():raise RuntimeError("API startup failed")
            time.sleep(.05)
        address=url+"/#token="+token
        try:
            if desktop and os.name=="nt":
                import webview
                webview.create_window("ExtraordinaryFEM",address,width=1520,height=980,min_size=(1024,700),
                                      background_color="#f1f4f8")
                webview.settings["ALLOW_DOWNLOADS"]=True
                webview.start(gui="edgechromium",private_mode=True)
            else:
                webbrowser.open(address)
                while thread.is_alive():thread.join(1)
        finally:
            server.should_exit=True;thread.join(12)
    except KeyboardInterrupt:pass
    finally:
        endpoint.unlink(missing_ok=True)
        sock.close()
