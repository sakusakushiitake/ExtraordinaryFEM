"""HDF5 result inspection and reporting for efem_inspect_result.

Structure checks (hard links only, no external or virtual storage, bounded
size), surface patch aggregation, the PECVD deposition report, general wafer
uniformity, the content hash and the verification scopes. Server keeps thin
static delegations with the original names and signatures.
"""
from __future__ import annotations
import json
import math

from .mcp_diagnostics import (
    DECISION_FLAGS,
    MAX_PATCHES,
    MAX_SURFACE_POINTS,
    PECVD_STATS,
    STAGE_KEYS,
    SURFACE_QUANTITIES,
    _plain,
    decision,
    gauss_uniformity,
    is_pecvd,
    is_wafer_series,
    pecvd_r1,
    short_digest,
    stored_verification,
)
from .mcp_schemas import ToolError

MAX_SUMMARY_ATTR=32*1024*1024
MAX_H5_OBJECTS=20000

__all__ = ["MAX_H5_OBJECTS", "MAX_SUMMARY_ATTR", "content_hash", "deposition", "general_wafer",
           "inspect_structure", "same_uniformity", "surface_patches", "verification"]


def inspect_structure(file):
    """Check the HDF5 layout before reading any data: only hard links,
    no external or virtual storage, the expected groups, bounded size.
    Returns (summary, model JSON, wafer profile series) without reading
    any 2D node or cell array."""
    import h5py
    import numpy as np
    from .result import assessment
    count=0
    def walk(group,depth):
        nonlocal count
        for name in group:
            count+=1
            if count>MAX_H5_OBJECTS:raise ToolError("Result file has too many objects")
            link=group.get(name,getlink=True)
            if isinstance(link,h5py.ExternalLink):raise ToolError("Result files with HDF5 external links are not accepted")
            if isinstance(link,h5py.SoftLink):raise ToolError("Result files with HDF5 soft links are not accepted")
            if not isinstance(link,h5py.HardLink):raise ToolError("Unsupported HDF5 link type")
            obj=group[name]
            if isinstance(obj,h5py.Group):
                if depth>=3:raise ToolError("Unexpected nesting in result file")
                walk(obj,depth+1)
            elif isinstance(obj,h5py.Dataset):
                if obj.external or obj.is_virtual:raise ToolError("Result files with external or virtual datasets are not accepted")
            else:raise ToolError("Unsupported HDF5 object")
    try:
        with h5py.File(file,"r") as h:
            if h.attrs.get("version")!=1:raise ToolError("Unsupported result version")
            walk(h,0)
            for section in ("mesh","nodes","cells","series"):
                if not isinstance(h.get(section,getlink=True),h5py.HardLink) or not isinstance(h[section],h5py.Group):
                    raise ToolError(f"Result file lacks the '{section}' group")
            for key in ("summary","model"):
                if key not in h.attrs:raise ToolError(f"Result file lacks the '{key}' attribute")
                if h.attrs.get_id(key).get_storage_size()>MAX_SUMMARY_ATTR:raise ToolError("Result metadata is too large")
            summary=json.loads(h.attrs["summary"])
            model=h.attrs["model"]
            series={}
            group=h["series"]
            if "r" in group:
                for name in group:
                    if name not in ("r","area") and not is_wafer_series(name):continue
                    data=group[name]
                    if data.ndim!=1 or data.shape!=group["r"].shape or data.size>1_000_000:continue
                    series[name]=np.asarray(data[:],dtype=float)
    except (OSError,KeyError,json.JSONDecodeError) as ex:
        raise ToolError("Not a readable ExtraordinaryFEM result: "+str(ex)[:300]) from ex
    if not isinstance(summary,dict) or not isinstance(summary.get("convergence"),dict):
        raise ToolError("Result summary is malformed")
    summary["assessment"]=assessment(summary["convergence"],summary.get("warnings",[]),
                                     summary.get("stats",{}),summary.get("metadata") or {})
    return summary,model,series


def surface_patches(file):
    """Per-patch (wafer / side / window ...) area-weighted mean, min and max
    of a few boundary quadrature quantities. Reads only the surface group,
    after the same hard-link / no-external-storage checks as
    inspect_structure; never returns the quadrature arrays."""
    import h5py
    import numpy as np
    from .pecvd import PATCH
    try:
        with h5py.File(file,"r") as h:
            link=h.get("surface",getlink=True)
            if link is None:return None
            if not isinstance(link,h5py.HardLink) or not isinstance(h["surface"],h5py.Group):
                raise ToolError("Unsupported HDF5 surface group")
            group=h["surface"]
            data={}
            for name in ("patch","area",*SURFACE_QUANTITIES):
                item=group.get(name,getlink=True)
                if item is None:continue
                if isinstance(item,h5py.ExternalLink):raise ToolError("Result files with HDF5 external links are not accepted")
                if isinstance(item,h5py.SoftLink):raise ToolError("Result files with HDF5 soft links are not accepted")
                if not isinstance(item,h5py.HardLink):raise ToolError("Unsupported HDF5 link type")
                obj=group[name]
                if not isinstance(obj,h5py.Dataset) or obj.external or obj.is_virtual:
                    raise ToolError("Result files with external or virtual datasets are not accepted")
                if obj.ndim!=1 or obj.size>MAX_SURFACE_POINTS or obj.dtype.kind not in "iuf":
                    raise ToolError("Surface datasets must be bounded 1D numeric arrays")
                data[name]=np.asarray(obj[:],dtype=float)
    except OSError as ex:
        raise ToolError("Not a readable ExtraordinaryFEM result: "+str(ex)[:300]) from ex
    if "patch" not in data:return None
    n=len(data["patch"])
    if any(len(v)!=n for v in data.values()):raise ToolError("Inconsistent surface quadrature lengths")
    codes=np.unique(data["patch"][np.isfinite(data["patch"])]).astype(int)
    if len(codes)>MAX_PATCHES:raise ToolError("Too many surface patches")
    area=data.get("area")
    out={}
    for code in codes:
        pick=data["patch"]==code
        w=area[pick] if area is not None else np.ones(int(pick.sum()))
        row=dict(patch=int(code),points=int(pick.sum()))
        if area is not None:row["area_m2"]=float(w.sum())
        for name in SURFACE_QUANTITIES:
            if name not in data:continue
            v=data[name][pick]
            ok=np.isfinite(v)
            if not ok.any():continue
            ww=w[ok]
            mean=float(ww@v[ok]/ww.sum()) if ww.sum()>0 else float(v[ok].mean())
            row[name]=dict(mean=mean,min=float(v[ok].min()),max=float(v[ok].max()))
            if name=="deposition_rate":row[name]["mean_A_min"]=mean*60.e10
        out[PATCH.get(int(code),f"patch_{int(code)}")]=row
    return out


def deposition(summary,patches):
    """Compact PECVD deposition and element-ledger report (metadata only,
    plus the bounded per-patch surface summary). No local paths, no raw
    cross sections, no quadrature arrays."""
    meta=summary.get("metadata") or {}
    stats=summary.get("stats") or {}
    wafer=meta.get("wafer_deposition")
    ledger=meta.get("ledger")
    if not isinstance(wafer,dict) and not isinstance(ledger,dict) and not patches:
        return dict(available=False,message="This result has no PECVD deposition data")
    keys=("mean_A_min","mean_m_s","minimum_m_s","maximum_m_s","cv","area_m2","integral_atoms_s","underflow","edge_exclusion")
    out=dict(available=True)
    if isinstance(wafer,dict):
        out["wafer_deposition"]={part:{k:wafer[part].get(k) for k in keys if k in wafer[part]}
                                 for part in ("full","edge_excluded") if isinstance(wafer.get(part),dict)}
    if isinstance(ledger,dict):
        fields=("inlet","exhaust","wafer","chamber","storage","residual","nominal","nominal_limit_A_min",
                "gross_inlet","backflow","actual","diffusion_excess","actual_limit_A_min","eta_nominal","eta_actual")
        book={}
        for element,row in ledger.items():
            if not isinstance(row,dict):continue
            item={k:row[k] for k in fields if isinstance(row.get(k),(int,float)) and not isinstance(row.get(k),bool)}
            if isinstance(row.get("fractions"),dict):
                item["fractions"]={str(k):v for k,v in row["fractions"].items() if isinstance(v,(int,float))}
            book[_plain(str(element))]=item
        out["ledger"]=book
    out.update({k:stats[k] for k in PECVD_STATS if k in stats})
    library=meta.get("collision_library") if isinstance(meta.get("collision_library"),dict) else {}
    out.update(data_fidelity=_plain(meta.get("data_fidelity")),
               experimentally_validated=bool(meta.get("experimentally_validated")),
               thermochemistry_complete=meta.get("thermochemistry_complete"),
               collision_manifest_sha256=_plain(meta.get("collision_manifest_sha256")),
               collision_library={k:_plain(library[k]) for k in ("dataset_id","version","origin","license","doi")
                                  if library.get(k) is not None},
               active_collision_partners=[_plain(str(x)) for x in (meta.get("active_collision_partners") or [])[:32]],
               excluded_reactions=len(meta.get("excluded_reactions") or []),
               recommendation_eligible=(summary.get("assessment") or {}).get("recommendation_eligible") is True)
    r1=pecvd_r1(stats,meta)
    if r1:out["r1"]=r1
    if patches:out["patches"]=patches
    return out


def general_wafer(series,edge,known,quadrature=False):
    """Uniformity of wafer series that the stored summary does not cover
    (non-flux surface quantities such as deposition_rate).

    quadrature: series['r'] / series['area'] are the wafer boundary Gauss
    points and their exact annular weights (PECVD CoupledDriver results).
    Every wafer series, fluxes included, is then integrated with those
    weights (gauss_uniformity, identical to pecvd.uniformity), never
    re-interpolated as nodal P1 vertices."""
    import numpy as np
    from .result import Wafer
    if quadrature and "area" in series and "r" in series:
        out={}
        for name,values in series.items():
            if name in ("r","area"):continue
            floor=name.endswith(("_flux","_m2_s"))
            try:
                full=gauss_uniformity(series["r"],series["area"],values,0.,floor)
                cut=gauss_uniformity(series["r"],series["area"],values,edge,floor)
            except ValueError as ex:
                out[name]={"error":str(ex)[:200]};continue
            pick=("mean","std","cv","underflow","nonuniformity","minimum","maximum","edge_exclusion_m","integral")
            out[name]=dict(edge_excluded={m:cut.get(m) for m in pick},full={m:full.get(m) for m in pick},
                           basis="boundary_gauss_quadrature")
        return out
    extra={k:v for k,v in series.items() if k not in ("r","area") and k not in known and not k.endswith("_flux")}
    if not extra or "r" not in series:return {}
    table=Wafer({"r":series["r"]},edge)
    order=np.argsort(series["r"])
    out={}
    for name,values in extra.items():
        table.data[name]=values[order]
        try:
            full=table.uniformity(name,edge_exclusion=0.)
            cut=table.uniformity(name)
        except ValueError as ex:
            out[name]={"error":str(ex)[:200]};continue
        pick=("mean","std","cv","underflow","nonuniformity","minimum","maximum","edge_exclusion_m")
        out[name]=dict(edge_excluded={m:cut.get(m) for m in pick},full={m:full.get(m) for m in pick})
    return out


def content_hash(file):
    """(stored solution_id, recomputed solution_id) of a result file. Rebuilds
    the Result from the stored arrays without re-running its certification."""
    import h5py
    from .config import Model
    from .mesh import Mesh
    from .result import Result
    with h5py.File(file,"r") as h:
        data=json.loads(h.attrs["summary"])
        def read(section):return {k:a[:] for k,a in h[section].items()}
        r=Result(Model.model_validate_json(h.attrs["model"]),Mesh(**read("mesh")),
                 dict(nodes=read("nodes"),cells=read("cells"),series=read("series"),
                      surface=read("surface") if "surface" in h else {},stats=data["stats"],
                      warnings=[w["code"] for w in data["warnings"]]),data["metadata"])
    stored=(data.get("metadata") or {}).get("solution_id")
    return (stored if isinstance(stored,str) else None),r.solution_id()


def verification(file,summary,mode,hasher=None):
    """(summary to report, verification block). The scope names what the
    reported summary, assessment and decision rest on, so a lightweight
    stored summary is never mistaken for an independently recomputed
    certificate.

    hasher: replaces content_hash(file) when given (Server passes its own
    content_hash so the delegation keeps the original method lookup)."""
    if mode=="full":
        from .result import Result
        loaded=Result.load(file)
        fresh=json.loads(json.dumps(loaded.summary(),default=lambda x:x.tolist() if hasattr(x,"tolist") else str(x)))
        stored,actual=loaded.metadata.get("solution_id"),loaded.solution_id()
        gas=loaded.model.parameters.gas
        out=dict(scope="full_certificate_recomputed",content_hash_verified=bool(stored) and stored==actual,
                 certificate_recomputed=True,solution_id_short=short_digest(actual))
        if "SiH4" not in gas and "O2" not in gas:
            out["note"]="this model has no independent certification checks; summary and assessment recomputed from the loaded arrays"
        if is_pecvd(summary):
            before,after=decision(summary),decision(fresh)
            out["changed_from_stored"]=sorted(k for k in (*STAGE_KEYS,*DECISION_FLAGS) if before[k]!=after[k])
        return fresh,out
    if mode=="content_hash":
        stored,actual=(hasher or content_hash)(file)
        ok=bool(stored) and stored==actual
        return summary,dict(scope="content_hash_verified" if ok else "stored_summary",content_hash_verified=ok,
                            certificate_recomputed=False,solution_id_short=short_digest(actual),
                            **({} if ok else {"note":"no stored solution_id" if not stored else "content hash mismatch: "
                                              "the stored arrays differ from the archived solution"}))
    return summary,stored_verification()


def same_uniformity(stored,general):
    """True when every stored uniformity metric equals the recomputed one (rel 1e-12)."""
    if not isinstance(stored,dict) or not isinstance(general,dict) or not stored:return False
    for key,value in stored.items():
        if key not in general:return False
        other=general[key]
        if isinstance(value,bool) or value is None or isinstance(other,bool) or other is None:
            if value!=other:return False
        elif not math.isclose(float(value),float(other),rel_tol=1.e-12,abs_tol=1.e-300):return False
    return True
