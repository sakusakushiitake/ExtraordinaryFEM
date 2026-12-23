"""Zero-dependency Model Context Protocol (MCP) server over stdio.

    .\\efem.cmd mcp                       (or: python -m extraordinaryfem.cli mcp)

JSON-RPC 2.0 messages are newline-delimited UTF-8 JSON on stdin/stdout, as in
the MCP stdio transport (protocol 2024-11-05, 2025-03-26 and 2025-06-18).
LSP-style ``Content-Length`` framing is accepted as well; replies use the
framing of the request. Only protocol frames are written to stdout. Logs and
anything printed by libraries or child processes go to stderr.

Heavy work (solve, sweep, optimize) runs in the same isolated worker processes
as the REST API (extraordinaryfem.jobs), with wall-clock, memory and node-count
limits. Tool results are compact JSON summaries, never nodal arrays.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import threading
import time
import traceback
from uuid import uuid4

PROTOCOL_VERSIONS=("2025-06-18","2025-03-26","2024-11-05")
SERVER_NAME="extraordinaryfem"
PARSE_ERROR,INVALID_REQUEST,METHOD_NOT_FOUND,INVALID_PARAMS,INTERNAL_ERROR=-32700,-32600,-32601,-32602,-32603
MAX_TEXT=200_000
# Input framing limits. A frame above MAX_FRAME is discarded in bounded chunks
# and answered with a JSON-RPC error; a malformed or oversized header block
# loses the framing and ends the session.
MAX_FRAME=4*1024*1024
MAX_HEADER=16*1024
MAX_HEADER_LINES=32
MAX_MESH_CHECKS=96       # distinct preflight meshes per study request
JOB_ID=re.compile(r"[a-f0-9]{32}")
OUTPUT_NAME=re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.\-/]{0,199}")

from .mcp_diagnostics import (  # noqa: E402
    C2_STATS,
    CERTIFICATION_STATES,
    COUPLED_DRIVER_CALIBRATION,
    CURRENT_STATS,
    DECISION_FLAGS,
    DECISION_KEYS,
    ELECTRONEGATIVE_STATS,
    GENERAL_PLASMA_CALIBRATION,
    KEY_STATS,
    MAX_PATCHES,
    MAX_REGISTERED,
    MAX_SURFACE_POINTS,
    PECVD_STATS,
    POLICY_NOTE,
    REGISTRY_NAME,
    STAGE_KEYS,
    SURFACE_QUANTITIES,
    VERIFICATION_SCOPES,
    WAFER_PREFIX,
    WAFER_SKIP,
    WAFER_SUFFIX,
    _coverage,
    _interpolate,
    _number,
    _plain,
    _plain_tree,
    aggregate_decision,
    certification_summary,
    collision_summary,
    decision,
    film_summary,
    gauss_uniformity,
    is_pecvd,
    is_wafer_series,
    pecvd_r1,
    plasma_diagnostics,
    registered_collisions,
    result_status,
    short_digest,
    stored_verification,
    warning_codes,
)
from . import mcp_results  # noqa: E402
from .mcp_results import MAX_H5_OBJECTS, MAX_SUMMARY_ATTR  # noqa: E402
from .mcp_schemas import (  # noqa: E402
    FrameError,
    ParamsError,
    RpcError,
    ToolError,
    clean,
    describe,
    estimate,
    validate,
)

# Public interface. The mcp_diagnostics and mcp_schemas names are kept as
# compatibility re-exports for callers that import them from this module.
__all__ = [
    "JOB_ID", "MAX_FRAME", "MAX_H5_OBJECTS", "MAX_HEADER", "MAX_HEADER_LINES", "MAX_MESH_CHECKS", "MAX_SUMMARY_ATTR",
    "MAX_TEXT", "OUTPUT_NAME", "PROTOCOL_VERSIONS", "SERVER_NAME", "Server", "log", "main",
    # mcp_diagnostics
    "C2_STATS", "CERTIFICATION_STATES", "COUPLED_DRIVER_CALIBRATION", "CURRENT_STATS", "DECISION_FLAGS",
    "DECISION_KEYS", "ELECTRONEGATIVE_STATS", "GENERAL_PLASMA_CALIBRATION", "KEY_STATS", "MAX_PATCHES",
    "MAX_REGISTERED", "MAX_SURFACE_POINTS", "PECVD_STATS", "POLICY_NOTE", "REGISTRY_NAME", "STAGE_KEYS",
    "SURFACE_QUANTITIES", "VERIFICATION_SCOPES", "WAFER_PREFIX", "WAFER_SKIP", "WAFER_SUFFIX",
    "_coverage", "_interpolate", "_number", "_plain", "_plain_tree", "aggregate_decision",
    "certification_summary", "collision_summary", "decision", "film_summary", "gauss_uniformity",
    "is_pecvd", "is_wafer_series", "pecvd_r1", "plasma_diagnostics", "registered_collisions",
    "result_status", "short_digest", "stored_verification", "warning_codes",
    # mcp_schemas
    "FrameError", "ParamsError", "RpcError", "ToolError", "clean", "describe", "estimate", "validate",
]


def log(*parts):
    print("[efem-mcp]",*parts,file=sys.stderr,flush=True)


class Server:
    def __init__(self,root,home=None,*,max_nodes=120000,timeout=1800,memory_mb=8192,max_cases=32,max_budget=48,workers=1,
                 max_solves=64,strict_design_only=False):
        self.root=Path(root).resolve()
        self.runs=(self.root/"runs").resolve()
        self.home=Path(home).resolve() if home else self.runs
        self.limits=dict(max_nodes=max_nodes,timeout_s=timeout,memory_mb=memory_mb,max_cases=max_cases,max_budget=max_budget,
                         max_solves=max_solves,workers=workers)
        self.strict_design_only=bool(strict_design_only)
        self.version=None
        self.lock=threading.Lock()          # serializes writes to the protocol stream
        self.state_lock=threading.RLock()   # in-flight requests, their jobs and reserved outputs
        self._jobs_lock=threading.Lock()
        self.out=None
        self.framing="lines"                # framing of the most recent frame (default for id-less errors)
        self.pool=ThreadPoolExecutor(max_workers=4,thread_name_prefix="mcp")
        self.inflight={}    # request id -> {"jobs": set(), "cancelled": bool, "framing": str}
        self.outputs=set()  # output files reserved by running requests
        self._jobs=None
        self._capabilities=None
        self._templates=None

    # ------------------------------------------------------------- plumbing
    @property
    def jobs(self):
        if self._jobs is None:
            with self._jobs_lock:
                if self._jobs is None:
                    from .jobs import Jobs
                    self._jobs=Jobs(self.home/"mcp-jobs",self.limits["workers"],self.limits["memory_mb"],self.limits["timeout_s"])
        return self._jobs

    def send(self,message,framing=None):
        data=json.dumps(message,ensure_ascii=False,allow_nan=False,separators=(",",":")).encode("utf8")
        with self.lock:
            if (framing or self.framing)=="content-length":
                self.out.write(b"Content-Length: %d\r\n\r\n"%len(data)+data)
            else:
                self.out.write(data+b"\n")
            self.out.flush()

    def reply(self,ident,result=None,error=None,framing=None):
        if ident is None:return
        self.send({"jsonrpc":"2.0","id":ident,**({"error":error} if error else {"result":result})},framing)

    @staticmethod
    def read_messages(stream):
        """Yield (payload, framing) from newline-delimited or Content-Length
        frames. Memory stays bounded by MAX_FRAME; an oversized frame yields a
        FrameError instead of a payload. A broken header block yields a
        FrameError and ends the stream, as the framing cannot be recovered."""
        while True:
            line=stream.readline(MAX_FRAME+1)
            if not line:return
            if len(line)>MAX_FRAME and not line.endswith(b"\n"):
                while True:                   # discard the rest of the line in chunks
                    chunk=stream.readline(1<<16)
                    if not chunk or chunk.endswith(b"\n"):break
                yield FrameError(f"Request exceeds {MAX_FRAME} bytes"),"lines"
                continue
            stripped=line.strip()
            if not stripped:continue
            if stripped[:15].lower()!=b"content-length:":
                yield stripped,"lines"
                continue
            value=stripped.split(b":",1)[1].strip()
            length=int(value) if value.isdigit() and len(value)<=12 else None
            size,count=len(line),1
            while True:
                header=stream.readline(MAX_HEADER+1)
                if not header:return
                size+=len(header);count+=1
                if size>MAX_HEADER or count>MAX_HEADER_LINES:
                    yield FrameError(f"Header block exceeds {MAX_HEADER} bytes or {MAX_HEADER_LINES} lines"),"content-length"
                    return
                if not header.strip():break
            if length is None:
                yield FrameError("Invalid Content-Length"),"content-length"
                return
            if length>MAX_FRAME:
                remaining=length
                while remaining>0:
                    chunk=stream.read(min(1<<16,remaining))
                    if not chunk:return
                    remaining-=len(chunk)
                yield FrameError(f"Request exceeds {MAX_FRAME} bytes"),"content-length"
                continue
            body=stream.read(length)
            if len(body)<length:return
            yield body,"content-length"

    def serve(self,instream,outstream):
        self.out=outstream
        try:
            for raw,framing in self.read_messages(instream):
                self.framing=framing
                if isinstance(raw,FrameError):
                    self.send({"jsonrpc":"2.0","id":None,"error":{"code":INVALID_REQUEST,"message":str(raw)}},framing)
                    continue
                try:message=json.loads(raw.decode("utf8"))
                except (UnicodeDecodeError,json.JSONDecodeError,RecursionError) as ex:
                    self.send({"jsonrpc":"2.0","id":None,"error":{"code":PARSE_ERROR,"message":"Parse error: "+str(ex)[:200]}},framing)
                    continue
                if isinstance(message,list):
                    if not message:
                        self.send({"jsonrpc":"2.0","id":None,"error":{"code":INVALID_REQUEST,"message":"Empty batch"}},framing)
                    for item in message:self.handle(item,framing)
                else:self.handle(message,framing)
        finally:
            self.shutdown()

    def shutdown(self):
        with self.state_lock:
            states=list(self.inflight.values())
            for state in states:state["cancelled"]=True
            keys=[key for state in states for key in state["jobs"]]
        for key in keys:
            try:self.jobs.cancel(key)
            except Exception:pass
        self.pool.shutdown(wait=True,cancel_futures=True)
        if self._jobs is not None:self._jobs.close()

    def handle(self,message,framing=None):
        framing=framing or self.framing
        if not isinstance(message,dict) or message.get("jsonrpc")!="2.0":
            ident=message.get("id") if isinstance(message,dict) else None
            self.send({"jsonrpc":"2.0","id":ident,"error":{"code":INVALID_REQUEST,"message":"Invalid JSON-RPC 2.0 message"}},framing)
            return
        if "method" not in message:return     # a response to us; we send no requests
        method,ident=message["method"],message.get("id")
        params=message.get("params") or {}
        if not isinstance(method,str) or not isinstance(params,dict):
            self.reply(ident,error={"code":INVALID_REQUEST,"message":"Invalid request"},framing=framing);return
        if "id" not in message:               # notification
            if method=="notifications/cancelled":self.cancel(params.get("requestId"))
            return
        if method=="tools/call":
            try:hash(ident)
            except TypeError:
                self.reply(ident,error={"code":INVALID_REQUEST,"message":"Invalid request id"},framing=framing);return
            with self.state_lock:
                if ident in self.inflight:
                    state=None
                else:
                    state=self.inflight[ident]={"jobs":set(),"cancelled":False,"framing":framing}
            if state is None:
                self.reply(ident,error={"code":INVALID_REQUEST,"message":"Request id is already in progress"},framing=framing)
                return
            self.pool.submit(self.call_tool,ident,params,state)
            return
        try:self.reply(ident,self.dispatch(method,params),framing=framing)
        except RpcError as ex:
            self.reply(ident,error={"code":ex.code,"message":str(ex),**({"data":ex.data} if ex.data is not None else {})},framing=framing)
        except Exception as ex:
            log("internal error",method,repr(ex))
            self.reply(ident,error={"code":INTERNAL_ERROR,"message":"Internal error: "+str(ex)[:300]},framing=framing)

    def cancel(self,ident):
        try:hash(ident)
        except TypeError:return
        with self.state_lock:
            state=self.inflight.get(ident)
            if not state:return
            state["cancelled"]=True
            keys=list(state["jobs"])
        for key in keys:
            try:self.jobs.cancel(key)
            except Exception:pass

    def dispatch(self,method,params):
        if method=="initialize":
            asked=params.get("protocolVersion")
            self.version=asked if asked in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0]
            from .project import VERSION
            return {"protocolVersion":self.version,
                    "capabilities":{"tools":{"listChanged":False},"resources":{"listChanged":False,"subscribe":False}},
                    "serverInfo":{"name":SERVER_NAME,"title":"ExtraordinaryFEM","version":VERSION},
                    "instructions":("Axisymmetric electromagnetic / low-temperature plasma FEM workbench. "
                        "Call efem_capabilities first, then efem_validate_model or efem_estimate_cost before "
                        "efem_solve. 'converged' is a numerical criterion only: read 'assessment' (conservation, "
                        "mesh verification, model applicability, branch check, experimental validation) before "
                        "drawing design conclusions. Experimental validation is not established.")}
        if method=="ping":return {}
        if method=="tools/list":return {"tools":self.tools()}
        if method=="resources/list":return {"resources":[
            {"uri":"efem://capabilities","name":"capabilities","title":"ExtraordinaryFEM capabilities",
             "description":"Templates, units, warning categories, optimization variable classes, solver backend and server limits.",
             "mimeType":"application/json"},
            {"uri":"efem://templates","name":"templates","title":"Model templates",
             "description":"Built-in project templates with discharge mode and key settings.","mimeType":"application/json"}]}
        if method=="resources/templates/list":return {"resourceTemplates":[]}
        if method=="resources/read":
            uri=params.get("uri")
            data={"efem://capabilities":self.capabilities,"efem://templates":self.templates}.get(uri)
            if data is None:raise RpcError(-32002,"Resource not found",{"uri":uri})
            return {"contents":[{"uri":uri,"mimeType":"application/json","text":json.dumps(clean(data()),ensure_ascii=False)}]}
        if method in ("logging/setLevel",):return {}
        raise RpcError(METHOD_NOT_FOUND,"Method not found: "+method)

    # ------------------------------------------------------------- tools
    def call_tool(self,ident,params,state):
        try:
            name=params.get("name")
            args=params.get("arguments") or {}
            spec=next((t for t in self.tools() if t["name"]==name),None)
            if spec is None:raise RpcError(INVALID_PARAMS,"Unknown tool: "+str(name))
            if not isinstance(args,dict):raise RpcError(INVALID_PARAMS,"arguments must be an object")
            try:validate(args,spec["inputSchema"])
            except ParamsError as ex:raise RpcError(INVALID_PARAMS,"Invalid arguments: "+str(ex)) from ex
            token=(params.get("_meta") or {}).get("progressToken")
            try:
                payload=getattr(self,"tool_"+name.removeprefix("efem_"))(args,state,token)
                text=json.dumps(clean(payload),ensure_ascii=False,allow_nan=False)
                if len(text)>MAX_TEXT:
                    raise ToolError(f"Result is too large ({len(text)} characters). Request fewer fields or points.")
                result={"content":[{"type":"text","text":text}],"isError":False}
                if self.version and self.version>="2025-06-18":result["structuredContent"]=json.loads(text)
            except (ToolError,ValueError,KeyError,OverflowError,FileNotFoundError,FloatingPointError,RuntimeError) as ex:
                message=describe(ex) if not isinstance(ex,KeyError) else str(ex.args[0] if ex.args else ex)
                result={"content":[{"type":"text","text":json.dumps({"error":type(ex).__name__,"message":message},ensure_ascii=False)}],"isError":True}
            if not state["cancelled"]:self.reply(ident,result,framing=state.get("framing"))
        except RpcError as ex:
            if not state["cancelled"]:self.reply(ident,error={"code":ex.code,"message":str(ex)},framing=state.get("framing"))
        except Exception as ex:
            log("tool failure",repr(ex));traceback.print_exc(file=sys.stderr)
            if not state["cancelled"]:self.reply(ident,error={"code":INTERNAL_ERROR,"message":"Internal error: "+str(ex)[:300]},
                                                 framing=state.get("framing"))
        finally:
            with self.state_lock:
                if self.inflight.get(ident) is state:self.inflight.pop(ident,None)

    def tools(self):
        from .wave_study import WaveSensitivity
        from .nonlinear import LayerStudy
        from .arn import ArNRates
        from .axis_harmonics import AxisStudy
        from .vibration_tail import TailStudy
        from .pulse import Pulse
        from .mixtures import MixtureStudy
        L=self.limits
        model={
            "template":{"type":"string","enum":list(self.template_names()),
                        "description":"Built-in template (default swp_300mm). Ignored when 'model' is given."},
            "parameters":{"type":"object","maxProperties":64,
                          "description":"Overrides as in 'efem solve --set', e.g. {\"pressure\": 10, \"microwave_power\": 600, \"size\": 0.004}. SI units except eV, sccm, phase_deg."},
            "model":{"type":"object","description":"Complete project JSON (schema_version 1) instead of a template."}}
        limits={
            "max_nodes":{"type":"integer","minimum":100,"maximum":L["max_nodes"],"description":f"Reject meshes larger than this (server cap {L['max_nodes']})."},
            "timeout_s":{"type":"integer","minimum":5,"maximum":L["timeout_s"],"description":f"Wall-clock limit for the worker process (server cap {L['timeout_s']} s)."},
            "memory_mb":{"type":"integer","minimum":256,"maximum":L["memory_mb"],"description":f"Peak RSS limit (server cap {L['memory_mb']} MB)."}}
        point={"type":"array","items":{"type":"number"},"minItems":2,"maxItems":2}
        obj=lambda props,**kw:{"type":"object","properties":props,"additionalProperties":False,**kw}
        ro={"readOnlyHint":True,"openWorldHint":False}
        # Every call starts new worker jobs (new job directories), so none is
        # idempotent. efem_solve may replace an existing file (output+overwrite).
        solve={"readOnlyHint":False,"destructiveHint":True,"idempotentHint":False,"openWorldHint":False}
        study={"readOnlyHint":False,"destructiveHint":False,"idempotentHint":False,"openWorldHint":False}
        def diagnostic(schema):
            return obj(limits|{"job_id":{"type":"string","pattern":"^[a-f0-9]{32}$"},
                               "case":{"type":"integer","minimum":0,"maximum":127},
                               "study":schema.model_json_schema()},required=["job_id"])
        return [
            {"name":"efem_capabilities","title":"Capabilities",
             "description":"Templates, units, warning categories, optimization variable classes, solver backend and server limits. Call this first.",
             "inputSchema":obj({"include_schema":{"type":"boolean","description":"Include the full project JSON schema (large)."},
                                "include_warning_messages":{"type":"boolean","description":"Include the text of every warning code."},
                                "include_collision_datasets":{"type":"boolean","description":"Read-only list of the verified pins of the user's electron collision registry (EFEM_COLLISION_REGISTRY): dataset_id, version, raw/normalized SHA-256, source, license, coverage, hybrid and the four collision_* parameters to pin a model. Never local paths; nothing can be registered here."}}),
             "annotations":ro},
            {"name":"efem_validate_model","title":"Validate model",
             "description":"Validate a template+parameters (or full model) without solving. Returns validity, model warnings and a preflight cost estimate from the generated mesh.",
             "inputSchema":obj(model|{"estimate":{"type":"boolean","description":"Mesh the domain for a node-count based estimate (default true)."},
                                      "include_species":{"type":"boolean","description":"Return the species inventory, driver, scope and external collision data status."}}),
             "annotations":ro},
            {"name":"efem_estimate_cost","title":"Estimate cost",
             "description":"Build the mesh (fast) and estimate nodes, elements, peak memory and runtime category before committing to a solve. Ar/O2 (GeneralPlasma) and SiH4/Ar PECVD (CoupledDriver, icp_sih4_ar) models use separate calibrations; all estimates are rough (±3x).",
             "inputSchema":obj(model|{"max_nodes":limits["max_nodes"]}),"annotations":ro},
            {"name":"efem_solve","title":"Solve",
             "description":"Run one simulation in an isolated worker with node, time and memory limits. Returns compact JSON: convergence, assessment, recommendation_eligible, execution_profile, power_balance, wafer uniformity, warnings, key stats, mesh quality and the result file for efem_inspect_result. Electronegative (Ar/O2 GeneralPlasma) results add 'diagnostics': electronegativity (alpha_0, alpha_inventory, alpha_local_avg, alpha_s, alpha_s_max, front_position), discharge_state, continuation_stages, temperature_ladder_used, C2 cache accuracy and currents. SiH4/Ar PECVD (icp_sih4_ar, CoupledDriver) results add diagnostics.pecvd (deposition_A_min, deposition_cv, Si_utilization, Si ledger/feed, mass, element and site errors, promotions), data_fidelity (synthetic: never recommendation eligible), thermochemistry_complete, active_collision_partners and excluded_reactions, plus diagnostics.pecvd_r1 (C4b-2/2.1: nominal and actual Si supply limits and utilization eta_nominal/eta_actual with their excess over 1, port flows and backflow ratio, H2+ QSSA, higher-silane metrics, formation audit, fidelity axes, effective_parameters, H2_plus_model / H2_plus_wall_fraction / H2_plus_relative_balance, thermalized_W / remaining_unassigned_W / electron_heat_fraction, higher_silane, film (pure-Si equivalent vs prescribed a-Si:H rate; the film H fraction is an input assumption) and collision_dataset) and a mandatory 'decision' block (five stages numerical_certified, boundary_valid, research_only, within_model_applicability, recommendation_eligible; split certification flags, operating_point_valid, blocking_reasons, model_limitations, certification_status_summary, witness_unavailable vs rate_cache_accuracy, verification_scope). research_only=true (sensitivity / research settings) is never a normal operating point. Never returns nodal arrays.",
             "inputSchema":obj(model|limits|{
                 "output":{"type":"string","maxLength":200,"pattern":OUTPUT_NAME.pattern+r"\.h5",
                           "description":"Optional copy of the HDF5 result, relative to <root>/runs (e.g. 'study/swp_10pa.h5')."},
                 "overwrite":{"type":"boolean"},
                 "detail":{"type":"string","enum":["compact","full_stats"],"description":"full_stats returns every scalar statistic."}}),
             "annotations":solve},
            {"name":"efem_mixture","title":"Mixture electron transport and reference reactors",
             "description":"Homogeneous swarm, prescribed-density TM load, helium balance or 0D ammonia kinetics. He/H2/NH3 require pinned local data. Ammonia uses an isothermal reactor with a frozen EEDF. Output histories and reactions are in summary_file.",
             "inputSchema":obj(model|limits|{"study":MixtureStudy.model_json_schema(ref_template="#/properties/study/$defs/{model}")},required=["study"]),
             "annotations":study},
            {"name":"efem_pulse","title":"Pulsed microwave transient",
             "description":"Time integration from a converged SWP job. The power reference and bias follow the source. Set frequency (Hz), duty and power_on in study.",
             "inputSchema":diagnostic(Pulse)|{"required":["job_id","study"]},"annotations":study},
            {"name":"efem_axis_harmonics","title":"Axisymmetric longitudinal harmonics",
             "description":"Fixed-plasma, 2D harmonic balance. Use solver=maxwell for modal port power at each frequency or electrostatic for a frozen carrier. No transport feedback.",
             "inputSchema":diagnostic(AxisStudy),"annotations":study},
            {"name":"efem_vibration_tail","title":"Upper vibrational levels",
             "description":"Solve a constrained local 38-level upper block using a converged V4 job.",
             "inputSchema":diagnostic(TailStudy),"annotations":study},
            {"name":"efem_nonlinear_layer","title":"Nonlinear resonance layer",
             "description":"Local harmonic and time-domain response from a converged single-feed or coherent SWP job. No feedback to the chamber.",
             "inputSchema":diagnostic(LayerStudy),"annotations":study},
            {"name":"efem_arn_screen","title":"Ar-N tracer screening",
             "description":"Sensitivity of seven Ar/N2 candidate species on a frozen job. Unknown formation rates remain unknown. No design eligibility.",
             "inputSchema":diagnostic(ArNRates),"annotations":study},
            {"name":"efem_wave_sensitivity","title":"Longitudinal wave sensitivity",
             "description":"Compare fixed-load and coupled SWP closures. Use incident power and off or fixed matching. Reports numerical sensitivity only. Unresolved rows are not design recommendations.",
             "inputSchema":obj(model|limits|{"study":WaveSensitivity.model_json_schema()}),"annotations":study},
            {"name":"efem_sweep","title":"Parameter sweep",
             "description":"Bounded operating-point sweep. Use 'paths' (e.g. [{}, {\"ne_initial\": 1e17}] or reverse continuation) to detect multiple solutions. Returns assessment, operating_points, multiple_solutions, secants and compact cases.",
             "inputSchema":obj(model|limits|{
                 "axes":{"type":"object","minProperties":1,"maxProperties":6,"additionalProperties":{"type":"array","minItems":1,"maxItems":L["max_cases"],"items":{"type":["number","string"]}},
                         "description":"Parameter -> list of values, e.g. {\"pressure\": [5, 10, 20]}."},
                 "paths":{"type":"array","maxItems":16,"items":{"type":"object"},"description":"Start paths: ne_initial, te_initial, seed_mesh, reverse, via."},
                 "continuation":{"type":"boolean"},
                 "branch_tolerance":{"type":"number","minimum":1e-6,"maximum":.999}},required=["axes"]),
             "annotations":study},
            {"name":"efem_optimize","title":"Design optimization",
             "description":"Bounded constrained design search. Only design and operating variables are accepted; numerical, evaluation and calibration variables (e.g. size, edge_exclusion, tolerance, mechanism.*) are rejected unless allow_non_design=true is requested explicitly for research. Returns assessment, variable_classes, best, pareto and designs; every design carries branch_checked, multiple_solutions, diagnostics and recommendation_eligible. A 'best' design that is not branch checked or has multiple solutions is not a verified unique optimum. Variable policy (allow_non_design / --strict-design-only) only decides which variables may vary; recommendation_eligible is the separate result gate (convergence, conservation, mesh verification, unique branch, model applicability, experimental validation).",
             "inputSchema":obj(model|limits|{
                 "bounds":{"type":"object","minProperties":1,"maxProperties":6,"additionalProperties":{"type":"array","items":{"type":"number"},"minItems":2,"maxItems":2},
                           "description":"Variable -> [low, high], e.g. {\"inner_power_fraction\": [0.4, 0.6]}."},
                 "objective":{"type":"string","maxLength":128,"description":"Metric path, default wafer.ion_flux.cv."},
                 "direction":{"type":"string","enum":["min","max"]},
                 "objective_scale":{"type":"number"},
                 "additional":{"type":"array","maxItems":5,"items":{"type":"object"}},
                 "constraints":{"type":"array","maxItems":16,"items":{"type":"object"}},
                 "scenarios":{"type":"array","maxItems":7,"items":{"type":"object"}},
                 "initial_path":{"type":"array","maxItems":12,"items":{"type":"object"}},
                 "budget":{"type":"integer","minimum":3,"maximum":L["max_budget"]},
                 "method":{"type":"string","enum":["coordinate","hybrid"]},
                 "continuation":{"type":"boolean"},
                 "allow_non_design":{"type":"boolean","description":"Research only. Default false. Controls the variable classes only, never recommendation_eligible."+
                                     (" Disabled on this server (--strict-design-only)." if self.strict_design_only else "")}},
                 required=["bounds"]),
             "annotations":study},
            {"name":"efem_inspect_result","title":"Inspect result",
             "description":"Read an existing .h5 result (file inside the workspace root, or job_id from efem_solve) and return bounded data: summary (with electronegative / C2 / PECVD diagnostics when present), assessment, wafer uniformity (particle fluxes and general surface series such as deposition_rate, Si_atoms_m2_s, theta_H_ads, theta_vacant), deposition (PECVD: wafer deposition rate in Å/min, Si/H/Ar element ledger with nominal supply limit and fractions, data fidelity, collision manifest hash and a per-patch wafer/side/window summary of the boundary quadrature, the C4b-2/2.1 'r1' block; never raw arrays); PECVD results always carry the top-level 'decision' block (five-stage decision, certification_status_summary and verification_scope; other results carry verification_scope at the top level): verification_scope is stored_summary by default (lightweight stored HDF5 summary), content_hash_verified with verify='content_hash' (solution_id recomputed from the stored arrays) or full_certificate_recomputed with verify='full' (every certification check re-run) - never read a stored summary as an independently recomputed certificate. wafer.general (mean, std, cv, underflow, ...) integrates the wafer Gauss points with their exact quadrature weights, power ledger, field names, point samples or a 1D line cut.",
             "inputSchema":obj({
                 "file":{"type":"string","maxLength":1024,"description":"Path to an .h5 result inside the workspace root."},
                 "job_id":{"type":"string","pattern":JOB_ID.pattern},
                 "case":{"type":"integer","minimum":0,"maximum":127},
                 "include":{"type":"array","maxItems":8,"items":{"type":"string","enum":["summary","assessment","wafer","wafer_profile","deposition","power","fields","stats"]}},
                 "points":{"type":"array","maxItems":64,"items":point,"description":"(r, z) sample points in m."},
                 "fields":{"type":"array","maxItems":16,"items":{"type":"string","maxLength":96},"description":"Field names for points/line (prefix nodes. or cells. to disambiguate)."},
                 "line":obj({"start":point,"end":point,"count":{"type":"integer","minimum":2,"maximum":201},
                             "material":{"type":["integer","null"],"minimum":0,"maximum":255}},required=["start","end"]),
                 "verify":{"type":"string","enum":["stored","content_hash","full"],
                           "description":"Basis of summary/assessment/decision. 'stored' (default): the lightweight stored HDF5 summary, "
                                         "assessment re-derived from it (verification_scope=stored_summary). 'content_hash': additionally "
                                         "recompute the solution_id content hash from the stored arrays and compare it with the stored one "
                                         "(content_hash_verified when they match). 'full': Result.load re-runs every independent "
                                         "certification check and the decision is reported from that recomputed certificate "
                                         "(full_certificate_recomputed)."}}),
             "annotations":ro},
            {"name":"efem_physics_db_list","title":"Physics database",
             "description":"Read-only list of physics dataset revisions (bundled literature, pinned external and user-registered): key (dataset_id@version, the value to pin in model.physics.datasets[gas]), category, targets, storage, archived, incomplete, raw/normalized SHA-256, block count, semantic bindings and sources. Never local paths. Registration is not offered over MCP.",
             "inputSchema":obj({"category":{"type":"string","maxLength":64,"enum":["electron_collisions","heavy_reactions","surface_reactions","transport_thermo","swarms_tables","experimental_reference"]},
                                "target":{"type":"string","maxLength":16,"description":"Gas, e.g. Ar, N2, He, H2, O2."},
                                "include_archived":{"type":"boolean"}}),
             "annotations":ro},
            {"name":"efem_physics_provenance","title":"Physics provenance",
             "description":"Physics provenance report (schema physics-provenance-v1) of a model (template+parameters or full model), an existing result (result_path inside the workspace or job_id) or, with no target, of the whole catalog: driver, effective datasets with hashes, pins, sources, overrides, assumptions_and_omissions, data_fidelity, physics_digest and bibliographic_digest. recommendation_eligible is always false here.",
             "inputSchema":obj(model|{"result_path":{"type":"string","maxLength":1024,"description":"Path to an .h5 result inside the workspace root."},
                                      "job_id":{"type":"string","pattern":JOB_ID.pattern},
                                      "case":{"type":"integer","minimum":0,"maximum":127}}),
             "annotations":ro},
            {"name":"efem_export_citations","title":"Export citations",
             "description":"Deduplicated citations of the physics data used by a model, a result or the catalog as JSON, Markdown or BibTeX text. Returns {format, content, sources, physics_digest, bibliographic_digest}.",
             "inputSchema":obj(model|{"result_path":{"type":"string","maxLength":1024,"description":"Path to an .h5 result inside the workspace root."},
                                      "job_id":{"type":"string","pattern":JOB_ID.pattern},
                                      "case":{"type":"integer","minimum":0,"maximum":127},
                                      "format":{"type":"string","enum":["json","markdown","bibtex"]}}),
             "annotations":ro},
        ]

    # Static data ---------------------------------------------------------
    @staticmethod
    def template_names():
        from .project import TEMPLATES
        return TEMPLATES

    def capabilities(self,include_schema=False,include_messages=False):
        from .project import capabilities
        from .result import WARNING_CATEGORY,WARNINGS
        from .studies import VARIABLE_GROUPS
        caps=capabilities()
        out=dict(version=caps["version"],backend=caps["backend"],reference_nd=caps["reference_nd"],
                 validated_hardware=caps["validated_hardware"],experimental_validation="not established",
                 units=caps["units"],closures=caps["closures"],templates=caps["templates"],
                 warning_categories=WARNING_CATEGORY,
                 variable_classes={k:v.split() for k,v in VARIABLE_GROUPS.items()},
                 optimization_policy=("Only design and operating variables" if self.strict_design_only else
                                      "Only design and operating variables unless allow_non_design=true"),
                 strict_design_only=self.strict_design_only,policy_note=POLICY_NOTE,
                 data=caps["data"],limits=self.limits,
                 workspace=dict(root=str(self.root),outputs=str(self.runs)),
                 # Read-only: efem_capabilities include_collision_datasets=true lists the verified pins.
                 # Registration needs a local file and is never offered over MCP or REST.
                 collision_registry=dict(configured=bool(os.environ.get("EFEM_COLLISION_REGISTRY")),
                                         listing="efem_capabilities include_collision_datasets=true",
                                         registration="local Python API only (CollisionRegistry.register)"))
        if include_messages:out["warnings"]=WARNINGS
        if include_schema:out["schema"]=caps["schema"]
        return out

    def templates(self):
        if self._templates is None:
            from .project import Project
            rows=[]
            for name in self.template_names():
                m=Project.from_template(name).model
                p=m.parameters
                rows.append(dict(name=name,title=m.name,mode=p.mode,discharge=bool(m.discharge),
                                 pressure_pa=p.pressure,microwave_frequency_hz=p.microwave_frequency,
                                 microwave_power_w=p.microwave_power,mesh_size_m=m.mesh.size))
            self._templates={"templates":rows}
        return self._templates

    # Shared helpers --------------------------------------------------------
    def project(self,args):
        from .project import Project
        if args.get("model") is not None:p=Project(args["model"])
        else:p=Project.from_template(args.get("template") or "swp_300mm")
        if args.get("parameters"):p.set_parameters(**args["parameters"])
        return p

    def node_limit(self,args):
        """effective_max_nodes=min(server cap, requested max_nodes). Each model
        sent to a worker additionally keeps min(.., model.mesh.max_nodes)."""
        server=self.limits["max_nodes"]
        asked=args.get("max_nodes")
        if asked is not None and int(asked)>server:
            raise ToolError(f"max_nodes={asked} is above the server limit of {server}")
        return min(server,int(asked)) if asked is not None else server

    @staticmethod
    def bounded(model,limit):
        """Copy of a model with mesh.max_nodes lowered to the effective limit.
        The mesher, FMG, wave refinement and moving sheath all obey it."""
        from .config import Model
        data=model.model_dump(mode="json")
        data["mesh"]["max_nodes"]=min(int(limit),int(data["mesh"]["max_nodes"]))
        return Model.model_validate(data)

    def mesh_check(self,model,limit):
        """Preflight mesh in this process with the node budget enforced, so an
        oversized request fails at the cheap area estimate before meshing."""
        from .project import Project
        if isinstance(model,Project):model=model.model
        with self.budget(limit):q=Project(self.bounded(model,limit)).mesh().quality
        if q["nodes"]>limit:
            raise ToolError(f"Mesh has {q['nodes']} nodes, above max_nodes={limit}. Increase 'size' or lower the refinement.")
        return q

    @staticmethod
    def budget(limit):
        """Report the mesher's node budget errors in terms of max_nodes."""
        from contextlib import contextmanager
        @contextmanager
        def guard():
            try:yield
            except ValueError as ex:
                if "budget" in str(ex):
                    raise ToolError(f"Mesh exceeds max_nodes={limit} ({ex}). Increase 'size' or lower the refinement.") from ex
                raise
        return guard()

    def checked_project(self,args,limit):
        """Project from the arguments, validated with the effective node limit."""
        from .project import Project
        p=self.project(args)
        with self.budget(limit):Project(self.bounded(p.model,limit)).validate()
        return p

    def limit(self,args,key):
        return min(int(args.get(key) or self.limits[key]),self.limits[key])

    def run_job(self,spec,args,state,token):
        if state["cancelled"]:raise ToolError("Cancelled")
        key=self.jobs.submit(spec,self.limit(args,"timeout_s"),self.limit(args,"memory_mb"))
        # Register and re-check under the lock: a cancellation that arrived
        # while the job was being submitted must still stop it.
        with self.state_lock:
            state["jobs"].add(key)
            cancelled=state["cancelled"]
        try:
            if cancelled:
                self.jobs.cancel(key)
                raise ToolError("Cancelled")
            return self._wait(key,args,state,token)
        finally:
            with self.state_lock:state["jobs"].discard(key)

    def _wait(self,key,args,state,token):
        from .jobs import TERMINAL
        last=None
        sent=0
        deadline=time.monotonic()+self.limit(args,"timeout_s")+60
        while True:
            info=self.jobs.status(key)
            if info["state"] in TERMINAL:break
            if state["cancelled"] or time.monotonic()>deadline:
                self.jobs.cancel(key);time.sleep(.5);info=self.jobs.status(key);break
            if token is not None:
                p=info.get("progress") or {}
                mark=(p.get("case"),p.get("iteration"))
                if mark!=last:
                    # MCP requires a strictly increasing progress value; the
                    # number of reported solver updates is used (no total).
                    last=mark;sent+=1
                    cases=p.get("cases") or 1
                    message=f"case {p.get('case',0)+1}/{cases}, iteration {p.get('iteration',0)}" if p else info["state"]
                    self.send({"jsonrpc":"2.0","method":"notifications/progress","params":{
                        "progressToken":token,"progress":sent,"message":message}},state.get("framing"))
            time.sleep(.25)
        if state["cancelled"]:raise ToolError("Cancelled")
        if info["state"]!="completed":
            error=(info.get("error") or {}).get("message","")
            raise ToolError(f"Job {key} ended as {info['state']}"+(f": {error}" if error else "")+
                            (" (raise timeout_s or coarsen the mesh)" if info["state"]=="timeout" else "")+
                            (" (raise memory_mb or coarsen the mesh)" if info["state"]=="memory_limit" else ""))
        return key,info

    def relpath(self,path):
        try:return Path(path).resolve().relative_to(self.root).as_posix()
        except ValueError:return str(path)

    @staticmethod
    def compact(summary,detail="compact"):
        stats=summary.get("stats",{})
        meta=summary.get("metadata",{})
        wafer={k:{m:v.get(m) for m in ("mean","cv","nonuniformity","minimum","maximum","edge_exclusion_m")}
               for k,v in (summary.get("wafer") or {}).items()}
        out=dict(name=summary.get("name"),mode=summary.get("mode"),convergence=summary.get("convergence"),
                    assessment=summary.get("assessment"),execution_profile=meta.get("execution_profile"),
                    backend=meta.get("backend"),power_balance=summary.get("power_balance"),wafer=wafer,
                    warnings=summary.get("warnings",[]),
                    stats=stats if detail=="full_stats" else {k:stats[k] for k in KEY_STATS if k in stats},
                    stats_available=len(stats),mesh={"quality":summary.get("mesh")},
                    timing={k:meta[k] for k in ("total_seconds","solve_seconds","mesh_seconds") if k in meta},
                    experimentally_validated=bool(meta.get("experimentally_validated")),
                    recommendation_eligible=(summary.get("assessment") or {}).get("recommendation_eligible") is True)
        diagnostics=plasma_diagnostics(stats,meta)
        if diagnostics:
            out["diagnostics"]=diagnostics
            if "discharge_state" in diagnostics:out["discharge_state"]=diagnostics["discharge_state"]
        if is_pecvd(summary):
            out["decision"]=decision(summary)|dict(verification_scope="stored_summary",verification=stored_verification())
        if summary.get("wafer"):out["wafer_discretization"]=_plain(meta.get("wafer_discretization")) or "nodal_p1"
        return out

    # Tools ---------------------------------------------------------------
    def tool_capabilities(self,args,state,token):
        out=self.capabilities(bool(args.get("include_schema")),bool(args.get("include_warning_messages")))
        if args.get("include_collision_datasets"):out["collision_datasets"]=registered_collisions()
        return out

    def tool_validate_model(self,args,state,token):
        try:
            p=self.project(args)
            check=p.validate()
        except (ValueError,KeyError) as ex:
            return dict(valid=False,errors=[describe(ex)],warnings=[])
        out=dict(valid=True,warnings=check["warnings"],mode=p.model.parameters.mode,name=p.model.name)
        if args.get("include_species"):
            if p.model.parameters.mode in ("swp","icp","ccp"):
                table=p.species_catalog()
                out["inventory"]={k:table[k] for k in ("species","external","driver","scope","mechanism_digest")}
            else:
                out["inventory"]=None
        if args.get("estimate",True):
            limit=self.limits["max_nodes"]
            try:
                q=self.mesh_check(p.model,limit)
                out["preflight"]=dict(nodes=q["nodes"],elements=q["elements"],quality_min=q["quality_min"],
                                      within_max_nodes=True,max_nodes=limit,
                                      **estimate(p.model.parameters.mode,q["nodes"],p.model.parameters.model_dump()))
            except ToolError as ex:
                out["preflight"]=dict(within_max_nodes=False,max_nodes=limit,message=str(ex))
            except (ValueError,RuntimeError) as ex:
                out.update(valid=False,errors=["Meshing failed: "+describe(ex)])
        return out

    def tool_estimate_cost(self,args,state,token):
        limit=self.node_limit(args)
        started=time.perf_counter()
        # Validation and meshing run here with the node budget enforced, so huge
        # 'size' overrides are refused by the area estimate before any meshing.
        try:
            p=self.checked_project(args,limit)
            q=self.mesh_check(p.model,limit)
        except ToolError as ex:
            return dict(mode=self.project(args).model.parameters.mode,nodes=None,max_nodes=limit,within_max_nodes=False,message=str(ex),
                        limits=dict(timeout_s=self.limits["timeout_s"],memory_mb=self.limits["memory_mb"]))
        return dict(mode=p.model.parameters.mode,nodes=q["nodes"],elements=q["elements"],mesh_quality=q,
                    mesh_seconds=round(time.perf_counter()-started,3),max_nodes=limit,within_max_nodes=q["nodes"]<=limit,
                    estimate=estimate(p.model.parameters.mode,q["nodes"],p.model.parameters.model_dump()),
                    limits=dict(timeout_s=self.limits["timeout_s"],memory_mb=self.limits["memory_mb"]))

    def reserve_output(self,args):
        """Validate the optional output path before any work and reserve it."""
        if not args.get("output"):return None
        target=(self.runs/args["output"]).resolve()
        if not target.is_relative_to(self.runs) or target==self.runs or target.suffix.lower()!=".h5":
            raise ToolError("output must be a .h5 path inside <root>/runs")
        if target.is_dir():raise ToolError(f"{self.relpath(target)} is a directory")
        if target.exists() and not args.get("overwrite"):raise ToolError(f"{self.relpath(target)} exists (set overwrite=true)")
        with self.state_lock:
            if target in self.outputs:raise ToolError(f"{self.relpath(target)} is being written by another request")
            self.outputs.add(target)
        return target

    def publish(self,source,target,overwrite):
        """Copy to a temporary sibling, then move into place atomically. Without
        overwrite the final step is an exclusive hard link (fails if present)."""
        target.parent.mkdir(parents=True,exist_ok=True)
        if not target.parent.resolve().is_relative_to(self.runs):raise ToolError("output must be inside <root>/runs")
        temp=target.with_name("."+target.name+"."+uuid4().hex+".tmp")
        try:
            shutil.copyfile(source,temp)
            if overwrite:os.replace(temp,target)
            else:
                try:os.link(temp,target)
                except FileExistsError as ex:
                    raise ToolError(f"{self.relpath(target)} exists (set overwrite=true)") from ex
                except OSError:              # no hard links on this volume
                    if target.exists():raise ToolError(f"{self.relpath(target)} exists (set overwrite=true)")
                    os.replace(temp,target)
        finally:
            try:temp.unlink()
            except FileNotFoundError:pass
        return target

    def tool_solve(self,args,state,token):
        limit=self.node_limit(args)
        p=self.checked_project(args,limit)
        model=self.bounded(p.model,limit)
        self.mesh_check(model,limit)
        target=self.reserve_output(args)
        try:
            key,info=self.run_job({"kind":"solve","model":model.model_dump(mode="json")},args,state,token)
            folder=self.jobs.directory(key)
            from .jobs import read_json
            out=self.compact(read_json(folder/"summary.json"),args.get("detail","compact"))
            stored=folder/"result.h5"
            if target is not None:stored=self.publish(stored,target,bool(args.get("overwrite")))
        finally:
            if target is not None:
                with self.state_lock:self.outputs.discard(target)
        out.update(job_id=key,result_file=self.relpath(stored),max_nodes=limit,elapsed_s=info["elapsed"],
                   peak_rss_mb=round(info["peak_rss_bytes"]/2**20,1))
        return out

    @staticmethod
    def mesh_key(model):
        # Only the domain, the mesh settings and the discharge mode decide the mesh.
        # 1D slab modes (pic, rf_fluid) also size the saved mesh by their cell count.
        p=model.parameters
        cells=p.pic_cells if p.mode=="pic" else [p.rf_cells,p.rf_stretch] if p.mode=="rf_fluid" else None
        return json.dumps([model.geometry.model_dump(mode="json"),model.mesh.model_dump(mode="json"),
                           p.mode,[m.model_dump(mode="json") for m in model.materials],cells],sort_keys=True)

    def check_cases(self,models,limit):
        """Preflight every distinct mesh of a study against the node limit."""
        meshes={}
        for model in models:
            if model.mesh.max_nodes>limit:
                raise ToolError(f"A case sets mesh.max_nodes={model.mesh.max_nodes}, above max_nodes={limit}")
            meshes.setdefault(self.mesh_key(model),model)
            if len(meshes)>MAX_MESH_CHECKS:
                raise ToolError(f"More than {MAX_MESH_CHECKS} distinct meshes in one request. Reduce geometry or mesh variations.")
        for model in meshes.values():self.mesh_check(model,limit)
        return len(meshes)

    @staticmethod
    def sweep_solves(study):
        """Worst-case number of solves of a sweep: every case may re-run its
        seed and via chain (failed continuation) and retry cold once."""
        from .studies import Start
        n=math.prod(len(v) for v in study.axes.values())
        total=0
        for path in study.paths or [Start()]:
            starts=int(path.seed_mesh is not None)+len(path.via)
            total+=n*(1+starts)
            if (study.continuation or path.seed_mesh is not None) and not path.via:total+=n
        return total

    def _local_diagnostic(self,kind,study,args,state,token):
        from .jobs import read_json
        self.resolve_result(args)
        limit=self.node_limit(args)
        if kind=="nonlinear_layer" and 2*study.cells+1>limit:
            raise ToolError("Refined layer exceeds max_nodes")
        key,info=self.run_job(dict(kind=kind,source=args["job_id"],case=args.get("case"),
                                   node_limit=limit,study=study.model_dump(mode="json")),args,state,token)
        path=self.jobs.directory(key)/"summary.json"
        data=read_json(path)["report"]
        for row in list(data.get("solutions",{}).values())+[data.get("kinetic",{})]:
            row.pop("profile",None)
            row.pop("continuation",None)
        return dict(job_id=key,summary_file=self.relpath(path),elapsed_s=info["elapsed"],report=data)

    def tool_nonlinear_layer(self,args,state,token):
        from .nonlinear import LayerStudy
        return self._local_diagnostic("nonlinear_layer",LayerStudy.model_validate(args.get("study",{})),
                                      args,state,token)

    def tool_arn_screen(self,args,state,token):
        from .arn import ArNRates
        return self._local_diagnostic("arn_screen",ArNRates.model_validate(args.get("study",{})),
                                      args,state,token)

    def tool_mixture(self,args,state,token):
        from .jobs import read_json
        from .mixtures import MixtureStudy
        options=MixtureStudy.model_validate(args["study"])
        limit=self.node_limit(args)
        model=self.bounded(self.checked_project(args,limit).model,limit)
        if options.mode in ("microwave","helium_balance"):self.mesh_check(model,limit)
        if options.mode=="helium_balance" and 3*options.max_evaluations+1>self.limits["max_solves"]:
            raise ToolError("Decrease max_evaluations for the server solve budget")
        key,info=self.run_job(dict(kind="mixture",model=model.model_dump(mode="json"),
                                   study=options.model_dump(mode="json")),args,state,token)
        path=self.jobs.directory(key)/"summary.json"
        data=read_json(path)["report"]
        data.pop("channels",None)
        data.pop("history",None)
        data.pop("reactions",None)
        for name in ("rates","costs"):data.get("solution",{}).pop(name,None)
        return dict(job_id=key,summary_file=self.relpath(path),elapsed_s=info["elapsed"],report=data)

    def tool_pulse(self,args,state,token):
        from .pulse import Pulse
        from .jobs import read_json
        self.resolve_result(args)
        options=Pulse.model_validate(args["study"])
        remaining=self.limits["max_solves"]-int(options.compare_cw)
        budget=min(remaining,options.max_steps)
        if budget<4 or options.nominal_steps()>budget:
            raise ToolError("Pulse steps exceed max_solves or max_steps")
        key,info=self.run_job(dict(kind="pulse",source=args["job_id"],case=args.get("case"),
                                   node_limit=self.node_limit(args),
                                   study=options.model_dump(mode="json")|dict(max_steps=budget)),
                              args,state,token)
        folder=self.jobs.directory(key)
        data=read_json(folder/"summary.json")
        pulse=data["metadata"]["pulse"]
        summary={k:pulse[k] for k in ("steps","reference","periodic","timestep_verified",
                 "average_setpoint_W","last_cycle_mean","residual_ne_m3","rise90_s","fall10_s")}
        return dict(job_id=key,result_file=self.relpath(folder/"result.h5"),elapsed_s=info["elapsed"],
                    pulse=summary,assessment=data["assessment"],warnings=data["warnings"],recommendation_eligible=False)

    def tool_axis_harmonics(self,args,state,token):
        from .axis_harmonics import AxisStudy
        return self._local_diagnostic("axis_harmonics",AxisStudy.model_validate(args.get("study",{})),
                                      args,state,token)

    def tool_vibration_tail(self,args,state,token):
        from .vibration_tail import TailStudy
        return self._local_diagnostic("vibration_tail",TailStudy.model_validate(args.get("study",{})),
                                      args,state,token)

    def tool_wave_sensitivity(self,args,state,token):
        from .wave_study import WaveSensitivity
        from .jobs import read_json
        from .config import changed
        limit=self.node_limit(args)
        model=self.bounded(self.checked_project(args,limit).model,limit)
        study=WaveSensitivity.model_validate(args.get("study",{}))
        cases=len(study.references)*len(study.closures)*(1+study.coupled)
        # Count both mesh levels, the baseline, seed and transport checks
        # and up to two TM solves per shared refined grid.
        solves=1+2*study.check_seed+(cases+2)*(1+study.verify_grid)
        if cases>self.limits["max_cases"] or solves>self.limits["max_solves"]:
            raise ToolError(f"Wave study exceeds server limits ({cases} cases, up to {solves} solves)")
        models=[model]
        if study.check_seed:models.append(changed(model,{"size":model.mesh.size*.75}))
        self.check_cases(models,limit)
        key,info=self.run_job(dict(kind="wave_sensitivity",model=model.model_dump(mode="json"),
                                   study=study.model_dump(mode="json")),args,state,token)
        path=self.jobs.directory(key)/"summary.json"
        report=read_json(path)["report"]
        return dict(job_id=key,summary_file=self.relpath(path),elapsed_s=info["elapsed"],
                    recommendation_eligible=False,error=report.get("error"),
                    rows=[{k:r[k] for k in ("mode","reference","closure","levels","effect","issues","warnings","error")
                           if k in r} for r in report["rows"]
                          if "effect" in r or "error" in r or "invalid_pair" in r["issues"]])

    def tool_sweep(self,args,state,token):
        from .studies import Sweep,Start
        from .config import changed
        limit=self.node_limit(args)
        p=self.checked_project(args,limit)
        spec={k:args[k] for k in ("axes","paths","continuation","branch_tolerance") if k in args}
        study=Sweep.model_validate(spec|{"model":self.bounded(p.model,limit).model_dump(mode="json")})
        if study.count>self.limits["max_cases"]:
            raise ToolError(f"{study.count} cases requested, above the server limit of {self.limits['max_cases']}")
        solves=self.sweep_solves(study)
        if solves>self.limits["max_solves"]:
            raise ToolError(f"Up to {solves} solves (cases, starts, via steps and retries), above the server limit "
                            f"of {self.limits['max_solves']}")
        models=[]
        for path in study.paths or [Start()]:
            for case,_ in study.cases(path):
                models.append(case)
                if path.seed_mesh is not None:models.append(changed(case,{"size":path.seed_mesh}))
                models.extend(changed(case,step) for step in path.via)
        self.check_cases(models,limit)
        key,info=self.run_job({"kind":"sweep","study":study.model_dump(mode="json")},args,state,token)
        from .jobs import read_json
        report=read_json(self.jobs.directory(key)/"summary.json")
        a=report.get("assessment") or {}
        extra={"decision":aggregate_decision([c.get("assessment") for c in report.get("cases",[])])} \
            if "SiH4" in p.model.parameters.gas else {}
        return extra|dict(job_id=key,assessment=a,branch_checked=report.get("branch_checked"),
                    multiple_solutions=report.get("multiple_solutions"),
                    recommendation_eligible=a.get("recommendation_eligible") is True,
                    branch_tolerance=report.get("branch_tolerance"),operating_points=report.get("operating_points"),
                    secants=report.get("secants"),eligible_count=report.get("eligible_count"),solves=report.get("solves"),
                    max_solves=solves,max_nodes=limit,
                    cases=[self.case(c) for c in report.get("cases",[])],
                    case_files=f"{self.relpath(self.jobs.directory(key))}/case-<index>.h5",elapsed_s=info["elapsed"])

    @staticmethod
    def case(c):
        stats=c.get("stats") or {}
        flux=(c.get("wafer") or {}).get("ion_flux") or {}
        a=c.get("assessment") or {}
        return {k:v for k,v in dict(index=c.get("index"),parameters=c.get("parameters"),path=c.get("path"),
            scenario=c.get("scenario"),design=c.get("design"),eligible=c.get("eligible"),feasible=c.get("feasible"),
            value=c.get("value"),error=c.get("error"),converged=(c.get("convergence") or {}).get("converged"),
            assessment={k:a[k] for k in ("numerical_converged","conservation_passed","mesh_verified","within_model_applicability",
                                          "branch_checked","multiple_solutions","experimentally_validated","design_eligible",
                                          "recommendation_eligible") if k in a} or None,
            branch_checked=a.get("branch_checked") is True if a else None,
            multiple_solutions=a.get("multiple_solutions") is True if a else None,
            recommendation_eligible=a.get("recommendation_eligible") is True if a else None,
            absorbed_w=stats.get("absorbed"),ne_avg=stats.get("ne_avg"),
            ion_flux_mean=flux.get("mean"),ion_flux_cv=flux.get("cv"),solution=c.get("solution"),
            solutions=c.get("solutions"),
            # PECVD cases: the per-case decision block (split flags, operating point, blocking reasons).
            decision=decision({"assessment":a,"metadata":{}}) if "operating_point_valid" in a else None,
            deposition_A_min=stats.get("deposition_A_min"),Si_utilization=stats.get("Si_utilization")).items()
            if v is not None}

    @staticmethod
    def design(d):
        out={k:d.get(k) for k in ("design","parameters","objectives","limiting_case","score","violation","feasible","eligible","indices") if k in d}
        diagnostics=list(d.get("diagnostics") or [])
        checked=d.get("branch_checked") is True
        if not checked and "branch_unchecked" not in diagnostics:diagnostics.insert(0,"branch_unchecked")
        out.update(branch_checked=checked,multiple_solutions=d.get("multiple_solutions") is True,diagnostics=diagnostics,
                   recommendation_eligible=d.get("recommendation_eligible") is True)
        return out

    @staticmethod
    def corner_models(study):
        """Models at the center and every corner of the bounds, for every load
        (settings, offsets) and initialization step, as the optimizer builds them."""
        from .config import changed
        keys=list(study.bounds)
        points=[{k:(a+b)*.5 for k,(a,b) in study.bounds.items()}]
        points+=[dict(zip(keys,corner)) for corner in product(*(study.bounds[k] for k in keys))]
        models=[study.model]
        for point in points:
            for load in study.loads:
                try:model=changed(study.model,load.conditions(point))
                except ValueError:continue    # the optimizer rejects this design without solving
                models.append(model)
                for step in load.via:
                    try:models.append(changed(model,step))
                    except ValueError:continue
        return models

    def tool_optimize(self,args,state,token):
        from .studies import Optimization
        if self.strict_design_only and args.get("allow_non_design"):
            raise ToolError("allow_non_design=true is disabled on this server (--strict-design-only). "
                            "Only design and operating variables can be optimized.")
        limit=self.node_limit(args)
        p=self.checked_project(args,limit)
        fields=("bounds","objective","direction","objective_scale","additional","constraints","scenarios",
                "initial_path","budget","method","continuation","allow_non_design")
        spec={k:args[k] for k in fields if k in args}
        spec["allow_non_design"]=bool(args.get("allow_non_design",False))
        study=Optimization.model_validate(spec|{"model":self.bounded(p.model,limit).model_dump(mode="json")})
        if study.budget>self.limits["max_budget"]:
            raise ToolError(f"budget {study.budget} is above the server limit of {self.limits['max_budget']}")
        if study.budget>self.limits["max_solves"]:
            raise ToolError(f"budget {study.budget} is above the server solve limit of {self.limits['max_solves']}")
        self.check_cases(self.corner_models(study),limit)
        key,info=self.run_job({"kind":"optimization","study":study.model_dump(mode="json")},args,state,token)
        from .jobs import read_json
        report=read_json(self.jobs.directory(key)/"summary.json")
        designs=report.get("designs",[])
        cases=report.get("cases",[])
        best=None
        if report.get("best_design") is not None:
            best=self.design(designs[report["best_design"]])
            if report.get("best_index") is not None:best["case"]=self.case(cases[report["best_index"]])
        a=report.get("assessment") or {}
        note=None if best else "No feasible, eligible design was found within the budget."
        if best and not best["branch_checked"]:
            note="The best design is not branch checked; it is not a verified unique optimum."
        if best and best["multiple_solutions"]:
            note="Multiple solutions were found for the best design; its ranking depends on the operating branch."
        extra={"decision":aggregate_decision([c.get("assessment") for c in cases])} if "SiH4" in p.model.parameters.gas else {}
        if extra and best and best.get("case",{}).get("decision"):extra["best_decision"]=best["case"]["decision"]
        return extra|dict(job_id=key,assessment=a,variable_classes=report.get("variable_classes"),
                    allow_non_design=report.get("allow_non_design"),goals=report.get("goals"),best=best,
                    pareto=[self.design(designs[i]) for i in report.get("pareto",[]) if i<len(designs)],
                    designs=[self.design(d) for d in designs],design_count=len(designs),
                    branch_checked=a.get("branch_checked") is True,multiple_solutions=a.get("multiple_solutions") is True,
                    diagnostics=report.get("diagnostics",[]),recommendation_eligible=a.get("recommendation_eligible") is True,
                    feasible_design_count=report.get("feasible_design_count"),
                    eligible_count=report.get("eligible_count"),solves=report.get("solves"),budget=report.get("budget"),
                    max_nodes=limit,rejected=len(report.get("rejected",[])),
                    case_files=f"{self.relpath(self.jobs.directory(key))}/case-<index>.h5",
                    elapsed_s=info["elapsed"],note=note)

    def resolve_result(self,args):
        if args.get("job_id"):
            folder=self.jobs.directory(args["job_id"])
            case=args.get("case")
            file=folder/("result.h5" if case is None else f"case-{int(case)}.h5")
        elif args.get("file"):
            raw=Path(args["file"])
            file=(raw if raw.is_absolute() else self.root/raw).resolve()
            allowed=[self.root,self.home]
            if not any(file.is_relative_to(a) for a in allowed):
                raise ToolError("file must be inside the workspace root")
            if file.suffix.lower() not in (".h5",".hdf5"):raise ToolError("file must be an .h5 result")
        else:raise ToolError("Give 'file' or 'job_id'")
        if not file.is_file():raise FileNotFoundError(f"No result file: {self.relpath(file)}")
        return file

    # HDF5 result inspection: implemented in mcp_results, delegated here with
    # the original names and signatures.
    @staticmethod
    def inspect_structure(file):
        """See mcp_results.inspect_structure: (summary, model JSON, wafer series)."""
        return mcp_results.inspect_structure(file)

    @staticmethod
    def surface_patches(file):
        """See mcp_results.surface_patches: per-patch boundary quadrature summary."""
        return mcp_results.surface_patches(file)

    @staticmethod
    def deposition(summary,patches):
        """See mcp_results.deposition: compact PECVD deposition and ledger report."""
        return mcp_results.deposition(summary,patches)

    @staticmethod
    def general_wafer(series,edge,known,quadrature=False):
        """See mcp_results.general_wafer: uniformity of series the summary does not cover."""
        return mcp_results.general_wafer(series,edge,known,quadrature)

    @staticmethod
    def content_hash(file):
        """See mcp_results.content_hash: (stored, recomputed) solution_id."""
        return mcp_results.content_hash(file)

    def verification(self,file,summary,mode):
        """See mcp_results.verification: (summary to report, verification block)."""
        return mcp_results.verification(file,summary,mode,hasher=self.content_hash)

    @staticmethod
    def same_uniformity(stored,general):
        """See mcp_results.same_uniformity: stored metrics equal recomputed ones (rel 1e-12)."""
        return mcp_results.same_uniformity(stored,general)

    # Physics database (read-only) ----------------------------------------------
    def provenance_target(self,args):
        if args.get("result_path") or args.get("job_id"):
            if any(args.get(k) is not None for k in ("model","template","parameters")):
                raise ToolError("Give either a model or a result, not both")
            from .result import Result
            return Result.load(self.resolve_result({"file":args.get("result_path"),"job_id":args.get("job_id"),
                                                    "case":args.get("case")}))
        if any(args.get(k) is not None for k in ("model","template","parameters")):return self.project(args)
        return None

    def tool_physics_db_list(self,args,state,token):
        from .physics_tools import listing
        rows=listing(category=args.get("category"),target=args.get("target"),
                     include_archived=bool(args.get("include_archived")))
        return {"count":len(rows),"datasets":rows}

    def tool_physics_provenance(self,args,state,token):
        from .physics_db import provenance_report
        return provenance_report(self.provenance_target(args))

    def tool_export_citations(self,args,state,token):
        from .physics_tools import citations
        out=citations(self.provenance_target(args),args.get("format","json"))
        report=out.pop("provenance")
        return out|dict(sources=len(report["sources"]),physics_digest=report["physics_digest"],
                        bibliographic_digest=report["bibliographic_digest"])

    def tool_inspect_result(self,args,state,token):
        from .config import Model
        file=self.resolve_result(args)
        summary,model,series=self.inspect_structure(file)
        model=Model.model_validate_json(model)
        summary,checked=self.verification(file,summary,args.get("verify","stored"))
        include=args.get("include") or (["summary"] if not (args.get("points") or args.get("line")) else [])
        out={"file":self.relpath(file),"name":model.name,"mode":model.parameters.mode}
        if "summary" in include:
            out["summary"]=self.compact(summary)
            out["summary"].pop("decision",None)            # reported once, at the top level
        if "assessment" in include:out["assessment"]=summary["assessment"]
        if "stats" in include:out["stats"]=summary.get("stats")
        # PECVD: the decision block is attached to every response, whatever 'include' asks for,
        # and names what it rests on; other results carry verification_scope at the top level.
        if is_pecvd(summary):out["decision"]=decision(summary)|dict(verification_scope=checked["scope"],verification=checked)
        else:out.update(verification_scope=checked["scope"],verification=checked)
        quadrature=bool((summary.get("fields") or {}).get("surface")) or \
            (summary.get("metadata") or {}).get("plasma_model")=="CoupledDriver"
        if "wafer" in include:
            out["wafer"]=dict(edge_excluded=summary.get("wafer"),full=summary.get("wafer_full"),ring=summary.get("ring"),
                              discretization=_plain((summary.get("metadata") or {}).get("wafer_discretization")) or "nodal_p1")
            general=self.general_wafer(series,model.parameters.edge_exclusion,summary.get("wafer") or {},quadrature)
            if general:out["wafer"]["general"]=general
            if general and quadrature:
                import numpy as np
                out["wafer"]["basis"]=("general: exact boundary Gauss-quadrature integration (series r/area, as "
                                       "pecvd.uniformity); edge_excluded/full: stored summary rows that differ from general")
                out["wafer"]["quadrature_area_m2"]=float(np.sum(series["area"]))
                # Since Stage 0 the stored summary uses the same quadrature (result.gauss_uniformity):
                # rows verified identical to 'general' are listed by name instead of repeated.
                same=set()
                for part in ("edge_excluded","full"):
                    stored=out["wafer"][part] if isinstance(out["wafer"][part],dict) else {}
                    twins={k for k,row in stored.items() if self.same_uniformity(row,(general.get(k) or {}).get(part))}
                    out["wafer"][part]={k:v for k,v in stored.items() if k not in twins}
                    same|=twins
                out["wafer"]["stored_identical_to_general"]=sorted(same)
        if {"wafer","wafer_profile"}&set(include):
            names=sorted(k for k in series if k not in ("r","area"))
            out["wafer_series"]=dict(flux=[k for k in names if k.endswith("_flux")],
                                     other=[k for k in names if not k.endswith("_flux")])
        if "wafer_profile" in include and "r" in series:
            import numpy as np
            order=np.argsort(series["r"])
            step=max(1,math.ceil(len(order)/200))
            keep=order[::step]
            out["wafer_profile"]={"r_m":series["r"][keep]}|{k:v[keep] for k,v in series.items() if k not in ("r","area")}
        if "deposition" in include:
            out["deposition"]=self.deposition(summary,self.surface_patches(file))
            # The C4b-2/2.1 block is reported once: under deposition when both are requested.
            diagnostics=(out.get("summary") or {}).get("diagnostics") or {}
            if "r1" in out["deposition"] and "pecvd_r1" in diagnostics:diagnostics["pecvd_r1"]="see deposition.r1"
        if "power" in include:out["power"]=dict(balance=summary.get("power_balance"),ledger=summary.get("power_ledger"))
        if "fields" in include:out["fields"]=summary.get("fields")
        fields=args.get("fields")
        if not (args.get("points") or args.get("line")):return out
        # Sampling needs the 2D mesh and fields: load them only now.
        from .result import Result
        r=Result.load(file)
        if args.get("points"):
            if not fields:raise ToolError("Give 'fields' for point samples")
            values=r.sample(args["points"],fields)
            out["points"]=[{"r":pt[0],"z":pt[1],"inside":bool(values["cell"][i]>=0),
                            **{f:values[f][i] for f in fields}} for i,pt in enumerate(args["points"])]
        if args.get("line"):
            if not fields:raise ToolError("Give 'fields' for a line cut")
            line=args["line"]
            values=r.line(line["start"],line["end"],fields,line.get("count",51),line.get("material"))
            out["line"]={"distance_m":values["distance"],"r_m":values["r"],"z_m":values["z"]}|{f:values[f] for f in fields}
        return out


def main(argv=None):
    parser=argparse.ArgumentParser(prog="efem mcp",description="ExtraordinaryFEM MCP stdio server")
    parser.add_argument("--root",default=os.getenv("EFEM_MCP_ROOT") or os.getcwd(),help="Workspace root; outputs go to <root>/runs")
    parser.add_argument("--home",default=None,help="Job and data directory (default EFEM_HOME or <root>/runs)")
    parser.add_argument("--max-nodes",type=int,default=120000)
    parser.add_argument("--timeout",type=int,default=1800,help="Per-tool wall-clock cap in seconds")
    parser.add_argument("--memory-mb",type=int,default=8192)
    parser.add_argument("--max-cases",type=int,default=32)
    parser.add_argument("--max-budget",type=int,default=48)
    parser.add_argument("--max-solves",type=int,default=64,
                        help="Worst-case solves per study request, including starts, via steps and retries")
    parser.add_argument("--strict-design-only",action="store_true",
                        help="Reject allow_non_design=true in efem_optimize (only design and operating variables)")
    args=parser.parse_args(argv)
    # Keep stdout exclusively for protocol frames: point fd 1 (and the Windows
    # standard output handle inherited by child processes) at stderr.
    protocol=os.fdopen(os.dup(sys.stdout.fileno()),"wb",buffering=0)
    sys.stdout.flush()
    os.dup2(sys.stderr.fileno(),sys.stdout.fileno())
    # Read requests from a private, non-inheritable copy of stdin and give
    # worker processes NUL instead. On Windows a child that inherits a pipe on
    # which this process has a pending synchronous read blocks during startup.
    stdin=os.fdopen(os.dup(sys.stdin.fileno()),"rb")
    null=os.open(os.devnull,os.O_RDONLY)
    os.dup2(null,0);os.close(null)
    if os.name=="nt":
        try:
            import ctypes,msvcrt
            ctypes.windll.kernel32.SetStdHandle(-11,msvcrt.get_osfhandle(sys.stderr.fileno()))
            ctypes.windll.kernel32.SetStdHandle(-10,msvcrt.get_osfhandle(0))
        except Exception:pass
    sys.stdout=sys.stderr
    root=Path(args.root).resolve()
    home=Path(args.home or os.getenv("EFEM_HOME") or root/"runs").resolve()
    os.environ["EFEM_HOME"]=str(home)
    package=str(Path(__file__).resolve().parents[1])
    os.environ["PYTHONPATH"]=os.pathsep.join(x for x in (package,os.getenv("PYTHONPATH")) if x)
    server=Server(root,home,max_nodes=args.max_nodes,timeout=args.timeout,memory_mb=args.memory_mb,
                  max_cases=args.max_cases,max_budget=args.max_budget,max_solves=args.max_solves,
                  strict_design_only=args.strict_design_only)
    log("ready",f"root={root}",f"home={home}")
    sys.stdin=open(os.devnull,encoding="utf8")
    try:server.serve(stdin,protocol)
    except KeyboardInterrupt:pass
    finally:
        stdin.close();protocol.close()
    return 0


if __name__=="__main__":
    raise SystemExit(main())
