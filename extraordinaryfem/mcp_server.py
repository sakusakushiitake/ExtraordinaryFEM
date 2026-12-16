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

PROTOCOL_VERSIONS=("2025-06-18","2025-03-26","2024-11-05")
SERVER_NAME="extraordinaryfem"
PARSE_ERROR,INVALID_REQUEST,METHOD_NOT_FOUND,INVALID_PARAMS,INTERNAL_ERROR=-32700,-32600,-32601,-32602,-32603
MAX_TEXT=200_000
JOB_ID=re.compile(r"[a-f0-9]{32}")
OUTPUT_NAME=re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.\-/]{0,199}")
KEY_STATS=("incident","absorbed","reflected","efficiency","net_power","ne_avg","Te_volume_average","Tg_max","dc_bias",
           "bias_power","bias_voltage_fundamental","sheath_width","ion_mean_ev","ion_mean_angle_deg","surface_density",
           "resonance_hz","current","electric_energy","magnetic_energy","ring_ion_fraction","em_error","energy_error",
           "worst_power_error","rf_balance_error","particle_error","poisson_error","current_divergence","iterations",
           "residual","s11_re","s11_im","device_s11_re","device_s11_im","terminal_power","supply_power")


def log(*parts):
    print("[efem-mcp]",*parts,file=sys.stderr,flush=True)


class ToolError(Exception):
    """A tool ran but could not do what was asked (reported with isError)."""


class ParamsError(Exception):
    """Arguments violate the tool's input schema (JSON-RPC -32602)."""


class RpcError(Exception):
    def __init__(self,code,message,data=None):
        super().__init__(message);self.code=code;self.data=data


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
    coupled 2D SWP 1.7k-42k nodes took 1.9-34 s and 94-700 MB peak RSS."""
    p=parameters or {}
    if mode in ("swp","icp","ccp","dc_glow"):
        seconds,ram=1.5+8.e-4*nodes,80+.016*nodes
        if p.get("sheath_domain","fixed")!="fixed":seconds*=3
        seconds*=1+int(p.get("wave_refinements",0) or 0)
        if p.get("electron_samples"):seconds*=4     # electron Monte Carlo coupling
    elif mode=="rf_fluid":seconds,ram=10.+.05*nodes,120.
    elif mode=="pic":seconds,ram=60.,250.
    else:seconds,ram=.5+1.e-4*nodes,60+.004*nodes
    category=("seconds" if seconds<10 else "about_a_minute" if seconds<120 else
              "minutes" if seconds<900 else "tens_of_minutes" if seconds<3600 else "hours")
    memory=("low" if ram<500 else "moderate" if ram<2048 else "high" if ram<8192 else "very_high")
    return dict(time_s_range=[round(seconds*.5,1),round(seconds*3,1)],time_category=category,
                ram_mb_estimate=round(ram),ram_category=memory,
                basis="heuristic for 1 worker on an AVX2 CPU; expect ±3x across machines and operating points")


class Server:
    def __init__(self,root,home=None,*,max_nodes=120000,timeout=1800,memory_mb=8192,max_cases=32,max_budget=48,workers=1):
        self.root=Path(root).resolve()
        self.runs=(self.root/"runs").resolve()
        self.home=Path(home).resolve() if home else self.runs
        self.limits=dict(max_nodes=max_nodes,timeout_s=timeout,memory_mb=memory_mb,max_cases=max_cases,max_budget=max_budget,workers=workers)
        self.version=None
        self.lock=threading.Lock()
        self.out=None
        self.framing="lines"
        self.pool=ThreadPoolExecutor(max_workers=4,thread_name_prefix="mcp")
        self.inflight={}    # request id -> {"jobs": set(), "cancelled": bool}
        self._jobs=None
        self._capabilities=None
        self._templates=None

    # ------------------------------------------------------------- plumbing
    @property
    def jobs(self):
        if self._jobs is None:
            from .jobs import Jobs
            self._jobs=Jobs(self.home/"mcp-jobs",self.limits["workers"],self.limits["memory_mb"],self.limits["timeout_s"])
        return self._jobs

    def send(self,message):
        data=json.dumps(message,ensure_ascii=False,allow_nan=False,separators=(",",":")).encode("utf8")
        with self.lock:
            if self.framing=="content-length":
                self.out.write(b"Content-Length: %d\r\n\r\n"%len(data)+data)
            else:
                self.out.write(data+b"\n")
            self.out.flush()

    def reply(self,ident,result=None,error=None):
        if ident is None:return
        self.send({"jsonrpc":"2.0","id":ident,**({"error":error} if error else {"result":result})})

    def read_messages(self,stream):
        """Yield raw JSON payloads from newline-delimited or Content-Length frames."""
        while True:
            line=stream.readline()
            if not line:return
            stripped=line.strip()
            if not stripped:continue
            if stripped[:15].lower()==b"content-length:":
                length=int(stripped.split(b":",1)[1])
                while True:
                    header=stream.readline()
                    if not header or not header.strip():break
                self.framing="content-length"
                yield stream.read(length)
            else:
                self.framing="lines"
                yield stripped

    def serve(self,instream,outstream):
        self.out=outstream
        try:
            for raw in self.read_messages(instream):
                try:message=json.loads(raw.decode("utf8"))
                except (UnicodeDecodeError,json.JSONDecodeError) as ex:
                    self.send({"jsonrpc":"2.0","id":None,"error":{"code":PARSE_ERROR,"message":"Parse error: "+str(ex)[:200]}})
                    continue
                if isinstance(message,list):
                    if not message:
                        self.send({"jsonrpc":"2.0","id":None,"error":{"code":INVALID_REQUEST,"message":"Empty batch"}})
                    for item in message:self.handle(item)
                else:self.handle(message)
        finally:
            self.shutdown()

    def shutdown(self):
        for state in list(self.inflight.values()):
            state["cancelled"]=True
            for key in list(state["jobs"]):
                try:self.jobs.cancel(key)
                except Exception:pass
        self.pool.shutdown(wait=True,cancel_futures=True)
        if self._jobs is not None:self._jobs.close()

    def handle(self,message):
        if not isinstance(message,dict) or message.get("jsonrpc")!="2.0":
            ident=message.get("id") if isinstance(message,dict) else None
            self.send({"jsonrpc":"2.0","id":ident,"error":{"code":INVALID_REQUEST,"message":"Invalid JSON-RPC 2.0 message"}})
            return
        if "method" not in message:return     # a response to us; we send no requests
        method,ident=message["method"],message.get("id")
        params=message.get("params") or {}
        if not isinstance(method,str) or not isinstance(params,dict):
            self.reply(ident,error={"code":INVALID_REQUEST,"message":"Invalid request"});return
        if "id" not in message:               # notification
            if method=="notifications/cancelled":self.cancel(params.get("requestId"))
            return
        if method=="tools/call":
            state=self.inflight[ident]={"jobs":set(),"cancelled":False}
            self.pool.submit(self.call_tool,ident,params,state)
            return
        try:self.reply(ident,self.dispatch(method,params))
        except RpcError as ex:
            self.reply(ident,error={"code":ex.code,"message":str(ex),**({"data":ex.data} if ex.data is not None else {})})
        except Exception as ex:
            log("internal error",method,repr(ex))
            self.reply(ident,error={"code":INTERNAL_ERROR,"message":"Internal error: "+str(ex)[:300]})

    def cancel(self,ident):
        state=self.inflight.get(ident)
        if not state:return
        state["cancelled"]=True
        for key in list(state["jobs"]):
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
            if not state["cancelled"]:self.reply(ident,result)
        except RpcError as ex:
            if not state["cancelled"]:self.reply(ident,error={"code":ex.code,"message":str(ex)})
        except Exception as ex:
            log("tool failure",repr(ex));traceback.print_exc(file=sys.stderr)
            if not state["cancelled"]:self.reply(ident,error={"code":INTERNAL_ERROR,"message":"Internal error: "+str(ex)[:300]})
        finally:
            self.inflight.pop(ident,None)

    def tools(self):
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
        heavy={"readOnlyHint":False,"destructiveHint":False,"idempotentHint":True,"openWorldHint":False}
        return [
            {"name":"efem_capabilities","title":"Capabilities",
             "description":"Templates, units, warning categories, optimization variable classes, solver backend and server limits. Call this first.",
             "inputSchema":obj({"include_schema":{"type":"boolean","description":"Include the full project JSON schema (large)."},
                                "include_warning_messages":{"type":"boolean","description":"Include the text of every warning code."}}),
             "annotations":ro},
            {"name":"efem_validate_model","title":"Validate model",
             "description":"Validate a template+parameters (or full model) without solving. Returns validity, model warnings and a preflight cost estimate from the generated mesh.",
             "inputSchema":obj(model|{"estimate":{"type":"boolean","description":"Mesh the domain for a node-count based estimate (default true)."}}),
             "annotations":ro},
            {"name":"efem_estimate_cost","title":"Estimate cost",
             "description":"Build the mesh (fast) and estimate nodes, elements, peak memory and runtime category before committing to a solve.",
             "inputSchema":obj(model|{"max_nodes":limits["max_nodes"]}),"annotations":ro},
            {"name":"efem_solve","title":"Solve",
             "description":"Run one simulation in an isolated worker with node, time and memory limits. Returns compact JSON: convergence, assessment, execution_profile, power_balance, wafer uniformity, warnings, key stats, mesh quality and the result file for efem_inspect_result. Never returns nodal arrays.",
             "inputSchema":obj(model|limits|{
                 "output":{"type":"string","maxLength":200,"pattern":OUTPUT_NAME.pattern+r"\.h5",
                           "description":"Optional copy of the HDF5 result, relative to <root>/runs (e.g. 'study/swp_10pa.h5')."},
                 "overwrite":{"type":"boolean"},
                 "detail":{"type":"string","enum":["compact","full_stats"],"description":"full_stats returns every scalar statistic."}}),
             "annotations":heavy},
            {"name":"efem_sweep","title":"Parameter sweep",
             "description":"Bounded operating-point sweep. Use 'paths' (e.g. [{}, {\"ne_initial\": 1e17}] or reverse continuation) to detect multiple solutions. Returns assessment, operating_points, multiple_solutions, secants and compact cases.",
             "inputSchema":obj(model|limits|{
                 "axes":{"type":"object","minProperties":1,"maxProperties":6,"additionalProperties":{"type":"array","minItems":1,"maxItems":L["max_cases"],"items":{"type":["number","string"]}},
                         "description":"Parameter -> list of values, e.g. {\"pressure\": [5, 10, 20]}."},
                 "paths":{"type":"array","maxItems":16,"items":{"type":"object"},"description":"Start paths: ne_initial, te_initial, seed_mesh, reverse, via."},
                 "continuation":{"type":"boolean"},
                 "branch_tolerance":{"type":"number","minimum":1e-6,"maximum":.999}},required=["axes"]),
             "annotations":heavy},
            {"name":"efem_optimize","title":"Design optimization",
             "description":"Bounded constrained design search. Only design and operating variables are accepted; numerical, evaluation and calibration variables (e.g. size, edge_exclusion, tolerance, mechanism.*) are rejected unless allow_non_design=true is requested explicitly for research. Returns assessment, variable_classes, best and pareto.",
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
                 "allow_non_design":{"type":"boolean","description":"Research only. Default false."}},required=["bounds"]),
             "annotations":heavy},
            {"name":"efem_inspect_result","title":"Inspect result",
             "description":"Read an existing .h5 result (file inside the workspace root, or job_id from efem_solve) and return bounded data: summary, assessment, wafer uniformity, power ledger, field names, point samples or a 1D line cut.",
             "inputSchema":obj({
                 "file":{"type":"string","maxLength":1024,"description":"Path to an .h5 result inside the workspace root."},
                 "job_id":{"type":"string","pattern":JOB_ID.pattern},
                 "case":{"type":"integer","minimum":0,"maximum":127},
                 "include":{"type":"array","maxItems":8,"items":{"type":"string","enum":["summary","assessment","wafer","wafer_profile","power","fields","stats"]}},
                 "points":{"type":"array","maxItems":64,"items":point,"description":"(r, z) sample points in m."},
                 "fields":{"type":"array","maxItems":16,"items":{"type":"string","maxLength":96},"description":"Field names for points/line (prefix nodes. or cells. to disambiguate)."},
                 "line":obj({"start":point,"end":point,"count":{"type":"integer","minimum":2,"maximum":201},
                             "material":{"type":["integer","null"],"minimum":0,"maximum":255}},required=["start","end"])}),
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
                 optimization_policy="Only design and operating variables unless allow_non_design=true",
                 data=caps["data"],limits=self.limits,
                 workspace=dict(root=str(self.root),outputs=str(self.runs)))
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

    def mesh_check(self,project,limit):
        mesh=project.mesh()
        q=mesh.quality
        if q["nodes"]>limit:
            raise ToolError(f"Mesh has {q['nodes']} nodes, above max_nodes={limit}. Increase 'size' or lower the refinement.")
        return q

    def limit(self,args,key):
        return min(int(args.get(key) or self.limits[key]),self.limits[key])

    def run_job(self,spec,args,state,token):
        if state["cancelled"]:raise ToolError("Cancelled")
        from .jobs import TERMINAL
        key=self.jobs.submit(spec,self.limit(args,"timeout_s"),self.limit(args,"memory_mb"))
        state["jobs"].add(key)
        last=None
        sent=0
        deadline=time.monotonic()+self.limit(args,"timeout_s")+60
        while True:
            info=self.jobs.status(key)
            if info["state"] in TERMINAL:break
            if time.monotonic()>deadline:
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
                        "progressToken":token,"progress":sent,"message":message}})
            time.sleep(.25)
        state["jobs"].discard(key)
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
        return dict(name=summary.get("name"),mode=summary.get("mode"),convergence=summary.get("convergence"),
                    assessment=summary.get("assessment"),execution_profile=meta.get("execution_profile"),
                    backend=meta.get("backend"),power_balance=summary.get("power_balance"),wafer=wafer,
                    warnings=summary.get("warnings",[]),
                    stats=stats if detail=="full_stats" else {k:stats[k] for k in KEY_STATS if k in stats},
                    stats_available=len(stats),mesh={"quality":summary.get("mesh")},
                    timing={k:meta[k] for k in ("total_seconds","solve_seconds","mesh_seconds") if k in meta},
                    experimentally_validated=bool(meta.get("experimentally_validated")))

    # Tools ---------------------------------------------------------------
    def tool_capabilities(self,args,state,token):
        return self.capabilities(bool(args.get("include_schema")),bool(args.get("include_warning_messages")))

    def tool_validate_model(self,args,state,token):
        try:
            p=self.project(args)
            check=p.validate()
        except (ValueError,KeyError) as ex:
            return dict(valid=False,errors=[describe(ex)],warnings=[])
        out=dict(valid=True,warnings=check["warnings"],mode=p.model.parameters.mode,name=p.model.name)
        if args.get("estimate",True):
            try:
                q=p.mesh().quality
                out["preflight"]=dict(nodes=q["nodes"],elements=q["elements"],quality_min=q["quality_min"],
                                      within_max_nodes=q["nodes"]<=self.limits["max_nodes"],
                                      **estimate(p.model.parameters.mode,q["nodes"],p.model.parameters.model_dump()))
            except (ValueError,RuntimeError) as ex:
                out.update(valid=False,errors=["Meshing failed: "+describe(ex)])
        return out

    def tool_estimate_cost(self,args,state,token):
        p=self.project(args)
        p.validate()
        started=time.perf_counter()
        q=p.mesh().quality
        limit=self.limit(args,"max_nodes")
        return dict(mode=p.model.parameters.mode,nodes=q["nodes"],elements=q["elements"],mesh_quality=q,
                    mesh_seconds=round(time.perf_counter()-started,3),max_nodes=limit,within_max_nodes=q["nodes"]<=limit,
                    estimate=estimate(p.model.parameters.mode,q["nodes"],p.model.parameters.model_dump()),
                    limits=dict(timeout_s=self.limits["timeout_s"],memory_mb=self.limits["memory_mb"]))

    def tool_solve(self,args,state,token):
        p=self.project(args)
        p.validate()
        self.mesh_check(p,self.limit(args,"max_nodes"))
        target=None
        if args.get("output"):
            target=(self.runs/args["output"]).resolve()
            if not target.is_relative_to(self.runs) or target.suffix.lower()!=".h5":
                raise ToolError("output must be a .h5 path inside <root>/runs")
            if target.exists() and not args.get("overwrite"):raise ToolError(f"{self.relpath(target)} exists (set overwrite=true)")
        key,info=self.run_job({"kind":"solve","model":p.model.model_dump(mode="json")},args,state,token)
        folder=self.jobs.directory(key)
        from .jobs import read_json
        out=self.compact(read_json(folder/"summary.json"),args.get("detail","compact"))
        stored=folder/"result.h5"
        if target is not None:
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(stored,target);stored=target
        out.update(job_id=key,result_file=self.relpath(stored),elapsed_s=info["elapsed"],peak_rss_mb=round(info["peak_rss_bytes"]/2**20,1))
        return out

    def check_cases(self,models,limit):
        seen=set()
        for model in models:
            digest=model.model_dump_json()
            if digest in seen:continue
            seen.add(digest)
            from .project import Project
            self.mesh_check(Project(model),limit)
        return len(seen)

    def tool_sweep(self,args,state,token):
        from .studies import Sweep,Start
        from .config import changed
        p=self.project(args)
        p.validate()
        spec={k:args[k] for k in ("axes","paths","continuation","branch_tolerance") if k in args}
        study=Sweep.model_validate(spec|{"model":p.model.model_dump(mode="json")})
        if study.count>self.limits["max_cases"]:
            raise ToolError(f"{study.count} cases requested, above the server limit of {self.limits['max_cases']}")
        models=[]
        for path in study.paths or [Start()]:
            for case,_ in study.cases(path):
                models.append(changed(case,{"size":path.seed_mesh}) if path.seed_mesh is not None else case)
        self.check_cases(models,self.limit(args,"max_nodes"))
        key,info=self.run_job({"kind":"sweep","study":study.model_dump(mode="json")},args,state,token)
        from .jobs import read_json
        report=read_json(self.jobs.directory(key)/"summary.json")
        return dict(job_id=key,assessment=report.get("assessment"),multiple_solutions=report.get("multiple_solutions"),
                    branch_tolerance=report.get("branch_tolerance"),operating_points=report.get("operating_points"),
                    secants=report.get("secants"),eligible_count=report.get("eligible_count"),solves=report.get("solves"),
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
            assessment={k:a[k] for k in ("numerical_converged","conservation_passed","within_model_applicability",
                                          "branch_checked","design_eligible") if k in a} or None,
            absorbed_w=stats.get("absorbed"),ne_avg=stats.get("ne_avg"),
            ion_flux_mean=flux.get("mean"),ion_flux_cv=flux.get("cv"),solution=c.get("solution")).items() if v is not None}

    def tool_optimize(self,args,state,token):
        from .studies import Optimization,variable_class
        from .config import changed
        p=self.project(args)
        p.validate()
        fields=("bounds","objective","direction","objective_scale","additional","constraints","scenarios",
                "initial_path","budget","method","continuation","allow_non_design")
        spec={k:args[k] for k in fields if k in args}
        spec["allow_non_design"]=bool(args.get("allow_non_design",False))
        study=Optimization.model_validate(spec|{"model":p.model.model_dump(mode="json")})
        if study.budget>self.limits["max_budget"]:
            raise ToolError(f"budget {study.budget} is above the server limit of {self.limits['max_budget']}")
        models=[study.model]+[changed(study.model,{k:v}) for k,pair in study.bounds.items() for v in pair]
        self.check_cases(models,self.limit(args,"max_nodes"))
        key,info=self.run_job({"kind":"optimization","study":study.model_dump(mode="json")},args,state,token)
        from .jobs import read_json
        report=read_json(self.jobs.directory(key)/"summary.json")
        designs=report.get("designs",[])
        cases=report.get("cases",[])
        def design(d):
            return {k:d.get(k) for k in ("design","parameters","objectives","limiting_case","score","violation","feasible","eligible","indices") if k in d}
        best=None
        if report.get("best_design") is not None:
            best=design(designs[report["best_design"]])
            if report.get("best_index") is not None:best["case"]=self.case(cases[report["best_index"]])
        return dict(job_id=key,assessment=report.get("assessment"),variable_classes=report.get("variable_classes"),
                    allow_non_design=report.get("allow_non_design"),goals=report.get("goals"),best=best,
                    pareto=[design(designs[i]) for i in report.get("pareto",[]) if i<len(designs)],
                    designs=len(designs),feasible_design_count=report.get("feasible_design_count"),
                    eligible_count=report.get("eligible_count"),solves=report.get("solves"),budget=report.get("budget"),
                    rejected=len(report.get("rejected",[])),case_files=f"{self.relpath(self.jobs.directory(key))}/case-<index>.h5",
                    elapsed_s=info["elapsed"],
                    note=None if best else "No feasible, eligible design was found within the budget.")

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

    def tool_inspect_result(self,args,state,token):
        from .result import Result
        file=self.resolve_result(args)
        r=Result.load(file)
        include=args.get("include") or (["summary"] if not (args.get("points") or args.get("line")) else [])
        summary=r.summary()
        out={"file":self.relpath(file),"name":r.model.name,"mode":r.model.parameters.mode}
        if "summary" in include:out["summary"]=self.compact(summary)
        if "assessment" in include:out["assessment"]=summary["assessment"]
        if "stats" in include:out["stats"]=summary["stats"]
        if "wafer" in include:out["wafer"]=dict(edge_excluded=summary["wafer"],full=summary["wafer_full"],ring=summary["ring"])
        if "wafer_profile" in include and "r" in r.series:
            import numpy as np
            order=np.argsort(r.series["r"])
            step=max(1,math.ceil(len(order)/200))
            keep=order[::step]
            out["wafer_profile"]={"r_m":r.series["r"][keep]}|{k:r.series[k][keep] for k in r.wafer.data if k.endswith("_flux")}
        if "power" in include:out["power"]=dict(balance=summary["power_balance"],ledger=summary["power_ledger"])
        if "fields" in include:out["fields"]=summary["fields"]
        fields=args.get("fields")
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
                  max_cases=args.max_cases,max_budget=args.max_budget)
    log("ready",f"root={root}",f"home={home}")
    sys.stdin=open(os.devnull,encoding="utf8")
    try:server.serve(stdin,protocol)
    except KeyboardInterrupt:pass
    finally:
        stdin.close();protocol.close()
    return 0


if __name__=="__main__":
    raise SystemExit(main())
