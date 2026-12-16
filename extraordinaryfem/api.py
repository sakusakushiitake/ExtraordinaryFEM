"""Loopback-only FastAPI service for desktop and headless clients."""
from __future__ import annotations
import asyncio
import base64
import binascii
import json
import os
import secrets
import socket
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Thread
import time
import webbrowser
from typing import Literal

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
from .project import Project,VERSION,capabilities,TEMPLATES
from .result import Result, WARNING_CATEGORY
from .studies import Sweep,Optimization,VARIABLE_CLASSES
from .refinement import Refinement
from .network import Mechanism
from .microwave import FeedScan
from .spectra import Spectrum, WaveStudy
from .swarm import SwarmStudy
from .edge import EdgeStudy
from .launcher import LauncherOptions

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
        response.headers["Content-Security-Policy"]="default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'"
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
    @app.post("/v1/chemistry/selection")
    def select_data(data:ChannelSelection):
        key=chemistry.select(data.key,data.omit)
        return {"key":key,"metadata":chemistry.metadata(key)}

    @app.get("/v1/chemistry/library")
    def library():
        return chemistry.library()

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
        if case is None and (summary or not file.exists()):return read_json(file.parent/"summary.json")
        if not file.is_file():raise HTTPException(404,"Missing case")
        result=Result.load(file)
        return result.summary() if summary else result.as_dict(fields.split(",") if fields else None)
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
        return jobs.status(jobs.submit(dict(kind="edge",source=key,case=case,study=body.model_dump(mode="json"))))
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
