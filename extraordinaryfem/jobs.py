from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import os
import re
import shutil
import subprocess
import sys
from threading import Event, Lock
import time
import uuid
import psutil
from .worker import write_json

TERMINAL={"completed","cancelled","timeout","memory_limit","failed","interrupted"}
def read_json(path):
    # ReplaceFile/MoveFileEx can temporarily deny a concurrent Windows open.
    # The writer renames a complete file, so only sharing failures merit retries.
    for attempt in range(12):
        try:return json.loads(path.read_text(encoding="utf8"))
        except PermissionError:
            if attempt==11:raise
            time.sleep(min(.02,.001*(attempt+1)))

def terminate(process):
    try:
        tree=psutil.Process(process.pid)
        children=tree.children(recursive=True)
        for child in children:
            try: child.kill()
            except psutil.NoSuchProcess:pass
        process.kill()
    except (ProcessLookupError,psutil.NoSuchProcess):pass
    process.wait(timeout=10)

class Jobs:
    def __init__(self,root,workers=1,memory_mb=8192,timeout=3600,queue_limit=32):
        self.root=Path(root).resolve()
        self.root.mkdir(parents=True,exist_ok=True)
        self.pool=ThreadPoolExecutor(max_workers=workers,thread_name_prefix="efem")
        self.workers=workers;self.memory=memory_mb;self.timeout=timeout;self.limit=queue_limit
        self.lock=Lock();self.events={};self.active={};self.closing=False

    def directory(self,key):
        if not re.fullmatch("[a-f0-9]{32}",key):raise KeyError("Unknown job")
        path=self.root/key
        if not path.is_dir() or path.resolve().parent!=self.root:raise KeyError("Unknown job")
        return path

    def submit(self,spec,timeout=None,memory_mb=None,resume=None):
        parent=None
        if resume:
            parent=self.directory(resume)/"checkpoint.npz"
            if not parent.is_file():raise ValueError("No checkpoint available")
        with self.lock:
            if self.closing or len(self.events)>=self.limit:raise OverflowError("Job queue full")
            key=uuid.uuid4().hex
            path=self.root/key;path.mkdir()
            if parent:
                shutil.copyfile(parent,path/"checkpoint.npz")
                spec=spec|{"resume":True}
            write_json(path/"request.json",spec)
            info=dict(id=key,kind=spec["kind"],state="queued",assessment=None,exit_code=None,created=time.time(),elapsed=0.,peak_rss_bytes=0,
                timeout=min(self.timeout,timeout or self.timeout),memory_mb=min(self.memory,memory_mb or self.memory))
            write_json(path/"status.json",info)
            self.active[key]=info.copy()
            event=self.events[key]=Event()
            self.pool.submit(self._run,path,info,event)
        return key
    def status(self,key):
        path=self.directory(key)
        # The server owns job state. Reading a running job's status.json on
        # Windows can hold a deny-delete handle across its atomic replacement.
        with self.lock:
            info=self.active.get(key,{}).copy()
        if not info:
            info=read_json(path/"status.json")
            if info["state"] not in TERMINAL:info["state"]="interrupted"
        if (path/"progress.json").is_file():info["progress"]=read_json(path/"progress.json")
        info["checkpoint"]=(path/"checkpoint.npz").is_file()
        return info
    def history(self,limit=30):
        paths=sorted((p for p in self.root.glob("*/status.json") if re.fullmatch("[a-f0-9]{32}",p.parent.name)),
                     key=lambda p:p.parent.stat().st_mtime,reverse=True)
        return [self.status(p.parent.name) for p in paths[:limit]]
    def cancel(self,key):
        self.directory(key)
        with self.lock:
            if key in self.events:self.events[key].set()
        return self.status(key)
    def _run(self,path,info,event):
        begin=time.monotonic()
        process=None
        flushed=None
        def save():
            nonlocal flushed
            now=time.monotonic()
            info.update(elapsed=now-begin)
            terminal=info["state"] in TERMINAL
            if flushed is None or terminal or now-flushed>=2.:
                write_json(path/"status.json",info)
                flushed=now
            with self.lock:
                self.active[info["id"]]=info.copy()
        try:
            if event.is_set():
                info["state"]="cancelled";return
            info["state"]="running";save()
            opts={"creationflags":subprocess.CREATE_NO_WINDOW} if os.name=="nt" else {}
            env=os.environ.copy()
            cores=psutil.cpu_count(logical=False) or os.cpu_count() or 2
            default_threads=str(min(32,max(1,cores//self.workers)))
            omp_threads=env.get("EFEM_THREADS") or (env.get("OMP_NUM_THREADS") if self.workers==1 and env.get("OMP_NUM_THREADS") else default_threads)
            env.update(PYTHONUTF8="1",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS=str(omp_threads))
            with (path/"process.log").open("wb") as log:
                process=subprocess.Popen([sys.executable,"-m","extraordinaryfem.worker",str(path)],env=env,
                                         stdout=log,stderr=log,**opts)
                root=psutil.Process(process.pid)
                while process.poll() is None:
                    try:
                        mem=root.memory_info()
                        rss=mem.rss+sum(x.memory_info().rss for x in root.children(recursive=True))
                        info["peak_rss_bytes"]=max(info["peak_rss_bytes"],rss,getattr(mem,"peak_wset",0))
                    except (psutil.NoSuchProcess,psutil.AccessDenied):pass
                    if event.is_set():info["state"]="cancelled"
                    elif time.monotonic()-begin>info["timeout"]:info["state"]="timeout"
                    elif info["peak_rss_bytes"]>info["memory_mb"]*1024**2:info["state"]="memory_limit"
                    if info["state"]!="running":terminate(process);return
                    save()
                    event.wait(.15)
                info["exit_code"]=process.returncode
                info["state"]="completed" if process.returncode==0 else "failed"
                if info["state"]=="completed" and info["kind"] in ("solve","refinement","wave","sweep","optimization"):
                    info["assessment"]=read_json(path/"summary.json").get("assessment")
                if (path/"error.json").is_file():info["error"]=read_json(path/"error.json")
                elif process.returncode:info["error"]={"type":"WorkerError","message":f"Exit {process.returncode}"}
        except Exception as e:
            if process and process.poll() is None:terminate(process)
            info.update(state="failed",error={"type":type(e).__name__,"message":str(e)})
        finally:
            if process is not None:info["exit_code"]=process.returncode
            try:save()
            finally:
                with self.lock:
                    self.events.pop(info["id"],None)
                    self.active.pop(info["id"],None)
    def close(self):
        with self.lock:
            self.closing=True
            for ev in self.events.values():ev.set()
        self.pool.shutdown(wait=True)
