"""Isolated job process. Only validated JSON is accepted, no script expressions."""
from pathlib import Path
import sys
import json
import os
import time
from .project import Project
from .studies import Sweep, Optimization, execute, manifest

def finalize_case(folder,i,meta,info):
    """Write the finalized branch status into a stored case file."""
    from .result import update_metadata
    file=Path(folder)/f"case-{int(i)}.h5"
    if file.is_file():update_metadata(file,meta,info)

def write_json(path,value):
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False),encoding="utf8")
    for retry in range(45):
        try:os.replace(temp,path);return
        except PermissionError:
            if retry==44:raise
            time.sleep(min(.05,.003*(retry+1)))

def work(path):
    spec=json.loads((path/"request.json").read_text(encoding="utf8"))
    kind=spec["kind"]
    last=0
    def event(case,total,i,stats):
        nonlocal last
        if time.monotonic()-last<.12 and i and i%10:return
        last=time.monotonic()
        write_json(path/"progress.json",dict(case=case,cases=total,iteration=i,metrics=stats))
    if kind=="solve":
        m=Project(spec["model"])
        initial=None
        if "initial" in spec:
            from .result import Result
            import re
            parent=spec["initial"]["id"]
            if not re.fullmatch(r"[a-f0-9]{32}",parent):raise ValueError("Invalid initial result ID")
            case=spec["initial"].get("case")
            initial=Result.load(path.parent/parent/("result.h5" if case is None else f"case-{int(case)}.h5"))
        checkpoint=None if m.model.parameters.wave_response=="nonlinear" else path/"checkpoint.npz"
        r=m.solve(progress=lambda i,v:event(0,1,i,v),checkpoint=checkpoint,
                  resume=spec.get("resume",False),initial=initial)
        if initial:r.metadata["initial_job"]=spec["initial"]
        r.export(path/"result.h5")
        write_json(path/"summary.json",r.summary())
    elif kind=="refinement":
        from .refinement import Refinement,solve
        study=Refinement.model_validate(spec["study"])
        def track(i,v):event(v["refinement_level"],study.levels,i,v)
        r=solve(study,progress=track,store=lambda i,r:r.export(path/f"case-{i}.h5"))
        r.export(path/"result.h5")
        write_json(path/"summary.json",r.summary())
    elif kind=="swarm":
        from .swarm import SwarmStudy
        write_json(path/"summary.json",SwarmStudy.model_validate(spec["study"]).report())
    elif kind=="mixture":
        from .mixtures import MixtureStudy
        options=MixtureStudy.model_validate(spec["study"])
        origin=spec.get("source")
        case=spec.get("case")
        if origin is None:
            model=Project(spec["model"])
        else:
            import re
            from .result import Result
            if not re.fullmatch(r"[a-f0-9]{32}",origin):raise ValueError("Invalid result ID")
            source=path.parent/origin/("result.h5" if case is None else f"case-{int(case)}.h5")
            model=Project(Result.load(source).model)
        report=options.run(model)
        write_json(path/"summary.json",dict(kind=kind,source=origin,case=case,report=report,
                                            settings=options.model_dump(mode="json")))
    elif kind=="wave_sensitivity":
        from .wave_study import WaveSensitivity
        options=WaveSensitivity.model_validate(spec["study"])
        origin=spec.get("source")
        case=spec.get("case")
        if origin is None:
            project=Project(spec["model"])
        else:
            import re
            from .result import Result
            if not re.fullmatch(r"[a-f0-9]{32}",origin):raise ValueError("Invalid result ID")
            source=path.parent/origin/("result.h5" if case is None else f"case-{int(case)}.h5")
            project=Project(Result.load(source).model)
        total=len(options.references)*len(options.closures)*(1+options.coupled)*(1+options.verify_grid)
        steps=iter(range(total))
        report=project.wave_sensitivity(progress=lambda row:event(next(steps),total,0,{"levels":row["levels"]}),
                                       **options.model_dump())
        write_json(path/"summary.json",dict(kind=kind,source=origin,case=case,report=report))
    elif kind in ("spectrum","edge","launchers","wave","nonlinear_layer","arn_screen","pulse",
                  "axis_harmonics","vibration_tail"):
        import re
        from .result import Result
        from .spectra import Spectrum,scan
        origin=spec["source"]
        if not re.fullmatch(r"[a-f0-9]{32}",origin):raise ValueError("Invalid result ID")
        case=spec.get("case")
        source=path.parent/origin/("result.h5" if case is None else f"case-{int(case)}.h5")
        r=Result.load(source)
        if kind=="pulse":
            from .pulse import Pulse
            from .config import changed
            options=Pulse.model_validate(spec["study"])
            limit=spec.get("node_limit",500000)
            if len(r.mesh.points)>limit:
                raise ValueError("Source mesh exceeds node limit")
            # A zero-power final time slice uses a dormant linear carrier.
            # Restore the driven model when continuing that pulse.
            settings=dict(max_nodes=min(limit,r.model.mesh.max_nodes))
            previous=r.metadata.get("pulse",{})
            if previous.get("wave_response") in ("nonlinear","maxwell"):
                settings.update(wave_response=previous["wave_response"],wave_harmonics=previous["wave_harmonics"],
                                microwave_power=options.power_on)
            if options.bias_modulated and (r.model.parameters.bias_mode=="power" or
                    previous.get("bias_mode")=="power" or
                    (previous.get("settings") or {}).get("bias_power_on") is not None):
                settings.update(bias_mode="power",bias_power=options.bias_power_on)
            model=changed(r.model,settings)
            total=options.nominal_steps()
            out=Project(model).solve_pulsed(initial=r,progress=lambda i,v:event(0,1,i,dict(v,pulse_steps=total)),
                                            **options.model_dump())
            out.metadata["initial_job"]=origin
            out.export(path/"result.h5")
            write_json(path/"summary.json",out.summary())
            return
        if kind in ("nonlinear_layer","arn_screen","axis_harmonics","vibration_tail"):
            if len(r.mesh.points)>spec.get("node_limit",500000):
                raise ValueError("Source mesh exceeds node limit")
            if kind=="axis_harmonics":
                report=r.nonlinear_swp(**spec["study"])
            elif kind=="vibration_tail":
                report=r.vibration_tail(**spec["study"])
            elif kind=="arn_screen":
                report=r.screen_arn(spec["study"])
            else:
                report=r.nonlinear_response(**spec["study"])
            write_json(path/"summary.json",dict(kind=kind,source=origin,case=case,report=report))
            return
        if kind=="wave":
            from .spectra import WaveStudy
            options=WaveStudy.model_validate(spec["study"])
            solved=r.wave_solution(**options.model_dump(exclude_none=True))
            solved.metadata["frozen_wave"].update(job_id=origin,case=case)
            solved.export(path/"result.h5")
            write_json(path/"summary.json",solved.summary())
            return
        if kind=="launchers":
            options=dict(spec["study"])
            def additional(load):
                key=load["id"]
                if not re.fullmatch(r"[a-f0-9]{32}",key):raise ValueError("Invalid additional result ID")
                i=load.get("case")
                return Result.load(path.parent/key/("result.h5" if i is None else f"case-{int(i)}.h5"))
            others=list(map(additional,options.pop("additional",[])))
            def update(i,v):
                event(i,options["generations"],v["evaluations"],dict(objective=v["best"]["cost"]))
            data=r.screen_launchers(others,progress=update,**options)|dict(kind="launchers",id=path.name,additional=spec["study"]["additional"])
        elif kind=="edge":
            e=r.edge_sheath(progress=lambda j,n,v:event(j,n,0,v),**spec["study"])
            e.export(path/"edge.h5")
            if e.history:e.export(path/"edge.csv")
            header=dict(kind="edge",source=origin,case=case,id=path.name)
            write_json(path/"edge.json",e.summary()|header)
            data=e.summary(False)|header
        else:
            data=scan(r,Spectrum.model_validate(spec["study"]),lambda j,n,v:event(j-1,n,0,v))
        write_json(path/"summary.json",data|{"source":origin,"case":case})
    elif kind=="mesh":
        mesh=Project(spec["model"]).mesh()
        write_json(path/"summary.json",mesh.json())
    elif kind in ("sweep","optimization"):
        study=(Sweep if kind=="sweep" else Optimization).model_validate(spec["study"])
        def store(i,r):
            r.export(path/f"case-{i}.h5")
        report=execute(study,notify=event,store=store,finalize=lambda i,meta,info:finalize_case(path,i,meta,info))
        write_json(path/"manifest.json",manifest(report))
        write_json(path/"summary.json",report)
    else:raise ValueError("Unknown job")
if __name__=="__main__":
    try:work(Path(sys.argv[1]))
    except Exception as exc:
        write_json(Path(sys.argv[1])/"error.json",{"type":type(exc).__name__,"message":str(exc)[:1500]})
        raise
