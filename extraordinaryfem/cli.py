import argparse
import json
import os
from pathlib import Path
import sys
from .project import Project, TEMPLATES,capabilities
from .result import Result, numerically_acceptable

def emit(data,stream=None):
    print(json.dumps(data,ensure_ascii=False,allow_nan=False),file=stream or sys.stdout,flush=True)

def physics_parser(cmd):
    """efem physics <action>: portable collision datasets, pins and citations."""
    root=cmd.add_parser("physics",help="Physics database: datasets, revisions and citations")
    sub=root.add_subparsers(dest="physics_action",required=True)
    p=sub.add_parser("list",help="List dataset revisions")
    p.add_argument("--category");p.add_argument("--target");p.add_argument("--all",action="store_true",help="Include archived revisions")
    p=sub.add_parser("show",help="Full manifest of one revision");p.add_argument("key")
    p=sub.add_parser("inspect",help="Draft manifest and ambiguities of an LXCat file")
    p.add_argument("file");p.add_argument("--target");p.add_argument("--rotation",metavar="FILE")
    def revision(p):
        for name in ("version","source","license"):p.add_argument("--"+name,required=True)
        p.add_argument("--doi");p.add_argument("--rotation",metavar="FILE");p.add_argument("--notes")
        p.add_argument("--bindings",help="Confirmed semantic bindings: JSON text or a JSON file")
        p.add_argument("--effective-policy",choices=["reject","raise_total"],default="reject")
        p.add_argument("--allow-incomplete",action="store_true")
    p=sub.add_parser("add",help="Register a new immutable revision")
    p.add_argument("file");p.add_argument("--id",required=True);p.add_argument("--target");revision(p)
    p=sub.add_parser("replace",help="Register a new version of an existing dataset")
    p.add_argument("old_key");p.add_argument("file");revision(p)
    p=sub.add_parser("remove",help="Archive a user revision (--purge deletes it)")
    p.add_argument("key");p.add_argument("--purge",action="store_true");p.add_argument("--force",action="store_true")
    p=sub.add_parser("restore",help="Restore an archived revision");p.add_argument("key")
    p=sub.add_parser("citations",help="Provenance citations of a model, a result or the whole catalog")
    g=p.add_mutually_exclusive_group()
    g.add_argument("--model",help="Template name or project JSON");g.add_argument("--result",help="Result .h5")
    p.add_argument("--format",choices=["json","markdown","bibtex"],default="json");p.add_argument("-o","--output")

def physics(args):
    from . import physics_tools as pt
    from .physics_db import PhysicsDB, inspect_lxcat
    db=PhysicsDB()
    a=args.physics_action
    if a=="list":emit(pt.listing(db,category=args.category,target=args.target,include_archived=args.all))
    elif a=="show":emit(pt.detail(db.get(args.key)))
    elif a=="inspect":
        rot=Path(args.rotation).read_bytes() if args.rotation else None
        emit(inspect_lxcat(Path(args.file).read_bytes(),target=args.target,rotation_file_or_bytes=rot,
                           filename=pt.safe_name(Path(args.file).name),
                           rotation_filename=pt.safe_name(Path(args.rotation).name,"rotation.txt") if args.rotation else None))
    elif a in ("add","replace"):
        rot=Path(args.rotation).read_bytes() if args.rotation else None
        rev,diff=pt.register(db,Path(args.file).read_bytes(),dataset_id=getattr(args,"id",None),version=args.version,
            source=args.source,license_name=args.license,target=getattr(args,"target",None),filename=Path(args.file).name,
            rotation=rot,rotation_filename=Path(args.rotation).name if args.rotation else None,doi=args.doi,
            bindings=args.bindings,effective_policy=args.effective_policy,allow_incomplete=args.allow_incomplete,
            notes=args.notes,old_key=getattr(args,"old_key",None))
        emit({"revision":pt.summary(rev),"diff":diff} if a=="replace" else pt.summary(rev))
    elif a=="remove":
        db.remove(args.key,purge=args.purge,force=args.force)
        emit({"key":args.key,"archived":not args.purge,"purged":args.purge})
    elif a=="restore":emit(pt.summary(db.restore(args.key)))
    elif a=="citations":
        if args.result:target=Result.load(args.result)
        elif args.model:target=Project.from_template(args.model) if args.model in TEMPLATES else Project.load(args.model)
        else:target=None
        out=pt.citations(target,args.format,db)
        if args.output:
            Path(args.output).write_text(out["content"],encoding="utf8")
            emit({"file":args.output,"format":args.format,"sources":len(out["provenance"]["sources"]),
                  "physics_digest":out["provenance"]["physics_digest"],
                  "bibliographic_digest":out["provenance"]["bibliographic_digest"]})
        else:
            sys.stdout.write(out["content"]+"\n");sys.stdout.flush()
    return 0

def main(argv=None):
    argv=sys.argv[1:] if argv is None else list(argv)
    if argv[:1]==["mcp"]:
        # Model Context Protocol server on stdio. It owns stdout for JSON-RPC frames.
        from .mcp_server import main as mcp
        return mcp(argv[1:])
    parser=argparse.ArgumentParser(prog="efem",description="ExtraordinaryFEM | axisymmetric discharge workbench")
    cmd=parser.add_subparsers(dest="action",required=True)
    cmd.add_parser("capabilities")
    agent = cmd.add_parser("agent", help="Run a bounded JSON experiment without a server")
    agent.add_argument("plan", nargs="?", help="Experiment plan JSON")
    agent.add_argument("--schema", action="store_true", help="Print the plan JSON Schema")
    agent.add_argument("--root", default="runs/agent", help="Parent directory for new experiments")
    cmd.add_parser("mcp",add_help=False,help="Model Context Protocol (MCP) stdio server for AI agents; see 'efem mcp --help'")
    t=cmd.add_parser("new");t.add_argument("template",choices=TEMPLATES);t.add_argument("file")
    for name in ["solve","mesh","validate","species","wave-sensitivity","rotation-compare","rotation-sweep"]:
        help_text="Run a uniform reversible-rotation SWP sweep (75 cold starts or a CSV)"
        p=cmd.add_parser(name,**({"help":help_text} if name=="rotation-sweep" else {}));p.add_argument("file",help="Template name or JSON path")
        p.add_argument("--set",action="append",default=[],metavar="KEY=VALUE")
        if name not in ("validate","species"):p.add_argument("-o","--output",default="result.h5" if name=="solve" else name+".json")
        if name in ("rotation-compare","rotation-sweep"):
            p.add_argument("--progress",action="store_true",help="Write progress to stderr")
            p.add_argument("--csv",metavar="FILE",help="Also write a CSV with per-case diagnostics")
            p.add_argument("--conditions",metavar="CSV",help="Columns gas, pressure_Pa, power_W. "+
                           ("One reversible cold start per line. Default: 75 cases." if name=="rotation-sweep"
                            else "Two cold starts per line."))
            if name=="rotation-sweep":
                p.add_argument("--save-dir",help="New directory for per-case HDF5 files")
        if name=="wave-sensitivity":
            p.add_argument("--levels",type=int,default=1)
            p.add_argument("--frozen-only",action="store_true")
            p.add_argument("--closures",nargs="+")
            p.add_argument("--references",nargs="+",choices=["incident","absorbed"])
        if name=="solve":
            p.add_argument("--initial",help="Continue from a converged coupled result .h5")
            p.add_argument("--checkpoint");p.add_argument("--resume",action="store_true");p.add_argument("--progress",action="store_true")
    p=cmd.add_parser("mixture",help="Electron swarm, prescribed TM load, helium balance or 0D ammonia kinetics")
    p.add_argument("settings",help="MixtureStudy JSON")
    p.add_argument("--project",default="swp_50ohm",help="Template or model JSON for the TM geometry")
    p.add_argument("--set",action="append",default=[],metavar="KEY=VALUE")
    p.add_argument("--data-dir",help="Local folder of pinned external cross sections")
    p.add_argument("-o","--output",default="mixture.json")
    p=cmd.add_parser("pulse",help="Transient microwave envelope from a template or model")
    p.add_argument("file")
    p.add_argument("--settings",required=True,help="Pulse inputs in JSON")
    p.add_argument("--initial",help="Start from a converged SWP result")
    p.add_argument("--set",action="append",default=[],metavar="KEY=VALUE")
    p.add_argument("--save-dir",help="New directory for a snapshot of every accepted time step")
    p.add_argument("-o","--output",default="pulse.h5")
    p=cmd.add_parser("swarm",help="Homogeneous electron swarm study from JSON")
    p.add_argument("file");p.add_argument("-o","--output",default="swarm.json")
    p=cmd.add_parser("wave",help="Reconstruct the fine TM field at fixed plasma load")
    p.add_argument("file")
    p.add_argument("--levels",type=int,default=0,help="Further levels after reconstruction")
    p.add_argument("--pressure-levels",type=int,default=0,help="Prioritize unresolved longitudinal waves on the last N levels")
    p.add_argument("--wave-pressure",type=float)
    p.add_argument("--pressure-poles",type=int)
    p.add_argument("--max-nodes",type=int)
    p.add_argument("-o","--output",default="wave.h5")
    p=cmd.add_parser("launchers",help="Optimize coaxial feed geometry over frozen SWP loads")
    p.add_argument("file",nargs="+",help="Converged .h5 loads with the same gas domain")
    p.add_argument("--settings",help="LauncherOptions JSON")
    p.add_argument("--project",help="Write a coupled project for the highest-ranked design")
    p.add_argument("--progress",action="store_true")
    p.add_argument("-o","--output",default="launchers.json")
    p=cmd.add_parser("edge",help="Resolve the RF sheath above a wafer and a coplanar guard")
    p.add_argument("file",help="Converged .h5 with a periodic ion sheath")
    p.add_argument("--settings",help="EdgeStudy JSON")
    p.add_argument("--samples",type=int,help="Trajectories per species (0 for fields only)")
    p.add_argument("--phases",type=int)
    p.add_argument("-o","--output",default="edge.h5")
    for action in ("nonlinear-layer","arn-screen","axis-harmonics","vibration-tail"):
        p=cmd.add_parser(action,help="Local sensitivity from a completed HDF5 result")
        p.add_argument("file",help="Source .h5")
        p.add_argument("--settings",help="Diagnostic settings in JSON")
        p.add_argument("-o","--output",default=action+".json")
    p=cmd.add_parser("spectrum");p.add_argument("file")
    p.add_argument("frequencies",nargs="+",help="Frequency values with optional units, e.g. 915MHz")
    p.add_argument("--retune",action="store_true")
    p=cmd.add_parser("feed-scan");p.add_argument("file");p.add_argument("settings",help="JSON with fractions, phases in degrees, coherent, power and matching")
    p=cmd.add_parser("match");p.add_argument("file")
    p.add_argument("--forward-limit",type=float,default=2.)
    p.add_argument("--reflection-limit",type=float,default=.95)
    p.add_argument("-o","--output",help="Save a new project with the proposed fixed tuner")
    t=cmd.add_parser("export");t.add_argument("file");t.add_argument("output")
    t=cmd.add_parser("refine");t.add_argument("file");t.add_argument("-o","--output",default="refined.h5")
    t.add_argument("--levels",type=int,default=4);t.add_argument("--tolerance",type=float,default=.02)
    t.add_argument("--ratio",type=float,default=1.45);t.add_argument("--metric",action="append",default=[])
    t.add_argument("--strategy",choices=["local","global"],default="local")
    for name in ("sweep","optimize"):
        p=cmd.add_parser(name);p.add_argument("file");p.add_argument("-o","--output",default="study")
    for name in ["gui","serve"]:
        p=cmd.add_parser(name);p.add_argument("--port",type=int,default=0 if name=="gui" else 8094)
        p.add_argument("--home",default=os.getenv("EFEM_HOME","runs"));p.add_argument("--browser",action="store_true")
        p.add_argument("--workers",type=int,choices=range(1,max(9,(os.cpu_count() or 8)+1)),default=1)
        p.add_argument("--memory-mb",type=int,default=8192);p.add_argument("--timeout",type=int,default=3600)
    p=cmd.add_parser("import-cross-sections");p.add_argument("file")
    for name in ("source","license-name","version"):p.add_argument("--"+name,required=True)
    physics_parser(cmd)
    args=parser.parse_args(argv)
    a=args.action
    try:
        if a=="physics":return physics(args)
        elif a=="capabilities":emit(capabilities())
        elif a=="agent":
            from .agent import Plan, run_plan
            if args.schema:
                emit(Plan.model_json_schema())
            elif args.plan:
                report = run_plan(Plan.model_validate_json(Path(args.plan).read_text(encoding="utf-8-sig")),
                                  root=args.root)
                emit(report)
                return 0 if report["ok"] else 3 if report["complete"] else 2
            else:
                raise ValueError("Specify a plan JSON path or --schema")
        elif a=="new":
            Project.from_template(args.template).save(args.file);emit({"file":args.file})
        elif a=="swarm":
            from .swarm import SwarmStudy
            report=SwarmStudy.model_validate_json(Path(args.file).read_text(encoding="utf-8-sig")).report()
            Path(args.output).write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf8")
            report.pop("series")
            emit(report|dict(file=args.output))
        elif a=="wave":
            from .spectra import WaveStudy
            spec=WaveStudy(additional_levels=args.levels,wave_pressure=args.wave_pressure,
                           pressure_poles=args.pressure_poles,max_nodes=args.max_nodes,wave_pressure_levels=args.pressure_levels)
            r=Result.load(args.file).verify().wave_solution(**spec.model_dump(exclude_none=True))
            r.export(args.output)
            emit(r.summary()|dict(file=args.output))
        elif a=="launchers":
            spec=json.loads(Path(args.settings).read_text(encoding="utf-8-sig")) if args.settings else {}
            base,*others=map(Result.load,args.file)
            def progress(i,v):emit(dict(generation=i,**v),sys.stderr)
            report=base.screen_launchers(others,progress=progress if args.progress else None,**spec)
            Path(args.output).write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf8")
            candidate=report["candidates"][0]
            if args.project:
                Project(base.model).set_parameters(**candidate["parameters"]).save(args.project)
            emit(dict(file=args.output,best=candidate,project=args.project,elapsed=report["elapsed_s"]))
        elif a=="edge":
            spec=json.loads(Path(args.settings).read_text(encoding="utf-8-sig")) if args.settings else {}
            for k in ("samples","phases"):
                if getattr(args,k) is not None:spec[k]=getattr(args,k)
            edge=Result.load(args.file).verify().edge_sheath(**spec)
            edge.export(args.output)
            report=edge.summary(False)
            report.pop("profiles")
            emit(report|{"file":args.output})
        elif a=="mixture":
            from .mixtures import MixtureStudy
            study=MixtureStudy.model_validate_json(Path(args.settings).read_text(encoding="utf-8-sig"))
            source=Project.from_template(args.project) if args.project in TEMPLATES else Project.load(args.project)
            for setting in args.set:
                key,value=setting.split("=",1)
                try:value=json.loads(value)
                except json.JSONDecodeError:pass
                source.set_parameters(**{key:value})
            report=study.run(source,data_dir=args.data_dir)
            Path(args.output).write_text(json.dumps(report,allow_nan=False,indent=2),encoding="utf8")
            emit(dict(output=args.output,mode=study.mode,converged=report.get("converged")))
            if not report.get("converged",True):return 3
        elif a in ("nonlinear-layer","arn-screen","axis-harmonics","vibration-tail"):
            result=Result.load(args.file).verify()
            options=json.loads(Path(args.settings).read_text(encoding="utf-8-sig")) if args.settings else {}
            if not isinstance(options,dict):raise ValueError("Expected a JSON object")
            if Path(args.output).resolve()==Path(args.file).resolve():
                raise ValueError("Choose a separate JSON output")
            if a=="arn-screen":data=result.screen_arn(options)
            elif a=="axis-harmonics":data=result.nonlinear_swp(**options)
            elif a=="vibration-tail":data=result.vibration_tail(**options)
            else:data=result.nonlinear_response(**options)
            Path(args.output).write_text(json.dumps(data,allow_nan=False,indent=2),encoding="utf8")
            passed=data.get("numerically_verified",data.get("transport_verified"))
            if a=="axis-harmonics" and passed is None:passed=data["nonlinear"]["converged"] and not data["nonlinear"]["warnings"]
            if a=="vibration-tail":passed=True
            emit(dict(output=args.output,numerical_checks=passed))
            if not passed:return 3
        elif a=="spectrum":
            emit(Result.load(args.file).verify().spectrum(args.frequencies,retune=args.retune))
        elif a=="feed-scan":
            from .microwave import FeedScan,MicrowaveResponse
            spec=FeedScan.model_validate_json(Path(args.settings).read_text(encoding="utf-8-sig"))
            mw=MicrowaveResponse.load(args.file)
            emit(mw.grid(spec)|{"best":mw.best_drive(spec.coherent,spec.matching,spec.rho)})
        elif a=="match":
            result=Result.load(args.file).verify()
            proposal=result.microwave.match(forward_limit=args.forward_limit,reflection_limit=args.reflection_limit)
            if args.output:
                Project(result.model).set_parameters(matching="fixed",matching_inner=proposal["matching_inner"],
                    matching_outer=proposal["matching_outer"]).save(args.output)
                proposal.update(file=args.output)
            emit(proposal)
        elif a=="export":
            Result.load(args.file).export(args.output);emit({"file":args.output})
        elif a=="refine":
            model=Project.from_template(args.file) if args.file in TEMPLATES else Project.load(args.file)
            r=model.solve_adaptive(levels=args.levels,tolerance=args.tolerance,ratio=args.ratio,
                                   strategy=args.strategy,metrics=args.metric)
            r.export(args.output);emit(r.summary())
            if not numerically_acceptable(r.assessment) or r.assessment["verification"]["mesh"]!="passed":return 3
        elif a in ("sweep","optimize"):
            from .studies import Optimization,Sweep,execute,manifest
            from .worker import finalize_case
            spec=(Sweep if a=="sweep" else Optimization).model_validate_json(Path(args.file).read_text(encoding="utf-8-sig"))
            target=Path(args.output);target.mkdir(exist_ok=True,parents=True)
            report=execute(spec,store=lambda i,r:r.export(target/f"case-{i}.h5"),
                           finalize=lambda i,meta,info:finalize_case(target,i,meta,info))
            (target/"manifest.json").write_text(json.dumps(manifest(report)),encoding="utf8")
            (target/"summary.json").write_text(json.dumps(report),encoding="utf8")
            emit(report)
            if not report["eligible_count"] or (a=="optimize" and report["best_index"] is None):return 3
        elif a in ("serve","gui"):
            from .api import serve
            serve(args.home,args.port,desktop=a=="gui" and not args.browser,browser=args.browser,
                  workers=args.workers,timeout=args.timeout,memory_mb=args.memory_mb)
        elif a=="import-cross-sections":
            from .chemistry import register
            emit({"chemistry":register(args.file,source=args.source,license_name=args.license_name,version=args.version)})
        else:
            model=Project.from_template(args.file) if args.file in TEMPLATES else Project.load(args.file)
            params={}
            for pair in args.set:
                k,val=pair.split("=",1)
                try:val=json.loads(val)
                except json.JSONDecodeError:pass
                params[k]=val
            model.set_parameters(**params)
            if a=="pulse":
                from .pulse import Pulse
                settings=Pulse.model_validate_json(Path(args.settings).read_text(encoding="utf-8-sig"))
                store=None
                if args.save_dir:
                    dest=Path(args.save_dir)
                    dest.mkdir(parents=True,exist_ok=False)
                    def store(i,t,result):
                        result.export(dest/f"frame-{i:05d}.h5")
                r=model.solve_pulsed(initial=Result.load(args.initial).verify() if args.initial else None,
                                     store=store,**settings.model_dump())
                r.export(args.output)
                emit(dict(output=args.output,pulse=r.metadata["pulse"],assessment=r.assessment))
                if settings.verify_timestep and not r.metadata["pulse"]["timestep_verified"]:return 3
            elif a=="validate":emit(model.validate())
            elif a=="species":emit(model.species_catalog())
            elif a in ("rotation-compare","rotation-sweep"):
                from .rotation import compare_conditions,write_comparison_csv
                single=a=="rotation-sweep"
                if single and params.get("n2_rotation","reversible")!="reversible":
                    raise ValueError("rotation-sweep always uses n2_rotation=reversible")
                target=Path(args.output)
                if args.csv and Path(args.csv).resolve()==target.resolve():
                    raise ValueError("Choose different files for JSON and CSV output")
                for path in [target]+([Path(args.csv)] if args.csv else []):
                    if path.exists():raise FileExistsError(f"Choose a new output file: {path}")
                    if single and args.save_dir and path.resolve()==Path(args.save_dir).resolve():
                        raise ValueError("Choose a directory separate from the report files")
                def done(i,n,row):
                    emit(dict(completed=i,total=n,id=row["id"],status=row["status"]),sys.stderr)
                if single:
                    report=model.reversible_sweep(args.conditions,save_dir=args.save_dir,
                                                  progress=done if args.progress else None)
                elif args.conditions:
                    report=compare_conditions(model,args.conditions,progress=done if args.progress else None)
                else:
                    def finished(name,row):
                        emit(dict(rotation=name,ok=row["ok"]),sys.stderr)
                    report=model.compare_rotation(progress=finished if args.progress else None)
                encoded=json.dumps(report,allow_nan=False,ensure_ascii=False,indent=2)
                target.parent.mkdir(parents=True,exist_ok=True)
                with target.open("x",encoding="utf8") as fp:
                    fp.write(encoded)
                if args.csv:
                    Path(args.csv).parent.mkdir(parents=True,exist_ok=True)
                    write_comparison_csv(report,args.csv)
                counts=report.get("counts") or {report["status"]:1}
                emit(dict(output=str(target),counts=counts,csv=args.csv))
                if any(counts.get(k) for k in ("neither","regressed","failed","error")):return 3
            elif a=="wave-sensitivity":
                opts={k:v for k in ("closures","references") if (v:=getattr(args,k))}
                report=model.wave_sensitivity(levels=args.levels,coupled=not args.frozen_only,**opts)
                Path(args.output).write_text(json.dumps(report,allow_nan=False,indent=2),encoding="utf8")
                emit(dict(output=args.output,rows=len(report["rows"]),error=report.get("error")))
                if "error" in report or any("error" in r or not r["converged"] or not r["conservation"]
                                            for r in report["rows"]):return 3
            elif a=="mesh":
                mesh=model.mesh()
                Path(args.output).write_text(json.dumps(mesh.json()),encoding="utf8")
                emit(mesh.quality)
            else:
                def progress(i,v):emit({"iteration":i,"metrics":v},sys.stderr)
                r=model.solve(progress=progress if args.progress else None,checkpoint=args.checkpoint,resume=args.resume,
                              initial=Result.load(args.initial).verify() if args.initial else None)
                r.export(args.output);emit(r.summary())
                if not r.assessment["converged"] or r.assessment["balances"]["passed"] is False:return 3
    except Exception as e:
        emit({"error":type(e).__name__,"message":str(e)},sys.stderr);return 2
    return 0

if __name__=="__main__":
    raise SystemExit(main())
