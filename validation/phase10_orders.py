"""Frozen Kang ICP tests of P1 and P2 on identical transport grids."""
import argparse
from io import StringIO
import json
from pathlib import Path
import subprocess

import numpy as np

from extraordinaryfem import Result
from validation.phase4b_em_p2 import GXX, CORE_INC, EIGEN_INC, _tool_env


def build(folder):
    folder.mkdir(parents=True,exist_ok=True)
    tool=folder/"te.exe"
    src=Path(__file__).with_name("phase10_te.cpp")
    subprocess.run([str(GXX),"-O3","-std=c++20","-Wall","-Wextra",f"-I{CORE_INC}",f"-I{EIGEN_INC}",
                    str(src),"-o",str(tool)],check=True,env=_tool_env(folder))
    return tool


def split(points,triangles,boundary):
    """Uniformly subdivide all cells and keep the midpoint prolongation."""
    n=len(points)
    edges=np.vstack((triangles[:,[0,1]],triangles[:,[1,2]],triangles[:,[2,0]],boundary[:,:2]))
    pairs,inverse=np.unique(np.sort(edges,axis=1),axis=0,return_inverse=True)
    inverse=inverse.ravel()+n
    a,b,c=triangles.T
    ab,bc,ca=inverse[:3*len(a)].reshape(3,-1)
    cells=np.stack([np.array(rows).T for rows in
                    ((a,ab,ca),(ab,b,bc),(ca,bc,c),(ab,bc,ca))],axis=1).reshape(-1,3)
    l,r,tags=boundary.T
    mid=inverse[3*len(a):]
    facets=np.vstack([np.c_[l,mid,tags],np.c_[mid,r,tags]])
    return np.vstack([points,points[pairs].mean(axis=1)]),cells,facets,pairs


def restrict(load,pairs):
    """Apply P^T to extensive watts. Constants prolong exactly."""
    n=len(load)-len(pairs)
    old=load[:n].copy()
    for j in (0,1):
        np.add.at(old,pairs[:,j],.5*load[n:])
    return old


def l2(x,y,vol):
    return float(np.sqrt(((x-y)**2)@vol/((y*y)@vol)))


def run_one(tool, source, depth):
    cfg=source.model.native()
    if (cfg["discharge"]!=2 or cfg["icp_plane"]!=0 or cfg["wall_sigma"] or cfg["coil_resistance"]
            or cfg["matching_resistance"] or cfg.get("nonlocal_broadening") or
            not source.assessment["numerical_converged"] or not source.assessment["conservation_passed"]):
        raise ValueError("Require a balanced ICP at the input plane with PEC walls and no circuit loss")
    m=source.mesh
    x,tri,bd=m.points,m.triangles,m.boundary.copy()
    tags=bd[:,2]
    bd[:,2]=np.where(tags==1,1,np.where(np.isin(tags,[6,9,12,13]),0,2))
    ids=m.kernel.gas_nodes
    vol=np.asarray(m.kernel.volumes)
    material=m.material
    w=2*np.pi*cfg["frequency"]
    sigma=np.zeros(len(x),dtype=complex)
    ne,nu,inertia=(source.nodes[k][ids] for k in ("ne","nu_ac","ac_inertia"))
    sigma[ids]=ne*1.602176634e-19**2/9.1093837139e-31/(nu+1j*w*inertia)
    conductivity=sigma[tri].mean(axis=1)
    conductivity[material!=0]=0.
    media=[a.numeric() for a in source.model.materials]
    maps,rows,heat=[],[],[]
    for level in range(depth+1):
        text=StringIO()
        print(len(x),len(tri),len(bd),len(media),w,cfg["power"],file=text)
        np.savetxt(text,media)
        np.savetxt(text,x)
        np.savetxt(text,np.c_[tri,material],fmt="%d")
        np.savetxt(text,bd,fmt="%d")
        np.savetxt(text,np.c_[conductivity.real,conductivity.imag])
        proc=subprocess.run([str(tool)],env=_tool_env(tool.parent),check=True,text=True,
                            input=text.getvalue(),stdout=subprocess.PIPE)
        if len(proc.stdout.splitlines())!=2:
            raise RuntimeError("Expected both FE orders")
        for order,line in enumerate(proc.stdout.splitlines(),1):
            a=np.fromstring(line,sep=" ")
            if len(a)!=8+len(x) or not np.isfinite(a).all():
                raise ValueError("Invalid TE output")
            dofs,nnz,ms,factor,residual,balance,coil,absorbed=a[:8]
            load=a[8:]
            for pairs in reversed(maps):load=restrict(load,pairs)
            transfer=abs(load[ids].sum()/absorbed-1.)
            if max(residual,balance,transfer)>1.e-7:
                raise ArithmeticError("Linear, energy or transfer error")
            heat.append(load[ids]/vol)
            rows.append(dict(order=order,level=level,dofs=int(dofs),nnz=int(nnz),solve_ms=ms,
                             factor_ms=factor,linear_residual=residual,balance=balance,transfer=transfer,
                             scale=coil,absorbed=absorbed))
        if level < depth:
            x,tri,bd,pairs=split(x,tri,bd)
            maps.append(pairs)
            material=np.repeat(material,4)
            conductivity=np.repeat(conductivity,4)
    for j,row in enumerate(rows):
        row.update(heat_L2=l2(heat[j],heat[-1],vol),coil_change=row["scale"]/rows[-1]["scale"]-1.)
    return dict(rows=rows,nodes=len(m.points),mesh=m.digest,solution_id=source.solution_id(),
                native_heat_L2=l2(heat[0],source.nodes["q_mw"][ids],vol),
                native_coil_change=rows[0]["scale"]/source.stats["coil_scale"]-1.,
                seconds_maxwell=source.stats["seconds_maxwell"],solve_s=source.metadata["solve_seconds"])


def run(root, skip_build=False):
    folder=(root/"fields").resolve()
    tool=(folder/"te.exe") if skip_build else build(folder)
    records=[]
    for level in range(3):
        for pressure in (100,150,200):
            key=f"p{pressure}-L{level}"
            source=Result.load(root/"argon"/(key+"-newton.h5"))
            data=run_one(tool,source,2 if level==0 else 1)
            data.update(case=key,pressure_mTorr=pressure,size_m=source.model.mesh.size)
            print(key,data["native_heat_L2"],data["native_coil_change"],[v["heat_L2"] for v in data["rows"]],flush=True)
            records.append(data)
            (folder/"orders.json").write_text(json.dumps(dict(schema="argon-frozen-te-v1",cases=records,
                experimentally_validated=False,recommendation_eligible=False),indent=2,allow_nan=False),encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--skip-build",action="store_true")
    args=p.parse_args()
    run(args.root,args.skip_build)
