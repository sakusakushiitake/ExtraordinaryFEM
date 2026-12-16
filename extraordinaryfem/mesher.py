"""Separate Gmsh process. No user-provided script or Gmsh expressions are evaluated."""
import sys
import json
import numpy as np
import gmsh

def generate(plan):
    coords,edges,loops,tags,settings=plan
    h=settings["size"];local=h*settings["wall_factor"]
    gmsh.initialize(["efem","-nopopup","-noenv"],readConfigFiles=False)
    try:
        gmsh.option.setNumber("General.Terminal",0)
        gmsh.option.setNumber("General.NumThreads",1)
        gmsh.option.setNumber("Mesh.Algorithm",5)
        gmsh.option.setNumber("Mesh.RandomSeed",1)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary",0)
        gmsh.option.setNumber("Mesh.MeshSizeMax",h)
        gmsh.model.add("rz")
        g=gmsh.model.geo
        for i,(r,z) in enumerate(coords,1):g.addPoint(r,z,0,h,i)
        for i,(a,b) in enumerate(edges,1):g.addLine(a,b,i)
        surfaces=[]
        for mat,rings in loops:
            surfaces.append((mat,g.addPlaneSurface([g.addCurveLoop(ring) for ring in rings])))
        g.synchronize()
        field=gmsh.model.mesh.field
        fields=[]
        wall=[int(i) for i,tag in tags.items() if tag in (2,6,7,8,10,12)]
        if wall and local<h:
            dist=field.add("Distance")
            field.setNumbers(dist,"CurvesList",wall)
            field.setNumber(dist,"Sampling",max(50,min(1200,int(.5/local))))
            th=field.add("Threshold")
            for name,val in [("InField",dist),("SizeMin",local),("SizeMax",h),("DistMin",local),("DistMax",2.5*h)]:
                field.setNumber(th,name,val)
            fields.append(th)
        for code,name in [(2,"wafer_spacing"),(6,"interface_spacing")]:
            spacing=settings[name]
            target=[int(i) for i,tag in tags.items() if tag==code or (code==2 and tag==12)]
            if spacing and target:
                if spacing<1e-6:raise ValueError("Requested interface spacing below 1 µm")
                dist=field.add("Distance")
                field.setNumbers(dist,"CurvesList",target)
                field.setNumber(dist,"Sampling",max(50,min(6000,int(.5/spacing))))
                th=field.add("Threshold")
                for key,val in [("InField",dist),("SizeMin",spacing),("SizeMax",h),("DistMin",spacing),("DistMax",3*h)]:
                    field.setNumber(th,key,val)
                fields.append(th)
        cost=0.
        for x,y,radius,small in settings["refine"]:
            cost+=4*(radius/small)**2
            if cost>settings["max_nodes"]*2:raise ValueError("Refinement exceeds node budget")
            ball=field.add("Ball")
            for name,val in [("XCenter",x),("YCenter",y),("VIn",small),("VOut",h),("Radius",radius),("Thickness",h)]:
                field.setNumber(ball,name,val)
            fields.append(ball)
        if fields:
            minimum=field.add("Min")
            field.setNumbers(minimum,"FieldsList",fields)
            field.setAsBackgroundMesh(minimum)
        gmsh.model.mesh.generate(2)
        ids,xyz,_=gmsh.model.mesh.getNodes()
        if len(ids)>settings["max_nodes"]:raise ValueError("Mesh node budget exceeded")
        idx=np.full(int(ids.max())+1,-1,dtype=np.int32)
        idx[ids]=np.arange(len(ids))
        tri=[];mat=[];bd=[]
        for reg,f in surfaces:
            blocks=gmsh.model.mesh.getElementsByType(2,f)[1].reshape(-1,3)
            tri.append(idx[blocks]);mat.extend([reg]*len(blocks))
        for key,tag in tags.items():
            line=gmsh.model.mesh.getElementsByType(1,int(key))[1].reshape(-1,2)
            bd.append(np.column_stack([idx[line],np.full(len(line),tag,dtype=np.int32)]))
        return dict(points=xyz.reshape(-1,3)[:,:2],triangles=np.vstack(tri),material=np.array(mat,np.int32),boundary=np.vstack(bd))
    finally:gmsh.finalize()

if __name__=="__main__":
    np.savez(sys.argv[1],**generate(json.load(sys.stdin)))
