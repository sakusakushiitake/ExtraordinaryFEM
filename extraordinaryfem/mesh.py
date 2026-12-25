from __future__ import annotations
from dataclasses import dataclass
from functools import cached_property, lru_cache
import hashlib
import json
import os
from pathlib import Path
from .primitives import PACKAGE_DIR
import subprocess
import sys
import tempfile
import numpy as np
from .geometry import topology

@dataclass
class Mesh:
    points: np.ndarray
    triangles: np.ndarray
    material: np.ndarray
    boundary: np.ndarray

    @cached_property
    def kernel(self):
        from . import _core
        return _core.Mesh(self.points,self.triangles,self.material,self.boundary)
    @cached_property
    def digest(self):
        return hashlib.sha256(b"".join(x.tobytes() for x in self.arrays().values())).hexdigest()
    @cached_property
    def spatial_index(self):
        import shapely
        return shapely.STRtree(shapely.polygons(self.points[self.triangles]))

    def locate(self,coords,material=None):
        """Find actual mesh elements, including holes and non-Delaunay interfaces."""
        import shapely
        xy=np.asarray(coords,dtype=float)
        if xy.ndim!=2 or xy.shape[1]!=2 or not np.isfinite(xy).all():
            raise ValueError("Expected finite r,z coordinates in metres")
        # Query a tiny tolerance neighborhood to include boundary coordinates
        # that differ by roundoff from the precision grid used to build the CAD.
        idx,cells=self.spatial_index.query(shapely.points(xy),predicate="dwithin",distance=1e-11)
        if material is not None:
            mask=self.material[cells]==material
            idx=idx[mask]
            cells=cells[mask]
        owners=np.full(len(xy),-1,np.int32)
        # Gas side wins a material tie unless explicitly overridden.
        order=np.lexsort((cells,self.material[cells],idx))
        _,first=np.unique(idx[order],return_index=True)
        pick=order[first]
        owners[idx[pick]]=cells[pick]
        found=owners>=0
        a,b,c=self.points[self.triangles[owners[found]]].transpose(1,0,2)
        w=np.zeros((len(xy),3))
        w[found,1:]=np.linalg.solve(np.stack((b-a,c-a),axis=-1),(xy[found]-a)[...,None])[...,0]
        w[found,0]=1.-w[found,1:].sum(axis=1)
        w=np.clip(w,0.,1.)
        w[found]/=w[found].sum(axis=1)[:,None]
        return owners,w
    def arrays(self):
        return {k:getattr(self,k) for k in ("points","triangles","material","boundary")}
    @cached_property
    def quality(self):
        pts=self.points[self.triangles]
        a,b,c=(pts[:,i,:]-pts[:,(i+1)%3,:] for i in range(3))
        det=a[:,0]*b[:,1]-a[:,1]*b[:,0]
        sides=np.stack([np.sum(x*x,axis=1) for x in (a,b,c)],axis=1)
        q=2*np.sqrt(3)*det/sides.sum(axis=1)
        if not (q.min()>1e-6):raise ValueError("Inverted or degenerate triangles")
        volume=np.pi*det*np.mean(pts[:,:,0],axis=1)
        return dict(nodes=len(self.points),elements=len(pts),quality_min=float(q.min()),quality_mean=float(q.mean()),
                    min_edge=float(np.sqrt(sides.min())),max_edge=float(np.sqrt(sides.max())),
                    gas_volume=float(volume[self.material==0].sum()))
    def json(self):
        return {k:v.tolist() for k,v in self.arrays().items()}|{"quality":self.quality,"hash":self.digest}

@lru_cache(maxsize=4)
def _build(payload):
    from .mapped import orthogonal,generate
    plan=json.loads(payload)
    setting=plan[-1]
    method=setting["generator"]
    if method=="mapped" or (method=="auto" and orthogonal(*plan[:2]) and not setting["refine"]):
        return checked(Mesh(**generate(*plan)))
    if setting["radial_bands"] or setting["axial_bands"]:
        raise ValueError("Directional refinement bands require a rectangular mapped mesh")
    with tempfile.TemporaryDirectory(prefix="efem-") as tmp:
        output=Path(tmp)/"mesh.npz"
        options={"creationflags":subprocess.CREATE_NO_WINDOW} if os.name=="nt" else {}
        run=subprocess.run([sys.executable,"-X","utf8",str(PACKAGE_DIR/"mesher.py"),str(output)],
                           input=payload,capture_output=True,timeout=100,**options)
        if run.returncode:
            raise ValueError("Gmsh: "+run.stderr.decode("utf8","replace")[-800:])
        with np.load(output,allow_pickle=False) as data:
            m=Mesh(**data)
        return checked(m)

def checked(m):
    _=m.quality
    for a in m.arrays().values():a.flags.writeable=False
    return m

def build(model):
    payload=(*topology(model),model.mesh.model_dump())
    return _build(json.dumps(payload,separators=(",",":")).encode())
