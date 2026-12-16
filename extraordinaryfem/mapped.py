"""Conformal, interface-aligned mesh for orthogonal revolved sections."""
from __future__ import annotations
import numpy as np
import shapely


def orthogonal(coords,edges):
    return all(coords[a-1][0]==coords[b-1][0] or coords[a-1][1]==coords[b-1][1] for a,b in edges)


def coordinates(anchors,walls,refinements,h,factor,limit):
    """Equidistribute the 1-D metric, ramping from each refinement at 0.28 m/m."""
    marks=sorted(set(anchors))
    constraints=[(p,0.,factor*h) for p in sorted(set(walls))]+sorted(refinements)
    out=[marks[0]]
    for left,right in zip(marks,marks[1:]):
        if (right-left)/h>limit:raise ValueError("Mapped mesh exceeds the node budget")
        # Resolve the metric breakpoints even when a band is far thinner
        # than the typical mesh spacing.
        knots=[left,right]
        for p,r,small in constraints:
            if small>=h:continue
            for sign in (-1,1):
                for d in (r,r+(h-small)/.28):
                    a=p+sign*d
                    if left<a<right:knots.append(a)
        boundaries=np.unique(knots)
        x=np.unique(np.linspace(boundaries[:-1],boundaries[1:],20,axis=1).ravel())
        size=np.full_like(x,h,dtype=float)
        for p,r,small in constraints:
            size=np.minimum(size,small+.28*np.maximum(0.,np.abs(x-p)-r))
        # Avoid a poor first cell near a very sharp size transition.
        s=np.r_[0.,np.cumsum(.5*(1/size[:-1]+1/size[1:])*np.diff(x))]
        n=max(1,int(np.ceil(s[-1]-1e-9)))
        if len(out)+n>limit:raise ValueError("Mapped mesh exceeds the node budget")
        y=np.interp(np.linspace(0.,s[-1],n+1),s,x)
        out.extend(y[1:])
    return np.array(out)


def generate(coords,edges,loops,tags,settings):
    if not orthogonal(coords,edges):raise ValueError("Mapped meshes require horizontal and vertical segments")
    limit=settings["max_nodes"]
    pts=np.asarray(coords)
    ids=np.array(edges)-1
    lengths=[]
    for axis in (0,1):
        walls=[]
        bands=set()
        for index,tag in tags.items():
            a,b=ids[int(index)-1]
            if pts[a,axis]!=pts[b,axis]:continue
            if tag in (2,6,7,8,10,12) or (tag==3 and pts[a,axis]==pts[:,axis].max()):
                walls.append(pts[a,axis])
            local=settings["wafer_spacing"] if tag in (2,12) else (settings["interface_spacing"] if tag==6 else 0)
            if local:bands.add((pts[a,axis],0.,local))
        bands.update(map(tuple,settings["axial_bands" if axis else "radial_bands"]))
        refine={(p[axis],p[2],p[3]) for p in settings["refine"]}|bands
        lengths.append(coordinates(pts[:,axis],walls,refine,settings["size"],settings["wall_factor"],limit))
    r,z=lengths
    if len(r)*len(z)>min(6*limit,1500000):raise ValueError("Mapped mesh exceeds the node budget")
    rc=(r[1:]+r[:-1])*.5
    zc=(z[1:]+z[:-1])*.5
    material=np.full((len(rc),len(zc)),-1,np.int32)
    for number,rings in loops:
        paths=[pts[[ids[abs(seg)-1,0 if seg>0 else 1] for seg in ring]] for ring in rings]
        region=shapely.Polygon(paths[0],paths[1:])
        shapely.prepare(region)
        material[shapely.contains_xy(region,rc[:,None],zc[None,:])]=number
    v=np.arange(len(r)*len(z),dtype=np.int32).reshape((len(r),len(z)))
    mask=material>=0
    a=v[:-1,:-1][mask]
    b=a+len(z)
    tri=np.concatenate([np.column_stack((a,b,b+1)),np.column_stack((a,b+1,a+1))])
    # A common diagonal keeps the control volumes consistent along planar walls.
    mat=np.tile(material[mask],2)
    nodes=np.unique(tri)
    if len(nodes)>limit:raise ValueError("Mapped mesh exceeds the node budget")
    renumber=np.full(v.size,-1,np.int32)
    renumber[nodes]=np.arange(len(nodes),dtype=np.int32)
    where=np.column_stack([np.searchsorted(r,pts[:,0]),np.searchsorted(z,pts[:,1])])
    boundary=[]
    for index,tag in tags.items():
        a,b=ids[int(index)-1]
        (i,j),(k,l)=where[[a,b]]
        line=v[min(i,k):max(i,k)+1,min(j,l):max(j,l)+1].ravel()
        if np.any(renumber[line]<0):raise ValueError("Boundary disconnected from mapped mesh")
        boundary.append(np.column_stack([renumber[line[:-1]],renumber[line[1:]],np.full(len(line)-1,tag,np.int32)]))
    points=np.column_stack((r[nodes//len(z)],z[nodes%len(z)]))
    return dict(points=points,triangles=renumber[tri],material=mat,boundary=np.vstack(boundary))
