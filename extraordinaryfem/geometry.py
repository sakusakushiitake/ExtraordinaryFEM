"""2D CSG, boundary tagging and DXF conversion. Coordinates are always metres."""
from __future__ import annotations
import io
import math
from collections import defaultdict
from shapely import Polygon, box, LineString, get_parts, unary_union, set_precision
from shapely.ops import polygonize, orient
from .config import Model, Region, BOUNDARIES

GRID=1e-10

def partition(model:Model):
    g=model.geometry
    R,h,t=g.radius,g.gap,g.window
    regions={}
    markers=[]
    def mark(tag,a,b):
        markers.append((BOUNDARIES.index(tag),LineString([a,b])))
    if g.template=="coax":
        a=g.feed_radii[0];b=a+g.feed_width
        regions[0]=box(a,0,b,h)
        mark("inner",(a,h),(b,h))
    elif g.template=="circular":
        regions[0]=box(0,0,R,h)
        mark("inner",(0,h),(R,h))
        mark("outer",(0,0),(R,0))
    elif g.template!="custom":
        regions[0]=box(0,0,R,h)
        if g.template=="parallel_plate":
            mark("wafer",(0,0),(R,0))
            mark("insulator",(R,0),(R,h))
        else:
            mark("wafer",(0,0),(g.wafer_radius,0))
            if g.powered_ring_width:mark("wafer",(g.wafer_radius,0),(g.powered_radius,0))
            mark("insulator",(g.powered_radius,0),(g.powered_radius+g.guard,0))
            if g.stage_height>0:
                regions[0]=regions[0].union(box(g.powered_radius+g.guard,-g.stage_height,R,0))
            mark("exhaust",(R-g.outlet_width,-g.stage_height),(R,-g.stage_height))
            mark("inlet",(R,h-g.inlet_height),(R,h))
        if g.template in ("swp_300mm","icp_300mm"):
            regions[1]=box(0,h,R,h+t)
        if g.template=="swp_300mm":
            z=h+t+g.window_standoff
            z1=z+g.plate
            z2=z1+g.cavity_height
            z3=z2+g.feed_length
            d=g.separator/2
            launch=[box(s-g.slot_width/2,z,s+g.slot_width/2,z1) for s in g.rings or g.slot_radii]
            if g.window_standoff:launch.append(box(0,h+t,R,z))
            nested=g.feed_layout=="coaxial"
            top=z1+g.inner_cavity_height if nested else z2
            launch.extend([box(0,z1,g.divider-d,top),box(g.divider+d,z1,R,z2)])
            wo=g.outer_feed_width or g.feed_width
            if nested:launch.append(box(g.feed_radii[1]-wo/2,top+g.separator,R,z2))
            for k,f in enumerate(g.feed_radii):
                width=wo if k else g.feed_width
                a,b=f-.5*width,f+.5*width
                launch.append(box(a,z2 if k else top,b,z3))
                mark("inner" if k==0 else "outer",(a,z3),(b,z3))
            regions[2]=unary_union(launch)
        if g.template=="icp_300mm":
            z=h+t
            half=.5*g.coil_width
            bottom=z+g.coil_standoff
            coils=unary_union([box(a-half,bottom,a+half,bottom+g.coil_height) for a in (g.rings or g.slot_radii)])
            air=box(0,z,R,z+g.shield_height)
            if not air.contains(coils):raise ValueError("Coil outside air enclosure")
            regions[2]=air.difference(coils)
            regions[3]=coils
    if g.sheath_height>0:
        sheath=box(0,0,g.powered_radius,g.sheath_height)
        regions[0]=regions[0].difference(sheath)
        k=g.sheath_material
        regions[k]=regions.get(k,Polygon()).union(sheath)
        # Split the interface from the physical microwave conductor.
        markers.append((12,LineString([(0,g.sheath_height),(g.wafer_radius,g.sheath_height)])))
        if g.powered_ring_width:
            markers.append((12,LineString([(g.wafer_radius,g.sheath_height),(g.powered_radius,g.sheath_height)])))
    for layer in g.regions:
        if g.sheath_height and Polygon(layer.points).intersects(sheath):
            raise ValueError("The displaced sheath intersects a user-defined region")
        poly=Polygon(layer.points)
        if not poly.is_valid or poly.area<GRID or poly.bounds[0]<0:
            raise ValueError(f"Invalid or self-intersecting contour: {layer.name}")
        if layer.operation=="intersect":
            regions={k:v.intersection(poly) for k,v in regions.items()}
        else:
            regions={k:v.difference(poly) for k,v in regions.items()}
            if layer.material>=0 and layer.operation!="subtract":
                regions[layer.material]=regions.get(layer.material,Polygon()).union(poly)
    for b in g.boundaries:mark(b.kind,b.start,b.end)
    regions={k:set_precision(v,GRID) for k,v in regions.items() if v.area>1e-16}
    if not regions:raise ValueError("Empty geometry")
    if model.discharge and 0 not in regions:raise ValueError("Missing gas region")
    # Union all rings before polygonizing so touching layers share vertices.
    lines=[v.boundary for v in regions.values()]
    clipped=[]
    for tag,line in markers:
        overlap=set_precision(line,GRID).intersection(unary_union(lines))
        if overlap.length>GRID:clipped.append((tag,overlap))
    faces=[]
    for poly in polygonize(unary_union(lines+[x for _,x in clipped])):
        p=poly.representative_point()
        material=next((k for k,v in regions.items() if v.contains(p)),None)
        if material is not None:faces.append((material,orient(poly,sign=1.)))
    if not faces:raise ValueError("Contours do not enclose an area")
    return faces,clipped

def topology(model):
    faces,markers=partition(model)
    pts={};edges={};owners=defaultdict(list);loops=[]
    def vertex(pt):
        a=tuple(round(x,10) for x in pt)
        return pts.setdefault(a,len(pts)+1)
    for material,poly in faces:
        rings=[]
        for ring in [poly.exterior,*poly.interiors]:
            ids=[vertex(x) for x in ring.coords]
            circuit=[]
            for i,j in zip(ids,ids[1:]):
                if i==j:continue
                a,b=sorted((i,j))
                segment=edges.setdefault((a,b),len(edges)+1)
                owners[segment].append(material)
                circuit.append(segment if i<j else -segment)
            rings.append(circuit)
        loops.append((material,rings))
    tags={}
    coords=list(pts)
    for (a,b),k in edges.items():
        x,y=coords[a-1],coords[b-1]
        if len(owners[k])>1:
            if 0 in owners[k]:
                tags[k]=6
                g=model.geometry
                if g.sheath_height and g.sheath_material in owners[k]:
                    if x[1]==y[1]==round(g.sheath_height,10) and max(x[0],y[0])<=g.powered_radius+GRID:
                        tags[k]=12
                    elif x[0]==y[0]==round(g.powered_radius,10) and max(x[1],y[1])<=g.sheath_height+GRID:
                        tags[k]=13
            continue
        if x[0]==y[0]==0:
            tags[k]=1;continue
        seg=LineString([x,y])
        tags[k]=next((tag for tag,line in reversed(markers) if line.distance(seg.interpolate(.5,normalized=True))<GRID and
                      line.distance(seg.interpolate(.25,normalized=True))<GRID),3)
    if model.discharge:
        gas_tags={t for k,t in tags.items() if 0 in owners[k]}
        if not ({2,12}&gas_tags):raise ValueError("Specify the wafer boundary on the plasma")
    if model.parameters.mode in ("swp","microwave","edge"):
        for tag,weight in [(7,model.parameters.inner_power_fraction),(8,1-model.parameters.inner_power_fraction)]:
            if weight>0 and tag not in tags.values():raise ValueError("Missing powered microwave port")
    if model.parameters.mode in ("pic","rf_fluid"):
        # 1D slab modes: the saved mesh is a two-column extrusion of the cells.
        check_node_budget(model)
    else:
        area=sum(p.area for _,p in faces)
        if area/model.mesh.size**2*1.15>model.mesh.max_nodes:raise ValueError("Estimated mesh exceeds node budget")
    return coords,list(edges),loops,tags

def check_node_budget(model:Model)->int|None:
    """Output-node count of a 1D slab mode, checked against mesh.max_nodes.

    PIC and RF fluid results are saved on a radial extrusion with two nodes
    per grid point (pic.slab). Other modes return None (area estimate in
    topology, actual count after meshing)."""
    p=model.parameters
    if p.mode=="pic":
        nodes=2*(p.pic_cells+1)
        if nodes>model.mesh.max_nodes:
            raise ValueError(f"Estimated mesh exceeds node budget: PIC slab requires {nodes} output nodes "
                             f"(2 * ({p.pic_cells} + 1)), above max_nodes={model.mesh.max_nodes}")
        return nodes
    if p.mode=="rf_fluid":
        nodes=2*(p.rf_cells+1)
        if nodes>model.mesh.max_nodes:
            raise ValueError(f"Estimated mesh exceeds node budget: RF fluid slab requires {nodes} output nodes "
                             f"(2 * ({p.rf_cells} + 1)), above max_nodes={model.mesh.max_nodes}")
        return nodes
    return None

def dxf_regions(data:bytes,material=1,scale=None):
    """Read closed outlines or stitched LINE/ARC segments from ASCII DXF."""
    import ezdxf
    from ezdxf import path,units
    from shapely.ops import polygonize_full
    from shapely import MultiLineString
    if len(data)>8_000_000:raise ValueError("DXF larger than 8 MB")
    doc=ezdxf.read(io.StringIO(data.decode("utf-8-sig",errors="replace")))
    if scale is None:
        if not doc.units:raise ValueError("Unitless DXF: specify metres per drawing unit")
        scale=units.conversion_factor(doc.units,units.M)
    if not math.isfinite(scale) or scale<=0:raise ValueError("Invalid DXF scale")
    wires=[]
    for entity in doc.modelspace():
        if entity.dxftype() in ("TEXT","MTEXT","DIMENSION","POINT","HATCH"):continue
        if entity.dxftype() not in ("LINE","POLYLINE","LWPOLYLINE","ARC","CIRCLE","ELLIPSE","SPLINE"):
            raise ValueError("Explode unsupported DXF entity: "+entity.dxftype())
        seg=[]
        for v in path.make_path(entity).flattening(distance=2e-5/scale,segments=8):
            if abs(v.z*scale)>1e-7:raise ValueError("DXF must lie in the XY plane")
            seg.append((round(v.x*scale,8),round(v.y*scale,8)))
            if len(seg)>4096:raise ValueError("DXF contour too complex")
        if len(seg)>=2:wires.append(seg)
        if len(wires)>8000:raise ValueError("Too many DXF edges")
    polygons,cuts,dangles,invalid=polygonize_full(MultiLineString(wires))
    if any(not x.is_empty for x in (cuts,dangles,invalid)) or polygons.is_empty:
        raise ValueError("Close all DXF contours and remove stray lines")
    regions=[]
    for i,poly in enumerate(sorted(get_parts(polygons),key=lambda v:-Polygon(v.exterior).area)):
        if poly.bounds[0]<0:raise ValueError("DXF radial coordinates must be nonnegative")
        regions.append(Region(name=f"DXF {i+1}",material=material,points=list(poly.exterior.coords)[:-1]))
    return regions

def fillet(points,index,radius,segments=12):
    """Tangent circular fillet on a single polygon vertex, retaining original units."""
    import numpy as np
    points=np.asarray(points,dtype=float)
    if radius<=0 or len(points)<3 or not 0<=index<len(points):raise ValueError("Invalid fillet")
    p=points[index]
    a,b=points[index-1]-p,points[(index+1)%len(points)]-p
    la,lb=np.linalg.norm(a),np.linalg.norm(b)
    if min(la,lb)<GRID:raise ValueError("Duplicate vertex")
    a/=la;b/=lb
    angle=np.arccos(np.clip(a@b,-1,1))
    if not .001<angle<np.pi-.001:raise ValueError("Collinear edges")
    d=radius/np.tan(angle/2)
    if d>=min(la,lb):raise ValueError("Fillet does not fit")
    center=p+(a+b)*radius/(np.linalg.norm(a+b)*np.sin(angle/2))
    start=np.arctan2(*(p+a*d-center)[::-1])
    theta=start-np.sign(a[0]*b[1]-a[1]*b[0])*np.linspace(0,np.pi-angle,segments+1)
    arc=center+np.column_stack((np.cos(theta),np.sin(theta)))*radius
    return np.vstack([points[:index],arc,points[index+1:]]).tolist()
