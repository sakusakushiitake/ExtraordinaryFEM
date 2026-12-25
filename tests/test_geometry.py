import io
import numpy as np
import pytest
import ezdxf
from ezdxf import units
from shapely import Polygon

from extraordinaryfem import Project
from extraordinaryfem.geometry import dxf_regions,fillet,partition,topology

def as_bytes(doc):
    data=io.StringIO()
    doc.write(data)
    return data.getvalue().encode("utf-8-sig")

@pytest.mark.slow
def test_dxf_arc_units_and_mesh():
    doc=ezdxf.new("R2010",units=units.MM)
    section=doc.modelspace()
    section.add_arc((45,15),10,0,180)
    section.add_line((35,15),(55,15))
    data=as_bytes(doc)
    regions=dxf_regions(data,material=-1)
    assert len(regions)==1
    poly=Polygon(regions[0].points)
    assert poly.area==pytest.approx(.5*np.pi*.01**2,rel=.004)
    assert poly.bounds==pytest.approx((.035,.015,.055,.025))
    p=Project.from_template("parallel_plate").set_parameters(regions=regions,size=.007)
    mesh=p.mesh()
    volume=np.pi*.235**2*.13-2*np.pi*poly.centroid.x*poly.area
    assert mesh.quality["gas_volume"]==pytest.approx(volume)
    idx,weights=mesh.locate([[.045,.02],[.045,.03],[.25,.05]])
    assert idx[0]==idx[2]==-1 and idx[1]>=0
    np.testing.assert_allclose(weights.sum(axis=1),[0,1,0])
    assert p.solve().stats["electric_energy"]>0

def test_invalid_dxf():
    doc=ezdxf.new("R2010",units=0)
    section=doc.modelspace()
    section.add_line((0,0),(10,0))
    with pytest.raises(ValueError,match="Unitless"):dxf_regions(as_bytes(doc))
    with pytest.raises(ValueError,match="Close all"):dxf_regions(as_bytes(doc),scale=.001)
    section.add_line((10,0),(0,0,2))
    with pytest.raises(ValueError,match="XY"):dxf_regions(as_bytes(doc),scale=.001)

def test_fillet():
    loop=[[0,0],[1,0],[1,1],[0,1]]
    for poses,i in [(loop,1),(list(reversed(loop)),2)]:
        rounded=fillet(poses,i,.2,segments=32)
        assert Polygon(rounded).area==pytest.approx(1-.04+.01*np.pi,rel=2e-5)
        assert Polygon(rounded).is_valid
    with pytest.raises(ValueError):fillet(loop,1,2)

def test_operations_and_shared_interfaces():
    model=Project.from_template("parallel_plate").set_parameters(
        template="custom",
        regions=[dict(name="gas",material=0,points=[[0,0],[.2,0],[.2,.05],[0,.05]]),
            dict(name="crop",material=0,operation="intersect",points=[[0,0],[.15,0],[.15,.2],[0,.2]]),
            dict(name="window",material=1,points=[[0,.05],[.15,.05],[.15,.06],[0,.06]]),
            dict(name="cutout",material=0,operation="subtract",points=[[.1,.02],[.11,.02],[.11,.025],[.1,.025]])],
        boundaries=[dict(kind="wafer",start=[0,0],end=[.15,0]),dict(kind="insulator",start=[.15,0],end=[.15,.06])])
    faces,_=partition(model.model)
    assert {k for k,v in faces}=={0,1}
    assert sum(v.area for k,v in faces if k==0)==pytest.approx(.15*.05-.01*.005)
    assert {1,2,3,6,9}.issubset(set(topology(model.model)[-1].values()))
    mesh=model.mesh()
    xy=[[.075,.05]]
    for k in (None,0,1):
        idx,w=mesh.locate(xy,material=k)
        assert mesh.material[idx[0]]==(k or 0)
        np.testing.assert_allclose((w[0,:,None]*mesh.points[mesh.triangles[idx[0]]]).sum(axis=0),xy[0])

def test_mesh_budget_and_invalid_geometry():
    with pytest.raises(ValueError):Project.from_template().set_parameters(feed_radii=[.001,.005])
    with pytest.raises(ValueError):Project.from_template().set_parameters(rings=[.095,.105,.135])
    with pytest.raises(ValueError):Project.from_template().set_parameters(size="1 mm",max_nodes=100).validate()
    with pytest.raises(ValueError,match="self-intersecting"):
        Project.from_template().set_parameters(regions=[dict(name="crossed",material=1,
                    points=[[.01,0],[.03,.02],[.01,.02],[.03,0]])]).validate()
