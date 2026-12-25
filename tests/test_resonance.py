import numpy as np
import pytest
from extraordinaryfem import Project
from extraordinaryfem.chemistry import EPS0,ME,EV
from extraordinaryfem.resonance import curl_normal,gradients,segments
from extraordinaryfem.field_metadata import units


def test_exact_level_edge():
    x=np.array([[.01,0.],[.02,0.],[.015,.02],[.015,-.02]])
    t=np.array([[0,1,2],[0,1,3]])
    for y in ([0.,0.,-1.,1.],[0.,0.,-1.,-1.]):
        cells,weights,edges,length=segments(x,t,np.array(y))
        assert cells.tolist()==[0]
        assert weights[0]==pytest.approx([.5,.5,0.])
        assert length[0]==pytest.approx(.01)
    assert not len(segments(x,t,np.array([0.,-1.,-1.,-1.]))[0])


@pytest.mark.parametrize("radial",[True,False])
def test_critical_layer_geometry_and_current(radial):
    p=Project.from_template("coax")
    mesh=p.mesh()
    r,z=mesh.points[mesh.kernel.gas_nodes].T
    omega=2*np.pi*p.model.parameters.microwave_frequency
    n=EPS0*ME*(omega/EV)**2
    te=np.full_like(z,3.25)
    ne=n*(1+(z-.043)/.2)
    nu=2.1e6
    result=p.solve(fields=dict(ne=ne,nu=np.full_like(z,nu),physical_Te=te))
    s=result.stats
    assert s["resonance_area"]==pytest.approx(np.pi*(max(r)**2-min(r)**2))
    assert s["resonance_collision_width"]==pytest.approx(nu/omega*.2)
    speed=np.sqrt(2.*EV*3.25/ME)
    assert s["resonance_width"]==pytest.approx(.2*(speed/.2/omega)**(2./3.))
    assert s["resonance_convective_fraction"]==pytest.approx(1.)
    assert units("resonance_width")=="m"
    np.testing.assert_allclose(result.series["resonance_z"],.043)
    np.testing.assert_allclose(result.series["resonance_nz"],1.)
    # The r-weighted rational basis reproduces a TEM magnetic
    # field exactly. The quadratic radial variant also reproduces r.
    t=mesh.triangles
    ids,B,_,_=segments(mesh.points,t,mesh.points[:,1]-.043)
    tri=t[ids]
    weights=curl_normal(mesh,tri,B,gradients(mesh.points[tri]),np.tile([0.,1.],(len(tri),1)),radial)
    R=mesh.points[tri,0]
    np.testing.assert_allclose((weights/R).sum(axis=1),0.,atol=1.e-10)
    if radial:np.testing.assert_allclose((weights*R).sum(axis=1),2.,rtol=1.e-11)
    result=p.solve(fields=dict(ne=np.full_like(z,.8*n),nu=np.full_like(z,nu)))
    assert result.stats["resonance_segments"]==0 and "resonance_r" not in result.series


def test_temperature_and_restriction_on_nested_mesh():
    p=Project.from_template("swp_50ohm").set_parameters(mode="microwave",size=.009,
        wave_pressure=3.,wave_refinements=2)
    mesh=p.mesh()
    g=mesh.kernel.gas_nodes
    r,z=mesh.points[g].T
    w=p.solve(fields=dict(ne=3.e16*(1+r+z),nu=9.e7*(1+r),Te=2.+z,physical_Te=3.+z))
    marks=w.series["wave_marks"]
    f=w.wave_solution()
    assert w.stats["wave_modulation_max"]==pytest.approx(f.stats["wave_modulation_max"],rel=2e-10)
    a=f.mesh.kernel.gas_nodes
    x,y=f.mesh.points[a].T
    np.testing.assert_allclose(f.nodes["wave_modulation"][a],f.nodes["chi_rms"][a]/(3.*(3.+y)))
    data={"mc_ne":f.nodes["drude_ne"],"mc_Te":f.nodes["drude_Te"],"mc_q_mw":f.nodes["q_mw"]}
    dwell=np.abs(f.cells["q_mw"])
    nodes,cells=mesh.kernel.wave_restrict_tracks(marks,data,{"mc_dwell":dwell})
    assert cells["mc_dwell"].sum()==pytest.approx(dwell.sum())
    def moments(data,g,x,y,V):
        energy=data["mc_ne"][g]*data["mc_Te"][g]*V
        return [energy.sum(),energy@x,energy@y,data["mc_q_mw"][g]@V]
    np.testing.assert_allclose(moments(nodes,g,r,z,mesh.kernel.volumes),
          moments(data,a,x,y,f.mesh.kernel.volumes),rtol=1.e-12)
    projected,_=mesh.kernel.wave_prolong(marks,{"ne":w.nodes["drude_ne"]},{})
    np.testing.assert_allclose(projected["ne"],data["mc_ne"])


@pytest.mark.slow
def test_nested_mcc_tracks_field_power():
    p=Project.from_template("swp_50ohm").set_parameters(size=.008,wave_refinements=1,
        microwave_reference="net",max_iterations=350,electron_samples=112,electron_time="12 ns")
    r=p.solve()
    assert r.convergence["converged"]
    assert r.stats["mc_grid_nodes"]==r.stats["wave_nodes"]>len(r.mesh.points)
    assert r.stats["mc_incident_W"]==pytest.approx(r.stats["incident"],rel=2.e-9)
    assert r.stats["mc_incident_W"]>r.stats["net_power"]
    assert len(r.nodes["mc_Te"])==len(r.mesh.points)
    assert len(r.cells["mc_dwell"])==len(r.mesh.triangles)
    assert abs(r.stats["mc_energy_error"])<1.e-10
    g=r.mesh.kernel.gas_nodes
    for field in ("mw","bias","dc"):
        integral=r.nodes["mc_q_"+field][g]@r.mesh.kernel.volumes
        assert integral==pytest.approx(r.stats["mc_window_"+field+"_W"],abs=1e-9,rel=2.e-11)
    assert r.stats["mc_dc_work_W"]-r.stats["mc_dc_line_W"]==pytest.approx(r.stats["mc_dc_error_W"],abs=1e-8)


def test_edge_projection_preserves_rotation_and_traces():
    # Check with independently oriented edge loops even when the local
    # FE vertex numbering is not counter-clockwise.
    r=Project.from_template("coax").solve()
    mesh=r.mesh
    raw=r.recover_electric()
    f=raw["cells"]
    points=mesh.points[mesh.triangles]
    center=points.mean(axis=1)
    def port(k):return f[k+"_inner_re"]+1j*f[k+"_inner_im"]
    r0,z0,alpha=map(port,("Er","Ez","turn"))
    traces={}
    rotations=np.zeros_like(alpha)
    for j in range(3):
        k=(j+1)%3
        dr,dz=(points[:,k]-points[:,j]).T
        x,y=(.5*(points[:,k]+points[:,j])-center).T
        value=(r0-alpha*y)*dr+(z0+alpha*x)*dz
        rotations+=value
        for row,v in zip(mesh.triangles,value):
            a,b=row[j],row[k]
            if a>b:a,b,v=b,a,-v
            traces.setdefault((a,b),[]).append(v)
    u,v=(points[:,1]-points[:,0]).T
    w,x=(points[:,2]-points[:,0]).T
    np.testing.assert_allclose(rotations,(u*x-v*w)*alpha,atol=1.e-12,rtol=1.e-10)
    for trace in traces.values():
        if len(trace)==2:assert abs(trace[0]-trace[1])<1.e-11
    for a,b,tag in mesh.boundary:
        if tag==3:assert abs(traces[min(a,b),max(a,b)][0])<1.e-11
    assert raw["stats"]["edge_after_inner"]<1.e-12
    assert raw["stats"]["edge_faraday_inner"]<1.e-10


@pytest.mark.slow
def test_tracking_only_refinement_and_recovery():
    r=Project.from_template("swp_50ohm").set_parameters(size=.008,wave_refinements=1,
        max_iterations=350,electron_samples=32,electron_time="4 ns",electron_field="edge",
        electron_wave_refinements=1).solve()
    assert r.stats["mc_grid_nodes"]>r.stats["wave_nodes"]>len(r.mesh.points)
    assert r.stats["edge_after_inner"]<1.e-10
    assert r.stats["mc_wave_absorbed_W"]==pytest.approx(r.wave_solution(additional_levels=1).stats["absorbed"])
    assert "mcc_sparse" in r.warnings
    assert len(r.nodes["mc_ne"])==len(r.mesh.points)
