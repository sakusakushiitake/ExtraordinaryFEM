import pytest
from extraordinaryfem import Project
from extraordinaryfem.studies import Sweep, summarize_paths


@pytest.mark.slow
def test_sweep_paired_paths_and_sensitivity():
    p=Project.from_template("swp_300mm").set_parameters(size=.007,rf_harmonics=1)
    kept=[]
    out=p.sweep({"microwave_power":["495 W","500 W"]},continuation=True,
                paths=[{"ne_initial":"1e17 m^-3"},{"ne_initial":"1.01e17 m^-3","reverse":True}],
                store=lambda i,r:kept.append(r))
    assert out["eligible_count"]==4
    assert out["cases"][1]["continued_from"]==0
    assert out["cases"][3]["continued_from"]==2
    assert "continued_from" not in out["cases"][2]
    assert out["cases"][2]["parameters"]=={"microwave_power":"500 W"}
    assert kept[2].metadata["study"]["path"]==1
    assert len(out["operating_points"])==2 and len(out["secants"])==2
    assert len({r.mesh.digest for r in kept})==1
    assert out["secants"][0]["derivative"]["stats.absorbed"]==pytest.approx(
        (kept[1].stats["absorbed"]-kept[0].stats["absorbed"])/5)


def test_solution_groups_and_filter():
    m=Project.from_template("swp_50ohm").model
    spec=Sweep(model=m,axes={"inner_power_fraction":[.5]},paths=[{},{"seed_mesh":"6 mm"},{"seed_mesh":"3 mm"},{}])
    records=[dict(index=i,eligible=i!=3,path=i,parameters={"inner_power_fraction":.5},stats={"absorbed":v}) for i,v in enumerate([437,280,434,20])]
    out=summarize_paths(spec,records)
    assert out["multiple_solutions"]
    assert out["operating_points"][0]["groups"]==[[0,2],[1]]
    assert records[2]["solution"]==1 and records[1]["solution"]==2
    assert "solution" not in records[3]


def test_path_validation():
    m=Project.from_template("swp_50ohm").model
    for changes in (dict(paths=[{"reverse":True}]),dict(paths=[{"ne_initial":-1}]),
                    dict(paths=[{"seed_mesh":"3 W"}]),dict(paths=[{},{}],axes={"pressure":list(range(1,66))})):
        with pytest.raises(ValueError):
            Sweep(model=m,**({"axes":{"pressure":[15]}}|changes))
