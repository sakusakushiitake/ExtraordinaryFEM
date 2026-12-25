import json
import math
import pytest
from extraordinaryfem import Project
from extraordinaryfem.studies import Optimization,Goal,frontier,score_design


def test_robust_offsets_exclude_design_without_excluding_nominal(tmp_path):
    p=Project.from_template("parallel_plate").set_parameters(size=.015)
    samples=[]
    g=p.model.geometry
    capacitance=8.8541878128e-12*math.pi*g.radius**2/g.gap
    out=p.optimize({"voltage":(50.,150.)},objective="stats.electric_energy",direction="max",
        scenarios=[dict(name="under",offsets={"voltage":-20.}),dict(name="over",offsets={"voltage":20.})],
        budget=9,constraints=[dict(metric="stats.electric_energy",operator="<=",value=.5*capacitance*110**2)],
        store=lambda i,r:samples.append(r))
    assert out["solves"]==len(samples)==9
    for case in out["cases"]:
        voltage=case["parameters"]["voltage"]
        assert case["objectives"]["stats.electric_energy"]==pytest.approx(.5*capacitance*voltage**2,rel=1e-7,abs=1e-17)
        assert case["feasible"]==(voltage<=110.)
    assert all(q["eligible"] for q in out["designs"])
    assert out["cases"][0]["feasible"] and not out["designs"][0]["feasible"]
    assert out["best_design"]==1 and out["best_index"]==3
    assert out["designs"][1]["limiting_case"]["stats.electric_energy"]==4
    assert samples[3].metadata["study"]["design"]==1
    json.dumps(out,allow_nan=False)


def test_multiobjective_independent_extrema_and_failed_case():
    study=Optimization(model=Project.from_template().model,bounds={"microwave_power":(200.,600.)},
        additional=[Goal(metric="stats.absorbed",direction="max",scale=500.,weight=.2)])
    def evaluate(i,pairs):
        rows=[dict(index=2*i+j,parameters={},eligible=active,violation=0.,
                   objectives={"wafer.ion_flux.cv":u,"stats.absorbed":q}) for j,(u,q,active) in enumerate(pairs)]
        return score_design(study,rows,{},i)
    first=evaluate(0,[(.03,320,True),(.06,500,True)])
    assert first["limiting_case"]=={"wafer.ion_flux.cv":1,"stats.absorbed":0}
    assert first["score"]==pytest.approx(.06-.2*320/500)
    second=evaluate(1,[(.01,420,True),(.07,475,True)])
    third=evaluate(2,[(.05,220,True),(.08,300,True)])
    bad=evaluate(3,[(.01,450,True),(.01,500,False)])
    assert not bad["eligible"] and not bad["feasible"]
    assert frontier([first,second,third,bad])==[0,1]


def test_hybrid_search_and_no_feasible_point():
    p=Project.from_template("parallel_plate").set_parameters(size=.018)
    def run():
        return p.optimize({"voltage":(100.,300.)},objective="stats.electric_energy",budget=8,
            method="hybrid",constraints=[dict(metric="stats.electric_energy",operator="<=",value=1.e-10)])
    a,b=run(),run()
    assert a["best_index"] is None and a["pareto"]==[]
    assert len(a["cases"])==8
    assert a["designs"]==b["designs"]


@pytest.mark.slow
def test_explicit_start_is_replayed():
    p=Project.from_template().set_parameters(size=.008,rf_harmonics=1)
    out=p.sweep({"microwave_power":[500.]},paths=[dict(via=[{"microwave_power":"490 W"}])])
    case=out["cases"][0]
    assert out["solves"]==2
    assert case["via"][0]["convergence"]["converged"]
    assert case["initialization"]=="continuation"
    assert case["via"][0]["solution_id"]!=case["solution_id"]


def test_reject_conflicting_scenarios():
    model=Project.from_template().model
    for opts in (dict(scenarios=[{"name":"nominal"}]),dict(initial_path=[{"size":.005}],continuation=True),
            dict(scenarios=[{"name":"bad","settings":{"pressure":2}}]),
            dict(budget=3,scenarios=[{"name":"plus","offsets":{"pressure":2}}]),
            dict(initial_path=[{"gap":.17}]),dict(additional=[dict(metric="wafer.ion_flux.cv")])):
        with pytest.raises(ValueError):Optimization(model=model,bounds={"pressure":(5.,20.)},**opts)
