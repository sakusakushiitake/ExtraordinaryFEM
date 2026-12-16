"""Freeze a reproducible plot sample. Numerical comparisons use full profiles."""
from pathlib import Path
import sys,json,csv
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
HERE=ROOT/"validation"
sys.path.insert(0,str(ROOT))

def extract(h5,level=6):
    import matplotlib.tri as tri
    from extraordinaryfem import Result
    from extraordinaryfem.geometry import partition
    r=Result.load(h5)
    record=json.loads((HERE/"coupled_ring.json").read_text(encoding="utf8"))["history"][level]
    if record["mesh_hash"]!=r.mesh.digest or abs(record["values"]["absorbed"]-r.stats["absorbed"])>1.e-6:
        raise ValueError("Unexpected grid or solution. Use the matching validation.coupled level.")
    info=dict(level=level,mesh_hash=r.mesh.digest,model=r.model.model_dump(mode="json"),
              stats=r.stats,settings=r.metadata["rate_axes"],warnings=r.warnings,
              geometry=[dict(material=tag,points=list(p.exterior.coords)) for tag,p in partition(r.model)[0]])
    (HERE/"report_sample.json").write_text(json.dumps(info,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf8")
    names=["phase_deg","current","generator_voltage","wafer_voltage","wafer_drop","ground_drop","sheath_width"]
    with (HERE/"report_rf.csv").open("w",encoding="utf8",newline="") as f:
        w=csv.writer(f)
        w.writerow(names)
        w.writerows(zip(*(r.series[k] for k in names)))
    # Sample the original gas triangles only. The repeated vertices at the
    # cavity and sheath edges must not interpolate through a metal barrier.
    pt=r.mesh.points
    grid=tri.Triangulation(pt[:,0],pt[:,1],r.mesh.triangles[r.mesh.material==0])
    R=np.linspace(.0,.235,471)
    Z=np.linspace(-.020,.13,301)
    x,y=np.meshgrid(R,Z)
    finder=grid.get_trifinder()
    idx=finder(x,y)
    sample={}
    for name in ("ne","Te","N","q_mw"):
        val=tri.LinearTriInterpolator(grid,r.nodes[name],trifinder=finder)(x,y).filled(np.nan)
        sample[name]=val.astype(np.float32)
    np.savez_compressed(HERE/"report_fields.npz",r=R,z=Z,**sample)

if __name__=="__main__":
    extract(sys.argv[1])
