"""Statistical PIC resolution test with a fresh averaging interval after cloning."""
from pathlib import Path
import argparse
import hashlib
from extraordinaryfem import Project,Result
from extraordinaryfem.pic import transfer
from .pic_benchmark import compare


def run(base=Path(".cache/r2fine"),dest=Path(".cache/r3"),pressure=20,particles=99000,steps=6144,
        cycles=None,cells=499,seed=1987,resume=False):
    source=base/f"pic{pressure}.npz"
    parent=base/f"pic_ar_{pressure}pa.h5"
    dest.mkdir(exist_ok=True,parents=True)
    target=dest/parent.name
    checkpoint=dest/source.name
    if cycles is None:cycles={20:800,40:1100,80:1400}[pressure]
    model=Project(Result.load(parent).model).set_parameters(pic_particles=particles,pic_steps=steps,pic_cells=cells,
                 pic_cycles=cycles,pic_average=300,random_seed=seed,pic_ion_stride=12)
    def log(i,s):
        if i==5 or i%50==0:
            print(pressure,i,round(s["elapsed"],2),round(s["ne_avg"]/1.e15,6),flush=True)
    options=dict(resume=True) if resume else dict(initial=transfer(model.model,source))
    result=model.solve(progress=log,checkpoint=checkpoint,**options)
    result.metadata["pic_transfer"]=dict(parent_hash=hashlib.sha256(source.read_bytes()).hexdigest(),
            premeasurement_cycles=cycles-300,seed=seed,method="integer cloning, phase-zero field restaggering")
    result.export(target)
    measured=compare(result)[0]
    print(pressure,result.warnings,measured["pic_average"],measured["table_6"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base",type=Path,default=Path(".cache/r2fine"))
    parser.add_argument("--dest",type=Path,default=Path(".cache/r3"))
    parser.add_argument("--pressure",type=int,choices=[20,40,80],required=True)
    parser.add_argument("--particles",type=int,default=99000)
    parser.add_argument("--steps",type=int,default=6144)
    parser.add_argument("--cycles",type=int)
    parser.add_argument("--cells",type=int,default=499)
    parser.add_argument("--seed",type=int,default=1987)
    parser.add_argument("--resume",action="store_true")
    run(**vars(parser.parse_args()))
