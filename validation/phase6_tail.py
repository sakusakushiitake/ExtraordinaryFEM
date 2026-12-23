"""Fixed two-moment test of a conditional tail on the open N2(X) ladder.

Only the 8--45 block is solved. The full local solution supplies two target
moments in the validation experiment, never a level population or rate fit.
"""
from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path
import json
import numpy as np

from extraordinaryfem import Result
from validation import benchmark_vdf_46level as ref


def conditional_tail(c, lo, hi, *, iterations=200, tolerance=1.e-8):
    from extraordinaryfem.vibration_tail import Bath, conditional_tail as compute
    bath = Bath(c.Tg, c.Te, c.ne, c.density-c.n2, c.n2, c.n2*c.atoms,
                c.R, c.gamma, vt_atoms=c.atom_scale, cascade=c.cascade)
    return compute(bath, lo, hi, iterations=iterations, tolerance=tolerance)


def metrics(c, p):
    vt, vv = ref.escape(c)
    return dict(escape_m3_s=float(c.n2*p[-1]*(vt+vv@p[1:])), p45=float(p[-1]),
                p14_24=float(sum(p[14:25])), vv_w_m3=float(1000.*ref.heat(c,p)))


def check(c):
    exact = ref.solve(c)
    lo, hi = exact@ref.BANDS
    result = dict(target=metrics(c,exact), v4=metrics(c,ref.reconstruct(c,lo,hi)),
                  name=c.name, Te=c.Te, Tg=c.Tg, Pa=c.Pa, ne=c.ne, moments=[lo,hi])
    try:
        tail, n = conditional_tail(c,lo,hi)
        result.update(conditional=metrics(c,tail), iterations=n)
    except ArithmeticError as e:
        result["error"] = str(e)
    return result


def chamber(r):
    nodes = np.asarray(r.mesh.kernel.gas_nodes)
    y = r.nodes
    j = nodes[np.argmax(y["vibration_diss_rate"][nodes])]
    ar, n2, n, tg, te, ne = (float(y[k][j]) for k in ("Ar","N2","N","Tg","Te","ne"))
    c = ref.Case(r.model.name, (ar+n2+n)*ref.KB*tg, n2/(ar+n2), tg, te, ne, n/n2)
    data = check(c)
    lo, hi = y["ev_lo"][j], y["ev_hi"][j]
    data["chamber"] = dict(rz=r.mesh.points[j].tolist(), moments=[lo,hi],
                           original=metrics(c,ref.reconstruct(c,lo,hi)))
    try:
        tail, n = conditional_tail(c,lo,hi)
        data["chamber"].update(conditional=metrics(c,tail), iterations=n)
    except ArithmeticError as exc:
        data["chamber"]["error"] = str(exc)
    return data


def score(rows):
    out = {}
    for key in ("escape_m3_s","p14_24","vv_w_m3"):
        out[key] = {}
        for model in ("v4","conditional"):
            log_errors = []
            wrong_sign = 0
            for row in rows:
                if "conditional" not in row:
                    continue
                a, b = row[model][key], row["target"][key]
                if a*b <= 0:
                    wrong_sign += 1
                    continue
                log_errors.append(abs(np.log10(abs(a/b))))
            out[key][model] = dict(wrong_sign=wrong_sign, count=len(log_errors),
                                   median_abs_log10=float(np.median(log_errors)),
                                   max_abs_log10=float(max(log_errors)))
    return out


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("arn_runs", type=Path)
    args = parser.parse_args()
    rows = [check(c) for c in ref.cases()]
    samples = [chamber(Result.load(args.arn_runs/f"arn-{n:02d}.h5")) for n in (3,4,5,9,10,11)]
    data = dict(schema="phase6-tail-v1", experimentally_validated=False, rows=rows, chamber=samples,
                score=score(rows), chamber_score=score(samples))
    args.output.write_text(json.dumps(data, allow_nan=False), encoding="utf-8")
    print(data["score"],data["chamber_score"])


if __name__ == "__main__":
    main()
