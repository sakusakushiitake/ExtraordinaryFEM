"""Compare paired solves without changing a baseline or fitting measurements."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path


def load(paths):
    data = defaultdict(dict)
    for path in paths:
        for line in path.read_text(encoding="utf8").splitlines():
            item = json.loads(line)
            name, arm = item["case"], item["arm"]
            if arm in data[name]:
                raise ValueError(f"Repeated case {name} in arm {arm}")
            data[name][arm] = item
    return data


def compare(data, baseline, arm):
    out = dict(paired=0, baseline_ok=0, candidate_ok=0, gained=[], lost=[], failed=[],
               balance_regressions=[], extra_warnings=[], missing=[], physical_changes=[],
               probe_errors=[], timings=[], iterations=[])
    for name, rows in data.items():
        if baseline not in rows or arm not in rows:
            out["missing"].append(name)
            continue
        a, b = rows[baseline], rows[arm]
        out["paired"] += 1
        out["baseline_ok"] += int(a["converged"])
        out["candidate_ok"] += int(b["converged"])
        if not a["converged"] or not b["converged"]:
            status = "lost" if a["converged"] else ("gained" if b["converged"] else "failed")
            out[status].append(name)
            continue
        if (a.get("assessment", {}).get("balances", {}).get("passed") and
                not b.get("assessment", {}).get("balances", {}).get("passed")) or b.get("post_finish_check_failed"):
            out["balance_regressions"].append(name)
        extra = sorted(set(b["warnings"])-set(a["warnings"]))
        if extra:
            out["extra_warnings"].append([name, extra])
        if a["seconds"] > 0:
            out["timings"].append(b["seconds"]/a["seconds"])
        out["iterations"].append([a["iterations"], b["iterations"]])
        if "probe" in a:
            for key, truth in a.get("reference", {}).items():
                field = {"Te_eV": "Te", "ne_m3": "ne", "N_m3": "N"}.get(key, key)
                if not truth:
                    continue
                if a["probe"].get(field) is None or b.get("probe", {}).get(field) is None:
                    out["missing"].append([name, key])
                    continue
                old, new = (abs(x["probe"][field]/truth-1.) for x in (a, b))
                out["probe_errors"].append([name, field, old, new, new-old])
            if "probe" not in b:
                out["missing"].append(name)
                continue
            left, right = a["probe"], b["probe"]
            scalar = [(k, left[k], right[k]) for k in ("Te", "ne", "N", "Tg", "Tv")
                      if left.get(k) is not None and right.get(k) is not None]
            scalar.append(("absorbed", a["ledger"]["absorbed"], b["ledger"]["absorbed"]))
            ions = [k for k in left if k.endswith("_plus") and left[k] is not None]
        else:
            left, right = ({k: v[1] for k, v in row.items() if isinstance(v, list) and
                            len(v) == 4 and k != "warnings"} for row in (a, b))
            scalar = [(k, left[k], right[k]) for k in ("Te", "ne", "N", "Tg", "Tv") if k in left]
            scalar += [("absorbed", a["absorbed"], b["absorbed"]),
                       ("Te_max", a["Te"][2], b["Te"][2]),
                       ("ne_cv", a["ne"][3]/a["ne"][1], b["ne"][3]/b["ne"][1])]
            ions = [k for k in left if k.endswith("_plus")]
        for k, old, new in scalar:
            limit = .01 if k == "absorbed" else .05 if k in ("Te", "Te_max", "Tg", "Tv") else .10
            delta = abs(new-old)/max(abs(old), 1.e-30)
            if not math.isfinite(delta) or delta > limit:
                out["physical_changes"].append([name, k, delta])
        for k in ions:
            before, after = [row[k]/max(sum(row[i] for i in ions), 1.) for row in (left, right)]
            if abs(before-after) > .10:
                out["physical_changes"].append([name, k, abs(before-after)])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--baseline", default="000")
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--full", action="store_true")
    args = ap.parse_args()
    data = load(args.files)
    for arm in args.arms:
        out = compare(data, args.baseline, arm)
        out["probe_regressions"] = [x for x in out["probe_errors"] if x[-1] > .05]
        if not args.full:
            out["probe_error_increase_max"] = max((x[-1] for x in out.pop("probe_errors")), default=None)
            out["physical_changes"] = len(out["physical_changes"])
            out["iterations"] = list(map(sum, zip(*out["iterations"])))
            out["time_ratio_max"] = max(out.pop("timings"), default=None)
        print(json.dumps(dict(arm=arm, **out), ensure_ascii=False))


if __name__ == "__main__":
    main()
