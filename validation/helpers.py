"""Small helpers shared by active validation scripts and the regression tests.

Extracted from the retired Phase 1 benchmark coordinators (``bench_phase1*``)
and the R1 verification generator (``phase2b_4a2``). See
``validation/historical_phase_summary.json`` for the archived metrics.
"""
from hashlib import sha256
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def phase0_exe() -> Path:
    """Return the prebuilt native phase0 executable from Build.cmd."""
    target = ROOT / "build" / ("phase0.exe" if os.name == "nt" else "phase0")
    if not target.is_file():
        raise FileNotFoundError(f"Missing {target}. Run Build.cmd --skip-gui first.")
    return target

# --------------------------------------------------------------- Phase 1 cases
RING = dict(gas_model="mixture", rate_model="local", sheath_domain="mean")
CASES = {
    "B0": ("swp_915_ring", dict(RING, size=.005)),
    "B1": ("swp_915_ring", dict(RING, size=.00195)),
    "B1-mixed": ("swp_915_ring", dict(RING, size=.00195, charge_solver="mixed")),
    "B2": ("swp_915_ring", dict(RING, size=.0011)),
    "S2": ("swp_50ohm", dict(size=.007, gas_model="mixture", vibration_model="transport")),
}
GHZ = ("swp_2ghz", dict(size=.003))
# Nodal fields compared on the gas mesh: result key -> continuation state key.
FIELDS = {"ne": "electron", "Te": "Te", "potential": "phi_bulk", "Tg": "Tg"}


def field_data(r, path, write):
    """Mass-lumped relative L2 on the FP64 gas nodes, with the physical voltage gauge.

    ``path=None`` returns only field hashes. ``write=True`` stores the reference
    fields in ``path``; ``write=False`` compares against them.
    """
    from extraordinaryfem.mesh import Mesh
    ids = r.mesh.kernel.gas_nodes
    arrays = {k: r.nodes[k][ids] for k in FIELDS}
    data = dict(field_sha256={k: sha256(v.tobytes()).hexdigest() for k, v in arrays.items()},
                height=r.model.geometry.sheath_height)
    if path is None:
        return data
    if write:
        np.savez(path, **r.mesh.arrays(), **arrays, height=data["height"])
    else:
        with np.load(path, allow_pickle=False) as ref:
            mesh = Mesh(**{k: ref[k] for k in r.mesh.arrays()})
            # Use the solver's continuation map to align the moving interface
            # before P1 interpolation. Never discard unmatched quadrature nodes.
            state = r.initial_state(mesh, new_height=float(ref["height"]))
            weights = np.asarray(mesh.kernel.volumes)
            data["reference_nodes"] = len(weights)
            data["reference_height"] = float(ref["height"])
            data["relative_l2"] = {
                k: float(np.sqrt((weights @ ((state[name]-ref[k])**2))/(weights @ (ref[k]**2))))
                for k, name in FIELDS.items()}
    return data


# ------------------------------------------------------- R1 (SiH4/Ar) compare
SIZES = dict(E0=.0035, E0fine=.003, E1=.00155, E2=.00092)


def L2(a, b, v):
    """Weighted relative L2 of ``a-b`` with weights ``v``, scaled by the larger maximum."""
    a, b = np.asarray(a), np.asarray(b)
    scale = max(abs(a).max(), abs(b).max())
    if not scale:
        return 0.
    norm = v@((a/scale)**2)
    return float(np.sqrt((v@(((a-b)/scale)**2))/norm)) if norm else 1.


def all_fields(a, b):
    """CV weights for gas fields, all-region P1 and cell weights for EM."""
    assert a.mesh.digest == b.mesh.digest and a.nodes.keys() == b.nodes.keys() and a.cells.keys() == b.cells.keys()
    mesh = a.mesh
    tri = mesh.triangles
    p = mesh.points[tri]
    r = p[:, :, 0]
    dr = p[:, 1:]-p[:, :1]
    area = .5*abs(dr[:, 0, 0]*dr[:, 1, 1]-dr[:, 0, 1]*dr[:, 1, 0])
    volume = area*2*np.pi*r.mean(axis=1)
    lump = 2*np.pi*area[:, None]*(r.sum(axis=1)[:, None]+r)/12
    node_volume = np.bincount(tri.ravel(), weights=lump.ravel(), minlength=len(mesh.points))
    ids = np.array(mesh.kernel.gas_nodes)
    gas_volume = np.asarray(mesh.kernel.volumes)
    output = {}
    for k, u in a.nodes.items():
        if k.startswith(("Aphi_", "Ephi_")):
            output[k] = L2(u, b.nodes[k], node_volume)
        else:
            output[k] = L2(u[ids], b.nodes[k][ids], gas_volume)
    for k, u in a.cells.items():
        output["cells."+k] = L2(u, b.cells[k], volume)
    return output


def cross(x):
    """Ar/O2 cross-check of the coupled oxygen ICP path against the reference solve."""
    from extraordinaryfem import Project, Result, oxygen, power, silane as si, _core
    from extraordinaryfem.chemistry import KB, EV
    p = Project.from_template("icp_ar_o2").set_parameters(**{"gas.O2": x})
    reference = []
    old = p.solve(progress=lambda i, s: reference.append(dict(s)))
    history = []
    raw, meta = oxygen.icp(old.model, old.mesh, None, lambda i, s: history.append(dict(s)), coupled=True)
    new = Result(old.model, old.mesh, raw, meta)
    power.audit(new)
    oxygen.certify(new)
    ids = np.array(old.mesh.kernel.gas_nodes)
    v = np.array(old.mesh.kernel.volumes)
    errors = {k: L2(a[ids], new.nodes[k][ids], v) for k, a in old.nodes.items() if k in new.nodes}
    # Same initial fields, before the first linear correction. Normalize
    # integrated equation norms against the reference row scales.
    errors0 = {k: abs(value-history[0][k])/max(abs(value), 1.e-30) for k, value in reference[0].items()
               if k.endswith("_residual") or k in ("charge_error", "current_error", "poisson_error", "energy_error")}
    net = oxygen.mechanism().compile()
    rates = np.asarray(new.series["volume_events"]).reshape(len(ids), -1)
    cols = {k.removeprefix("coefficient_"): a for k, a in new.series.items() if k.startswith("coefficient_")}
    names = ["ne", *net.gas[1:]]
    difference = 0.
    for j, node in enumerate(ids):
        c = [new.nodes[k][node] for k in names]
        moments = {k: a[j] for k, a in cols.items()}
        # Frozen C3b map evaluator versus packed channel slots.
        y = net.native.context(c, new.nodes["Tg"][node], new.nodes["Te"][node], moments, {}, [])["rates"]
        difference = max(difference, float(np.max(abs(rates[j]-y)/np.maximum(np.abs(y), 1.e-100))))
    sg = 0.
    for a, b, w, *flux in np.asarray(new.series["charge_faces"]).reshape(-1, 7):
        i, j = int(a), int(b)
        for k in range(4):
            theta = new.series["negative_temperature"] if k == 3 else new.nodes["Tg"][ids]*KB/EV
            u = new.nodes[names[k+1]]
            mu = new.series["mu"+str(k)]
            dv = new.nodes["potential"][ids[i]]-new.nodes["potential"][ids[j]]
            f = _core.charged_face(net.z[k+1], u[ids[i]]/1.e16, u[ids[j]]/1.e16, w, dv,
                                   theta[i], theta[j], .5*(mu[i]+mu[j]))
            # Normalize against gross opposed particle flows at equilibrium.
            scale = (abs(f[1]*u[ids[i]])+abs(f[2]*u[ids[j]]))
            sg = max(sg, float(abs(f[0]*1.e16-flux[k])/max(1.e-100, scale)))
    passed = (old.convergence["converged"] and new.convergence["converged"] and difference < 1.e-12
              and sg < 1.e-12 and max(errors0.values()) < 1.e-10 and max(errors.values()) < 1.e-3)
    print("Ar/O2", x, passed, difference, sg, max(errors0.values()), max(errors.values()), flush=True)
    return dict(x=x, passed=passed, reference_iterations=old.stats["iterations"], iterations=new.stats["iterations"],
                reaction_error=difference, SG_error=sg, first_assembly=errors0, volume_L2=errors,
                reference_id=old.solution_id(), collision_sha256=si.DIGEST, gas_nodes=len(ids))
