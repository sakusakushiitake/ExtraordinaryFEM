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


def solve_registered_fixture(project, home, initial=None):
    """Use a temporary pinned R1 fixture, including the production preflight."""
    from extraordinaryfem.collision_registry import CollisionRegistry
    from validation.phase2b_4c1 import fixture
    previous=os.environ.get("EFEM_COLLISION_REGISTRY")
    try:
        os.environ["EFEM_COLLISION_REGISTRY"]=str(home/"registry")
        pin=fixture(CollisionRegistry(),home,"full")
        return project.with_registered_collisions(pin).solve(initial=initial)
    finally:
        if previous is None:os.environ.pop("EFEM_COLLISION_REGISTRY",None)
        else:os.environ["EFEM_COLLISION_REGISTRY"]=previous
