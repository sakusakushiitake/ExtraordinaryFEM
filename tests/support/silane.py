"""R1 (SiH4/Ar) field comparison, extracted from the retired ``validation/phase4a_validate.py``."""
from validation.helpers import L2, all_fields

MAJOR = ("ne", "Te", "Tg", "potential", "Ar", "H2", "SiH4", "SiH3", "SiH2", "H", "Si2H6",
         "Ar_plus", "H2_plus", "H3_plus", "SiH3_plus", "SiH2_plus", "SiH3_minus")


def compare(a, b):
    """Gas CV, EM P1/cell and boundary Gauss weighted errors. Keep
    near-zero residual fields in their own absolute and relative table."""
    fields = all_fields(a, b)
    assert a.surface.keys() == b.surface.keys()
    surf = {k: L2(v, b.surface[k], a.surface["area"]) for k, v in a.surface.items()}
    physical = {k: v for k, v in fields.items() if "residual" not in k}
    physical_wall = {k: v for k, v in surf.items() if "residual" not in k}
    absolute = {f"{group}.{k}": float(abs(v-getattr(b, group)[k]).max())
                for group in ("nodes", "surface") for k, v in getattr(a, group).items() if "residual" in k}
    rate = a.stats["deposition_A_min"]
    return dict(field_L2=fields, surface_L2=surf, residual_max_abs=absolute,
                physical_L2=max(physical.values()), surface_physical_L2=max(physical_wall.values()),
                major_L2=max(fields[k] for k in MAJOR if k in fields),
                all_L2=max(max(fields.values()), max(surf.values())),
                deposition_relative=abs(b.stats["deposition_A_min"]/rate-1) if rate else None,
                delta_cv_pp=100*(b.stats["deposition_cv"]-a.stats["deposition_cv"]),
                both_certified=bool(a.convergence["converged"] and b.convergence["converged"]),
                same_iterations=a.stats["iterations"] == b.stats["iterations"],
                same_initial=a.metadata["effective_initial_hash"] == b.metadata["effective_initial_hash"])
