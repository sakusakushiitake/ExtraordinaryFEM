"""User-facing inventory built from the actual reaction compiler inputs."""
from __future__ import annotations
from .primitives import AMU
from .resolved import resolve
from .network import LEVEL_EV
from .mixtures import DATABASES, PROVENANCE, PINS, data_directory, _read


def catalog(model):
    resolved=resolve(model)
    mechanism=resolved.mechanism
    if resolved.descriptor.chemistry is None:
        raise ValueError("Select a coupled discharge to list transported species")
    driver,scope=resolved.descriptor.label,resolved.descriptor.scope
    sources=dict(resolved.sources)
    extra={}
    if model.physics is not None:
        from .physics_db import provenance_report
        report=provenance_report(model)
        extra=dict(physics=model.physics.model_dump(),physics_digest=report["physics_digest"],
                   effective_datasets=report["effective_datasets"])
    network=mechanism.compile()
    reactions=[]
    species=[]
    for r in mechanism.reactions:
        formula=(r.applicability or "").removeprefix("native:") if (r.applicability or "").startswith("native:") else None
        reactions.append(dict(id=r.id,reactants=r.reactants,products=r.products,location=r.location,
            coefficient=None if r.moment or formula else r.prefactor,moment=r.moment,source=r.source,
            exponent=r.exponent,temperature=r.temperature,reference=r.reference,activation_ev=r.activation_ev,
            units=r.original_units,orders=r.orders or r.reactants,electrode=r.electrode,incident=r.incident,
            third_body=r.third_body,rate_law=formula,
            reference_rate=dict(value=r.prefactor,Tg_K=300.,Te_eV=1.) if formula else None))
    for item in mechanism.species:
        k=item.id
        idx=network.names.index(k)
        parents=[r for r in mechanism.reactions if k in r.products]
        moments=[r.moment for r in parents if r.moment]
        walls=[r.id for r in mechanism.reactions if r.location=="surface" and k in r.reactants]
        energy=item.formation_ev
        if energy is None and driver!="CoupledDriver":
            energy=LEVEL_EV.get(k,{"He":0.,"He_meta":19.82}.get(k))
        species.append(dict(id=k,phase=item.phase,mass_amu=network.masses[idx]/AMU,charge=item.charge,
                            composition=item.composition,formation_ev=energy,impact_moments=moments,
                            wall_reactions=walls,driver=driver))
    external={}
    for gas in sorted(model.parameters.gas.keys()&PROVENANCE.keys()):
        if model.physics and gas in model.physics.datasets:
            continue
        for filename,digest in PINS.items():
            if not filename.startswith(gas+"_"):
                continue
            try:
                _read(data_directory(),filename)
                status="verified"
            except (OSError,ValueError):
                status="missing_or_mismatched"
            external[filename]=dict(source=PROVENANCE[gas],database=DATABASES[gas],sha256=digest,status=status)
    return dict(**extra,schema="species-v1",driver=driver,scope=scope,mode=model.parameters.mode,sources=sources,
                external=external,species=species,reactions=reactions,mechanism_digest=network.digest,
                experimentally_validated=False)
