"""BOLSIG+ block reader. Block indices refer to the unfiltered target in DIGEST.
TOTAL and non-transport sections are not collision channels. An unregistered
file must supply its own physical assignments, never guessed from free text.
"""
from dataclasses import dataclass
from pathlib import Path
import gzip
import hashlib
import math
import re

import numpy as np

from .chemistry import DIGEST, HEADER, KB, EV

# Half-open target-local ranges, pinned to the uncompressed file hash.
MAP = {
    "Ar": [(0,1,"elastic"),(1,8,"electronic"),(8,10,"metastable"),(10,31,"electronic"),(31,32,"ionization")],
    "N": [(0,1,"elastic"),(1,11,"electronic"),(11,12,"ionization")],
    "N2": [(0,1,"effective"),(1,2,"ionization"),(2,17,"vibration"),(17,18,"dissociation"),
           (18,19,"electronic"),(19,20,"C"),(20,23,"electronic"),(23,24,"B"),(24,27,"electronic"),
           (27,28,"A"),(28,37,"electronic"),(37,109,"molecular_rotation")],
    "O": [(0,1,"elastic"),(1,4,"atomic_fine_structure"),(4,17,"electronic"),(17,18,"ionization")],
    "O2": [(0,1,"effective"),(1,2,"ionization"),(2,43,"vibration"),(43,44,"vibrational_dissociation"),(44,51,"electronic"),
           (51,52,"complementary_electronic"),(52,53,"dissociative_attachment"),(53,67,"molecular_rotation")],
    "NO": [(0,1,"effective"),(1,2,"ionization"),(2,12,"vibration"),(12,13,"vibration"),
           (13,56,"vibration"),(56,74,"electronic"),(74,75,"complementary_electronic"),
           (75,76,"dissociative_attachment"),(76,102,"molecular_rotation")],
}
ATTACHMENT = {("O2",52):("O_minus","O"), ("NO",75):("N","O_minus")}


@dataclass(frozen=True)
class Block:
    target: str
    index: int
    kind: str
    process: str
    label: str
    threshold: float
    energy: np.ndarray
    sigma: np.ndarray
    multiplicity: int
    products: tuple[str,...]
    # (target, manifold, level), energy in eV, statistical weight
    levels: tuple = ()

    def attachment(self, coefficient):
        from .chem_model import Reaction
        if self.multiplicity or not self.products:
            raise ValueError("No registered electron attachment products")
        return Reaction(id=f"{self.target}_{self.index}", reactants={"e":1,self.target:1},
                        products={s:self.products.count(s) for s in sorted(set(self.products))},
                        prefactor=coefficient, source=f"{DIGEST}/{self.target}/{self.index}")

    def require_boltzmann(self):
        if self.multiplicity == 0 or self.target not in ("Ar","N","N2"):
            raise ValueError("Unsupported Boltzmann target or electron attachment (C3)")


def parse(text, targets, assignments=None):
    """Read transport blocks. Assignments map (target,index) to a physical class."""
    chunks = re.split(r"(?m)^\s*-{5,}[ \t]*\r?$",text)
    result = []
    counts = dict.fromkeys(targets,0)
    for header, body in zip(chunks[::2],chunks[1::2]):
        matches = list(HEADER.finditer(header))
        if not matches:continue
        if len(matches)!=1:raise ValueError("Incomplete collision block")
        match = matches[0]
        lines = header[match.end():].strip().splitlines()
        label = lines[0].strip()
        target = re.split(r"\s|->|<->",label)[0]
        if target not in counts:continue
        i = counts[target]
        counts[target] += 1
        kind = match[1]
        process = (assignments or {}).get((target,i),"unclassified")
        levels = ()
        if kind=="ROTATION":
            lo,hi = (tuple(map(float,line.split()[:2])) for line in lines[1:3])
            if process=="atomic_fine_structure":
                a,b = {1:(2,1),2:(2,0),3:(1,0)}[i]
            else:
                transition = re.fullmatch(r".*\(J=(\d+)-(\d+)\)",label)
                if not transition:raise ValueError(f"Missing level IDs: {label}")
                a,b = map(int,transition.groups())
            levels = (((target,process,a),*lo),((target,process,b),*hi))
            threshold = hi[0]-lo[0]
        elif kind in ("ELASTIC","EFFECTIVE"):
            threshold = 0.
        elif kind=="ATTACHMENT":
            # The O2 mass ratio in line 2 is not an eV threshold.
            eth = re.search(r"\bEth=([+\d.eE-]+)\s*eV",header)
            threshold = float(eth[1]) if eth else 0.
        else:
            threshold = float(lines[1].split()[0])
        raw = np.array([line.split() for line in body.replace("D","E").splitlines() if line.strip()],float)
        if (raw.ndim!=2 or len(raw)<2 or raw.shape[1]!=2 or not np.isfinite(raw).all()
                or raw.min()<0 or not np.all(np.diff(raw[:,0])>0) or not math.isfinite(threshold)):
            raise ValueError(f"Invalid cross sections for {target}/{i}")
        raw.setflags(write=False)
        products = ATTACHMENT.get((target,i),()) if process=="dissociative_attachment" else ()
        result.append(Block(target,i,kind,process,label,threshold,raw[:,0],raw[:,1],
                            {"IONIZATION":2,"ATTACHMENT":0}.get(kind,1),products,levels))
    if not result:raise ValueError("No requested transport blocks")
    return tuple(result)


def legacy_labels(channels, omitted):
    """Preserve the old ABI names and original indices across duplicate exclusions."""
    ids = dict.fromkeys(MAP,0)
    alias = {"metastable":"meta","molecular_rotation":"rotation","ionization":"ion",
             "vibration":"vibration","dissociation":"diss","A":"A","B":"B","C":"C"}
    for index,c in enumerate(channels):
        i = ids[c.gas]
        ids[c.gas] += 1
        if index not in omitted:
            name = next(kind for a,b,kind in MAP[c.gas] if a<=i<b)
            yield alias.get(name,"exc")


def builtin(targets=tuple(MAP)):
    raw = gzip.decompress(Path(__file__).with_name("data").joinpath("iaa-2023.txt.gz").read_bytes())
    if hashlib.sha256(raw).hexdigest()!=DIGEST:raise ValueError("Cross-section digest mismatch")
    table = {(s,i):kind for s in targets for a,b,kind in MAP[s] for i in range(a,b)}
    blocks = parse(raw.decode("utf-8-sig"),targets,table)
    if set(table)!={(b.target,b.index) for b in blocks}:raise ValueError("Block count mismatch")
    return blocks


def populations(blocks, temperature):
    if not math.isfinite(temperature) or temperature<=0:raise ValueError("Positive temperature required")
    levels = {}
    for b in blocks:
        for key,energy,g in b.levels:
            if not (math.isfinite(energy) and math.isfinite(g) and g>0):raise ValueError("Invalid level")
            if levels.setdefault(key,(energy,g))!=(energy,g):
                raise ValueError(f"Conflicting level {key}")
    out = {}
    for group in sorted({k[:2] for k in levels}):
        keys = sorted(k for k in levels if k[:2]==group)
        low = min(levels[k][0] for k in keys)
        w = {k:levels[k][1]*math.exp(-(levels[k][0]-low)*EV/(KB*temperature)) for k in keys}
        z = math.fsum(w.values())
        out.update({k:v/z for k,v in w.items()})
    return out
