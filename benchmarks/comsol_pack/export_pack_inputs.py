"""Export SHA-256-pinned public inputs for the COMSOL 6.4 / v2027 cross-validation pack.

Exports ONLY public CC BY 4.0 IAA-2023 (Schmalzried 2023) cross-section subsets
already bundled in ExtraordinaryFEM, plus analytical frozen-conductivity reference
tables for Case C0. Zero proprietary or third-party licensed data is touched.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import re
import sys
from pathlib import Path

PACK_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACK_DIR.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
from scipy.special import j0

from extraordinaryfem.chemistry import DIGEST, EV, HEADER, ME

INPUTS_DIR = PACK_DIR / "inputs"
IAA_GZ = REPO_ROOT / "extraordinaryfem" / "data" / "iaa-2023.txt.gz"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def extract_bolsig_blocks(raw_text: str, targets: tuple[str, ...]) -> tuple[str, list[dict]]:
    """Extract verbatim BOLSIG+ / LXCat blocks for selected target species."""
    chunks = re.split(r"(?m)^\s*-{5,}[ \t]*\r?$", raw_text)
    out_blocks: list[str] = [
        f"# Public IAA-2023 (Schmalzried 2023, CC BY 4.0) subset for targets: {', '.join(targets)}",
        f"# DOI: https://doi.org/10.5281/zenodo.8192503",
        f"# Uncompressed source SHA-256: {DIGEST}",
        "",
    ]
    manifest_rows: list[dict] = []
    counts = dict.fromkeys(targets, 0)
    for header, body in zip(chunks[::2], chunks[1::2]):
        matches = list(HEADER.finditer(header))
        if len(matches) != 1:
            continue
        match = matches[0]
        kind = match.group(1)
        lines = [ln.strip() for ln in header[match.end() :].strip().splitlines() if ln.strip()]
        if not lines:
            continue
        label = lines[0]
        target = re.split(r"\s|->|<->", label)[0]
        if target not in counts:
            continue
        idx = counts[target]
        counts[target] += 1
        # Keep standard BOLSIG+ header + delimiter + energy-sigma pairs
        block_header = header[match.start() :].strip()
        block_body = body.strip()
        out_blocks.append(block_header)
        out_blocks.append("-----------------------------")
        out_blocks.append(block_body)
        out_blocks.append("-----------------------------")
        out_blocks.append("")
        threshold = 0.0
        if kind not in ("ELASTIC", "EFFECTIVE") and len(lines) >= 2:
            try:
                threshold = float(lines[1].split()[0])
            except ValueError:
                threshold = 0.0
        manifest_rows.append(
            {
                "target": target,
                "index": idx,
                "kind": kind,
                "label": label,
                "threshold_eV": threshold,
            }
        )
    return "\n".join(out_blocks).rstrip() + "\n", manifest_rows


def export_c0_profiles() -> dict[str, str]:
    """Export analytical frozen-conductivity reference CSVs along C0 probe lines."""
    spec = json.loads((PACK_DIR / "cases_spec.json").read_text(encoding="utf8"))
    digests = {}
    j01 = 2.404825557695773

    # C0-icp radial & axial profile table
    c0_icp = next(c for c in spec["cases"] if c["case_id"] == "C0_icp_frozen_em")
    R = c0_icp["geometry"]["R_m"]
    H = c0_icp["geometry"]["H_plasma_m"]
    ne0 = c0_icp["physics"]["frozen_drude_profile"]["ne0_m3"]
    nu = c0_icp["physics"]["frozen_drude_profile"]["nu_m_s"]
    omega = 2.0 * np.pi * c0_icp["physics"]["frequency_Hz"]

    p_path = INPUTS_DIR / "C0_icp_frozen_sigma_samples.csv"
    with p_path.open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["line", "r_m", "z_m", "ne_m3", "nu_m_s", "sigma_re_S_m", "sigma_im_S_m"])
        for r in np.linspace(0.0, R, 31):
            z = 0.065
            ne = ne0 * max(1e-3, float(j0(j01 * r / R) * np.sin(np.pi * z / H)))
            sig = ne * EV * EV / (ME * complex(nu, omega))
            w.writerow(["radial_z65mm", f"{r:.6f}", f"{z:.6f}", f"{ne:.6e}", f"{nu:.6e}", f"{sig.real:.6e}", f"{sig.imag:.6e}"])
        for z in np.linspace(0.0, H, 21):
            r = 0.060
            ne = ne0 * max(1e-3, float(j0(j01 * r / R) * np.sin(np.pi * z / H)))
            sig = ne * EV * EV / (ME * complex(nu, omega))
            w.writerow(["axial_r60mm", f"{r:.6f}", f"{z:.6f}", f"{ne:.6e}", f"{nu:.6e}", f"{sig.real:.6e}", f"{sig.imag:.6e}"])
    digests[p_path.name] = sha256_bytes(p_path.read_bytes())

    # C0-swp subcritical & overdense profile table
    c0_swp = next(c for c in spec["cases"] if c["case_id"] == "C0_swp_frozen_em")
    R = c0_swp["geometry"]["R_m"]
    H = c0_swp["geometry"]["H_plasma_m"]
    omega = 2.0 * np.pi * c0_swp["physics"]["frequency_Hz"]
    eps0 = 8.8541878128e-12

    s_path = INPUTS_DIR / "C0_swp_frozen_eps_samples.csv"
    with s_path.open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["subcase", "r_m", "z_m", "ne_m3", "nu_m_s", "eps_re", "eps_im"])
        for sub in c0_swp["physics"]["subcases"]:
            ne0 = sub["ne0_m3"]
            nu = sub["nu_m_s"]
            for z in np.linspace(0.0, H, 21):
                r = 0.030
                ne = ne0 * max(1e-3, float(j0(j01 * r / R) * np.sin(np.pi * z / H)))
                sig = ne * EV * EV / (ME * complex(nu, omega))
                eps = 1.0 + sig / (1j * omega * eps0)
                w.writerow([sub["subcase_id"], f"{r:.6f}", f"{z:.6f}", f"{ne:.6e}", f"{nu:.6e}", f"{eps.real:.6f}", f"{eps.imag:.6f}"])
    digests[s_path.name] = sha256_bytes(s_path.read_bytes())
    return digests


def export_all() -> dict:
    INPUTS_DIR.mkdir(parents=True, exist_ok=True)
    raw_bytes = gzip.decompress(IAA_GZ.read_bytes())
    actual_digest = sha256_bytes(raw_bytes)
    if actual_digest != DIGEST:
        raise ValueError(f"IAA-2023 digest mismatch: expected {DIGEST}, got {actual_digest}")
    raw_text = raw_bytes.decode("utf-8-sig")

    files_manifest = {}
    for fname, targets in (
        ("iaa2023_Ar_bolsig.txt", ("Ar",)),
        ("iaa2023_Ar_O2_O_bolsig.txt", ("Ar", "O", "O2")),
    ):
        text, blocks = extract_bolsig_blocks(raw_text, targets)
        dest = INPUTS_DIR / fname
        dest.write_text(text, encoding="utf8", newline="\n")
        files_manifest[fname] = {
            "sha256": sha256_bytes(dest.read_bytes()),
            "bytes": dest.stat().st_size,
            "targets": list(targets),
            "block_count": len(blocks),
        }

    c0_digests = export_c0_profiles()
    for fname, dig in c0_digests.items():
        files_manifest[fname] = {"sha256": dig, "bytes": (INPUTS_DIR / fname).stat().st_size}

    manifest = {
        "schema_version": 1,
        "source_id": "iaa-2023",
        "source_license": "CC BY 4.0",
        "source_uncompressed_sha256": DIGEST,
        "files": files_manifest,
    }
    mpath = INPUTS_DIR / "manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf8", newline="\n")
    print(f"Exported COMSOL pack inputs to {INPUTS_DIR} ({len(files_manifest)} files).", flush=True)
    return manifest


if __name__ == "__main__":
    export_all()
