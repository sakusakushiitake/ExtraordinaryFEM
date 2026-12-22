# Reference Papers — Ar/N₂, Ar/O₂ & Argon CRM Kinetics

Local reference PDFs stored in this directory (excluded from public Git push via `.gitignore` unless the repository is private and explicitly configured otherwise).

## Catalog

| Local file | Citation | Regime & Key Content |
|---|---|---|
| `kimura2010_ar_n2_icp.pdf` | T. Kimura & H. Kasugai, *J. Appl. Phys.* **108**, 033305 (2010) | 13.56 MHz Ar/N₂ ICP, 30–110 mTorr (4–15 Pa), Ar 50–95%, 200 W. Langmuir probe EEPF, OES $T_r, T_v, [\mathrm{N}], [\mathrm{N}_2^+]$, global model (Tables I–IV: $\mathrm{Ar}_m/\mathrm{Ar}_r/\mathrm{Ar}_{4p}$, $\mathrm{N}_2(A,B,C,a')$, $\mathrm{N}(^4S,^2D,^2P)$). |
| `thorsteinsson2009_n2.pdf` | E. G. Thorsteinsson & J. T. Gudmundsson, *Plasma Sources Sci. Technol.* **18**, 045001 (2009) | Pure N₂ ICP global model, 1–100 mTorr (0.13–13 Pa), Maxwellian–Druyvesteyn EEDF, $\mathrm{N}_2(X, v=0\text{–}6)$, $\mathrm{N}_2(A)$, $\mathrm{N}(^4S,^2D,^2P)$, $\mathrm{N}^+, \mathrm{N}_2^+, \mathrm{N}_3^+, \mathrm{N}_4^+$. |
| `henriques2002_part1_model.pdf` | J. Henriques, E. Tatarova, V. Guerra & C. M. Ferreira, *J. Appl. Phys.* **91**, 5622 (2002) | 2.45 GHz Ar/N₂ SWP self-consistent model, 0.5–2 Torr (67–267 Pa). Full VDF + EEDF + $\mathrm{N}_2(A,B,C,a',a,w)$ + $\mathrm{Ar}(4s)$ + $\mathrm{N}_2^+, \mathrm{N}_4^+, \mathrm{Ar}^+, \mathrm{Ar}_2^+$ + gas heating. |
| `henriques2002_part2_exp.pdf` | J. Henriques, E. Tatarova, F. M. Dias & C. M. Ferreira, *J. Appl. Phys.* **91**, 5632 (2002) | Companion experiment to Part I (0.5–2 Torr, 200–600 W): probe $n_e$, OES $T_g$, $T_v$, $[\mathrm{N}]/[\mathrm{N}_2]$, 391.4 nm $\mathrm{N}_2^+$ (bidirectional $\mathrm{Ar}^+ \leftrightarrow \mathrm{N}_2^+$ validation), absorption $\mathrm{Ar}(^3P_2)$. |
| `bogaerts2009_ar_n2.pdf` | A. Bogaerts, *Spectrochim. Acta Part B* **64**, 126–140 (2009) | Hybrid MC–fluid model of Ar/N₂ glow discharge (850 Pa ≈ 6.4 Torr, 0.1–10% N₂), 16 species / 74 reactions including $\mathrm{N}_3^+, \mathrm{N}_4^+$ and $\mathrm{N}_2(A,B,a',a,w,C)$. |
| `bogaerts2009_ar_o2.pdf` | A. Bogaerts, *Spectrochim. Acta Part B* **64**, 126–140 companion (2009, Ar/O₂ effects) | Effects of O₂ addition to Ar glow discharges (relevant for `icp_ar_o2` validation). |
| `zhu2010_ar_4s.pdf` | X.-M. Zhu & Y.-K. Pu, *J. Phys. D: Appl. Phys.* **43**, 403001 (2010) | Topical review of OES line-ratio methods and Ar / N₂ collisional–radiative models across $<1\text{ Pa}$ to $10^5\text{ Pa}$. |
| `siepa2014_oes_ar.pdf` | S. Siepa, S. Danko, T. V. Tsankov, T. Mussenbrock & U. Czarnetzki, *J. Phys. D: Appl. Phys.* **47**, 445201 (2014) | Ar 14-level ($1s, 2p$) CRM with radiation trapping escape factors ($\eta(k_0 R)$) and molecular-gas quenching regimes (20–1200 Pa). |

## Key Quantitative Takeaways for EFEM (10–60 Pa & 2–3 Torr) — Audited with Astra 6.3

1. **$\mathrm{ArN}$ / $\mathrm{ArN}^+$ / $\mathrm{ArN}_2^+$**: While $\mathrm{ArN}^+$ and $\mathrm{ArN}_2^+$ are physically real molecular ions (detected in spectroscopy and hollow-cathode discharges), none of the four bulk Ar/N₂ discharge models (Kimura 2010 [4–15 Pa], Thorsteinsson 2009 [0.1–13 Pa], Henriques 2002 [67–267 Pa], Bogaerts 2009 [850 Pa]) require them. **Defer** unless mass-resolved measurements show significant abundance under target operating conditions.
2. **REJECT as a default: $\mathrm{Ar}_m + \mathrm{N}_2 \to \mathrm{Ar} + 2\mathrm{N}$**:
   - **Klages et al. (2020)** (*Plasma Process. Polym.* `10.1002/ppap.202000070`) proved the widely copied `3.6e-17` (Bogaerts 2009) and `1.6e-17` (Kimura 2010) dissociation coefficients are misattributed **total quenching rates** of $\mathrm{Ar}(^3P_2)$ and $\mathrm{Ar}(^3P_0)$ (Piper et al. 1973).
   - Primary product measurements (Kolts, Brashears & Setser 1977) establish $k_B/k_C = 1.0 \pm 0.2$ (~50% $\mathrm{N}_2(B)$, ~50% $\mathrm{N}_2(C)$) and no large direct `2N` branch (resonance-state dissociation $< 2\times 10^{-19}\ \mathrm{m^3/s}$). Adding `Ar_m + N2 -> Ar + 2N` on top of `Ar_to_C` (`3.2e-17`) would double-count $\mathrm{Ar}_m$ removal.
3. **Top-priority real gaps in EFEM (10–60 Pa primary regime)**:
   - **P1 — Missing electron-impact predissociation products (`+65%` to `+95%` of $k_{\mathrm{diss}}$)**: The bundled `IAA-2023` dataset intentionally subtracted predissociation from `N2_diss` because electronic excitations (`b 1Πu` 96%, `b' 1Σu+` 88%, `c3 1Πu` 100%, `o3 1Πu` 100%, `a 1Πg` 12%) are tracked separately; EFEM counts their electron energy loss but currently omits their atomic-N product yield!
   - **P2 — Bidirectional charge transfer & endothermic `n_charge_transfer`**:
     - Current EFEM `n_charge_transfer` ($\mathrm{N}^+ + \mathrm{N}_2 \to \mathrm{N} + \mathrm{N}_2^+$, default `1e-16 m^3/s`) is **1.05 eV endothermic** for $v=0$ (Thorsteinsson 2009 restricts it to $v=4\text{–}6$ at `2e-17`, giving $\sim 2.6\times 10^{-19}\ \mathrm{m^3/s}$ at $T_v=3000\text{ K}$ — ~400× lower!).
     - Reverse $\mathrm{N}_2^+ + \mathrm{Ar} \to \mathrm{N}_2 + \mathrm{Ar}^+$ is 0.18 eV endothermic for $v^+=0$ ($\sim 10^{-17}$) and exothermic for $v^+\ge 1$ ($\sim 4\times 10^{-16}$); Henriques' `2.81e-16` implicitly assumes ~70% hot $\mathrm{N}_2^+$ ions and must be swept/modeled carefully rather than blindly hardcoded.
   - **P3 — Complete $\mathrm{Ar}(4s)$ kinetics (`Ar_m` + `Ar_r` + radiation trapping)**: Direct electron excitation to $\mathrm{Ar}_r$ is **2.8–3.1× larger** than to $\mathrm{Ar}_m$ in EFEM's cross sections; adding `Ar_r` with bidirectional mixing + escape factor $\eta(k_0 L_{\mathrm{eff}})$ (Siepa 2014 / Kimura 2010) avoids the destructive one-way quenching collapse.
   - **P4 — $\mathrm{N}_2(X,v)$ vibrationally enhanced dissociation & $\mathrm{N}_2(A)$ additional chemistry** (stepwise ionization, $\mathrm{N}_2(A)+\mathrm{N} \to \mathrm{N}_2+\mathrm{N}(^2P)$).
   - **P5 — $\mathrm{N}(^2D, ^2P)$ & bimolecular $\mathrm{N}_3^+$** ($\mathrm{N}_2(A)+\mathrm{N}_2^+ \to \mathrm{N}+\mathrm{N}_3^+$ reaches ~10% of ions at 100 mTorr in pure N₂, Thorsteinsson 2009).
4. **Top-priority gaps for 2–3 Torr (267–400 Pa secondary regime)**:
   - **P1 — Gas heating $T_g$ (650–1,100 K) & VDF**: EFEM currently omits exothermic gas heating from most built-in excited-state reactions (e.g., $2\mathrm{N}_2(A) \to \mathrm{N}_2(B)+\mathrm{N}_2$ releases up to ~5 eV); $T_g$ shifts $N \propto T_g^{-1}$ and 3-body clustering $\propto T_g^{-3.64}$.
   - **P2 — $\mathrm{N}_2(a')$ + associative ionization + $\mathrm{N}_4^+$**: Henriques Part I Fig. 6(a) shows **$\mathrm{N}_4^+$ reaches 25–45% of positive ions at 2 Torr** (70% N₂ / 30% Ar), and recombines **4.5× faster** than $\mathrm{N}_2^+$ into $2\mathrm{N}_2$ (not $2\mathrm{N}$). Requires screening via `chem_model.py` (`f4 = n4/ne`) and eventual multi-ion transport if $f_4 > 10\%$ or mass-resolved wafer flux is required.
   - **P3–P4**: Bidirectional state-dependent charge transfer, $\mathrm{Ar}(4s/4p)$ + trapping.

