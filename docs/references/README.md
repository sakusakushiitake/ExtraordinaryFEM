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

## Key Quantitative Takeaways for EFEM (10–60 Pa & 2–3 Torr)

1. **$\mathrm{ArN}^+$ / $\mathrm{ArN}_2^+$**: None of the four Ar/N₂ discharge models (Kimura 2010 [4–15 Pa], Henriques 2002 [67–267 Pa], Bogaerts 2009 [850 Pa], Thorsteinsson 2009 [0.1–13 Pa]) require $\mathrm{ArN}^+$ or $\mathrm{ArN}_2^+$ to reproduce bulk $n_e, T_e, T_g, [\mathrm{N}], [\mathrm{N}_2^+]$.
2. **Cluster ions ($\mathrm{N}_3^+, \mathrm{N}_4^+, \mathrm{Ar}_2^+$)**:
   - $\mathrm{Ar}_2^+$ remains negligible up to at least 2 Torr (Henriques 2002).
   - In pure/high-N₂ discharges, $\mathrm{N}_3^+$ reaches ~10% of total ions around 100 mTorr (13 Pa, Thorsteinsson 2009).
   - At 0.5–3 Torr (67–400 Pa), associative ionization $\mathrm{N}_2(A)+\mathrm{N}_2(a') \to \mathrm{N}_4^+ + e$ and fast dissociative recombination $e+\mathrm{N}_4^+ \to 2\mathrm{N}_2$ ($2\times 10^{-6}\,(300/T_e)^{1/2}\ \mathrm{cm^3/s}$) contribute noticeably to the ionization/recombination balance (especially at high N₂ fraction; up to ~10% of electron recombination even at 10% N₂ / 850 Pa in Bogaerts 2009).
3. **Highest-impact excited-state gaps vs current EFEM `network.py` / `chem_model.py`**:
   - **$\mathrm{Ar}_m/\mathrm{Ar}_r + \mathrm{N}_2 \to \mathrm{Ar} + 2\mathrm{N}$** ($1.6\text{–}3.6\times 10^{-17}\ \mathrm{m^3/s}$): accounts for 28–74% of N-atom production at 4–15 Pa (Kimura 2010) and is the dominant N-atom source at 850 Pa (Bogaerts 2009). EFEM currently only includes `Ar_to_C`.
   - **Reverse charge transfer $\mathrm{N}_2^+ + \mathrm{Ar} \to \mathrm{N}_2 + \mathrm{Ar}^+$** ($k \approx 2.81\times 10^{-16}\ \mathrm{m^3/s}$): essential to match 391.4 nm $\mathrm{N}_2^+$ Ar-fraction scaling (Henriques 2002 Part II Fig. 5; Kimura 2010 Table IV).
   - **$\mathrm{Ar}(4s_m) \leftrightarrow \mathrm{Ar}(4s_r)$ + Holstein radiation trapping** (Kimura 2010 Table I; Siepa 2014): governs `Ar_meta` density without over-quenching stepwise ionization.
   - **$\mathrm{N}_2(a')$ + associative ionization ($\mathrm{N}_4^+$)** (Henriques 2002 Table IV): becomes important in the 2–3 Torr regime.
