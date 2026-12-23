# Reference Papers — Ar/N₂, Ar/O₂ & Argon CRM Kinetics

This directory holds 19 journal articles and one doctoral thesis. All `*.pdf` files in this directory are excluded from Git via `.gitignore` and kept locally only.

[論文一覧・DOI・全文公開先](bibliography.md) · [CSV](bibliography.csv) — Full bibliographic details for the local PDFs and papers cited in `docs`. Public copies may include author manuscripts. “Unverified” means no free full text was located.

For the full consensus kinetics specification derived from reading all 20 papers and conducting a joint technical review with Astra 6.3, see [`docs/ar_n2_kinetics_design_2026-12-22.md`](../ar_n2_kinetics_design_2026-12-22.md).

## Catalog (20 Local PDFs)

### Discharge Models, OES & Experimental Benchmarks (9 PDFs)

| Local file | Citation | Regime & Key Content |
|---|---|---|
| `kimura2010_ar_n2_icp.pdf` | T. Kimura & H. Kasugai, *J. Appl. Phys.* **108**, 033305 (2010) | 13.56 MHz Ar/N₂ ICP, 30–110 mTorr (4–15 Pa), Ar 50–95%, 200 W. Langmuir probe EEPF, OES $T_r, T_v, [\mathrm{N}], [\mathrm{N}_2^+]$, global model (Tables I–IV). |
| `thorsteinsson2009_n2.pdf` | E. G. Thorsteinsson & J. T. Gudmundsson, *Plasma Sources Sci. Technol.* **18**, 045001 (2009) | Pure N₂ ICP global model, 1–100 mTorr (0.13–13 Pa), $\mathrm{N}_2(X, v=0\text{–}6)$, $\mathrm{N}_2(A)$, $\mathrm{N}(^4S,^2D,^2P)$, $\mathrm{N}^+, \mathrm{N}_2^+, \mathrm{N}_3^+, \mathrm{N}_4^+$ (Table 2 R25–R29). |
| `singh2000_icp_eedf.pdf` | H. Singh & D. B. Graves, *J. Appl. Phys.* **87**, 4098–4106 (2000) | 13.56 MHz ICP EEPF & QMS benchmark (2–100 mTorr Ar, N₂, O₂, Ar/N₂, Ar/O₂). Table I Ar tail slopes, Table II N₂ $\mathrm{N}^+:\mathrm{N}_2^+:\mathrm{N}_3^+$ & $[\mathrm{N}]/[\mathrm{N}_2]$, Table III O₂. |
| `henriques2002_part1_model.pdf` | J. Henriques, E. Tatarova, V. Guerra & C. M. Ferreira, *J. Appl. Phys.* **91**, 5622 (2002) | 2.45 GHz Ar/N₂ SWP self-consistent model, 0.5–2 Torr (67–267 Pa). Full VDF + EEDF + $\mathrm{N}_2(A,B,C,a',a,w)$ + $\mathrm{Ar}(4s)$ + $\mathrm{N}_2^+, \mathrm{N}_4^+, \mathrm{Ar}^+, \mathrm{Ar}_2^+$ + gas heating. |
| `henriques2002_part2_exp.pdf` | J. Henriques, E. Tatarova, F. M. Dias & C. M. Ferreira, *J. Appl. Phys.* **91**, 5632 (2002) | Companion experiment to Part I (0.5–2 Torr, 200–600 W): probe $n_e$, OES $T_g, T_v, [\mathrm{N}]/[\mathrm{N}_2]$, 391.4 nm $\mathrm{N}_2^+$, $\mathrm{Ar}(^3P_2)$ absorption. |
| `bogaerts2009_ar_n2.pdf` | A. Bogaerts, *Spectrochim. Acta Part B* **64**, 126–140 (2009) | Hybrid MC–fluid model of Ar/N₂ glow discharge (850 Pa, 0.1–10% N₂), 16 species / 74 reactions (note: Table 3 #34 matches Thorsteinsson R25; #28 $\mathrm{Ar}^++\mathrm{N}$ is an unmeasured assumption). |
| `bogaerts2009_ar_o2.pdf` | A. Bogaerts, *Spectrochim. Acta Part B* **64**, 1266–1279 (2009) | Effects of O₂ addition to Ar glow discharges (`icp_ar_o2` reference). |
| `zhu2010_ar_4s.pdf` | X.-M. Zhu & Y.-K. Pu, *J. Phys. D: Appl. Phys.* **43**, 403001 (2010) | Topical review of OES line-ratio methods and Ar / N₂ collisional–radiative models ($<1\text{ Pa}$ to $10^5\text{ Pa}$). |
| `siepa2014_oes_ar.pdf` | S. Siepa, S. Danko, T. V. Tsankov, T. Mussenbrock & U. Czarnetzki, *J. Phys. D: Appl. Phys.* **47**, 445201 (2014) | Ar 14-level ($1s, 2p$) CRM with radiation trapping escape factors ($\eta(k_0 R)$) and molecular-gas quenching regimes (20–1200 Pa). |

### Elementary Kinetics, Cross Sections & Gas Heating (11 PDFs)

| Local file | Citation | Full text | Key Quantitative Content |
|---|---|---|---|
| `viggiano1993_arplus_n2_vibrational_ct.pdf` | A. A. Viggiano & R. A. Morris, *J. Chem. Phys.* **99**, 3526–3530 (1993) | Unverified | State-resolved $\mathrm{Ar}^+(^2P_{3/2})+\mathrm{N}_2(v)$ forward CT (Table I, $v=0\text{–}3$, Fig. 3 $v>3$ fit `1.0e-16`); $>90\%$ $v=0\to v^+=1$; confirms $\mathrm{Ar}^+$ does not react thermally with $\mathrm{N}$. |
| `kato1996_n2plus_ar_charge_transfer.pdf` | S. Kato, J. A. de Gouw, C.-D. Lin, V. M. Bierbaum & S. R. Leone, *Chem. Phys. Lett.* **256**, 305–311 (1996) | Unverified | State-selected $\mathrm{N}_2^+(v^+=0\text{–}4)+\mathrm{Ar}$ reverse CT: $k_r(0)=(9.2\pm 1.3)\times 10^{-18}$, $k_r(1\text{–}4)=3.45\text{–}4.21\times 10^{-16}\ \mathrm{m^3/s}$; Table 2 FCFs ($q_{0,0}=0.9170$). |
| `kato1998_n2plus_vibrational_relaxation.pdf` | S. Kato, V. M. Bierbaum & S. R. Leone, *J. Phys. Chem. A* **102**, 6659–6667 (1998) | Unverified | Isotope-resolved SIFT-LIF $\mathrm{N}_2^+(v^+)+\mathrm{N}_2,\mathrm{O}_2$ multiquantum vibrational relaxation & symmetric CT ($k_L=8.30\times 10^{-16}$, Table 1 branching). |
| `kato2005_ion_review.pdf` | S. Kato, *J. Mass Spectrom. Soc. Jpn.* **53**, 183–202 (2005) | Public | SIFT-LIF review confirming $\mathrm{N}_2^+(v^+=1)+\mathrm{Ar}$ nonreactive quenching upper bound $<1.2\times 10^{-17}\ \mathrm{m^3/s}$ and multiquantum $\mathrm{N}_2^++\mathrm{N}_2$ transfer. |
| `kolts1977_ar_n2_bc_branching.pdf` | J. H. Kolts, H. C. Brashears & D. W. Setser, *J. Chem. Phys.* **67**, 2931–2933 (1977) | Unverified | Flowing afterglow $\mathrm{Ar}(^3P_{0,2})+\mathrm{N}_2$: $k_C/k_{B,\mathrm{direct}}=1.0\pm 0.2$, direct $B$ favors $v'=0,1$. |
| `klages2020_ar_n2_dissociation.pdf` | C.-P. Klages, A. Martinovs, L. Bröcker & D. Loffhagen, *Plasma Process. Polym.* **17**, e2000070 (2020) | Public | Refutes $\mathrm{Ar}_m+\mathrm{N}_2\to \mathrm{Ar}+2\mathrm{N}$ literature misattribution; Table 1 quenching rates for $1s_2\text{–}1s_5$; bounds $k_{\mathrm{diss}}(1s_2)+k_{\mathrm{diss}}(1s_4)<2\times 10^{-19}\ \mathrm{m^3/s}$. |
| `schmalzried2023_thesis.pdf` | A. Schmalzried, PhD thesis, Universidad de Granada (2023) | Public | Primary documentation for EFEM's bundled `iaa-2023.txt.gz` dataset; Eq. (11.65) & Table 11.6 exact predissociation yields $\eta_{\mathrm{pd}}$ subtracted from Cosby (1993). |
| `pintassilgo2017_n2_gas_heating.pdf` | C. D. Pintassilgo & V. Guerra, *Plasma Sources Sci. Technol.* **26**, 055001 (2017) | Unverified | 1–10 Torr N₂ gas heating: pooling R1 (`4.0 eV`) / R2 (`0.4 eV`), non-resonant anharmonic V–V (Eq. 3), multiquantum $\mathrm{N}_2\text{--}\mathrm{N}$ V–T (Eq. 4), B→A sensitivity (`0 / 0.18 / 0.86 eV`). |
| `guerra2003_n2_vib_dissociation.pdf` | V. Guerra, E. Galiaskarov & J. Loureiro, *Chem. Phys. Lett.* **371**, 576–581 (2003) | Public | 0.5–4 Torr N₂ DC glow ESR $[\mathrm{N}]$: vibrationally assisted dissociation $\mathrm{N}_2(A)+\mathrm{N}_2(v=14\text{–}19)$ & $2\mathrm{N}_2(10<v<25)$ above ~1 Torr. |
| `guerra2004_n2_review.pdf` | V. Guerra, P. A. Sá & J. Loureiro, *Eur. Phys. J. Appl. Phys.* **28**, 125–152 (2004) | Public | Comprehensive 1–10 Torr N₂ discharge/afterglow kinetics review: Table 5 (C1–C55, $\mathrm{N}_2(a')$ associative ionization, $\mathrm{N}_4^+$ breakup C51), V–V heating Eq. (31), Fig. 3 440 Pa VDF benchmark. |
| `bohringer1982_n4plus_o4plus_association.pdf` | H. Böhringer & F. Arnold, *J. Chem. Phys.* **77**, 5534–5541 (1982) | Unverified | Three-body association $\mathrm{N}_2^++2\mathrm{N}_2\to \mathrm{N}_4^++\mathrm{N}_2$ ($6.8\times 10^{-41}(300/T)^{1.64}$, 45–400 K) and $\mathrm{O}_2^++2\mathrm{O}_2$ ($4.0\times 10^{-42}(300/T)^{2.93}$, 51–340 K); no Ar third-body data; Wannier $T_{\mathrm{eff}}$ fails. |

## Quick Summary of Priorities (See Full Spec for Equations & Brackets)

1. **10–60 Pa primary regime**:
   - **Phase 1A**: Restore full threshold-gated `iaa-2023` predissociation (`iaa_full`, recovering 2.15–4.14× $k_{\mathrm{diss}}$ relative to residual-only `N2/17`), paired with a factorial $\gamma_N$ check on Singh (2000) & Kang (2011).
   - **Phase 1B–1D**: Disable broken endothermic `n_charge_transfer = 1e-16`; add Thorsteinsson R25–R27; split `Ar_to_C` / `Ar_to_B` 50:50 (reject `Ar_m+N2->2N`); implement normalized scaled 2-group cold/hot $\mathrm{N}_2^+$ closure with Kato (1996/1998) + Viggiano (1993) (`v>=4` center `1.0e-16`).
   - **Phase 2A–2B**: Split `Ar_res4` ($1s_4$) and `Ar_res2` ($1s_2$) with continuous escape-factor trapping; add $\mathrm{N}(^2D, ^2P)$ and $\mathrm{N}_2(a')$.
2. **2–3 Torr (267–400 Pa) secondary regime**:
   - **Phase 1C + 3A**: Add `N2(A)` pooling heat (`4.0 / 0.4 eV` + $v=2$, with `2.0 / 0.4 eV` variant) and opt-in 16-level detailed-balance anharmonic V–V heating $H_{VV}(T_g, T_v)$.
   - **Phase 3B → 4**: Screen $\mathrm{N}_3^+$ and $\mathrm{N}_4^+$ (including $\mathrm{N}_2(a')$ associative ionization, $\xi_{\mathrm{Ar}}$, and high-$T_g$ clustering/breakup brackets) + offline 46-level VDF check before expanding native C++ ion transport.
