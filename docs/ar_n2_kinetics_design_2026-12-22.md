# EFEM Ar/N₂ Kinetics Upgrade — Consensus Design Specification

- **Date**: 2026-12-22
- **Authors**: Antigravity & Astra 6.3 (`gpt-6.3-astra`) — independent reading of 20 primary references + multi-round technical review
- **Target Regimes**:
  - **Primary**: 10–60 Pa (~75–450 mTorr) Ar/N₂ ICP & SWP
  - **Secondary**: 2–3 Torr (267–400 Pa) Ar/N₂ SWP & ICP
- **Primary Corpus**: 20 local PDFs cataloged in [`docs/references/README.md`](references/README.md) (all copyrighted PDFs remain local and gitignored).
- **Status**: Implemented & validated through **Phase 4 (Waves 1–7, complete)**; all new controls remain opt-in with legacy defaults preserved (`Model()`/`Mechanism()` byte-identical) and accessible via `ar_n2_physics(level="validated" | "full" | "high_pressure")` / `Project.with_ar_n2_physics(...)`.

---

## 1. Executive Consensus Matrix

| Topic | Consensus Design Decision | Nominal Value / Closure | Uncertainty / Ablation Variants | Primary Sources |
|---|---|---|---|---|
| **Electron-impact predissociation** | Target physical default: full threshold-aware IAA restoration (`iaa_full`) | Restore Table 11.6 $\eta_{\mathrm{pd}}$ on `N2/18..34`; gate `N2/20` ($a\,^1\Pi_g$) at $\ge 9.7537\text{ eV}$ and `N2/19` ($C\,^3\Pi_u$) at $\ge 12.14\text{ eV}$ | Keep `legacy` (`N2/17` only) and `core4` (`18,22,24,26`); pair with $\gamma_N$ factorial sweep | Schmalzried (2023) Eq. (11.65) & Table 11.6; Lofthus & Krupenie; Ajello (2017); Cosby (1993) |
| **$\mathrm{Ar}_m + \mathrm{N}_2$ branching** | Preserve total quenching (`3.2e-17`); split 50:50 direct $B/C$; **reject** direct `2N` default | `Ar_to_C = 1.60e-17`, `Ar_to_B = 1.60e-17`, `Ar_to_2N = 0` | `Ar_to_B.gas_heat_ev` staged: `0.52` (control) / `2.10` (half) / `4.197` (full) + explicit unresolved-energy ledger | Kolts et al. (1977); Klages et al. (2020) |
| **Forward $\mathrm{Ar}^+ + \mathrm{N}_2$ CT** | Keep $v=0\text{–}3$ measured rates; revise $v \ge 4$ reference center | $k_f(0..3) = [0.12, 3.0, 7.6, 7.6]\times 10^{-16}$; $k_f(v\ge 4) = 1.0\times 10^{-16}\ \mathrm{m^3/s}$ | Bracket $k_f(v\ge 4) \in \{0,\ 1.2\times 10^{-17}\text{ (legacy)},\ 1.0\times 10^{-16},\ 7.6\times 10^{-16}\}$ | Viggiano & Morris (1993) Table I & Fig. 3 |
| **Reverse $\mathrm{N}_2^+ + \mathrm{Ar}$ CT & cold/hot $\mathrm{N}_2^+$** | Normalized 2-group algebraic closure ($v^+=0$ cold, $v^+\ge 1$ hot) with scaled quadratic root | $k_{r,c}=9.2\times 10^{-18}$, $k_{r,h}=3.83\text{–}4.0\times 10^{-16}$, $k_{hc}=5.2\times 10^{-16}$, $k_{ch,\mathrm{eff}}=4.15\times 10^{-16}\ \mathrm{m^3/s}$; $\beta_e = 1 - 0.917 p_0 - 0.083 p_1$ | $k_{hc}\in[3.32, 6.2]\times 10^{-16}$; $k_{ch,\mathrm{eff}}\in\{0, 2.08, 4.15, 8.30\}\times 10^{-16}$; $k_{hc,\mathrm{Ar}}\in[0, 1.2\times 10^{-17}]$; $\beta_e \pm 0.1$ | Kato et al. (1996) Tables 1–2; Kato et al. (1998) Table 1; Kato (2005) |
| **$\mathrm{N}^+ \leftrightarrow \mathrm{N}_2^+$ & $\mathrm{Ar}^+ + \mathrm{N}$** | **Disable** broken endothermic `n_charge_transfer = 1e-16`; add exothermic $\mathrm{N}_2^+ + \mathrm{N}$ + excited $\mathrm{N}^+$ channels; exclude $\mathrm{Ar}^+ + \mathrm{N}$ | `n_charge_transfer = 0`; R25: $7.2\times 10^{-19}(T_g/300)$; R26 ($v=4\text{–}6$): $2.0\times 10^{-17}$; R27 ($\mathrm{N}_2(A)$): $2.0\times 10^{-17}\ \mathrm{m^3/s}$ | Compare against Singh & Graves (2000) Table II $\mathrm{N}^+:\mathrm{N}_2^+:\mathrm{N}_3^+$ | Thorsteinsson (2009) Table 2; Bogaerts (2009) Table 3 #34; Viggiano (1993) p. 3527 |
| **$\mathrm{N}_2(A)$ pooling & quenching gas heat** | Adopt Pintassilgo (2017) `4.0 / 0.4 eV` primary + paired $\mathrm{N}_2(X, v=2)$ vib injection; keep B→A, $\mathrm{N}(^2D,^2P)$ baseline `0 eV` | `A_pool_B = 4.0 eV` (+ $v=2$), `A_pool_C = 0.4 eV` (+ $v=2$); `B_to_A = 0 eV` | Guerra (2004) `2.0 / 0.4 eV` (+ $v=8/2$); `B_to_A` sensitivity `0.18 / 0.86 eV` | Pintassilgo & Guerra (2017); Guerra et al. (2004) |
| **Anharmonic V–V gas heating** | Opt-in 16-level detailed-balance $H_{VV}(T_g, T_v)$ in `vibration.py` as intermediate bridge (V2), gated by offline 46-level state-to-state check (V3) | Exact IAA $\Delta_{vw}$ ladder + `-expm1(...)` diagonal-preserving table | Explicitly document single-$T_v$ Boltzmann vs Treanor plateau limitation before 2–3 Torr claims | Guerra et al. (2004) Eq. (31); Pintassilgo & Guerra (2017) Eq. (3) |
| **$\mathrm{Ar}(4s)$ resonance states** | **Two separate populations** from the outset (`Ar_res4` = $1s_4$/`Ar/1`, `Ar_res2` = $1s_2$/`Ar/2`) with continuous escape-factor trapping | Distinct $A_j$ (`1.19e8` vs `5.10e8 s^-1`), $k_{Q,\mathrm{N}_2}$ (`0.8e-17` vs `5.4e-17`), and Doppler optical depth ($k_{0,2}/k_{0,4}\approx 4.07$) | Optically thin vs continuous $\eta(\tau_j)$ vs strong-trapping asymptotic; pressure broadening check at 2–3 Torr | Klages et al. (2020) Table 1; Siepa et al. (2014); Zhu & Pu (2010) |
| **Cluster ions ($\mathrm{N}_3^+, \mathrm{N}_4^+$)** | Reduced reaction-budget screening (`chem_model.py` + post-solve diagnostic) **before** expanding C++ 3-ion transport | Include $\mathrm{N}_2(a')$ associative ionization (`C41, C42`), 3-body clustering (`Böhringer`), breakup (`C51` & `R29`), bimolecular $\mathrm{N}_3^+$ (`R28/reverse`) | Sweep $\xi_{\mathrm{Ar}}\in\{0,0.1,0.3,1\}$, $b_4\in\{0.5,0.9,1.0\}$, $T^{-1.64}$ vs $T^{-3.8}$ above 400 K | Böhringer & Arnold (1982); Guerra (2004); Thorsteinsson (2009); Singh & Graves (2000) |
| **$\mathrm{ArN} / \mathrm{ArN}^+ / \mathrm{ArN}_2^+$** | **Defer** (no bulk Ar/N₂ model in 0.1–850 Pa requires them) | Absent from default | Revisit only if mass-resolved diagnostics show appreciable fraction | Kimura (2010); Henriques (2002); Bogaerts (2009) |

---

## 2. Key Technical Debates & Mutual Corrections During Review

Our two-round discussion between Antigravity and Astra 6.3 resolved five subtle scientific points that directly changed the final specification:

1. **`core4` vs `iaa_full` predissociation**: Astra initially preferred restoring only the 4 principal singlets (`18, 22, 24, 26`) due to uncertainty in `a`, `c'4`, `G`, `F`. Antigravity verified directly from `extraordinaryfem/data/iaa-2023.txt.gz` headers that `N2/17` (`N2*(N+N)`) was built by subtracting **all** Table 11.6 $\eta_{\mathrm{pd},j}\sigma_j$ terms from Cosby (1993), so `core4` alone leaves a **19.9–45.8% deficit** at $T_e = 1.5\text{–}3.0\text{ eV}$. Astra confirmed this numerically and revised the target physical configuration to `iaa_full` (keeping `legacy` and `core4` for ablation).
2. **`a 1Πg` vs `C 3Πu` dissociation gates**: Astra originally proposed a universal 12.14 eV gate; Antigravity pointed out that $a\,^1\Pi_g$ spin-orbit predissociates to $2\,\mathrm{N}(^4S)$ near 9.76 eV (not 12.14 eV). Astra cross-checked Lofthus & Krupenie (breaking-off at $v'=6, J'=13$, $9.774 \pm 0.006\text{ eV}$) and Ajello et al. (2017, yield 0.1229 at 100 eV) and adopted distinct gates: **9.7537 eV for `N2/20` ($a\,^1\Pi_g$)** and **12.14 eV for `N2/19` ($C\,^3\Pi_u$)**.
3. **Franck–Condon indexing in `kato1996` Table 2**: Antigravity initially read $q_{1,0}=0.0780$ as the neutral $v=1 \to v^+=0$ overlap. Astra enlarged Table 2 and caught that $q_{v,v'}$ has **ionic $v$ first, neutral $v'$ second** ($0.0780$ is $v'=0 \to v^+=1$, not $v'=1 \to v^+=0$). Using Franck–Condon closure $\sum_{v\ge 1} q_{0,v} \lesssim 0.083$, we converged on the rigorously justified proxy $\beta_{e,\mathrm{proxy}} = 1 - 0.917 p_0 - 0.083 p_1$ with $\pm 0.1$ sensitivity for $A/B$ ionic-state cascades.
4. **Upward ionic vibrational transfer $U$ & detailed balance**: Antigravity initially proposed $0.5 k_L = 4.15\times 10^{-16}\ \mathrm{m^3/s}$ as a symmetric-CT lower bound forcing $f_h \to 1 - p_0$. Astra demonstrated from Kato (1998) Table 1 that $0.5 k_L$ is a charge-exchange scale rather than a vibrational-transfer minimum, and that $\omega_e(\mathrm{N}_2^+) < \omega_e(\mathrm{N}_2)$ ($\Delta_1 \approx 0.019\text{ eV}$) shifts equilibrium $k_{\mathrm{up}}/k_{\mathrm{down}} = \exp(\Delta_1/k_B T_g) \approx 1.22\text{–}2.09$. We converged on $k_{ch,\mathrm{eff}} = 4.15\times 10^{-16}$ as a nominal engineering estimate with explicit sweep $\{0, 2.08, 4.15, 8.30\}\times 10^{-16}\ \mathrm{m^3/s}$.
5. **Single-$T_v$ anharmonic V–V heating**: Antigravity proposed adding exact detailed-balance $H_{VV}(T_g, T_v)$ on EFEM's existing 16-level ladder; Astra verified the thermodynamic identities ($Q_{VV}=0$ at $T_v=T_g$, sign flip, exact energy conservation) and proved analytically that a Treanor distribution gives $Q_{VV}=0$ with $5\text{–}16\times$ larger $p_{15}$ at $T_g=900\text{ K}$ than an iso-energetic Boltzmann VDF. Result: implement $H_{VV}$ as opt-in **Phase 3A** (`V2`) and require an offline 46-level state-to-state benchmark (**Phase 3B**, `V3`) before making quantitative 2–3 Torr heating claims.

---

## 3. Electron-Impact Predissociation Restoration (`iaa-2023`)

### 3.1 Exact Block Mapping (Zero-Based N₂ Indices in `extraordinaryfem/collision_data.py`)

In `extraordinaryfem/data/iaa-2023.txt.gz`, `N2/17` is defined by Schmalzried (2023) Eq. (11.65) as $\sigma_{\mathrm{rd}}(\epsilon) = \sigma_{\mathrm{diss}}(\epsilon) - \sum_j \eta_{\mathrm{pd},j}\sigma_j(\epsilon)$. Every $\eta_{\mathrm{pd},j}$ is pinned in the dataset header and Thesis Table 11.6 (noting a prose/table swap of 0.88 vs 0.96 between $b$ and $b'$ that shifts total 3 eV dissociation by only 0.17%):

| N₂ Block | State | Native $E_{\mathrm{th}}$ [eV] | Table 11.6 $\eta_{\mathrm{pd}}$ | Incident-Energy Gate | Mode Membership |
|---:|---|---:|---:|---|---|
| 17 | Residual `N2*(N + N)` | 9.7537 | 1.00 | Native | `legacy`, `core4`, `iaa_full` |
| 18 | $b\,^1\Pi_u$ | 12.4997 | 0.96 | Native | `core4`, `iaa_full` |
| 19 | $C\,^3\Pi_u$ | 11.0320 | 0.0039 | $\epsilon \ge 12.14\text{ eV}$ ($\mathrm{N}(^4S)+\mathrm{N}(^2D)$) | `iaa_full` (reduce surviving `N2_C` source by $(1-\eta_C)$) |
| 20 | $a\,^1\Pi_g$ | 8.5490 | 0.12 | $\epsilon \ge 9.7537\text{ eV}$ ($2\,\mathrm{N}(^4S)$) | `iaa_full` |
| 21 | $c'_4\,^1\Sigma_u^+$ | 12.9344 | 0.15 | Native (uncertain) | `iaa_full` |
| 22 | $b'\,^1\Sigma_u^+$ | 12.8535 | 0.88 | Native | `core4`, `iaa_full` |
| 24 | $c_3\,^1\Pi_u$ | 12.9115 | 1.00 | Native | `core4`, `iaa_full` |
| 26 | $o_3\,^1\Pi_u$ | 13.1030 | 1.00 | Native | `core4`, `iaa_full` |
| 33 | $G\,^3\Pi_u$ | 12.8097 | 1.00 | Native (uncertain) | `iaa_full` |
| 34 | $F\,^3\Pi_u$ | 12.9849 | 1.00 | Native (uncertain) | `iaa_full` |

Blocks 23, 25, 27–32, 35, 36 have zero assigned predissociation yield.

### 3.2 Quantitative Impact (Maxwellian Cross-Check on Bundled `iaa-2023.txt.gz`)

Ratio of reconstructed dissociation rate $k_{\mathrm{diss}}^{\mathrm{tot}} / k_{17}$:

| $T_e$ [eV] | `legacy` | `core4` | `iaa_full` (gated) | `core4` deficit vs `iaa_full` |
|---:|---:|---:|---:|---:|
| 1.5 | 1.000 | 2.245 | 4.144 | 45.8% |
| 2.0 | 1.000 | 2.085 | 3.046 | 31.6% |
| 2.5 | 1.000 | 2.003 | 2.642 | 24.2% |
| 3.0 | 1.000 | 1.955 | 2.441 | 19.9% |
| 4.0 | 1.000 | 1.903 | 2.246 | 15.3% |
| 5.0 | 1.000 | 1.876 | 2.151 | 12.8% |

### 3.3 Two-Stage Energy Accounting
- **Stage 1 (Phase 1A)**: Product-weighted moment $\sigma_{\mathrm{N,events}}(\epsilon) = \sigma_{17}(\epsilon) + \sum_j \eta_j(\epsilon)\sigma_j(\epsilon)$ with **zero modification** to the Boltzmann collision operator, momentum transfer, or electron energy-loss moments (strict regression invariant!). Emit a diagnostic for the sub-origin energy gap on `N2/20` ($9.7537 - 8.549 = 1.2047\text{ eV}$) and `N2/19` ($12.14 - 11.032 = 1.108\text{ eV}$).
- **Stage 2 (follow-up)**: Energy-consistent split of parent cross sections into surviving + predissociating branches preserving $\sigma_{\mathrm{parent}}$ identically, gated by an EEDF regression test.

---

## 4. Bidirectional Charge Transfer & Normalized Two-Group $\mathrm{N}_2^+$ Closure

### 4.1 Forward $\mathrm{Ar}^+(^2P_{3/2}) + \mathrm{N}_2(X,v) \to \mathrm{Ar} + \mathrm{N}_2^+(X, v^+)$ (Viggiano & Morris 1993)

- $k_f(v=0..3) = [1.20\pm 0.30,\; 30\pm 5,\; 76\pm 10,\; 76\pm 15]\times 10^{-17}\ \mathrm{m^3/s}$ ($>90\%$ of $v=0$ produces $v^+=1$, so $\beta_f \approx 0.95$ nominal, sensitivity $[0.90, 1.00]$).
- $k_f(v \ge 4)$: **Reference center `1.0e-16 m^3/s`** (matches Viggiano Fig. 3 plotted fit); explicit sensitivity set $\{0,\; 1.2\times 10^{-17}\text{ (legacy)},\; 1.0\times 10^{-16},\; 7.6\times 10^{-16}\}$.

### 4.2 Reverse $\mathrm{N}_2^+(X, v^+) + \mathrm{Ar} \to \mathrm{N}_2(X, v') + \mathrm{Ar}^+$ & $\mathrm{N}_2^+ + \mathrm{N}_2$ Relaxation (Kato 1996, 1998, 2005)

- Cold reverse CT ($v^+=0$): $k_{r,c} = (9.2\pm 1.3)\times 10^{-18}\ \mathrm{m^3/s}$ (finite SIFT-LIF measurement).
- Hot reverse CT ($v^+\ge 1$): $k_{r,h} = 3.83\times 10^{-16}\ \mathrm{m^3/s}$ (mean of $v^+=1..4$: $[4.00, 4.21, 3.45, 3.66]\times 10^{-16}$; $4.0\times 10^{-16}$ if $v^+=1$-dominated).
- Hot-to-cold cooling by $\mathrm{N}_2(v=0)$: $k_{hc} = 5.2\times 10^{-16}\ \mathrm{m^3/s}$ nominal, sensitivity bracket $[3.32, 6.2]\times 10^{-16}\ \mathrm{m^3/s}$ (Kato 1998 Table 1 Model 3/4: $3.32\times 10^{-16}$ for $v^+=2\to 0$, $5.2\text{–}6.2\times 10^{-16}$ for $v^+=1\to 0$). Nonreactive cooling by Ar: $k_{hc,\mathrm{Ar}} = 0$ nominal, upper bound $1.2\times 10^{-17}\ \mathrm{m^3/s}$ (Kato 2005).
- Cold-to-hot upward transfer by $\mathrm{N}_2(v\ge 1)$: $U = n_{\mathrm{N}_2}(1-p_0)\,k_{ch,\mathrm{eff}}$, with $k_{ch,\mathrm{eff}} = 4.15\times 10^{-16}\ \mathrm{m^3/s}$ nominal engineering estimate and explicit sweep $\{0, 2.08, 4.15, 8.30\}\times 10^{-16}\ \mathrm{m^3/s}$.
- Electron-impact ionization hot yield: $\beta_{e,\mathrm{proxy}}(T_v) = 1 - 0.917 p_0 - 0.083 p_1$ (derived from Kato 1996 Table 2 $q_{0,0}=0.9170$ and FCF completeness), with $\pm 0.1$ sensitivity clamped to $[0,1]$.

### 4.3 Scaled Normalized Algebraic Closure (Native `core/plasma.cpp` & `core/spacecharge.cpp`)

Partition total transported molecular-ion density $n_i = [\mathrm{N}_2^+] = n_c + n_h$ with hot fraction $f_h = n_h/n_i$. Define:
$$
\begin{aligned}
S_h &= \beta_f S_f + \beta_e S_e + \sum_j \beta_j S_j, \qquad S_c = S_{\mathrm{tot}} - S_h, \\
D &= n_{\mathrm{N}_2} p_0 k_{hc} + n_{\mathrm{Ar}} k_{hc,\mathrm{Ar}}, \qquad U = n_{\mathrm{N}_2}(1-p_0) k_{ch,\mathrm{eff}}, \\
\delta &= L_h - L_c = (k_{r,h} - k_{r,c}) n_{\mathrm{Ar}} + (\alpha_h - \alpha_c) n_e + \Delta\nu_{\mathrm{other}}.
\end{aligned}
$$
Scaling through by $n_i$ avoids division by tiny densities:
$$
A' = S_h + n_i U, \qquad B' = S_c + n_i D, \qquad \delta' = n_i \delta.
$$
The unique physical root $f_h \in [0, 1]$ (for $A', B' > 0$, $\delta' \ge 0$) is:
$$
f_h = \frac{2A'}{A' + B' + \delta' + \sqrt{(A' + B' - \delta')^2 + 4B'\delta'}}
$$
(handling degenerate $A'=B'=0$ gracefully). Then $k_{r,\mathrm{eff}} = k_{r,c} + (k_{r,h} - k_{r,c}) f_h$ and $R_r = n_{\mathrm{Ar}} n_i k_{r,\mathrm{eff}}$, applied conservatively to $\mathrm{Ar}^+$ and $\mathrm{N}_2^+$ with **zero net electron source**. Monitor the local Damköhler number $\mathrm{Da}_h = (D + U + L_h)/\nu_{\mathrm{transport}}$ and flag regions where $\mathrm{Da}_h < 10$. Extend `cx_energy` so vibrational energy returned by reverse CT and symmetric exchange is conserved in the neutral vibrational ledger.

### 4.4 Thermal $\mathrm{N}^+ \leftrightarrow \mathrm{N}_2^+$ Correction & $\mathrm{Ar}^+ + \mathrm{N}$ Exclusion

- Set `n_charge_transfer = 0.0` in the target physical configuration (EFEM's current `1.0e-16 m^3/s` for $\mathrm{N}^+ + \mathrm{N}_2 \to \mathrm{N} + \mathrm{N}_2^+$ is 1.05 eV endothermic at thermal energies).
- Add the corpus-supported reactions (Thorsteinsson 2009 Table 2; Bogaerts 2009 Table 3 #34):
  - **R25**: $\mathrm{N}_2^+ + \mathrm{N} \to \mathrm{N}_2 + \mathrm{N}^+$, $k_{25}(T_g) = 7.20\times 10^{-19}(T_g/300)\ \mathrm{m^3/s}$ (immediately expressible in `Mechanism`).
  - **R26**: $\mathrm{N}_2(X, v=4\text{–}6) + \mathrm{N}^+ \to \mathrm{N} + \mathrm{N}_2^+$, $k_{26} = 2.00\times 10^{-17}\ \mathrm{m^3/s}$ (rate-weighted by $p_4+p_5+p_6$ when vibration is enabled, removing the corresponding vibrational energy).
  - **R27**: $\mathrm{N}_2(A) + \mathrm{N}^+ \to \mathrm{N}(^2P) + \mathrm{N}_2^+$, $k_{27} = 2.00\times 10^{-17}\ \mathrm{m^3/s}$ (lumped to $\mathrm{N}$ until Phase 2B adds $\mathrm{N}(^2P)$).
- **Exclude** $\mathrm{Ar}^+ + \mathrm{N} \to \mathrm{Ar} + \mathrm{N}^+$ from the thermal baseline (Viggiano 1993 p. 3527 confirms no thermal reaction; Bogaerts' `4.45e-16` was an unmeasured assumption).

---

## 5. Excited-State Branching, Gas Heating & Vibrational Kinetics

### 5.1 $\mathrm{Ar}_m + \mathrm{N}_2$ Branching (Kolts 1977; Klages 2020)

- Preserve EFEM's total metastable quenching (`3.2e-17 m^3/s`; Klages 7:1 mixture gives `3.35e-17`):
  - `Ar_to_C`: `1.60e-17 m^3/s` ($\mathrm{Ar}_m + \mathrm{N}_2 \to \mathrm{Ar} + \mathrm{N}_2(C)$)
  - `Ar_to_B`: `1.60e-17 m^3/s` ($\mathrm{Ar}_m + \mathrm{N}_2 \to \mathrm{Ar} + \mathrm{N}_2(B)$)
  - `Ar_to_2N`: **`0`** (rejected as default; Klages Eq. 9 bounds resonance dissociation $< 2\times 10^{-19}\ \mathrm{m^3/s}$).
- Staged `gas_heat_ev` ablation (with explicit unresolved internal-energy ledger):
  1. **Branching-only control**: `Ar_to_C = 0.52 eV`, `Ar_to_B = 0.52 eV` (preserves prior total direct heat).
  2. **Intermediate partition**: `Ar_to_C = 0.52 eV`, `Ar_to_B = 2.10 eV` (~50% of 4.197 eV available energy).
  3. **Full local thermalization upper bound**: `Ar_to_C = 0.518 eV`, `Ar_to_B = 4.197 eV`.

### 5.2 Electronic Pooling & Quenching Heat (Pintassilgo 2017; Guerra 2004)

| Process | Rate [m³/s] | Primary `gas_heat_ev` | Paired Vib Injection | Sensitivity Variant |
|---|---:|---:|---|---|
| `A_pool_B`: $2\mathrm{N}_2(A) \to \mathrm{N}_2(B) + \mathrm{N}_2(X,v)$ | $7.7\times 10^{-17}$ | **4.0** (Pintassilgo 2017 R1) | $v=2$ (`0.573 eV`) | `2.0 eV` + $v=8$ (`2.211 eV`, Guerra 2004 C2) |
| `A_pool_C`: $2\mathrm{N}_2(A) \to \mathrm{N}_2(C) + \mathrm{N}_2(X,v)$ | $1.5\times 10^{-16}$ | **0.4** (Pintassilgo 2017 R2) | $v=2$ (`0.573 eV`) | `0.4 eV` + $v=2$ |
| `B_to_A`: $\mathrm{N}_2(B) + \mathrm{N}_2 \to \mathrm{N}_2(A) + \mathrm{N}_2$ | $2.85\times 10^{-17}$ | **0** (vib-favored baseline) | Track unresolved gap | `0.18 eV` (15%), `0.86 eV` (historical 70%) |
| `A_quench_N`, `B_quench_N2`, `a'_quench_N2` | $4\times 10^{-17}$, $1.5\times 10^{-18}$, $1.9\times 10^{-19}$ | **0** (provisional) | Track unresolved gap | Never dump full electronic energy to translation |
| $\mathrm{N}(^2D, ^2P) + \mathrm{N}_2$ (Phase 2B) | $10^{-19}e^{-510/T_g}$, $6\times 10^{-20}$ | **0** (2017 baseline) | Vib-favored | Extreme full-heat sensitivity only |

### 5.3 Vibrational Kinetics & Opt-In Anharmonic V–V Heating (`vibration.py`)

- **Preserve existing V–T $\mathrm{N}_2\text{--}\mathrm{N}$ closure** in `extraordinaryfem/vibration.py` (`0.2×` Guerra 2019 Eq. 24 multiquantum fit with detailed balance).
- **Opt-in Phase 3A (`V2`)**: Precompute $H_{VV}(T_g, T_v) = Q_{VV}/(e n_{\mathrm{N}_2}^2)$ [$\mathrm{eV\,m^3/s}$] on EFEM's exact 16-level IAA energy table:
  $$
  H_{VV}(T_g, T_v) = \sum_{1 \le v < w \le 15} k_{vw}(T_g)\,\Delta_{vw}\,p_v(T_v)p_{w-1}(T_v)\,\left[-\operatorname{expm1}\!\left(-\Delta_{vw}\left(\frac{1}{k_B T_g} - \frac{1}{k_B T_v}\right)\right)\right]
  $$
  where $\Delta_{vw} = E_v + E_{w-1} - E_{v-1} - E_w > 0$, using an identified V–V rate source (Billing & Fisher / FHO) and consistent symmetry factor for identical reactants ($w = v+1$). Apply $\dot{\epsilon}_{\mathrm{vib}}^{VV} = -n_{\mathrm{N}_2} H_{VV}$ and $Q_g^{VV} = +e n_{\mathrm{N}_2}^2 H_{VV}$ from the **same** interpolated quantity (factoring out the temperature affinity so $H_{VV}=0$ holds identically on the $T_v=T_g$ diagonal).
- **Mandatory Limitation & V1–V4 Roadmap**: Because a Treanor distribution gives $Q_{VV}=0$ with $5\text{–}16\times$ larger $p_{15}$ than an iso-energetic Boltzmann VDF at $T_g=900\text{ K}$, **defer** vibrationally assisted dissociation (`guerra2003` C5/C29, requiring $v = 11\text{–}24$) until an offline 46-level state-to-state VDF reference (**V3**, Phase 3B) benchmarks the reduction error and informs a 2-moment spatial closure (**V4**).

---

## 6. Two-State Argon Resonance Kinetics & Radiation Trapping (Phase 2A)

Introduce **two separate neutral tracers** immediately alongside lumped `Ar_meta`:
- **`Ar_res4`** ($1s_4,\ ^3P_1$, block `Ar/1`, 11.62 eV, $\lambda = 106.666\text{ nm}$, $A_4 = 1.19\times 10^8\ \mathrm{s^{-1}}$, $k_{Q,\mathrm{N}_2} = 0.8\times 10^{-17}\ \mathrm{m^3/s}$).
- **`Ar_res2`** ($1s_2,\ ^1P_1$, block `Ar/2`, 11.83 eV, $\lambda = 104.822\text{ nm}$, $A_2 = 5.10\times 10^8\ \mathrm{s^{-1}}$, $k_{Q,\mathrm{N}_2} = 5.4\times 10^{-17}\ \mathrm{m^3/s}$).

Splitting from the outset is mandatory because Doppler line-center optical depth scales as $k_{0,2}/k_{0,4} \approx 4.07$: in strongly trapped plasmas their effective radiative rates $A_{\mathrm{eff},j} = A_j \eta(\tau_j)$ converge while their $\mathrm{N}_2$ quenching rates still differ by **6.7×**, causing their population ratio to shift strongly with gas mixture and geometry.

- Include direct excitation moments (`Ar/1`, `Ar/2`, without double-counting electron energy loss), partitioned reversible electron mixing with `Ar_meta` (do **not** duplicate Kimura's lumped mixing rate across both states!), stepwise ionization, state-specific $\mathrm{N}_2$ quenching, wall deactivation, and a continuous escape factor $\eta(\tau_j)$ (validating optically thin vs continuous vs strong-trapping limits per Siepa 2014; assess pressure broadening before claiming quantitative trapping at 2–3 Torr).

---

## 7. Reduced Screening Protocol for $\mathrm{N}_3^+$ and $\mathrm{N}_4^+$ (Phase 3B → Phase 4 Gate)

Before expanding EFEM's native C++ 3-ion transport solver (`Ar+`, `N2+`, `N+`), run a reduced 0D (`chem_model.py`) + post-solve local field screening study covering both 4–60 Pa and 2–3 Torr:

1. **$\mathrm{N}_3^+$ (relevant even at 4 Pa — Singh & Graves Table II measures $\mathrm{N}_3^+/\mathrm{N}_2^+ = 0.05\text{–}0.08$)**:
   - $\mathrm{N}_2(A) + \mathrm{N}_2^+ \to \mathrm{N} + \mathrm{N}_3^+$ ($k = 5.5\times 10^{-17}\ \mathrm{m^3/s}$, Thorsteinsson)
   - $\mathrm{N} + \mathrm{N}_3^+ \to \mathrm{N}_2(A) + \mathrm{N}_2^+$ ($k = 6.6\times 10^{-17}\ \mathrm{m^3/s}$)
   - Compare both density ratio $n_{\mathrm{N}_3^+}/n_{\mathrm{N}_2^+}$ and Bohm wall-flux proxy $(n_{\mathrm{N}_3^+}/n_{\mathrm{N}_2^+})\sqrt{28/42}$ against Singh & Graves Table II.
2. **$\mathrm{N}_4^+$ (critical gatekeeper at 2–3 Torr — driven by $\mathrm{N}_2(a')$ associative ionization when $T_g \approx 900\text{ K}$)**:
   - Three-body association: $R_{\mathrm{assoc}} = k_{3,N}\,n_{\mathrm{N}_2^+} n_{\mathrm{N}_2}(n_{\mathrm{N}_2} + \xi_{\mathrm{Ar}} n_{\mathrm{Ar}})$, $k_{3,N} = 6.8\times 10^{-41}(300/T_g)^{1.64}\ \mathrm{m^6/s}$ (Böhringer 1982, 45–400 K).
   - Above 400 K sensitivity bracket: reference $T^{-1.64}$ continuation / steep Headley $T^{-3.8}$ matched at 400 K / constant 400 K cap / original Headley fit.
   - Unknown Ar third-body efficiency sweep: $\xi_{\mathrm{Ar}} \in \{0,\ 0.1,\ 0.3,\ 1.0\}$.
   - Associative ionization (Guerra C41/C42): $\mathrm{N}_2(A) + \mathrm{N}_2(a')$ ($1.0\times 10^{-17}$) and $2\mathrm{N}_2(a')$ ($5.0\times 10^{-17}$) with $\mathrm{N}_4^+$ branching $b_4 \in \{0.5,\ 0.9,\ 1.0\}$.
   - Thermal breakup comparison: Guerra C51 $k_b = 2.1\times 10^{-22}\exp(T_g/121)$ vs Thorsteinsson R29 $k_b = 8.67\times 10^{-23}(300/T_g)^{-6.45}\exp(900/T_g)\ \mathrm{m^3/s}$ (emit extrapolation diagnostic outside measured range).
   - Dissociative recombination: $\alpha_4 = 2.0\times 10^{-12}\sqrt{300/T_e[\mathrm{K}]}\ \mathrm{m^3/s}$ producing $2\,\mathrm{N}_2(X)$ (vs $\alpha_2 = 4.8\times 10^{-13}\sqrt{300/T_e[\mathrm{K}]}$ producing $2\,\mathrm{N}$).
   - **Phase 4 trigger**: Expand native C++ ion transport to general positive-ion lists whenever screened $n_{\mathrm{N}_4^+}/n_e$ or $n_{\mathrm{N}_3^+}/n_e$, recombination sink shift, or mass-resolved wafer flux exceeds engineering tolerance (>5–10%).

---

## 8. Unified Phased Implementation Roadmap & Validation Matrix

| Phase | Scope | EFEM Files Touched | Validation Benchmarks & Acceptance Criteria |
|---|---|---|---|
| **0** | Freeze baseline regression snapshots & energy-ledger diagnostics | Validation scripts / tests only | Kang (2011), Shin (2022), Yasaka; exact bit-for-bit baseline preserved |
| **1A** | `legacy` / `core4` / `iaa_full` threshold-gated predissociation moments | `chemistry.py`, `collision_data.py`, rate table tests | Exact EEDF invariance at fixed composition; Cosby reconstruction; factorial `predissociation × γ_N ∈ {0.001, 0.005, 0.01, 0.05, 0.10, 0.20}` on Singh Table II & Kang |
| **1B** | `n_charge_transfer = 0`, R25–R27, constant reverse-CT screening | `network.py`, `vibration.py`, `core/plasma.cpp` | Singh Table II $\mathrm{N}^+/\mathrm{N}_2^+$ (0.11–0.27 at 400–700 W) & Kang `[N]` |
| **1C** | Fixed-total `Ar_to_B`/`Ar_to_C` 50:50 split + pooling heat variants (`4.0/0.4` & `2.0/0.4` eV) + `Ar_to_B` heat ablation | `network.py`, vibrational energy injection | Kang, Henriques $T_g$, total energy-ledger closure |
| **1D** | Normalized scaled 2-group cold/hot $\mathrm{N}_2^+$ closure + `cx_energy` vibrational return + $\mathrm{Da}_h$ diagnostic | `vibration.py`, `core/vibration.hpp`, `core/plasma.cpp`, `core/spacecharge.cpp` | Henriques Part II Fig. 5 (391.4 nm $\mathrm{N}_2^+$ vs Ar%), Kimura (2010), strict charge/electron conservation |
| **2A** | `Ar_res4` + `Ar_res2` tracers, partitioned mixing, continuous escape-factor trapping | `chemistry.py`, `network.py`, `core/plasma.cpp` | Pure-Ar Kang, Yasaka, Kimura $\mathrm{Ar}(4s)$ |
| **2B** | State-resolved $\mathrm{N}(^2D, ^2P)$ and $\mathrm{N}_2(a')$ tracers | `collision_data.py`, `network.py`, `core/plasma.cpp` | Singh Table II, Thorsteinsson (2009), Kimura (2010) |
| **3A** | Opt-in 16-level detailed-balance anharmonic V–V heating $H_{VV}(T_g, T_v)$ | `vibration.py`, `core/vibration.hpp` | 7 numerical invariants ($T_v=T_g$ zero, harmonic zero, sign, $p^2$ scaling, exact vib↔gas conservation, Ar-only zero) + Pintassilgo budgets |
| **3B** | Standalone reduced $\mathrm{N}_3^+/\mathrm{N}_4^+$ screening & offline 46-level state-to-state VDF benchmark | `chem_model.py`, standalone scripts | Singh Table II $\mathrm{N}_3^+/\mathrm{N}_2^+$, Henriques 2 Torr $\mathrm{N}_4^+$, Guerra 2004 Fig. 3 VDF (440 Pa) |
| **4** | General positive-ion C++ transport expansion & 2-moment VDF (if justified by 3B) | `core/plasma.cpp`, `core/spacecharge.cpp` | Species-resolved wafer fluxes, 2–3 Torr SWP |

### Singh & Graves (2000) EEPF & QMS Benchmark Targets
- **Reactor**: Stainless-steel ICP, $D=200\text{ mm}$, $L=100\text{ mm}$, 3-turn coil, 9.5 mm alumina window, 13.56 MHz, probe at $r=0, z=76\text{ mm}$ below window. **Power caveat**: reported power is net generator power (match absorbed power / $n_e$, not raw generator W).
- **Benchmarks**: Table I Ar tail $T_{\mathrm{slope}}$ (3.17 / 2.22 / 1.73 / 1.55 eV at 2 / 10 / 20 / 40 mTorr); Table II N₂ 30 mTorr QMS ($\mathrm{N}^+:\mathrm{N}_2^+:\mathrm{N}_3^+ = 0.11:1:0.08 \to 0.27:1:0.05$, $[\mathrm{N}]/[\mathrm{N}_2] = 1.2\text{–}1.6\%$, $T_w = 300\text{–}387\text{ K}$); Figs. 7/9/10 N₂ & Ar/N₂ EEPF 3 eV vibrational dip $D_3 = 1 - f_0(3)/\sqrt{f_0(2)f_0(4)}$ (vanishes at 50% Ar, two-slope at 75% Ar, 60 mTorr); Table III O₂ ($\mathrm{O}^+/\mathrm{O}_2^+ = 0.40\text{–}0.50$, $[\mathrm{O}]/[\mathrm{O}_2] = 10.4\text{–}16.5\%$) for `icp_ar_o2`.

---

## 9. Remaining Open Scientific Uncertainties (Keep Explicit as Knobs/Diagnostics)

1. **`Ar_m + N2 -> Ar + N2(B)` translational heat partition** (`0.52` vs `2.10` vs `4.197 eV`): not calorimetrically measured; keep unresolved internal-energy accounting explicit.
2. **State-specific upward ionic vibrational transfer $k_{ch,\mathrm{eff}}$** ($U$): Kato (1998) constrained $v=0$ neutral targets; keep $\{0, 2.08, 4.15, 8.30\}\times 10^{-16}\ \mathrm{m^3/s}$ sweep.
3. **Electron-impact ionic vibrational distribution $\beta_e$**: direct X-state FCF proxy omits $A/B$ ionic-state radiative cascades; keep $\pm 0.1$ sensitivity.
4. **High-$v$ VDF & V–V rate matrix**: single-$T_v$ Boltzmann closure cannot represent the Treanor plateau or high-$v$ dissociation; requires Phase 3B offline 46-level reference and documented V–V rate source.
5. **High-$T_g$ (>400 K) $\mathrm{N}_4^+$ clustering, Ar third-body efficiency $\xi_{\mathrm{Ar}}$, and thermal breakup law** (`C51` vs `R29`): expose all three as screening parameters in Phase 3B.
6. **Surface recombination $\gamma_N$**: use one fixed material-specific $\gamma_N$ across each reactor's pressure/power series (never refit per operating point).

---

## 10. Implementation & Final Validation Summary (Phases 0–4, Waves 1–7)

All planned phases through **Phase 4** are implemented on `main`, independently reviewed by separate GPT-6.3-Astra (`effort: high`) advisor sessions at every wave gate, and verified without altering legacy `Model()`/`Mechanism()` defaults or breaking `SiH4`/`O2` validators.

### 10.1 Delivered Presets & Validation Artifacts

| Preset (`ar_n2_physics`) | Scope | Key Modules & Artifacts |
|---|---|---|
| Legacy default (`Model()`) | Unchanged baseline (bit-for-bit identical) | `validation/ar_n2_phase0_baseline.json` (21/21), `validation/ar_n2_phase1a_factorial.json` (54/54) |
| `"validated"` (Waves 1–2) | `iaa_full` predissociation, `fix_n_plus` (R25–R27), 50:50 `Ar_to_B/C` + Pintassilgo 4.0/0.4 eV pooling (`vib_energy_ev` + `unresolved_energy_ledger`), `two_group` `N2+` (`vib_ct_v4_rate=1e-16`, charge-conserving Jacobian) | `core/{mechanism,vibration,spacecharge}.*`, `extraordinaryfem/network.py`, `validation/ar_n2_wave2_validation.json` (16/16) |
| `"full"` (Waves 1–3 + 5) | Adds `two_state` `Ar(4s)` with coupled `Blocks<3>` mixing & continuous trapping, `state_resolved` `N(²D,²P)/N₂(a′)` with Kimura Table III `k43/k44` & `(1-γ_N)` wall return, revised SSH V–V heating (`ssh_suppressed`) | `core/plasma.cpp`, `extraordinaryfem/{vibration,collision_data,chemistry,local_rates}.py`, `validation/ar_n2_wave3_validation.json` (18/21) |
| `"high_pressure"` (Phase 4, Waves 6–7) | Opt-in 60 Pa–3 Torr preset adding native `Blocks<5|6|7>` general positive-ion transport (`cluster_ions="n3_n4"`: `N₄⁺`, `N₃⁺`, coupled ambipolar block, `C41/C42`, `R23/R24/R28/R52`, `C51/R29`, `μ_ref` 2.34e-4 / 1.90e-4) and native `Blocks<2>` two-moment V4 VDF (`vibration_vdf="two_moment"`, 537 KB 1D tables, simplex realizability, strict `< 1e-3` certification) | `core/{spacecharge,momentum,vibration,residual}.*`, `validation/cluster_ion_screening_summary.json`, `validation/vdf_46level_summary.json`, `validation/ar_n2_phase4_final_validation.json` (21/21) |

### 10.2 Key Quantitative Benchmarks

- **Singh & Graves (2000) Table II** (30 mTorr N₂, 400 W abs, `γ_N=0.20`): double ratio `(N⁺/N₂⁺)/(N/N₂)` improved from `0.02` (Phase 1A) → `1.75` (`validated`) → **`13.67`** (`full`) → **`13.13`** (`high_pressure`, Table II band `9.2–16.9`; `N₃⁺/N₂⁺ = 0.0414` bulk / `0.0372` wafer vs Table II `0.05–0.08`, `N₄⁺/nₑ = 1.25%` vol).
- **Guerra (2004) Fig. 3** (440 Pa MW, 46-level V3): `p₃₀` discrepancy vs Fig. 3 dropped from `92.6×` → **`1.39×`** (dominated by unattenuated `1.0×` atomic V–T + open upper dissociation boundary); offline V4 reduced mean error across 38 points vs V2 (`Q_VV`: `19.4% → 1.87%`, `T₀₁`: `80.7% → 5.04%`, `p₄₋₆`: `16.4% → 0.65%`, `p₁₄₋₂₄`: `57.8% → 5.12%`).
- **10–60 Pa primary & 2 Torr secondary self-consistent `high_pressure` (`N₃⁺/N₄⁺ + V4`)**:
  - `10 Pa (50% N₂)`: `N₄⁺ = 0.66%` vol / `0.87%` wafer, `Q_VV = 0.037 W`
  - `30 Pa (50% N₂)`: `N₄⁺ = 2.39%` vol / `3.29%` wafer, `Q_VV = 0.364 W`
  - `60 Pa (50% N₂)`: `N₄⁺ = 4.86%` vol / `7.49%` wafer, `Q_VV = 1.053 W`
  - `60 Pa (90% N₂)`: `N₄⁺ = 14.18%` vol / `29.45%` wafer, `N₃⁺ = 9.56%` vol, `Q_VV = 1.591 W`
  - `2 Torr (50% N₂)`: `N₄⁺ = 35.19%` vol / `72.48%` wafer (`C51` vs `R29`: `34.96%/72.47%`; `ξ_Ar=0..1`: `31.5–41.5%` vol), `N₃⁺ = 12.32%` vol, `Tg_max = 717.0 K`, `Q_VV = 7.638 W`, `|cost_error| ≤ 1.2e-15`.
- **SWP 300 mm (30 Pa, Ar/20% N₂, `high_pressure`, `relaxation=0.12`)**: converged cleanly with `|cost_error| = 7.66e-16`, `|particle_error| = 5.44e-5`, `|vibration_error| = 2.07e-5`, `|gas_energy_error| = 1.02e-4`.

### 10.3 Remaining Open Items as of 2026-12-22

For subsequent implementation and verification of vibrational products,
state-resolved pumping and cold rate tables see [Phase 5](phase5.md) and
the [independent vibrational comparison](phase6.md#振動上限の再構成). The [pure Ar solver study](phase10.md) covers the subsequent global Newton correction.
- **V4 ladder dissociation product coupling**: open upper-boundary escape tracks `vibration_diss_W` separately without yet injecting `2 N` into `heavy()`.
- **Cold electron rate-table floor (`< 0.25 eV`)**: extending `extraordinaryfem/chemistry.py` below `0.25 eV` is required for strict certification of `2 Torr 90% N₂` and `3 Torr 50% N₂` (cold-wall nodes hit the `0.06 eV` floor).
- **Outer global Newton for high-density pure Ar (100–200 mTorr)**: `pure_ar_kang 200mT_continuous` converges in 481 iterations (`ar_res_coupled` + stiff pseudo-time damping), but outer stepwise-ionization feedback remains sensitive to mesh/relaxation.
- **State-resolved e–V pumping in V4**: electron rates still read the low-moment Boltzmann lookup while routing net e–V into `E_lo`.

