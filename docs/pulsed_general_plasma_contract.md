# Pulsed GeneralPlasma engineering contract

The first supported discharge is unbiased He/N₂ on a fixed mesh with prescribed gas temperature and fixed boundary definitions. Keep the existing steady reaction, transport and sheath closures. Reject unsupported mixtures and bias at entry. Treat all results as research outputs.

## One physical step

Split the time grid at drive edges. At accepted time \(t_n\), freeze species inventories, electron energy and any evolving wall reservoirs. Copy those arrays into a trial state. Newton updates, Anderson history, field iterations and pseudo-time stabilization may change the trial state only. On failure discard it, restore the accepted state and retry within the subdivision and work budgets. Stop with the failed interval and diagnostics when either budget is exhausted.

For each fixed control volume \(V\), use backward Euler with outward flux positive. Evaluate sources, losses and fluxes at the new physical time.

\[
\frac{V(n_s^{n+1}-n_s^n)}{\Delta t}+
\sum_f A_f\Gamma_{s,f}^{n+1}=V S_s^{n+1}
\]

\[
\frac{V(u_e^{n+1}-u_e^n)}{\Delta t}+
\sum_f A_f F_{e,f}^{n+1}
=V(Q_{\rm EM}+\mathbf j_e\cdot\mathbf E_{\rm dc}-L_e)^{n+1},
\qquad u_e=\tfrac32 e n_e T_e
\]

Here \(T_e\) is in eV and \(u_e\) in J/m³. Count wall energy in the face flux exactly once. Retain algebraic Poisson and sheath constraints. Include surface charge storage wherever a wall accumulates current. When gas heating is enabled later, advance gas internal energy and account for flow enthalpy and wall heat. Do not apply storage twice through a steady pseudo-time term.

At zero incident power bypass carrier normalization, clear driven fields and set microwave heating exactly to zero. Continue particle, chemistry, electrostatic and energy evolution with the stored state. Report any rate-table or sheath applicability failure. Never inject a positive sustaining power.

## Acceptance before expansion

- Audit species, elemental, charge and energy residuals with physical storage at every accepted step and over a full period. Retain failed attempts and warnings.
- Start at steady constant drive and verify invariance. Perturb the start and check relaxation to the same steady solution.
- Halve every interval on identical physical cycles and compare density, electron energy, afterglow minima and integrated wafer doses against declared tolerances.
- Restart at drive edges and mid-afterglow. Preserve time, phase, mesh and mechanism IDs and every physical inventory. Compare the remaining trajectory and budgets to an uninterrupted run.
- Test rollback by forcing a failed trial. Require identical previous-time inventories on every retry and genuine zero deposited power throughout OFF.

Add O₂ after negative-ion storage, attachment, detachment and mutual neutralization pass these tests under energy-grid refinement. Add H₂ separately after vibrational storage, wall recombination sensitivity and mixed inlet/window diagnostics pass. A grounded sheath approaching zero ends continuation. Preserve the potential floor and report the applicability limit.
