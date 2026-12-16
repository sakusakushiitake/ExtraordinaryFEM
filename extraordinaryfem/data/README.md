# Electron impact data

`iaa-2023.txt.gz` is a lossless gzip encoding of **Cross section.txt** by Anthony Schmalzried,
Instituto de Astrofísica de Andalucía (2023), *Bolsig+ format cross section of e-N2, O2, NO, Ar, O, N*,
[v1, Zenodo](https://doi.org/10.5281/zenodo.8192503).
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Retrieved 2026-12-15. Source SHA-256 a203418d62b3ff62d34f0d1d8ad670df27058bd62bb7d88a8f1405a6bdfa1c1b.
Original channel-specific literature references and comments are retained.
Energies in eV, cross sections in m². The included set was compiled for atmospheric discharges.
No claim of low-pressure reactor validation is made.

At run time only the Ar, N₂ and N ground-state targets are selected. Disabled blocks,
bremsstrahlung and gross totals are excluded. For N₂ the effective momentum cross section
is used once. Rotational channels are weighted by populations of the lower J levels.
The N₂ total ionization channel is split between parent and dissociative ionization with
the fraction obtained from the two experimental fits in
[Table V and Eq. 4](https://www.osti.gov/servlets/purl/1543898).
The branching is a model assumption. The original data are unchanged.
Cross sections outside the recorded energy range are zero for inelastic channels and
endpoint-held for elastic/effective data. 
The default two-term model omits higher angular harmonics. Reversible
vibrational exchange can be enabled with `vibration_model="transport"`.
The optional superelastic rates and hot-band estimates are derived at
runtime. They are not additional measurements from the archive.

## Argon electron transport and reaction coefficients

`argon-becker-2017.csv` is a transcription of the two argon tables in
[the published supplement](https://iopscience.iop.org/article/10.1088/1361-6595/aa5cce/data).
Attribution to M. M. Becker, H. Kählert, A. Sun, M. Bonitz and D. Loffhagen,
[Advanced fluid modeling and PIC/MCC simulations of low-pressure ccrf discharges](https://doi.org/10.1088/1361-6595/aa5cce),
Plasma Sources Science and Technology **26**, 044001 (2017).
Licensed under [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/).
Retrieved 2026-12-15 UTC. We removed PDF line numbers and wrapped lines,
combined the tables on their identical energy column and renamed columns.
The energy range is 0.0387782 to 9.91491 eV, 300 K Ar. Units follow the
supplement. ND is in m⁻¹ s⁻¹ and Nμ in m⁻¹ V⁻¹ s⁻¹.
No helium rows are included. The zero-field dissipation frequencies are
zero in the original table, so the DDAn flux uses the next nonzero
frequency there. No change is made to the CSV.

- Original `psstaa5ccesupp1.zip` SHA-256 is `b6fe70311c4b525f6f53961b55ca4b413a9cb87980509c5910020e92d79c8666`.
- LF-normalized CSV SHA-256 is `96d1650ec7b8378cc2f706577873f76bbfb2a28de7ee0c865c43a2f2d949704b`.
- Reproduce with `python -m validation.becker_tables <path-to-zip>` and PyMuPDF.

