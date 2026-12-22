# Open RF discharge profiles

The files argon20.csv, argon40.csv and argon80.csv are unchanged copies of
the 20, 40 and 80 Pa argon data tables by Markus M. Becker, Hanno Kählert,
Anbang Sun and Detlef Loffhagen (2019), [Benchmark data for fluid modelling
of low-pressure CCRF discharge plasmas](https://doi.org/10.34711/inptdat.72),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Downloaded on
2026-12-15 UTC. The file names were shortened. The authors do not endorse
ExtraordinaryFEM. Column one is z/d. The four density columns are in
10¹⁵ m⁻³ and refer to PIC-ITAP, PIC-INP, Fluid-DDAn and Fluid-DDA53.

| Data | SHA-256 |
|---|---|
| [20 Pa](https://www.inptdat.de/dataset/60dbcdd4-8be4-4f41-896c-e725bdb37fe2/resource/ceb3f641-fa38-4165-9c67-0ebb517d4c32/download/node72_data-table_ni_ar20pa.csv) | `0b9365e4f6e038f9c378881e0cc0d71af4593361a06815d900de2b520ae5e101` |
| [40 Pa](https://www.inptdat.de/dataset/60dbcdd4-8be4-4f41-896c-e725bdb37fe2/resource/0276f0b1-b839-4500-972b-bed5d0b9c130/download/node72_data-table_ni_ar40pa.csv) | `95a418205e877f442f59d78c6d41dc3d1fb2502171a3f60f70d90b9238ef4fb4` |
| [80 Pa](https://www.inptdat.de/dataset/60dbcdd4-8be4-4f41-896c-e725bdb37fe2/resource/5d2db3a0-78ed-40b2-991a-544381cbd1d5/download/node72_data-table_ni_ar80pa.csv) | `78256a54aa040c4d3f658dd042aa588363723f91136f9ad5f1ce18f1ee7b643c` |

The related [paper by M. M. Becker et al.](https://oa.tib.eu/renate/server/api/core/bitstreams/02797560-45dd-4d1c-bed2-f7c16706ed86/content) specifies
a 25 mm gap, a 300 K gas and a 13.56 MHz voltage with peak amplitude 90,
70 and 60 V, respectively. See Tables 1, 4 and 5. The default verification
cases here have lower numerical resolution than the paper.

## Measurement coordinates recovered from published figures

The three CSV files below contain numerical readings from the plotted curves
or markers, in SI units except where column headings specify other units.
These are estimates limited by plot resolution, overlapping marks and
rounding. They are not the authors' raw measurement files. Neither the
observations nor their uncertainties were adjusted to match the solver.
The PDFs are not shipped. Extraction uses PyMuPDF and the listed
`python -m validation.digitize_… paper.pdf` modules. Sources accessed
2026-12-15 UTC.

* `../yasaka_fig4.csv` uses Y. Yasaka, N. Tobita and A. Tsuji (2013),
  [Control of plasma profile in microwave discharges via inverse-problem approach](https://da.lib.kobe-u.ac.jp/da/kernel/90002679/90002679.pdf),
  AIP Advances 3, 122102, Fig. 4, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/).
  `digitize_yasaka` uses the median centre of each coloured curve at 5 mm
  intervals up to 150 mm, interpolates obscured points, and rounds
  ion saturation current density to 0.1 A/m². Columns identify incident
  power on the inner port in W. The repository adds a dated cover sheet.
* `kang_2011.csv` uses numerical observations in Figs. 6.9 and 6.12 of
  Namjun Kang (2011), [Modeling and experimental study of low pressure
  inductively coupled discharges](https://utheme.utoulouse.fr/files/original/bd778b608f38b24c1991fc98741e04eee8b53ecb.pdf),
  doctoral thesis, Université Toulouse III – Paul Sabatier. See also
  the [associated paper](https://doi.org/10.1088/0963-0252/20/4/045015).
  `digitize_kang` maps the positions of the measured markers onto the
  linear or logarithmic axis, retaining four significant digits for
  reproducibility. Missing readings are empty, never zero. No license to
  redistribute the dissertation or its illustrations is presumed.
* `shin_2022.csv` uses J.-H. Shin, Y.-H. Kim, J.-B. Park, D.-C. Kim,
  Y.-W. Kim, J.-S. Kim and J.-S. Yoon (2022),
  [A Study on the Characteristics of Inductively Coupled Plasma Nitridation Process](https://doi.org/10.3390/coatings12101372),
  Coatings 12, 1372, Fig. 3, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  `digitize_shin` converts vector coordinates into point estimates and
  half the plotted bar lengths. The bars are not interpreted as 95%
  confidence intervals.

| File | SHA-256 |
|---|---|
| yasaka_fig4.csv | `fc638303990231ee5bebf3a4d48c363bf0f3c7975ac54c5763ba54d503c12ceb` |
| kang_2011.csv | `ddca5805fd4e3e2a5f73993d4db8147f418faf9662318caf876a2e14c2017e2a` |
| shin_2022.csv | `d1d0cb3064943849e0e614672157d848ea2836145e733e22771afbd9c106003c` |

## Ar/N₂ kinetics references (Phase 0)

`singh_2000.csv`, `kimura_2010.csv` and `henriques_2002.csv` share one schema:
`dataset,gas,pressure_mTorr,power_W,Ar_fraction,observable,value,unit,source_loc,notes`.
Blank cells mean the paper does not state the condition. The PDFs (cataloged in
`docs/references/README.md`) are local only and are not shipped. Values were
read on 2026-12-22 with PyMuPDF from the local copies:

* **Table / text values** (`source_loc` = `Table …` or `Sec. …`) are transcribed
  from the PDF text layer without change. Singh & Graves (2000) Tables I–III,
  including the O₂ Table III rows tagged `gas=O2`. Singh powers are *net generator*
  power including transmission and matching losses, not absorbed power.
  Kimura & Kasugai (2010) Tables I–IV are global-model reaction sets. Only a few
  of their rate inputs are kept, under `model_*` observables.
* **`VECTOR-EXTRACTED`** (Kimura 2010, Figs. 4, 5, 6, 9) are marker centres from
  the PDF vector drawing coordinates, with axes calibrated on the drawn tick marks.
  Ar fractions are the nominal 50–95 % values (positions agree within 0.6 %).
  Kimura reports Pabs = 200 W absorbed. Ar(4s) is only a global-model output in
  this paper and is not tabulated.
* **`FIGURE-READ`** (Singh Figs. 9/10, Henriques Figs. 2, 3, 5, 8, 10) are raster
  readings: filled-marker centroids or curve pixel rows, with axes calibrated on
  tick pixels. Singh EEPF readings are about ±10 %. D₃ = 1 − f₀(3)/√(f₀(2)f₀(4)) is
  computed from the unrounded readings; negative values indicate a flat shoulder
  rather than a local dip. Singh Fig. 7 (450 W) is not tabulated because its 60 and
  100 mTorr curves overlap at 2–4 eV. Henriques markers hidden by the theory curves
  were omitted rather than guessed. Paired Henriques readings at one Ar fraction
  (two lines) are averaged, or geometric-averaged for Ar(³P₂), and the notes give
  both readings. Part II reports no N₂ Tv and gives no launcher power per figure.
