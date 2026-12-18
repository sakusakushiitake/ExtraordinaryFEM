# Sol 6.2 作業指示書：COMSOL 6.4 / v2027 交差検証バッチ（分離ラダー C0 → C3）

本ドキュメントは、別環境の **COMSOL Multiphysics（6.4 / v2027：Plasma, RF, AC/DC, CFD, 化学種輸送 等）** を操作するエージェント **Sol 6.2** への自己完結型指示書です。

> [!IMPORTANT]
> **クリーンルーム契約（知的財産・ライセンス遵守）**
> - COMSOL 内蔵の許諾保護データベース・ライセンス保護断面積ファイル・`.mph` バイナリ本体は**一切返却しないでください**。
> - 断面積は本パック同梱の公開データ（`inputs/iaa2023_Ar_bolsig.txt` および `inputs/iaa2023_Ar_O2_O_bolsig.txt`、Schmalzried 2023 / CC BY 4.0）のみを使用してください。
> - 返却物は **`comsol_results/` 配下の 1D プロファイル CSV・スカラー要約 JSON（`*_summary.json`）・モデリング差分所見**のみとしてください。

---

## 1. 実行順序（分離ラダー：必ず上から順に実行）

1往復のバッチで不一致原因を完全に切り分けるため、以下の優先順で実行してください。**C4 は任意枠**であり、C0〜C3 完了まで着手しないでください。

| 優先順 | Case ID | 内容 | COMSOL モジュール | 目的（何を分離するか） |
| :-: | :--- | :--- | :--- | :--- |
| **1** | `C0_icp_frozen_em` | 13.56 MHz 4 ターン ICP（解析的固定 Drude 導電率 $\sigma_p(r,z)$） | AC/DC (`mf`, Frequency Domain, 2D Axisym) | 電磁場 TE（$A_\phi$）離散化とコイル結合・電力積分の純粋照合 |
| **1** | `C0_swp_frozen_em` | 2.45 GHz 単一同軸 SWP（固定 Drude：臨界未満 `subcritical` & 臨界超え `overdense`） | RF (`emw`, Frequency Domain, 2D Axisym TM) | 電磁場 TM（$H_\phi, E_r, E_z$）・同軸ポート $S_{11}$・$\operatorname{Re}(\varepsilon)=0$ 共鳴層離散化の純粋照合 |
| **2** | `C1_pure_ar_icp` | 単純円筒 13.56 MHz 純 Ar ICP（**固定吸収電力** 100/300 W, 20/50 mTorr） | Plasma (`icp`, 2D Axisym) | `core/plasma.cpp` の EEDF・Poisson-SG・Bohm シース境界条件の照合（Maxwellian 先行 → Two-term） |
| **3** | `C2_single_coax_ar_swp` | クリーン単一同軸 2.45 GHz 円筒 Ar SWP（**固定吸収電力** 200/400 W, 20/50 mTorr） | Plasma (`mwpl`, 2D Axisym TM) | 8 スロット共振を除いた純粋 SWP 連成の照合（`core/plasma.cpp` + `Wave::tm`） |
| **4** | `C3_ar_o2_icp` | 13.56 MHz 電気陰性 Ar/O₂ ICP（20 mTorr, 500 W, 10/90 Ar/O₂, $\gamma_O=0.2$） | Plasma (`icp`, COMSOL 6.4 `icp_argon_oxygen` 準拠) | `core/general_plasma.cpp` / `coupled_driver.cpp` の負イオン・電気陰性フロント照合 |
| 任意 | `C4_diagnostic_optional` | Yasaka 2013 2D 環状形状 / SiH₄/Ar 収支仕様 | — | 余力がある場合のみモデリング所見を記述（計算不要） |

すべての厳密な座標・物性・条件・プローブ点数は **`cases_spec.json`** を正本としてください。

---

## 2. 規約・単位・公平性ルール（必須）

1. **時間調和規約・フェーザ換算**:
   - ExtraordinaryFEM は $\exp(+i\omega t)$、**ピーク値フェーザ**（$E_{\mathrm{rms}} = |E|/\sqrt{2}$、$H_{\mathrm{rms}} = |H|/\sqrt{2}$）を採用しています。
   - COMSOL 既定（$\exp(+i\omega t)$、ピーク振幅）でも出力列は必ず **`E_rms_V_m` (`|E|/sqrt(2)`), `H_rms_A_m` (`|H|/sqrt(2)`), `q_mw_W_m3`（時間平均発熱密度 $\frac{1}{2}\operatorname{Re}(\sigma)|E|^2$）** に統一してください。
   - `C0_icp_frozen_em` は線形のまま解いた後、**プラズマ全吸収電力 $P_{\mathrm{abs}} = \int_{\Omega_p} Q_{\mathrm{mw}}\,2\pi r\,dr\,dz = 300.0\text{ W}$** となるよう電界をスケーリングして出力してください（あわせて単位電流あたりの実効コイルプラズマ抵抗 `coil_plasma_resistance_ohm` も記録）。
2. **軸対称ヤコビアン $2\pi r$**:
   - 全積分量（吸収電力、誘電損、壁損失）は必ず `2*pi*r` を掛けた 2D 軸対称体積積分（COMSOL `intop` の Revolution 2D 有効）で算出してください。
3. **時間・メモリ計測（公平比較）**:
   - 使用したスレッド数（`-np`）、線形ソルバ（MUMPS / PARDISO 等）、メッシュ要素数・自由度数（DOF）、**Cold Wall-clock 時間（メッシュ生成〜求解完了）**、および **COMSOL プロセスツリー全体の Peak RSS（MB）** を記録してください。

---

## 3. 実行手順（ルート A：自動スクリプト / ルート B：GUI 手順の両対応）

### ルート A：COMSOL Java API / バッチコマンド自動実行（推奨）

`comsol_java/` に 4 本の Java テンプレート（`C0_FrozenEM.java`, `C1_PureArICP.java`, `C2_SingleCoaxArSWP.java`, `C3_ArO2ICP.java`）を同梱しています。

1. `comsol_java/*.java` の幾何構築コードをベースに、COMSOL 6.4 / v2027 の実環境のフィジックスタグ（`mf`, `emw`, `plas`, `mwpl`）と `inputs/iaa2023_*.txt` の絶対パスを補完してください。
2. コンパイル・バッチ実行例（Windows PowerShell）：
   ```powershell
   comsolcompile comsol_java/C0_FrozenEM.java
   comsol batch -np 6 -inputfile comsol_java/C0_FrozenEM.class -outputfile work_C0.mph -batchlog work_C0.log
   ```
3. Python `mph` ライブラリが利用可能な環境では、`mph.start(cores=6)` 経由で同一の `.mph` モデルをロードし、プローブ線 CSV と `*_summary.json` を直接書き出して構いません。

### ルート B：COMSOL GUI / 既存チュートリアル改造による実行

Java API が使えない場合は、COMSOL GUI で以下の手順により `cases_spec.json` の座標通りに構築してください：

1. **Case C0-icp**: `2D Axisymmetric` → `Magnetic Fields (mf)` → `Frequency Domain (13.56 MHz)`。`cases_spec.json` の 4 領域（`plasma`, `quartz_window`, `air_enclosure`, 4ターン矩形コイル）を作成。プラズマ領域に解析変数 `ne_icp = 2e17*max(1e-3, besselj(0, 2.4048255577*r/0.15)*sin(pi*z/0.08))` と複素導電率 `sigma_icp = ne_icp*e_const^2/(me_const*(5e7 + j*2*pi*13.56e6))` を設定。外周壁は Magnetic Insulation ($A_\phi=0$)。
2. **Case C0-swp**: `2D Axisymmetric` → `Electromagnetic Waves, Frequency Domain (emw)` → `Frequency Domain (2.45 GHz)`、電場成分を **In-plane vector**（TM: $E_r, E_z, H_\phi$）に設定。3つの矩形（`plasma` `0..0.15 × 0..0.10`、`quartz` `0..0.15 × 0.10..0.12`、`coax_air` `0.010..0.023 × 0.12..0.18`）を作成。上端 `z=0.18, r∈[0.010, 0.023]` に `Coaxial Port`（`Pin = 300 W`）、他外周は `PEC`。`subcritical`（`ne0=4e16`）と `overdense`（`ne0=2e17`）の 2 条件を実行。
3. **Case C1**: `C0-icp` と同一形状に `Inductively Coupled Plasma` を設定し、`inputs/iaa2023_Ar_bolsig.txt` をインポート。Ar 準安定種 $\mathrm{Ar}^*$（`Ar/8`, `Ar/9`）、段階電離 $k_{\mathrm{step}} = 6.8\times 10^{-15} T_e^{0.67}\exp(-4.20/T_e)\text{ m}^3/\text{s}$、プーリング $2\mathrm{Ar}^* \to \mathrm{Ar}^+ + \mathrm{Ar} + e$（$6.2\times 10^{-16}\text{ m}^3/\text{s}$）を登録。`Tg = Tw = 300 K` 固定、**吸収電力固定**（100/300 W）で Maxwellian 3 点 → Two-term 2 点を実行。
4. **Case C2**: `C0-swp` と同一の 3 矩形形状に `Microwave Plasma`（TM, 2.45 GHz）を設定し、`inputs/iaa2023_Ar_bolsig.txt` をインポート。吸収電力が `200 W`（20/50 mTorr）および `400 W`（50 mTorr）になるよう入射電力を調整（入射・反射・吸収をすべて記録）。$\operatorname{Re}(\varepsilon)=0$ 付近で安定化パラメータやメッシュ細分化を入れた場合は `modeling_notes` に明記。
5. **Case C3**: COMSOL 6.4 付属の `icp_argon_oxygen` モデルをベースに、形状・コイル位置を `cases_spec.json` の `C3_ar_o2_icp` へ合わせ、断面積を `inputs/iaa2023_Ar_O2_O_bolsig.txt` に差し替えて実行。

---

## 4. 返却ファイル形式（`comsol_results/` 厳密スキーマ）

### 4.1 1D プロファイル CSV（`efem_results/` と同一ファイル名・同一列名）

| 対象ケース | 返却 CSV ファイル名 | 必須ヘッダ列 |
| :--- | :--- | :--- |
| `C0_icp_frozen_em` | `C0_icp_frozen_em_radial.csv` / `_axial.csv` | `r_m,E_rms_V_m,q_mw_W_m3` / `z_m,E_rms_V_m,q_mw_W_m3` |
| `C0_swp_frozen_em` | `C0_swp_subcritical_radial.csv` / `_axial.csv`<br>`C0_swp_overdense_radial.csv` / `_axial.csv` | `r_m,E_rms_V_m,H_rms_A_m,q_mw_W_m3` / `z_m,...` |
| `C1_pure_ar_icp` | `C1_ar_icp_<point_id>_radial.csv` / `_axial.csv` | `r_m,ne_m3,Te_eV,potential_V,Ar_meta_m3` / `z_m,ne_m3,Te_eV,potential_V,q_mw_W_m3` |
| `C2_single_coax_ar_swp` | `C2_ar_swp_<point_id>_radial.csv` / `_axial.csv` | `r_m,ne_m3,Te_eV,potential_V,Ar_meta_m3,Jis_A_m2` / `z_m,ne_m3,Te_eV,potential_V,q_mw_W_m3` |
| `C3_ar_o2_icp` | `C3_ar_o2_icp_radial.csv` / `_axial.csv` | `r_m,ne_m3,O_minus_m3,O2_plus_m3,Ar_plus_m3,Te_eV,potential_V` / `z_m,ne_m3,O_minus_m3,O2_plus_m3,Te_eV,potential_V` |

### 4.2 スカラー要約 JSON（`comsol_results/<case_id>_summary.json`）

```json
{
  "schema_version": 1,
  "case_id": "C1_pure_ar_icp",
  "comsol_version": "6.4",
  "hardware": {
    "os": "Windows 11",
    "cpu_model": "...",
    "physical_cores": 8
  },
  "linear_solver": "MUMPS",
  "discretization": "P2 Lagrange / Curl",
  "threads": 6,
  "elements": 12400,
  "dofs": 48200,
  "cold_wall_s": 18.4,
  "warm_wall_s": 6.2,
  "peak_rss_mb": 1450.0,
  "scalars": {
    "20mTorr_300W_maxwell": {
      "ne_max_m3": 1.23e17,
      "ne_center_m3": 1.15e17,
      "Te_center_eV": 2.45,
      "phi_center_V": 14.2,
      "absorbed_W": 300.0
    }
  },
  "modeling_notes": [
    "Used exact inputs/iaa2023_Ar_bolsig.txt without COMSOL built-in database overrides.",
    "Any sheath/wall reflection or stabilization differences noted here."
  ]
}
```

返却後、EFEM 側で `.\.runtime\Scripts\python.exe benchmarks/comsol_pack/compare_with_comsol.py` を実行すると、全プロファイルの $2\pi r$ 重み付き相対 $L^2$ 差と等精度性能比が自動集計されます。
