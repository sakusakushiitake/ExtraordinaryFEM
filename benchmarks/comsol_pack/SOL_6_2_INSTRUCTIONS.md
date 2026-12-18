# Sol 6.2 作業指示書：COMSOL 6.4 / v2027 交差検証バッチ（分離ラダー C0 → C3・超軽量返却版）

本ドキュメントは、別環境の **COMSOL Multiphysics（6.4 / v2027：Plasma, RF, AC/DC, CFD, 化学種輸送 等）** を **Java サーバー経由（MCP なし）** で操作するエージェント **Sol 6.2** への自己完結型指示書です。

> [!IMPORTANT]
> **クリーンルーム契約 ＆ 帯域制約（数 KB〜最大数十 KB）**
> - COMSOL 内蔵の許諾保護データベース・ライセンス保護断面積ファイル・`.mph` バイナリ本体は**一切返却しないでください**。
> - 断面積は本パック同梱の公開データ（`inputs/iaa2023_Ar_bolsig.txt` および `inputs/iaa2023_Ar_O2_O_bolsig.txt`、Schmalzried 2023 / CC BY 4.0）のみを使用してください。
> - COMSOL 環境から開発環境への返却容量が **数 KB〜最大数十 KB** に限られるため、**1 ファイルの超軽量 JSON（`comsol_results/comsol_bundle.json`、目安 5〜15 KB、上限 30 KB）** に全結果を集約して返却してください。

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
| 任意 | `C4_diagnostic_optional` | Yasaka 2013 2D 環状形状 / SiH₄/Ar 収支仕様 | — | 余力がある場合のみ短い `notes` 所見のみ（計算不要） |

すべての厳密な座標・物性・条件は **`cases_spec.json`** を正本としてください。

---

## 2. Java サーバー経由実行の規約・単位・公平性ルール（必須）

1. **Java サーバー接続（MCP 不使用）**:
   - `comsol_java/C0_FrozenEM.java` 〜 `C3_ArO2ICP.java` の幾何・変数定義をベースに、常駐 COMSOL Java サーバー（`comsolmphserver` 等）へ接続して実行してください（`ModelUtil.connect("localhost", port)` または既存サーバーセッション経由）。
   - `cold_wall_s` は **モデル作成（`ModelUtil.create`）〜メッシュ生成〜求解完了**までの実測秒数とし、サーバー起動時間は除外した旨を `meta.execution_mode = "java_server"` に明記してください。
   - **`server_peak_rss_mb` は必ずクライアントではなく COMSOL サーバープロセス（`comsolmphserver` / 計算用 `java` プロセスツリー）側の Peak Working Set RSS（MB）を記録**してください。
2. **時間調和規約・フェーザ換算**:
   - EFEM は $\exp(+i\omega t)$、**ピーク値フェーザ**（$E_{\mathrm{rms}} = |E|/\sqrt{2}$、$H_{\mathrm{rms}} = |H|/\sqrt{2}$）を使用します。
   - 出力は必ず **`E_rms_V_m`, `H_rms_A_m`, `q_mw_W_m3`（時間平均発熱密度 $\frac{1}{2}\operatorname{Re}(\sigma)|E|^2$）** に統一してください。
   - `C0_icp_frozen_em` は線形のまま解いた後、**プラズマ全吸収電力 $P_{\mathrm{abs}} = \int_{\Omega_p} Q_{\mathrm{mw}}\,2\pi r\,dr\,dz = 300.0\text{ W}$** にスケーリングして出力してください（あわせて `coil_plasma_resistance_ohm` も記録）。
3. **軸対称ヤコビアン $2\pi r$**:
   - 全積分量（吸収電力、誘電損、壁損失）は必ず `2*pi*r` を含む 2D 軸対称体積積分（Revolution 2D）で算出してください。

---

## 3. 超軽量 1 ファイル返却フォーマット（`comsol_results/comsol_bundle.json`：目安 5〜15 KB）

複数 CSV を送る必要はありません。以下の **1 ファイル JSON（`comsol_bundle.json`、スペース省略/minify 可）** に全結果をまとめて返却してください。

### サイズ削減の 3 ルール（精度劣化なし）
1. **プロファイルは等間隔 11 点**（`r = 0, 0.1R, ..., R`、`z = 0, 0.1H, ..., H`）にする。座標配列 `r_m` / `z_m` は等間隔なら**省略可能**（EFEM 側 `compare_with_comsol.py` が自動で `linspace(0, R, 11)` を復元し、EFEM の 61 点基準格子へ補間して $2\pi r$ 重み付き $L^2$ 差を計算します）。
2. **数値は有効数字 4 桁**（例: `1.234e17`, `2.451`, `0.9535`）に丸める（0.01% 精度で 1% 比較目標に対して 100 倍の余裕）。
3. **転送容量に応じた出力ティア選択**:
   - **最小パック（約 3〜5 KB）**: `meta` + 全ケース `C0`〜`C3` の `cases`（スカラー＋時間＋Peak RSS）＋ 主要 5 本の径方向 11 点プロファイル（`C0_icp_radial`, `C0_swp_over_radial`, `C1_20mT_300W_maxwell_radial`, `C2_50mT_200W_maxwell_radial`, `C3_aro2_radial`）。
   - **標準パック（約 8〜15 KB・推奨）**: 上記に加え、下表の主要プロファイル（径方向＋軸方向 11 点）をすべて格納。

### `comsol_bundle.json` 厳密スキーマ（コピペ用テンプレート）

```json
{
  "schema_version": 1,
  "meta": {
    "comsol_version": "6.4",
    "execution_mode": "java_server",
    "threads": 6,
    "linear_solver": "MUMPS",
    "discretization": "P2",
    "cpu_model": "Intel/AMD ...",
    "notes": ["Executed via persistent comsolmphserver; server startup excluded from cold_wall_s."]
  },
  "cases": {
    "C0_icp_frozen_em": {
      "cold_wall_s": 1.2,
      "server_peak_rss_mb": 420.0,
      "elements": 8500,
      "dofs": 17400,
      "scalars": {
        "coil_plasma_resistance_ohm": 1.800,
        "unit_absorbed_W": 0.0,
        "em_error": 1e-12
      },
      "notes": []
    },
    "C0_swp_frozen_em": {
      "cold_wall_s": 2.4,
      "server_peak_rss_mb": 510.0,
      "elements": 9200,
      "dofs": 38000,
      "scalars": {
        "subcritical": {"absorbed_W": 0.47, "S11_mag": 0.9984},
        "overdense": {"absorbed_W": 26.8, "S11_mag": 0.9535}
      },
      "notes": ["Note any stabilization or mesh refinement at Re(eps)=0"]
    },
    "C1_pure_ar_icp": {
      "cold_wall_s": 18.5,
      "server_peak_rss_mb": 1250.0,
      "elements": 7200,
      "dofs": 42000,
      "scalars": {
        "20mTorr_100W_maxwell": {"ne_max_m3": 0, "ne_center_m3": 0, "Te_center_eV": 0, "phi_center_V": 0, "absorbed_W": 100.0},
        "20mTorr_300W_maxwell": {"ne_max_m3": 0, "ne_center_m3": 0, "Te_center_eV": 0, "phi_center_V": 0, "absorbed_W": 300.0},
        "50mTorr_300W_maxwell": {"ne_max_m3": 0, "ne_center_m3": 0, "Te_center_eV": 0, "phi_center_V": 0, "absorbed_W": 300.0},
        "20mTorr_300W_twoterm": {"ne_max_m3": 0, "ne_center_m3": 0, "Te_center_eV": 0, "phi_center_V": 0, "absorbed_W": 300.0},
        "50mTorr_300W_twoterm": {"ne_max_m3": 0, "ne_center_m3": 0, "Te_center_eV": 0, "phi_center_V": 0, "absorbed_W": 300.0}
      },
      "notes": []
    },
    "C2_single_coax_ar_swp": {
      "cold_wall_s": 35.0,
      "server_peak_rss_mb": 1600.0,
      "elements": 8400,
      "dofs": 51000,
      "scalars": {
        "20mTorr_200W_maxwell": {"ne_max_m3": 0, "ne_probe_center_m3": 0, "Te_probe_center_eV": 0, "Jis_area_mean_A_m2": 0, "Jis_area_cv_pct": 0, "incident_W": 0, "reflected_W": 0, "absorbed_W": 200.0},
        "50mTorr_200W_maxwell": {"ne_max_m3": 0, "ne_probe_center_m3": 0, "Te_probe_center_eV": 0, "Jis_area_mean_A_m2": 0, "Jis_area_cv_pct": 0, "incident_W": 0, "reflected_W": 0, "absorbed_W": 200.0},
        "50mTorr_400W_maxwell": {"ne_max_m3": 0, "ne_probe_center_m3": 0, "Te_probe_center_eV": 0, "Jis_area_mean_A_m2": 0, "Jis_area_cv_pct": 0, "incident_W": 0, "reflected_W": 0, "absorbed_W": 400.0},
        "50mTorr_200W_twoterm": {"ne_max_m3": 0, "ne_probe_center_m3": 0, "Te_probe_center_eV": 0, "Jis_area_mean_A_m2": 0, "Jis_area_cv_pct": 0, "incident_W": 0, "reflected_W": 0, "absorbed_W": 200.0}
      },
      "notes": []
    },
    "C3_ar_o2_icp": {
      "cold_wall_s": 42.0,
      "server_peak_rss_mb": 1900.0,
      "elements": 9600,
      "dofs": 98000,
      "scalars": {
        "ne_max_m3": 0,
        "O_minus_max_m3": 0,
        "alpha_0": 0,
        "Te_center_eV": 0,
        "phi_center_V": 0,
        "absorbed_W": 500.0
      },
      "notes": []
    }
  },
  "profiles": {
    "C0_icp_radial": {"E_rms_V_m": [0,0,0,0,0,0,0,0,0,0,0], "q_mw_W_m3": [0,0,0,0,0,0,0,0,0,0,0]},
    "C0_icp_axial": {"E_rms_V_m": [0,0,0,0,0,0,0,0,0,0,0], "q_mw_W_m3": [0,0,0,0,0,0,0,0,0,0,0]},
    "C0_swp_sub_radial": {"E_rms_V_m": [], "H_rms_A_m": [], "q_mw_W_m3": []},
    "C0_swp_over_radial": {"E_rms_V_m": [], "H_rms_A_m": [], "q_mw_W_m3": []},
    "C1_20mT_300W_maxwell_radial": {"ne_m3": [], "Te_eV": [], "potential_V": []},
    "C1_20mT_300W_maxwell_axial": {"ne_m3": [], "Te_eV": [], "potential_V": [], "q_mw_W_m3": []},
    "C1_20mT_300W_twoterm_radial": {"ne_m3": [], "Te_eV": [], "potential_V": []},
    "C1_50mT_300W_twoterm_radial": {"ne_m3": [], "Te_eV": [], "potential_V": []},
    "C2_50mT_200W_maxwell_radial": {"ne_m3": [], "Te_eV": [], "potential_V": [], "Jis_A_m2": []},
    "C2_50mT_200W_maxwell_axial": {"ne_m3": [], "Te_eV": [], "potential_V": [], "q_mw_W_m3": []},
    "C2_50mT_200W_twoterm_radial": {"ne_m3": [], "Te_eV": [], "potential_V": [], "Jis_A_m2": []},
    "C3_aro2_radial": {"ne_m3": [], "O_minus_m3": [], "O2_plus_m3": [], "Te_eV": [], "potential_V": []},
    "C3_aro2_axial": {"ne_m3": [], "O_minus_m3": [], "O2_plus_m3": [], "Te_eV": [], "potential_V": []}
  }
}
```

### プロファイルキーとサンプリング線座標の対応表（すべて等間隔 11 点）

| `profiles` キー | 対象線座標（SI: m） | 省略可能な既定座標軸 | 推奨フィールド |
| :--- | :--- | :--- | :--- |
| `C0_icp_radial` / `_axial` | `z=0.065, r∈[0, 0.150]` / `r=0.060, z∈[0, 0.080]` | `r_m` / `z_m` | `E_rms_V_m`, `q_mw_W_m3` |
| `C0_swp_sub_radial` / `_axial` | `z=0.095, r∈[0, 0.150]` / `r=0.030, z∈[0, 0.100]` | `r_m` / `z_m` | `E_rms_V_m`, `H_rms_A_m`, `q_mw_W_m3` |
| `C0_swp_over_radial` / `_axial` | 同上（`ne0 = 2e17`） | `r_m` / `z_m` | `E_rms_V_m`, `H_rms_A_m`, `q_mw_W_m3` |
| `C1_*_radial` / `_axial` | `z=0.040, r∈[0, 0.150]` / `r=0, z∈[0, 0.080]` | `r_m` / `z_m` | `ne_m3`, `Te_eV`, `potential_V` (+ `Ar_meta_m3`, `q_mw_W_m3`) |
| `C2_*_radial` / `_axial` | `z=0.045, r∈[0, 0.150]` / `r=0, z∈[0, 0.100]` | `r_m` / `z_m` | `ne_m3`, `Te_eV`, `potential_V`, `Jis_A_m2` (+ `q_mw_W_m3`) |
| `C3_aro2_radial` / `_axial` | `z=0.075, r∈[0, 0.300]` / `r=0, z∈[0, 0.150]` | `r_m` / `z_m` | `ne_m3`, `O_minus_m3`, `O2_plus_m3`, `Te_eV`, `potential_V` |

※ もし 11 点以外の点数・不等間隔点で出力する場合は、プロファイル辞書の中に `"r_m": [...]` または `"z_m": [...]` を明示してください。`compare_with_comsol.py` がそのまま補間比較します。

---

## 4. GUI / Model Builder からの構築リファレンス（Java サーバー補助用）

Java テンプレート（`comsol_java/*.java`）でフィジックス詳細を確認する際の対応表：

1. **Case C0-icp**: `2D Axisymmetric` → `Magnetic Fields (mf)` → `Frequency Domain (13.56 MHz)`。プラズマ領域に `ne_icp = 2e17*max(1e-3, besselj(0, 2.4048255577*r/0.15)*sin(pi*z/0.08))`、`sigma_icp = ne_icp*e_const^2/(me_const*(5e7 + j*2*pi*13.56e6))`。外周壁は Magnetic Insulation ($A_\phi=0$)。
2. **Case C0-swp**: `2D Axisymmetric` → `Electromagnetic Waves, Frequency Domain (emw)` → `Frequency Domain (2.45 GHz)`、電場成分 **In-plane vector**（TM）。3 矩形（`plasma` `0..0.15 × 0..0.10`、`quartz` `0..0.15 × 0.10..0.12`、`coax_air` `0.010..0.023 × 0.12..0.18`）。上端 `z=0.18` に `Coaxial Port`（`Pin=300 W`）、他外周 `PEC`。
3. **Case C1**: `C0-icp` と同一形状に `Inductively Coupled Plasma`。`inputs/iaa2023_Ar_bolsig.txt` をインポート。Ar 準安定種 $\mathrm{Ar}^*$（`Ar/8`, `Ar/9`）、段階電離 $k_{\mathrm{step}} = 6.8\times 10^{-15} T_e^{0.67}\exp(-4.20/T_e)\text{ m}^3/\text{s}$、プーリング $2\mathrm{Ar}^* \to \mathrm{Ar}^+ + \mathrm{Ar} + e$（$6.2\times 10^{-16}\text{ m}^3/\text{s}$）。`Tg=Tw=300 K`、**吸収電力固定**（100/300 W）。
4. **Case C2**: `C0-swp` と同一 3 矩形に `Microwave Plasma`（TM, 2.45 GHz）、`inputs/iaa2023_Ar_bolsig.txt`。吸収電力 200 / 400 W になるよう入射電力を設定し、入射・反射・吸収をすべて記録。
5. **Case C3**: COMSOL 6.4 付属 `icp_argon_oxygen` ベースに形状を `cases_spec.json` の `C3_ar_o2_icp` へ合わせ、`inputs/iaa2023_Ar_O2_O_bolsig.txt` を適用。

返却された `comsol_bundle.json` を `benchmarks/comsol_pack/comsol_results/comsol_bundle.json` へ配置し、EFEM 側で次を実行すると自動で比較レポートが出力されます：
```powershell
$env:PYTHONUTF8="1"; .\.runtime\Scripts\python.exe benchmarks/comsol_pack/compare_with_comsol.py
```
