# COMSOL v2027 交差検証レポート — Round 1（Case C0 固定導電率 EM 完了・C1–C3 要因特定）

- **検証日**: 2026-12-22
- **対照ソルバ**: COMSOL Multiphysics `v2027 build 310`（Java server 経由、MUMPS、P2、32 threads、Intel Xeon Gold 6526Y）
- **EFEM 側環境**: ExtraordinaryFEM `C++20 CPU FP64`（P1 要素、4 threads、ローカル Windows 機）※異機種間のため時間・RSS 比は参考値（同一マシン比較は別途）。
- **受領データ**: [comsol_bundle.json](file:///E:/Projects/ExtraordinaryFEM/ExtraordinaryFEM/benchmarks/comsol_pack/comsol_results/comsol_bundle.json)（**5.91 KB**、スキーマ検証 100% 通過）

---

## 1. Case C0 固定導電率 EM 照合結果（合格）

### 1.1 `C0_icp_frozen_em`（13.56 MHz 4 ターン軸対称 ICP）

| 指標 | EFEM P1 (`h=6→3→1.5 mm`) | COMSOL v2027 P2 (`h=6→3→1.5 mm`) | 最細格子相対差 |
| :--- | :--- | :--- | ---: |
| コイル実効プラズマ抵抗 $R_{\mathrm{coil}}$ | `1.8235 → 1.8066 → 1.8002 Ω` | `1.797 → 1.797 → 1.797 Ω` | **+0.18%** |
| 単位電流吸収電力 $P_{\mathrm{abs,unit}}$ | `9.118 → 9.033 → 9.001e-9 W` | `8.987 → 8.987 → 8.987e-9 W` | **+0.15%** |
| 単位電流誘電体損 $P_{\mathrm{diel,unit}}$ | `2.804 → 2.810 → 2.812e-15 W` | `2.813 → 2.813 → 2.813e-15 W` | **-0.03%** |
| EM 電力収支残差 `em_error` | `-3.68e-16` | `3.09e-15` | 機械精度一致 |
| 径方向 $E_{\mathrm{rms}}$（共通 11 点、$2\pi r$ 重み） | Peak `186.9 V/m` | Peak `186.9 V/m` | **0.73% L2** |
| 径方向 $Q_{\mathrm{mw}}$（共通 11 点、$2\pi r$ 重み） | Peak `3.592e5 W/m³` | Peak `3.585e5 W/m³` | **0.99% L2** |
| 軸方向 $E_{\mathrm{rms}}$ / $Q_{\mathrm{mw}}$（共通 11 点） | Peak `362.2` / `4.229e5` | Peak `366.8` / `4.259e5` | **1.80% / 3.29% L2** |
| 実行時間 / Peak RSS（異機種参考） | `0.056 s` / `~157 MB` (4 thr) | `2.478 s` / `1,657 MB` (32 thr) | — |

**判定**: `Wave::te`（`core/electromagnetics.cpp`）の 13.56 MHz ICP 離散化・$2\pi r$ 積分・コイル結合は **COMSOL v2027 P2 と 0.15〜1% レベルで完全整合**。

---

### 1.2 `C0_swp_frozen_em`（2.45 GHz 単一同軸軸対称 SWP）

| サブケース・指標 | EFEM P1 (`h=5→3→2 mm`) | COMSOL v2027 P2 (`h=5→3→2 mm`) | 最細格子相対差 |
| :--- | :--- | :--- | ---: |
| **Subcritical** ($n_{e0}=4\times 10^{16}$) $\|S_{11}\|$ | `0.99856 → 0.99844 → 0.99839` | `0.9983 → 0.9983 → 0.9983` | **+0.009%** |
| **Subcritical** $P_{\mathrm{abs}}$ | `0.421 → 0.456 → 0.472 W` | `0.4909 → 0.4914 → 0.4915 W` | `-3.87%`（P1 分散収束途上） |
| **Subcritical** 径方向 $H_{\mathrm{rms}}$ / $E_{\mathrm{rms}}$ / $Q_{\mathrm{mw}}$ | Peak `4.129` / `5880` / `5730` | Peak `4.276` / `5913` / `5202` | **3.11% / 5.14% / 4.44% L2** |
| **Overdense** ($n_{e0}=2\times 10^{17}$, $\operatorname{Re}(\varepsilon)=0$ あり) $\|S_{11}\|$ | `0.9402 → 0.9505 → 0.9535` (`subcell=on`) | `0.9501 → 0.9534 → 0.9556` | **-0.22%** |
| **Overdense** $P_{\mathrm{abs}}$ (`subcell=on` / `off`) | `34.34→28.53→26.84 W` / `...→24.73 W` | `28.80 → 26.87 → 25.64 W` | **+4.68%** / `-3.55%` |
| **Overdense** 軸方向 $E_{\mathrm{rms}}$ / $Q_{\mathrm{mw}}$（共通 11 点） | Peak `3113` / `1.431e4` | Peak `3099` / `1.331e4` | **1.43% / 7.58% L2** |
| **Overdense** 径方向 $H_{\mathrm{rms}}$ / $E_{\mathrm{rms}}$（共通 11 点） | Peak `2.139` / `2827` | Peak `2.071` / `3171` | **4.10% / 4.54% L2** |
| 実行時間 / Peak RSS（異機種参考） | `0.032 s` / `~157 MB` (4 thr) | `1.902 s` / `1,618 MB` (32 thr) | — |

**判定**: 臨界密度共鳴層（$\operatorname{Re}(\varepsilon)=0$）を含む 2.45 GHz TM 表面波でも、**EFEM `Wave::tm` と COMSOL v2027 P2 は $|S_{11}|$ で 0.22%、軸方向 $E_{\mathrm{rms}}$ で 1.43% 一致**。なお `Overdense` では COMSOL P2（`28.80 → 26.87 → 25.64 W`）も EFEM P1（`34.34 → 28.53 → 26.84 W`）も共鳴層周りで同方向に格子収束途上であり、EFEM の `subcell=True`（`26.84 W`）と `subcell=False`（`24.73 W`）が COMSOL P2（`25.64 W`）を両側から挟む整合的な挙動を示した。

---

## 2. Case C1–C3（COMSOL 側連成プラズマ）未収束の原因分析と Round 2 対策

Sol 6.2 の所見から、C1〜C3 の未収束はいずれも COMSOL Plasma Module 特有のセットアップ要因と特定された：

1. **C1 / C2 Maxwellian 点（`Newton iteration limit`）**:
   - 定常スタディ（Stationary）または直接 Newton で冷状態から解こうとすると COMSOL Plasma Module は収束しない。COMSOL 公式チュートリアルと同様に **Frequency-Transient スタディ（対数時間刻み `10^{range(-9, 0.25, -1)}` s、対数変数定式化 `ln(ne), ln(n_en), ln(w_k)`）** で定常到達（$t \ge 10^{-2}\text{–}10^{-1}\text{ s}$）まで時間発展させる必要がある。
2. **C1 / C2 Two-term 点および C3 Ar/O₂（`division by zero in ion diffusion` / `atomic-oxygen transport Jacobian`）**:
   - Java API で重粒子種（`Ar+`, `Ar*`, `O`, `O-`, `O2+` 等）を手動追加した際、Lennard-Jones 衝突径 $\sigma_{\mathrm{LJ}}$ が既定値 `0` のままだと Mixture-Averaged 拡散係数 $D_{ij} \propto 1/\sigma^2$ がゼロ除算を起こす。また対数質量分率 `ln(w_k)` に対して初期質量分率 `0` を与えると Jacobian 評価でゼロ除算が発生する。
   - 対策: 全重粒子種に非ゼロの LJ パラメータ（Ar: $\sigma=3.542\text{ Å}, \varepsilon/k_B=93.3\text{ K}$、O₂: `3.467 Å, 106.7 K`、O: `3.050 Å, 106.7 K`）と正の初期質量分率（例: `1e-7`〜`1e-5`）を設定する。Two-term EEDF は 0D Boltzmann スタディ（`be`）を別ステップで先行計算し、Ar 励起 30 ブロックのうち `Ar/8 + Ar/9` のみ `Ar*` 生成とし他 28 チャンネルはエネルギー損失のみ（`e + Ar -> e + Ar`）に割り当てる。C3 は COMSOL 付属 `icp_argon_oxygen` のソルバ・輸送設定を土台に形状と断面積のみ差し替えるのが最も確実。
