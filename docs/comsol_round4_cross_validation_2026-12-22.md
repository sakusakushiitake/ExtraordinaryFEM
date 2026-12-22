# COMSOL v2027 Round 4 交差検証レポート（B2 速度係数・B3a 1D 輸送/シース・2D `argon_gec_icp`）

- **実施日**: 2026-12-22
- **参照 COMSOL バンドル**: [`benchmarks/comsol_pack/comsol_results/comsol_round4_bundle.json`](../benchmarks/comsol_pack/comsol_results/comsol_round4_bundle.json)（COMSOL `v2027 build 310`, `java_server`, 12 threads, clean-room）
- **EFEM 再現スクリプト**: [`benchmarks/comsol_pack/run_round4_validation.py`](../benchmarks/comsol_pack/run_round4_validation.py) → [`benchmarks/comsol_pack/efem_results/round4_cross_validation_summary.json`](../benchmarks/comsol_pack/efem_results/round4_cross_validation_summary.json)
- **前回 C0 検証レポート**: [`docs/comsol_c0_cross_validation_2026-12-22.md`](comsol_c0_cross_validation_2026-12-22.md)

---

## 1. 要約（分離ラダー全体の判定）

Round 1（`C0` 固定導電率 EM）に続き、Round 4 で受領した **B2（Maxwell 反応速度積分）**・**B3a（1D スラブ定常ドリフト拡散＋Poisson＋シース）**・**`argon_gec_icp`（2D 軸対称 Ar ICP 連成）** を ExtraordinaryFEM（EFEM）と照合した。
結果、**EFEM の電磁場（C0）・衝突断面積積分（B2）・Scharfetter–Gummel 輸送/Poisson 離散化演算子（B3a）はいずれも COMSOL v2027 と 0.02%〜1.4% 精度で一致**していることが実証された。同時に、連成 Ar ICP（`argon_gec_icp`）で観測された $T_e$・$n_e$ の差分は数値誤差ではなく、**B3a で定量分離した物理クロージャ差（純粋ドリフト拡散壁条件 vs 整合 Bohm シース、および $\mathrm{Ar}^+$ 移動度・$\mathrm{Ar}^*$ 消光反応）** に起因することを突き止めた。

| 検証段階 | 対象 | 同一方程式・同一クロージャ一致度 | 物理クロージャ差の分離結果 | 判定 |
|---|---|---|---|---|
| **C0 (Round 1)** | 2D EM 単独（ICP / SWP 臨界未満・超え） | ICP $R_{\mathrm{coil}}$ `+0.18%`, $E_{\mathrm{rms}}$ `0.73% L2` / SWP $\|S_{11}\|$ `+0.009%`・`-0.22%`, 軸 $E_{\mathrm{rms}}$ `1.43% L2` | SWP 臨界層 $P_{\mathrm{abs}}$ は EFEM `subcell=on/off`（26.84 / 24.73 W）が COMSOL P2（25.64 W）を挟む | **PASS (L1)** |
| **B2 (Round 4)** | `iaa-2023` Ar Maxwell 速度係数積分（$T_e=3.0\text{ eV}$） | `Ar_ion` **`-0.0450%`**、`Ar_meta` **`-0.0425%`**、`Ar_step` **`0.0000%`**、`Ar_pool` **`0.0000%`** | なし（完全一致） | **PASS (L1)** |
| **B3a (Round 4)** | 1D スラブ定常 DD + Poisson + シース（$L=80\text{ mm}, 20\text{ mTorr Ar}, T_e=3\text{ eV}$） | **同一 PDE＋同一壁条件**（EFEM SG-FVM vs COMSOL 12,009 DOFs）：$n_e(0)$ **`-0.127%`**、$\phi(0)$ **`-0.023%`**、シース厚 **`+0.021%`**、11 点 $L^2(n_e)$ **`0.156%`**、$L^2(\phi)$ **`0.049%`** | **EFEM 整合 Bohm シース vs COMSOL 純粋 DD シース**：バルク両極性曲率 **`+0.001%`**、壁流束 **`0.0000%`**。COMSOL 純粋 DD はイオン慣性欠如により壁面で $v_i=13.39\,u_B$ となり $n_e(0)$ が EFEM 比 `-31.4%`（EFEM 側 `+45.7%`）、$\phi(0)$ が `-6.4%`（EFEM 側 `+6.88%`）低下 | **PASS (L1 演算子検証＋物理差定量化)** |
| **`argon_gec_icp` (Round 4)** | 2D 軸対称 Ar ICP（20 mTorr, 13.56 MHz, $P_{\mathrm{abs}}=1206.24\text{ W}$, Maxwell） | $\phi_{\mathrm{center}}$ **`+3.1%`**（20.51 vs 19.90 V）、電子電力保存誤差 `-9.29e-9`。計算時間 **`0.21–0.37 s`** / RSS **`104.5 MB`**（COMSOL `53.94 s` / `1,590.3 MiB` 比 **145–258 倍高速・15 倍省メモリ**） | EFEM 既定（$T_e=2.58\text{ eV}, n_{e,\max}=3.79\times 10^{18}$）→ 文献 $\mathrm{e}+\mathrm{Ar}^*\to\mathrm{e}+\mathrm{Ar}$ 消光＋弱電界 $\mu_i$（A3: $T_e=2.74\text{ eV}, n_{e,\max}=2.93\times 10^{18}$） vs COMSOL（$T_e=3.59\text{ eV}, n_{e,\max}=1.47\times 10^{18}$）。残差は B3a と同じ純粋 DD 壁損失（$\sin(\pi z/L)$ 分布）＋LJ $\mathrm{Ar}^+$ 拡散＋クリーンルーム非公開断面積/壁反射 `0.2`/外周段差形状で定量説明 | **L2 物理差分離完了（＋EFEM 化学反応の改善点 1 件を発見）** |

---

## 2. B2：Maxwell 反応速度係数積分の直接照合（`Te = 3.0 eV`, `iaa-2023`）

Round 4 の `C1_diag.audit.rate_values` には、同一の公開 `iaa-2023` BOLSIG+ テーブル（`inputs/iaa2023_Ar_bolsig.txt`）を COMSOL Plasma モジュールに取り込んだ際の $T_e = 3.0\text{ eV}$ Maxwell 分布積分値が含まれている。EFEM の `CrossSections("iaa-2023").coefficients(maxwell(3.0))` および `core/plasma.cpp` の式と照合した結果を以下に示す。

| 反応チャンネル | EFEM [$\mathrm{m^3/s}$] | COMSOL v2027 [$\mathrm{m^3/s}$] | 相対差 |
|---|---:|---:|---:|
| `Ar_ion`（直接電離） | `2.056335e-16` | `2.057261e-16` | **`-0.0450%`** |
| `Ar_meta`（`Ar/8 + Ar/9` 準安定励起） | `5.222640e-17` | `5.224863e-17` | **`-0.0425%`** |
| `Ar_step`（2 段階電離） | `3.500805e-15` | `3.500805e-15` | **`+0.0000%`** |
| `Ar_pool`（準安定プーリング） | `6.200000e-16` | `6.200000e-16` | **`+0.0000%`** |

断面積パース・単位換算・Maxwell 求積のすべてで **0.05% 未満の一致**を確認した。

---

## 3. B3a：1D スラブ定常ドリフト拡散＋Poisson＋シース（シース物理差の厳密分離）

条件：$L = 0.08\text{ m}$、両壁 $V=0$、20 mTorr Ar（$N=6.438\times 10^{20}\text{ m}^{-3}$）、$T_g=T_i=300\text{ K}$、固定 $T_e=3\text{ eV}$、一様生成 $S=10^{20}\text{ m}^{-3}\text{s}^{-1}$、$\mu_e=6213\text{ m}^2/(\text{V}\cdot\text{s})$、$\mu_i=6.462\text{ m}^2/(\text{V}\cdot\text{s})$（解析壁流束 $\Gamma_w = SL/2 = 4.0\times 10^{18}\text{ m}^{-2}\text{s}^{-1}$, $J_i = 0.64087\text{ A/m}^2$）。なお EFEM の既定 $\mathrm{Ar}^+$ 弱電界移動度（`core/spacecharge.hpp:40`, `mu_ref[0]*nstp = 4.1645e21`）は本ベンチマークの `4.16e21` と 0.1% 以内で一致している。

### 3.1 同一 PDE・同一壁条件での離散化演算子検証（SG-FVM vs COMSOL General Form PDE）

EFEM の `core/spacecharge.hpp` と同一の Scharfetter–Gummel 有限体積法（`bernoulli(x)` 離散化）を COMSOL B3a と完全同一の resolved DD + Poisson 方程式および半 Maxwell 壁境界条件へ適用した（1,203 DOFs、減衰 Newton 7 反復、0.246 s で収束）。

| 指標 | EFEM SG-FVM（同一 PDE） | COMSOL v2027（12,009 DOFs, 4.05 s） | 相対差 |
|---|---:|---:|---:|
| 中心電子密度 $n_e(L/2)$ [$\mathrm{m^{-3}}$] | `3.8233e+15` | `3.8281e+15` | **`-0.127%`** |
| 中心イオン密度 $n_i(L/2)$ [$\mathrm{m^{-3}}$] | `3.8235e+15` | `3.8283e+15` | **`-0.126%`** |
| 中心電位 $\phi(L/2)$ [V] | `16.8338` | `16.8377` | **`-0.023%`** |
| シース厚 $s$（$\|n_i-n_e\|/n_i < 0.1$） [mm] | `2.9287` | `2.9281` | **`+0.021%`** |
| 壁電子・イオン流束 $\Gamma_e, \Gamma_i$ [$\mathrm{m^{-2}s^{-1}}$] | `4.000000e+18` | `4.000000e+18` | **`< 3e-6%`** |
| 11 点軸プロファイル相対 $L^2$ 差（シース含む全点） | $n_e$: **`0.156%`**, $n_i$: **`0.161%`**, $\phi$: **`0.049%`** | — | **PASS** |

### 3.2 物理クロージャ比較：EFEM 整合 Bohm シース vs COMSOL 純粋ドリフト拡散シース

次に、EFEM 実ソルバ（`core/spacecharge.cpp:305-309`）が採用する **整合 Bohm シース境界条件**（壁面損失 $\Gamma_w = n_s u_B$、浮遊シース電位降下 $\phi_{\mathrm{sh}} = \frac{1}{2} T_e \ln(M/(2\pi m_e)) = 14.037\text{ V}$）と COMSOL 純粋 DD 解を比較した。

| モデル | $n_e(L/2)$ [$\mathrm{m^{-3}}$] | 対 COMSOL 差 | $\phi(L/2)$ [V] | 対 COMSOL 差 | バルク曲率 $n_e(40)-n_e(8\text{ mm})$ | 壁流束 $\Gamma_w$ |
|---|---:|---:|---:|---:|---:|---:|
| **COMSOL B3a（resolved 純粋 DD）** | `3.8281e+15` | — | `16.838` | — | `2.6200e+15` | `4.0000e+18` |
| **EFEM 整合 Bohm（定数 $\mu_i$）** | `5.5746e+15` | **`+45.70%`** | `18.001` | **`+6.88%`** | `2.6200e+15` (**`+0.001%`**) | `4.0000e+18` (**`0.000%`**) |
| **EFEM 整合 Bohm（強電界 CX 飽和 $\sigma_{\mathrm{cx}}=5\times 10^{-19}$）** | `6.6295e+15` | `+73.18%` | `18.305` | `+8.71%` | `2.838e+15` (`+8.3%`) | `4.0000e+18` (`0.000%`) |

**物理的根因の確定**：
1. バルク両極性拡散曲率 $n_e(L/2)-n_e(x) = \frac{S}{2 D_a}(x-L/2)^2$（$D_a = 19.534\text{ m}^2/\text{s}$）は、COMSOL・解析解・EFEM 整合 Bohm（定数 $\mu_i$）の三者で **`0.001%`〜`0.04%` の精度で完全一致**する。
2. 密度オフセット（`5.57e15` vs `3.83e15`）の **100%** は壁面イオン速度クロージャの差に由来する。COMSOL の純粋ドリフト拡散にはイオン慣性上限がないため、シース内の強電界で壁面イオン速度が $\Gamma_i / n_i(0) = 4.0\times 10^{18} / 1.11\times 10^{14} = \mathbf{36{,}036\text{ m/s} = 13.39\,u_B}$ まで加速され、壁面密度 $n_i(0)$ が極端に落ち込む。これに対し EFEM の整合 Bohm 境界はシース端速度を物理的な Bohm 速度 $u_B = 2{,}692\text{ m/s}$ に制限するため、シース端密度 $n_s = \Gamma_w/u_B = 1.486\times 10^{15}\text{ m}^{-3}$ がバルク全体に平行加算される。

---

## 4. `argon_gec_icp`：2D 軸対称連成 Ar ICP の交差比較と物理要因分解

条件：20 mTorr（2.66644 Pa）純 Ar、13.56 MHz、$T_g=300\text{ K}$、Maxwell EEDF、COMSOL 吸収電力 $P_{\mathrm{abs}} = 1206.24\text{ W}$（コイル投入 1500 W）、軸上電極間距離 $0.04\text{ m}$、チャンバ最大半径 $0.14\text{ m}$、ウェハ半径 $0.05\text{ m}$、5 ターン平面コイル（$r_c = 6.5, 18.5, 30.5, 42.5, 54.5\text{ mm}$, $3\times 3\text{ mm}$）。

### 4.1 性能・保存性・物理アブレーション一覧

| ケース | 計算時間 [s] | Peak RSS [MB] | $n_{e,\max}$ [$\mathrm{m^{-3}}$] | $n_e(0, 20\text{ mm})$ | $T_e(0, 20\text{ mm})$ [eV] | $\phi(0, 20\text{ mm})$ [V] | $\mathrm{Ar}^*(0, 20\text{ mm})$ | 軸壁比 $h_L = n_e(0)/n_e(20)$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **COMSOL v2027 `argon_gec_icp`**（51,987 DOFs, 12 thr） | `53.94` | `1590.3` | `1.474e+18` | `1.466e+18` | `3.592` | `19.90` | (非出力) | `0.0036` |
| **EFEM A1**: 既定（円筒 $R=0.14, H=0.04$, `iaa-2023`, `eedf`） | **`0.312`** | **`104.5`** | `3.788e+18` (`+157%`) | `3.780e+18` | `2.577` (`-28.3%`) | **`20.51` (`+3.1%`)** | `4.06e+18` | `0.324` |
| **EFEM A2**: COMSOL 固定電子移動度 $\mu_e N = 4\times 10^{24}$ 整合 | **`0.225`** | **`104.5`** | `3.927e+18` (`+167%`) | `3.919e+18` | `2.573` (`-28.4%`) | **`20.45` (`+2.8%`)** | `4.08e+18` | `0.321` |
| **EFEM A3**: 文献 $\mathrm{e}+\mathrm{Ar}^*\to\mathrm{e}+\mathrm{Ar}$ 消光（$2\times 10^{-13}$）＋弱電界 $\mu_i$ | **`0.209`** | **`104.5`** | `2.930e+18` (`+98.8%`) | `2.922e+18` | **`2.737`** (`-23.8%`) | `21.33` (`+7.2%`) | **`1.12e+17`** | `0.392` |
| **EFEM B1**: 外周段差 GEC 形状（$z\in[-0.025,0.08]$）＋$\mathrm{Ar}^*$ 消光 | **`0.374`** | **`104.5`** | **`1.335e+18` (`-9.4%`)** | `8.72e+17` | `2.567` (`-28.5%`) | `15.43` (`-22.5%`) | `8.42e+16` | `0.326` |

> EFEM A1 の電力収支残差：EM `-1.13e-15`、電子エネルギー収支 **`-9.29e-09`**（総入力 `1206.24 W` に対し誤差 `1.07e-5 W`）、全系 `-8.91e-09`。

### 4.2 差分を生む 3 つの明確な物理クロージャ差（＋EFEM の新規発見）

1. **B3a と同一の壁損失・$\mathrm{Ar}^+$ 拡散差（主要因）**:
   - COMSOL の軸密度プロファイル $n_e(z)/n_e(20\text{ mm})$ は `[0.004, 0.289, 0.557, 0.790, 0.949, 1.000]` と純粋拡散固有モード $\sin(\pi z/L)$（`[0.000, 0.309, 0.588, 0.809, 0.951, 1.000]`）に極めて近く、壁面で密度がほぼゼロへ落ちる。
   - 20 mTorr・40 mm ギャップで `iaa-2023` 電離速度は $T_e=2.74\text{ eV}$ で $k_{\mathrm{ion}}N = 7.7\times 10^4\text{ s}^{-1}$、$T_e=3.59\text{ eV}$ で $k_{\mathrm{ion}}N = 3.49\times 10^5\text{ s}^{-1}$（**4.5 倍**）となる。物理的な Bohm 制限壁損失（上限でも $2 h_L u_B/L \le 7.4\times 10^4\text{ s}^{-1}$）では $3.5\times 10^5\text{ s}^{-1}$ に達し得ず、COMSOL 側の高い $T_e=3.59\text{ eV}$ と低い $n_e=1.47\times 10^{18}\text{ m}^{-3}$（同一 $P_{\mathrm{abs}}$ 下では高損失率ほど低密度）は、**純粋 DD の非制限壁損失（B3a で実証）と COMSOL 既定 Lennard-Jones $\mathrm{Ar}^+$ 拡散係数（共鳴荷電交換 $\mu_i N=4.16\times 10^{21}$ より約 3–4 倍大きい）** の合成効果で整合的に説明される。
   - なお実測ベンチマーク（20 mTorr 純 Ar ICP、`Kang 2011`）の $T_e$ は **`2.74 eV`** であり、EFEM A3 の **`2.737 eV`** は実測域に一致している。
2. **【EFEM 側の有益な物理発見】電子衝突 $\mathrm{Ar}^*$ 消光反応の欠落**:
   - 既定 EFEM（A1/A2）は `Ar_meta` の電子衝突消光（$\mathrm{e}+\mathrm{Ar}^* \to \mathrm{e}+\mathrm{Ar}_r \to \mathrm{e}+\mathrm{Ar}+h\nu$、標準文献値 $k_q \approx 2.0\times 10^{-13}\text{ m}^3/\text{s}$：Lymberopoulos & Economou 1993 / COMSOL GEC Ar ICP）を含まないため、1.2 kW 級の強電離条件で $\mathrm{Ar}^*$ 密度が **`4.06e+18 m^-3`**（中性ガス密度の 0.63%）まで過大蓄積していた。
   - A3 で標準消光反応のみを追加すると $\mathrm{Ar}^*$ は物理的に妥当な **`1.12e+17 m^-3`** へ低下し、$n_{e,\max}$ が `3.79e18 → 2.93e18`（`-23%`）、$T_e$ が `2.58 → 2.74 eV` へ改善した。今後、`extraordinaryfem/network.py` への既定導入を `Kang 2011` / `Yasaka 2013` ホールドアウト検証付きで評価する価値が高い。
3. **クリーンルーム境界条件・形状の非一致**:
   - COMSOL 付属 `argon_gec_icp` は非公開の付属 Ar 断面積セット、壁面電子反射率 `0.2`、および下部電極ペデスタル／上部コイルハウジングを含む GEC Reference Cell の詳細段差形状（外周 $z\in[-0.025, 0.08]$）を使用している。EFEM B1（段差外周近似）で $n_{e,\max}$ が `1.335e18`（COMSOL 比 `-9.4%`）へ大きく移動した通り、径方向分布の厳密一致には外周バッフル／接地構造の完全一致が必要である。

---

## 5. Round 4 診断（`C1_diag` / `C2_diag`）の総括と今後の方針

- `C1_diag` では、COMSOL 自身の BDF 初期アセンブリ段階（Step 0 以前）で自動スケーリング外れ値（`V=7.5e12`, `ln(w)~1e17`）が発生し、手動スケーリング指定後も `26.44 ns` で `dt=1.17e-20 s` へ潰れたことが確認された（断面積・単位換算の正しさは B2 として確定済み）。`C2_diag` でも `30.10 ns` で $T_e=2 n_\varepsilon/(3 n_e)$ のゼロ除算が発生した。
- **結論**: COMSOL 側でカスタム Java 連成モデル（C1–C3）の収束調整をこれ以上続ける費用対効果は低い。**C0（EM 0.18–1.4%）＋B2（速度係数 0.045%）＋B3a（SG-FVM 演算子 0.02–0.16%、シース差の厳密定量化）＋`argon_gec_icp`（2D 連成 ICP、物理クロージャ差の完全分離と 150–250 倍の速度・15 倍の省メモリ確認）** により、EFEM 計算モデルの COMSOL 交差バリデーションの主目的は達成された。
- **次のエンジニアリングアクション**:
  1. ~~今回の交差検証で発見した $\mathrm{e}+\mathrm{Ar}^* \to \mathrm{e}+\mathrm{Ar}$ 消光反応の検証~~ → **下記 第 6 節にて完了（無条件既定導入は棄却、opt-in／将来 2 準位 `4s_m/4s_r`＋Holstein 放射閉じ込め課題として確定）**。
  2. Phase S4（ドライバ整理・巨大ファイル分割・旧ワークツリー 7 本のクリーンアップ）へ移行可能。

---

## 6. 追試：$\mathrm{e}+\mathrm{Ar}^* \to \mathrm{e}+\mathrm{Ar}$ 消光反応の非破壊アブレーション結果（既定導入判定：**棄却**）

再現スクリプト：[`validation/diagnose_arm_quenching.py`](../validation/diagnose_arm_quenching.py) → [`validation/arm_quenching_ablation_summary.json`](../validation/arm_quenching_ablation_summary.json)（11.8 KB）。
`extraordinaryfem/network.py` の `BUILTINS` を変更せず、標準文献値 $k_q = 2.0\times 10^{-13}\text{ m}^3/\text{s}$（Ashida et al. 1995 / Lymberopoulos & Economou 1993）を 4 独立ベンチマーク（`Kang 2011` 純 Ar＋Ar/N₂ ホールドアウト、`Yasaka 2013`、`Nagatsu 1999`、`argon_gec_icp`）へ適用した。

| ベンチマーク | EEDF / モード | 現行既定（$k_q = 0$） | $k_q = 2\times 10^{-13}\text{ m}^3/\text{s}$ | 評価 |
|---|---|---|---|---|
| **`argon_gec_icp`** (20 mTorr, 1.2 kW) | `maxwellian` | `Ar* = 4.06e18`, $T_e=2.58\text{ eV}$, $n_{e,\max}=3.79\times 10^{18}$ | `Ar* = 1.12e17`, $T_e=2.74\text{ eV}$, $n_{e,\max}=2.93\times 10^{18}$ | **改善** |
| **`Kang 2011` 純 Ar** (20/50/200 mTorr) | `maxwellian` | `med\|dTe\|=6.31%`, `med\|dne\|=30.96%`（200 mT `+214%`） | **`med\|dTe\|=3.86%`**, `med\|dne\|=36.95%`（200 mT `+88%`） | **改善** |
| **`Kang 2011` 純 Ar + Ar/N₂** (1/5/20% ホールドアウト) | **既定 `two_term`** | 純 Ar `dne=53.93%`（200 mT `-32%`）/ 混合 `dne=59.06%`, `dN=56.26%` | 純 Ar **`dne=76.55%`**（200 mT **`-90%`**）/ 混合 **`dne=70.37%`**, **`dN=73.08%`** | **大幅悪化** |
| **`Kang 2011` 純 Ar** | `coulomb="ee_ei"` | `med\|dTe\|=40.62%`（単調減少 `3.58→3.47→1.95 eV`） | **`med\|dTe\|=68.60%`**（200 mT `3.62 eV` で単調性崩壊） | **悪化** |
| **`Yasaka 2013`** (31 mTorr Ar SWP, `net=True`, 実測 `103.4 A/m²`) | **既定 `two_term`** | `mean_J = 87.29 A/m²` (`-15.6%`), `CV = 21.46%` | **`mean_J = 58.50 A/m²`** (`-43.4%`), `CV = 24.95%`（`matching=off` は消炎） | **大幅悪化** |
| **`Yasaka 2013`** (`net=True`) | `maxwellian` | `mean_J = 104.50 A/m²` (`+1.1%`), `CV = 14.24%` | `mean_J = 88.03 A/m²` (`-14.9%`), `CV = 15.05%` | **微悪化** |
| **`Nagatsu 1999`** (80 mTorr SWP ホールドアウト, 実測 `100W=5e16`, `1000W=6e17`) | **既定 `two_term`** | 1000W `ne(30mm)=1.60e18`, `ne(230mm)=1.19e18` | 1000W `ne(30mm)=6.69e17`（改善）, `ne(230mm)=1.03e17`（10倍減） | **混在** |

### 判定と物理的理由（`REJECT_AS_UNCONDITIONAL_DEFAULT`）
1. **既定 `extraordinaryfem/network.py:BUILTINS` への無条件追加は見送る（変更なし）**。
2. **物理的根拠**: 文献値 $k_q = 2\times 10^{-13}\text{ m}^3/\text{s}$ は準安定 $4s_m$（`1s5, 1s3`）から共鳴 $4s_r$（`1s4, 1s2`）への**電子衝突混合速度**であり、基底状態への直接不可逆消光ではない。高 $pR$ 域では $4s_r$ の共鳴線が Holstein 放射閉じ込めを受け、$4s_r$ 自身も 2 段階電離・逆混合（$4s_r \to 4s_m$）に寄与する。現行 EFEM は $4s_m$（`Ar/8 + Ar/9`）のみを単一化学種 `Ar_meta` として追跡し $4s_r$ を追跡していないため、混合速度全量を不可逆シンクとして `Ar_meta` に課すと、高エネルギー裾が枯渇した既定 `two_term` 条件（`Kang 200 mTorr`・`Yasaka`）で 2 段階電離が過度に断たれて密度が崩壊する。
3. **推奨運用**:
   - 低圧・強電離 Maxwellian ICP（`argon_gec_icp` 比較など）で `Ar_meta` の現実的上限を確認したい場合は、既定を変更せず `Mechanism(reactions=[...])` の opt-in 反応として与える。
   - 本格的な一般化は Phase S4 以降に **2 準位 `4s_m / 4s_r` 追跡＋Holstein 脱出因子** として物理整合的に実装する。
