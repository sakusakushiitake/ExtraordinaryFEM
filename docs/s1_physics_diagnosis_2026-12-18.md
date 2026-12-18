# Phase S1 ローカル物理根因分解レポート（2026-12-18）

- **実行スクリプト**: [diagnose_s1_physics.py](file:///E:/Projects/ExtraordinaryFEM/ExtraordinaryFEM/validation/diagnose_s1_physics.py)
- **出力データ**: [s1_root_cause_summary.json](file:///E:/Projects/ExtraordinaryFEM/ExtraordinaryFEM/validation/s1_root_cause_summary.json)（約 40 KB、計算時間 94.1 秒）
- **方針遵守**: 物理コア（`core/*.cpp`）・既存テンプレート既定値は一切未改変。実測値への経験的フィッティングなし（非破壊アブレーションのみ）。

---

## エグゼクティブ・サマリー（3つの実験乖離の根因が確定）

| ベンチマーク | 現行既定の主要誤差 | S1 非破壊アブレーションで特定された主因 | アブレーション結果（フィットなし） |
| :--- | :--- | :--- | :--- |
| **S1-A: 純 Ar ICP**<br>(`Kang 2011`, `N2=0%`, 20–200 mTorr) | 圧力上昇で $T_e$ が逆方向に上昇 (`3.20→3.60 eV` vs 実測 `2.74→1.39 eV`、中央値誤差 `60.7%`)、$n_e$ 誤差 `53.9%` | 高密度 Ar（$n_e \sim 10^{18}\text{ m}^{-3}$）で既定 `coulomb="off"` + `two_term` により EEDF 高エネルギー裾が過剰枯渇。また `electron_transport="einstein"` が拡散・移動度を歪めていた。 | `eedf="maxwellian"` + `electron_transport="eedf"` で $T_e(p)$ 単調減少が完全回復し **中央値誤差 `60.7% → 6.3%`**（10倍改善）。`coulomb="ee_ei"` でも単調減少が回復（`200 mTorr` で `3.60 → 1.95 eV`）。 |
| **S1-B: 2.45 GHz Ar SWP**<br>(`Yasaka 2013`, 290–450 W) | 径方向 CV `22.2%` vs 実測 `0.99%`（中心集中 `grad=-0.359`）、内側電力増加でトレンド逆転 | ① `matching="automatic"` で循環電力 `36–68 kW`・空洞導体壁損 `49–92 W` が発生し、`net=False` と相まって内側増分の約半分が空洞壁で消失。<br>② 8本全周環状スロットの強いインピーダンス不整合により、`matching="automatic"`（中心過駆動 `grad=-0.359`）と `matching="off"`（内側反射80%で外周集中 `grad=+0.203`）が実測（`grad=+0.003`）を両側から挟み込んでいる。 | ① `net=True` にするだけで均一性トレンドの符号が実測と一致（`trend_ok=True`）。<br>② `matching="off"` で壁損 `64.8 → 3.7 W`、CV `22.2 → 14.4%`、勾配符号が `-0.359 → +0.203` へ反転。<br>③ `wave_refinements=1, wave_pressure=3` の影響は `0.1%` 未満であり、共鳴層分解不足が主因ではないことを棄却実証。 |
| **S1-C: 純 $\mathrm{N}_2$ ICP**<br>(`Shin 2022`, 10–30 mTorr, 400–800 W) | 30 mTorr で $T_e$ が `1.12 eV`（`-54.2%`）へ急落、$n_e$ が結合効率 100% 仮定により `+74〜+170%` 過大 | ① 既定 `vibration_model="off"` による $\mathrm{N}_2(v)$ 超弾性 $\mathrm{e}\text{--}\mathrm{V}$ 加熱の欠落。<br>② 発振器入力の 100% がプラズマへ入る仮定（コイル・整合回路損失未考慮）。 | `vibration_model="transport"` + `electron_transport="eedf"` で 600 W 中央値 $T_e$ 誤差が **`26.2% → 8.7%`** へ改善（20 mTorr は `-2.65%`）。単一固定効率 $\eta_{\mathrm{RF}}=0.40$ で全9点収束・中央値誤差 **$T_e$ `10.7%` / $n_e$ `29.7%`**（既定 `96.1%` から大幅改善）。 |

---

## 1. S1-A: 純 Ar 圧力スケーリング分解（`Kang 2011`, `N2=0%`, 160 W）

プローブ位置 $(r, z) = (0, 25\text{ mm})$ での比較結果：

| バリアント | 20 mTorr $T_e$ (実測 2.743) | 50 mTorr $T_e$ (実測 2.219) | 200 mTorr $T_e$ (実測 1.388) | $T_e(p)$ 単調減少 | 中央値 $\|dT_e\|$ | 中央値 $\|dn_e\|$ |
| :--- |---:|---:|---:|:---:|---:|---:|
| `baseline` (`two_term`, `coulomb=off`, `einstein`) | 3.203 (+16.8%) | 3.565 (+60.7%) | 3.598 (+159.2%) | × | 60.7% | 53.9% |
| `eedf_transport` (`electron_transport=eedf`) | 2.921 (+6.5%) | 3.361 (+51.5%) | 3.622 (+161.0%) | × | 51.5% | **19.2%** |
| `coulomb_ee_ei` (`two_term`, `coulomb=ee_ei`, `eedf`) | 3.581 (+30.5%) | 3.467 (+56.2%) | 1.952 (+40.6%) | **○** | 40.6% | 62.7% |
| `maxwellian_eedf` (`maxwellian`, `eedf`) | **2.662 (-2.9%)** | **2.079 (-6.3%)** | **1.497 (+7.8%)** | **○** | **6.3%** | 31.0% |
| `coulomb_ee_ei_arm_quench_heat`（放射捕捉なしの強消光） | 3.742 (+36.4%) | 3.817 (+72.0%) | 3.659 (+163.6%) | × | 72.0% | 76.1% |

### S1-A の技術的結論と副次発見（バグ検知）
1. **逆転現象の主因は EEDF 高エネルギー裾の過剰枯渇**: 高密度 Ar ICP（$n_e \sim 10^{18}\text{ m}^{-3}$）では e–e Coulomb 衝突と低圧非局所輸送により EEDF が Maxwell 分布に近づく。`coulomb="off"` の局所 2 項近似は 11.55 eV 以上が過度に枯渇するため、高圧になるほど電離維持のためにバルク平均エネルギー $T_e$ が逆に上昇する。
2. **電子輸送閉包**: `electron_transport="einstein"` から `"eedf"` へ変えるだけで、既定でも $n_e$ 誤差が `53.9% → 19.2%` へ低下する。
3. **$\mathrm{Ar}_m$ 消光の扱い**: 放射捕捉（escape factor $g_{\mathrm{eff}} \ll 1$）を考慮せずに裸の $k_{\mathrm{mix}}=2\times 10^{-13}\text{ m}^3/\text{s}$ を入れると $\mathrm{Ar}_m$ 密度が 1/10 に潰れて段階電離が過小評価されるため、安易な定数追加は不適切。COMSOL `Case C1` で同一 Ar 断面積・Maxwellian / Two-term の双方を直接比較すべき。
4. **検知したソフト不具合（次段改修対象）**: 純 Ar に対して `rate_cache="adaptive"` + `coulomb="ee_ei"` を組み合わせると、`extraordinaryfem/local_rates.py` 内の forward Landau ソルバが $T_e \approx 1.32\text{ eV}, x \approx 1.9\times 10^{-4}$ で `closure_invalid: forward Landau iteration stalled` を起こして停止する（標準 `rate_cache="off"` では 39 反復で正常収束）。

---

## 2. S1-B: 2.45 GHz Ar SWP 径方向分布・空洞壁損分解（`Yasaka 2013`）

代表点（内側入射 350 W / 外側 180 W、実測平均 `103.4 A/m²`・CV `0.99%`・勾配 `+0.0029`）と 290→450 W 掃引トレンド：

| バリアント | 350 W 平均 (A/m²) | 350 W CV (%) | 350 W 勾配 | 導体壁損 (W) | 循環進行波 (kW) | 勾配トレンド符号 |
| :--- |---:|---:|---:|---:|---:|:---:|
| **実測（Yasaka Fig. 4）** | **103.4** | **0.99** | **+0.0029** | — | — | **低下 (+0.029→-0.027)** |
| `baseline_incident_automatch` | 91.2 | 22.15 | -0.3589 | 64.8 | 47.6 | × (-0.358→-0.330) |
| `net_power_automatch` (`net=True`) | 72.6 | 20.86 | -0.3353 | 39.9 | 29.1 | **○ (-0.293→-0.361)** |
| `matching_off_absorbed_net` (`matching=off`) | 41.0 | 14.44 | **+0.2034** | 0.0 | 2.18 | × (ほぼ一定 +0.198→+0.203) |
| `matching_off_net_realwall` (`matching=off`) | 40.5 | 14.41 | **+0.2028** | **3.7** | 2.18 | × (ほぼ一定 +0.197→+0.202) |
| `wave_refined_p3_350W` (`refine=1, P_e=3`) | 40.8 | 14.43 | +0.2035 | 0.0 | 2.20 | — |

### S1-B の技術的結論
1. **原因の切り分け完了**:
   - **主因は「8本全周環状スロット置換のインピーダンス不整合＋2ポート整合モデル」**: `matching="automatic"`（中心過集中 `grad=-0.359`、給電空洞循環電力 `29–68 kW`・壁損 `40–92 W`）と `matching="off"`（内側ポート反射 ~80% による外周集中 `grad=+0.203`・壁損 `3.7 W`）が、実測の平坦プロファイル（`grad=+0.0029`）を**正負の両側から挟み込んでいる**。
   - **棄却された仮説**: `wave_refinements=1, wave_pressure=3` による臨界密度共鳴層細分化＋縦波電子圧力の影響は `CV 14.44% → 14.43%`、`grad +0.2034 → +0.2035` と **0.1% 未満**であり、20% CV 乖離の主因ではない。
2. **COMSOL 交差検証への設計指針**: `yasaka_2013` の 8 環状スロット形状は 3D 離散スロットの給電結合と整合器挙動に強く依存するため、COMSOL とのコード対コード検証には**単一同軸給電・固定吸収電力の単純円筒 SWP（`Case C2`）**を先に通す方針が全面的に裏付けられた。

---

## 3. S1-C: 純 $\mathrm{N}_2$ ICP 振動超弾性加熱・結合効率分解（`Shin 2022`）

プローブ位置 $(r, z) = (200, 20\text{ mm})$、600 W 圧力掃引および全 9 条件ホールドアウト結果：

| バリアント | 10 mTorr $T_e$ (実測 3.089) | 20 mTorr $T_e$ (実測 2.604) | 30 mTorr $T_e$ (実測 2.443) | 全点中央値 $\|dT_e\|$ | 全点中央値 $\|dn_e\|$ |
| :--- |---:|---:|---:|---:|---:|
| `baseline_600W` (`vibration=off`) | 2.998 (-2.9%) | 1.921 (-26.2%) | 1.120 (-54.2%) | 26.2% | 74.3% |
| `vib_transport_600W` (`vibration=transport`, `eedf`) | 3.357 (+8.7%) | **2.535 (-2.65%)** | **2.002 (-18.1%)** | **8.7%** | 81.6% |
| `vib_transport_eta040_all9`（全9点、単一 $\eta_{\mathrm{RF}}=0.40$） | 3.177 (+2.9%) | 2.354 (-9.6%) | 1.786 (-26.9%) | **10.7%** | **29.7%** |

### S1-C の技術的結論
- 既定の `shin_2022` で見られた 30 mTorr の $T_e$ 54% 急落は、**`vibration_model="transport"` を有効化するだけで大幅に回復する**（`1.12 → 2.00 eV`、20 mTorr は `-2.65%` 一致）。
- また 10 mTorr での $n_e$ 3 倍過大は RF 結合効率 100% 仮定に起因しており、単一の固定効率（例: $\eta_{\mathrm{RF}}=0.40$）で全 9 条件の $n_e$ 中央値誤差が `96.1% → 29.7%` へ収束する（特に 10 mTorr 800 W では $T_e$ `-0.03%`, $n_e$ `-0.03%`）。

---

## 4. 次段（Phase S2 完了後）のコア改修候補（本セッションでは未適用）

Phase S2（COMSOL 交差検証）の結果と照合したうえで、以下の最小修正を次段で検討する：
1. `extraordinaryfem/local_rates.py`: 純 Ar 低 $T_e$・高電離度域における `rate_cache="adaptive"` + `coulomb="ee_ei"` の Landau 反復停滞修正。
2. テンプレート既定の見直し: `shin_2022` の `vibration_model="transport"` 推奨化、および `yasaka_2013` 検証スクリプトへの 2 ポート個別正味電力監査の追加（実機反射・整合回路の明示的扱い）。
3. 純 Ar における EEDF 輸送閉包（`electron_transport="eedf"`）および高電離度域 Coulomb 衝突の COMSOL `Case C1 / C2` との照合確定。
