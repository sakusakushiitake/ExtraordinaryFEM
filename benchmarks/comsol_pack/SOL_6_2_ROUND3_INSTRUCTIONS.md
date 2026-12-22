# Sol 6.2 Round 3 作業指示書：代表 3 アンカー集中・高速収束版（COMSOL 6.4 / v2027）

Round 2 で Round 1 のゼロ除算・NaN エラーがすべて解消されたことを確認しました。
一方、Round 2 の全 C1 / C2 ケースが 65 秒タイムアウト時点で時刻 $t \approx 3\times 10^{-9}\text{–}1.3\times 10^{-8}\text{ s}$（シース形成初期）に留まった主因は、**① 壁面境界層メッシュ不足、② 吸収電力固定のグローバル代数制約×Fully Coupled による密行列化、③ 1 ケース 65 秒の時間上限** です。また C3 の `failed to find consistent initial values` は、流体（`spf`）＋プラズマ（`icp`）の $t=0$ 同時求解または初期電荷中性の不一致が原因です。

Round 3 では 10 点すべてを回さず、**以下の代表 3 アンカーのみに絞って 1 点あたり最大 300 秒** で確実に定常到達させてください（`C0` は再実行不要）。

> [!IMPORTANT]
> **クリーンルーム契約（厳守）**
> - 断面積は必ず同梱の公開ファイル `inputs/iaa2023_Ar_bolsig.txt` および `inputs/iaa2023_Ar_O2_O_bolsig.txt`（CC BY 4.0）のみを使用してください。
> - COMSOL 内蔵断面積ファイル・`.mph` バイナリ本体は一切返却しないでください。

---

## 1. 必須の高速収束設定（全 3 アンカー共通）

1. **壁面境界層メッシュ（必須）**:
   - すべてのプラズマ壁境界（`z=0`, `r=R`, `z=H`）に **`BoundaryLayers`**（6〜8 層、第 1 層厚さ `0.15 mm`、伸長率 `1.25`）を追加してください。バルクのメッシュは `h = 4–5 mm` で構いません。
2. **Segregated ソルバ＋グローバル電力制約の廃止（最重要）**:
   - `Frequency-Transient` スタディでは必ず **Segregated ソルバ**（電磁場 `mf`/`emw` グループとプラズマ輸送グループを分離）を使用し、プラズマ変数の要素次数は **`Linear (P1)`** としてください。
   - **吸収電力固定のグローバル代数制約は外してください**（密行列化で 1 反復が極端に重くなるため）。代わりに下記の**固定コイル電流 `I_coil` / 固定入射電力 `P_inc`** で回し、定常到達時の実測 **`absorbed_W`** をそのまま報告してください（EFEM 側はその exact な `absorbed_W` に合わせて 0.5 秒で同一条件照合します）。
   - 時間刻みは `t = 10^{range(-9, 0.5, -1)}` s（初期 `ne0 = 1e15 [1/m^3]`, `Te0 = 3 [eV]`、相対許容誤差 `rtol = 1e-2`、最大 `300 s`/ケース）。最終 1 桁時間で `ne_center`, `Te_center` の変化が `< 2%` であれば定常到達とみなします。
3. **非ゼロ LJ パラメータと正の初期微量分率（Round 2 継続）**:
   - Ar / Ar\* / Ar+: `sigma = 3.542 [angstrom]`, `eps/kB = 93.3 [K]`
   - O2 / O2+ / O2_a: `sigma = 3.467 [angstrom]`, `eps/kB = 106.7 [K]`
   - O / O+ / O- / O_D: `sigma = 3.050 [angstrom]`, `eps/kB = 106.7 [K]`
   - 微量種初期分率は `1e-7`〜`1e-5`（`0` 禁止）。

---

## 2. 実行する代表 3 アンカー（上から優先順）

### Anchor 1: `C1_20mTorr_fixedI_maxwell`（純 Ar ICP）
- 形状: `cases_spec.json` の `C1_pure_ar_icp`（$R=0.150\text{ m}, H=0.080\text{ m}$, 石英窓 `15 mm`, 4 ターンコイル）。
- 条件: 純 Ar `20 mTorr`、Maxwellian EEDF、`inputs/iaa2023_Ar_bolsig.txt`、`Tg = Tw = 300 K`、静止ガス。
- 励振: グローバル電力制約なし・**固定コイル電流 `I_coil = 15 [A]`（ピーク値；放電維持しない場合は 10〜25 A で調整し採用値を記録）**。`Ar+` は初期電気中性制約。
- 余裕があれば同一設定で `50 mTorr`（`C1_50mTorr_fixedI_maxwell`）も 1 点追加。

### Anchor 2: `C2_50mTorr_fixedPin_maxwell`（単一同軸 Ar SWP）
- 形状: `cases_spec.json` の `C2_single_coax_ar_swp`（3 矩形単一同軸 SWP）。
- 条件: 純 Ar `50 mTorr`、2.45 GHz TM、Maxwellian EEDF、`inputs/iaa2023_Ar_bolsig.txt`、`Tg = Tw = 300 K`、静止ガス。
- 励振: グローバル電力制約なし・**固定入射ポート電力 `P_inc = 500 [W]`**（反射が大きく消炎する場合は `1000 W`、または入射電力ランプ）。定常到達時の `incident_W`, `reflected_W`, `absorbed_W` をすべて記録。

### Anchor 3: `C3_20mTorr_aro2`（電気陰性 Ar/O₂ ICP）
- `consistent initial values` エラー回避のため、**流体（`spf`）はオフ（静止ガス、または先に Stationary で解いて速度場凍結）**とし、**`O2+` を初期電気中性制約、`O-` 初期分率 `1e-8`、`phi(0) = 0`** として `Frequency-Transient` を実行してください。
- 可能な限り COMSOL 付属 `icp_argon_oxygen` のソルバ・初期値・境界層設定を土台にし、形状と断面積（`inputs/iaa2023_Ar_O2_O_bolsig.txt`）のみ差し替えてください（固定コイル電流 `I_coil = 15 [A]` 方式でも可。定常 `absorbed_W` を記録）。

---

## 3. 返却フォーマット（超軽量 1 ファイル `comsol_bundle.json`：目安 5〜15 KB）

収束したアンカーについて、以下を 1 つの minified JSON ブロックで返却してください：
- `meta`: `comsol_version`, `execution_mode: "java_server"`, `threads`, `linear_solver`, `discretization`
- `cases.<anchor_id>`: `cold_wall_s`, `server_peak_rss_mb`, `elements`, `dofs`, `scalars`（必須: `absorbed_W`, `t_end_s`, `I_coil_A` または `incident_W`/`reflected_W`, `ne_max_m3`, `ne_center_m3`, `Te_center_eV`, `phi_center_V`, C3 では `O_minus_max_m3`, `alpha_0`）, `notes`
- `profiles`: 等間隔 11 点・有効数字 4 桁の径方向・軸方向プロファイル（`C1_20mT_fixedI_radial/axial`, `C2_50mT_fixedPin_radial/axial`, `C3_aro2_radial/axial`；座標配列 `r_m`/`z_m` 省略可）。
