# Sol 6.2 Round 2 作業指示書：Case C1 / C2 / C3 連成プラズマ収束版（COMSOL 6.4 / v2027）

Round 1 の `C0`（固定導電率 EM）結果（5.91 KB）を受領し、ExtraordinaryFEM との整合（`C0-ICP` コイル抵抗差 **+0.18%**、径方向 $E_{\mathrm{rms}}$ **0.73% L2**、`C0-SWP` $|S_{11}|$ 差 **0.009%〜0.22%**）を確認しました。

Round 2 では **`C0` は再実行せず、未達だった `C1` → `C2` → `C3` の連成プラズマのみ** を以下の COMSOL Plasma Module 収束設定で実行し、同じ超軽量 1 ファイル JSON（`comsol_bundle.json`、目標 5〜15 KB・上限 25 KB）で返却してください。

> [!IMPORTANT]
> **クリーンルーム契約（厳守）**
> - 断面積は必ず同梱の公開ファイル `inputs/iaa2023_Ar_bolsig.txt` および `inputs/iaa2023_Ar_O2_O_bolsig.txt`（Schmalzried 2023 / CC BY 4.0）のみを使用してください。
> - COMSOL 内蔵の許諾保護断面積ファイルや `.mph` バイナリ本体は一切返却しないでください。

---

## 1. Round 1 未収束原因に対する必須修正設定

### 修正 1：スタディを `Frequency-Transient` へ変更（Stationary 禁止）
- COMSOL Plasma Module（`icp` / `mwpl`）では、冷状態から直接 Stationary Newton を回すと `Newton iteration limit` に達します。
- 全連成ケース（C1 / C2 / C3）で **`Frequency-Transient` スタディ**（対数時間発展 `t = 10^{range(-9, 0.25, -1)}` s、定常到達しない場合は `1` s まで延長）を使用し、対数変数定式化（`ln(ne)`, `ln(n_en)`, `ln(w_k)`）および初期条件 `ne0 = 1e16 [1/m^3]`, `Te0 = 3 [eV]`（または平均エネルギー `en0 = 4.5 [eV]`）を設定してください。
- 最終時刻のフィールドが定常到達していること（最終 1 桁時間での $n_e, T_e$ 変化 $< 1\%$）を確認し、最終時刻の到達時間 $t_{\mathrm{end}}$ を `notes` に記録してください。

### 修正 2：ゼロ除算（`ion diffusion` / `atomic-oxygen transport Jacobian`）の解消
- Java API で重粒子種（`Ar+`, `Ar*`, `O`, `O-`, `O2+`, `O+`, `O2_a`, `O_D`）を追加した際、Lennard-Jones 衝突径 $\sigma_{\mathrm{LJ}} = 0$ のままだと Mixture-Averaged 拡散係数 $D_{ij} \propto 1/\sigma^2$ でゼロ除算が発生します。全重粒子種に以下の非ゼロ LJ パラメータを設定してください：
  - **Ar / Ar\* / Ar+**: `sigma = 3.542 [angstrom]`, `eps/kB = 93.3 [K]`
  - **O2 / O2+ / O2_a**: `sigma = 3.467 [angstrom]`, `eps/kB = 106.7 [K]`
  - **O / O+ / O- / O_D**: `sigma = 3.050 [angstrom]`, `eps/kB = 106.7 [K]`
- すべての微量種・イオン種の初期質量分率（または初期モル分率）は `0` にせず、正の微小値（例：`1e-7`〜`1e-5`）を設定してください。
- イオン移動度・拡散係数は Einstein 関係または文献移動度（例：$\mathrm{Ar}^+$ に対し $\mu_i N = 4.6\times 10^{21}\text{ [1/(V·m·s)]}$）を明示指定しても構いません（採用値を各ケースの `notes` に明記）。

### 修正 3：C1 / C2 の実行優先順と Two-term EEDF の扱い
1. **最優先（Maxwellian EEDF）**:
   - `C1_pure_ar_icp`: `20mTorr_100W_maxwell`, `20mTorr_300W_maxwell`, `50mTorr_300W_maxwell`
   - `C2_single_coax_ar_swp`: `20mTorr_200W_maxwell`, `50mTorr_200W_maxwell`, `50mTorr_400W_maxwell`
2. **次点（Two-term Boltzmann EEDF）**:
   - `C1_pure_ar_icp`: `20mTorr_300W_twoterm`, `50mTorr_300W_twoterm`
   - `C2_single_coax_ar_swp`: `50mTorr_200W_twoterm`
   - `inputs/iaa2023_Ar_bolsig.txt` に含まれる Ar 励起 30 ブロックのうち、**準安定準位 2 チャンネル（`Ar/8`, `Ar/9`: 閾値 11.55 eV / 11.72 eV）のみを `Ar*` 生成**に割り当て、残り 28 励起チャンネルは化学種を増やさない純エネルギー損失（`e + Ar -> e + Ar`）としてください。
   - 先に 0D `Boltzmann Equation, Two-Term Approximation (be)` スタディステップを実行して速度係数・輸送係数テーブルを生成してから、`Frequency-Transient` ステップを実行してください。

### 修正 4：C3（Ar/O₂ ICP）の推奨構築ルート
- COMSOL 内蔵 Application Library の `icp_argon_oxygen` の輸送・反応・`Frequency-Transient` ソルバ設定を土台にし、幾何寸法・コイル位置を `cases_spec.json` の `C3_ar_o2_icp` へ合わせ、電子衝突断面積のみ `inputs/iaa2023_Ar_O2_O_bolsig.txt` に差し替えて実行してください（`gamma_O = 0.2`, `20 mTorr`, `500 W`, `Ar/O2 = 10/90`）。

---

## 2. 返却フォーマット（超軽量 1 ファイル `comsol_bundle.json`：目安 5〜15 KB）

- Round 1 と同一スキーマ（`SOL_6_2_INSTRUCTIONS.md` §3 準拠）で、`C1`・`C2`・`C3` の結果を 1 つの minified JSON ブロックにまとめて出力してください（`C0` のデータは再送不要）。
- プロファイルは等間隔 11 点・有効数字 4 桁（座標配列 `r_m` / `z_m` 省略可）。
- もし容量が厳しい場合は、**全ケースのスカラー＋計算時間・`server_peak_rss_mb`＋主要径方向 5 本**（`C1_20mT_300W_maxwell_radial`, `C1_20mT_300W_twoterm_radial`, `C2_50mT_200W_maxwell_radial`, `C2_50mT_200W_twoterm_radial`, `C3_aro2_radial`）を最優先で含めてください。
- 途中で未収束の点があればスキップせず原因を `notes` に残し、収束した全点の結果を返却してください。
