# ExtraordinaryFEM セッション引き継ぎ書

## 2026年12月25日　次のセッションはここから（Phase E 完了時点）

**要点**　`main` の HEAD は `afa3a7d`（直後に本引継書更新をコミット）。全件 `pytest` 回帰テスト **`1,295 passed, 0 failed, 0 errors, 0 skipped, 1 warning`（42 分 19 秒、`runs/phase6/pytest-phasee.xml`）**、GUI 実ブラウザ試験全 6 モード順次終了コード 0、Phase 4 既存記録確認（`arn2-phase4-final-v2`）合格、比較レポート ZIP 完全一致（SHA-256 `7bfd177b8c7aaa934a4829e79cae941a4dc464d7b1b6b0b7d0a432212e4d17d1`、81 メンバー）。全結果は数値検査に限ります。実験による検証はなく、`recommendation_eligible` は全記録で `false` です。詳細は [開発引き継ぎ書](docs/handoff_2026-12-24.md) の第10節 を参照してください。

| 項目 | 状態 |
|---|---|
| コミット列 | `b7836ce` → `23e219e` → `9ae4a6d` → `5446afe` → `dcaf454` → `d758d8c` → `ca92939` → `afa3a7d` |
| 最終監査と修正 | Astra 6.3 High 最終監査の P1 指摘 4 件（Python `pulse.integrate` の `wave_response` 復元、Carbone CSV 失敗集計、定常バイアスの搬送波誤制限、3 mm タイムアウトの `unavailable` 分類）を `afa3a7d` で修正・再検証済み |
| PhysicsDB | 出典・引用の一元管理、CRUD データセット、上書き、CLI/REST/MCP/GUI（`23e219e`）。監査指摘の修正（`9ae4a6d`） |
| 反応系・パルス | 純 `Ar2+` の接続（`b7836ce`）。RF バイアス同期パルス、継続と適用範囲の修正（`5446afe`、`dcaf454`、`d758d8c`） |
| E1 915 MHz 運転マップ | 局所 → 縦波の `D_Q` 8.17〜15.48%。4 mm 凍結背景の振幅継続で継続可能な最大は SWP 50 Ω が 320 W（H7、`R_min` 0.123）、リングは 340.3 W（H5、`R_min` 0.107）。リング 340.3 W・H7 は収束したが `R_min` 0.097 で継続不可。3 mm（H5、281.25 W）は外部の 300 s 制限で時間切れのため未完了 |
| E2 He/H₂ 混合角 | H₂ 90%・He 系の階段継続で 9.6875 Pa は収束・収支合格。9.84375 Pa は節点 1307（入口と窓の混在角）の電位下限で停止。結論は `boundary_model_applicability_limit` で、放電限界は示していない |
| E3 CW 電磁場の寄与 | 4.5 mm 輸送格子を固定し、電磁場格子だけを細分化。平均イオン束の変化は −1.425%（観測した −4.267% の 33.40%）で、`transport_dominated`（輸送格子が主因） |
| E4 ガス別の適格性 | 7 系統の根拠・PhysicsDB データセット・感度を集計（`runs/phase8/gas_qualification_matrix.json`）。パルス GeneralPlasma の仕様は [docs/pulsed_general_plasma_contract.md](docs/pulsed_general_plasma_contract.md) |
| Stage E-UI & Report | パルス継続時の RF バイアス欄の表示、バイアス変調時の 20 搬送波周期の検査。比較レポートに 4 画面を追加。`fixed.json`・`driven.json` を両方とも凍結背景として改名（`maxwell_frozen_legacy`・`maxwell_frozen_revised`） |

**次の優先課題**（未着手）

1. 仕様書に沿ったパルス GeneralPlasma の実装。
2. NH₃ の LoKI-B との同一入力比較。
3. SiH₄ の合成断面積を実測・評価済みデータに置換。
4. 混合角とシースの物理モデルの見直し（E2 の適用限界）。
5. 全周期の 3D 化と輸送格子の精緻化（E1 の 3 mm 確認を含む）。

## 2026年12月24日　Phase 6〜10 統合時の引き継ぎ

**[開発引き継ぎ書の全文](docs/handoff_2026-12-24.md)** に承認済み計画、M1〜M8 の進行状況、結果・限界、変更箇所、未解決の問題、再開と試験の手順をまとめました。[最新の計算記録](validation/handoff_2026-12-24.json) と [20画面の比較レポート](runs/phase6/report/index.html) も参照してください。

- `main` の HEAD は `2efa912`。Phase 6〜10 の実装は未コミットです。新規ソースが多いため未追跡も保全してください。
- 3.375 mm のパルス計算 `s240` が引き継ぎ時点で進行中です。二重起動を避け、全文の第2節で回収方法を確認してください。
- 純 Ar の `cluster_ions="ar2"` は反応種一覧・GUI が未接続です。第5節の再現例から修正できます。全件試験 1,152 件合格は途中版です。
- 放射を含む `wave_response="maxwell"` は入射電力固定で試作済みです。高振幅の格子検証は未完了です。旧版の「未実装」表記より今回の引き継ぎを優先してください。

## 2026年12月23日までの履歴

- **更新日**: 2026-12-23（Phase S1–S4-5 および Ar/N₂ キネティクス高度化 Phase 0–4 / Waves 1–7 完了・全テスト通過）
- **作業ルート**: `E:\Projects\ExtraordinaryFEM\ExtraordinaryFEM`（ブランチ: `main`）
- **GitHub リモート**: `https://github.com/sakusakushiitake/ExtraordinaryFEM`
- **Python 実行環境**: `.\.runtime\Scripts\python.exe`（`PYTHONUTF8=1` 推奨、一時ファイルは `runs\` へ逃がして最後に削除）
- **GUI / ビルド**: `.\Build.cmd`（全ビルド） / `cd gui; npm.cmd run build` / デスクトップ起動 `.\ExtraordinaryFEM.cmd` / ブラウザ GUI `.\efem.cmd serve --browser`

### 既存機能と開発メモ

- **Phase 6** は [非線形応答と候補種](docs/phase6.md) を参照。1D 時間領域、調和バランス、Vlasov–Poisson、2D 吸収電力固定の加熱再配分、次数別衝突損失を実装。`wave_pressure_levels` で縦波優先の電磁場細分化を選択できる。非線形解の空間格子依存は大きい。`arn_ions` で ArN⁺・ArN₂⁺・Ar₂⁺ を含む 8 イオン連成の感度計算。未確定係数に注意。中性候補種・励起状態と振動上限の局所再計算は後処理。
- **Phase 7** は [パルスの実時間積分](docs/phase7.md) を参照。固定シース・入口組成を維持する Ar/N₂ SWP で使用可能。パルスの HDF5 は最終時刻の場と時系列、周期平均を保存。過渡解を定常設計の順位付けから除外。
- **Phase 8** は [追加ガスの準備と計算例](docs/mixtures.md) を参照。既存の GeneralPlasma に TM 加熱を接続。純 He、He/N₂、Ar/O₂、He/O₂、Ar/H₂、He/H₂ をバイアスなしの SWP で計算。外部の LXCat 入力は `.cache/phase8` または `EFEM_MIXTURE_DIR` に置く。H₂ は Alves の試験表。He 系の高い必要入射電力、O₂ の負イオン比、H₂ の壁反応感度に注意。実機照合と成膜予測は未完了。
- **Phase 9** は [NH₃ と Ar/SiH₄ の計算](docs/phase9.md) を参照。`mixture` で固定電子分布の 0D 反応系を積分。`swp_sih4_ar` は R1 に TM 加熱を連成する。合成データでの数値試験で、成膜予測には使用しない。NH₃ は H₂ と NH₃ の外部ファイルを両方使う。
- **Phase 10** は [純 Ar ICP の反復と電磁場の比較](docs/phase10.md) を参照。`kang_2011_ar` に限り大域 Newton 法が既定。通常の終了検査は全経路で共通。TE の P2 は独立検査のみ。
- [検証スクリプトと比較画面の再生成](validation/README.md#phase-610) に入力条件と出力先を記載。C++ の変更を含むためローカルでは `Build.cmd` で更新する。

- **Phase 5（M1・M2）** は [実行手順](docs/phase5.md) と [検証記録](docs/phase5_results.md) を参照。固定負荷への切替、縦波の対比較、開放上限解離の生成物と46準位の励起配分を追加。旧設定の再現のため `vibration_products` は既定で無効、`vibration_pumping` は `low`。高圧検証では生成物を明示的に有効化した。

- **完了**: Phase S1–S4（COMSOL 交差検証・安定化・2 層 `trust_summary`・巨大ファイル分割・多コア/GPU 化、§3）と Ar/N₂ キネティクス高度化 Phase 0–4 / Waves 1–7（§4.3）。
- **進行中の改善**: [docs/project_review_2026-12-23.md](docs/project_review_2026-12-23.md) の指摘に基づく修正。
  - A. クラスタイオン（N₄⁺/N₃⁺）の軌道追跡脱落：非対応種の入射束を検知し混合分布・熱流束を停止（警告 `ion_species_omitted`）。GUI 端部パネルは存在する N₄⁺/N₃⁺ を選択肢に表示。
  - B. `Project.solve(auto_continue=True)` は要求圧力・格子に到達できない場合 `AutoContinuationError` を送出し、途中解は `partial_result`（警告 `continuation_incomplete`、`metadata["auto_continuation"]` に要求・到達条件）として渡す。`checkpoint` と `fields` は最終段のみに適用。
  - C. 1 次元スラブ（PIC: `2 × (pic_cells + 1)`、RF 流体: `2 × (rf_cells + 1)`）の出力節点数を `max_nodes` で入力検証時に拒否（Project / agent / MCP 共通）。
  - D. 出典を `metadata["chemistry"]["origin"]` / `dataset_id` で明示し、`trust_summary.provenance.data_source` に `not_applicable` / `unknown` を追加（旧 HDF5 は出典 URL で判定）。
  - 静的検査の解消（`ruff F401/F811/F841` 0 件、`tsc --noUnusedLocals --noUnusedParameters` 0 件。`mcp_server.py` / `silane.py` の互換再エクスポートは `__all__` で明示）。
- **検証範囲**　レビュー E の21条件は保存則付き v2 に更新。高圧6条件は別に評価した。F の過去入力は [復元手順](validation/README.md) を参照。N₃⁺・N₄⁺ は質量別の弾性軌道と親イオンの消失感度を評価可能。娘イオンの輸送、励起断面積の実測検証が未完了。放射付きポート連成は上記の新しい引き継ぎを参照。

---

## 1. 現在の確定到達点（3 トラック統合済み・リポジトリ軽量化済み）

前セッションまでに並列開発していた 3 本のトラックはすべて `main` に統合済みです：

1. **Track 1 — Phase 4A + C4c-3（高圧収束突破＋高速化基盤）**:
   - `core/coupled_prepare.hpp`, `core/coupled_nonlinear.hpp`, `extraordinaryfem/silane_certification.py` へ責務を分離。
   - `signed260` の荷電因子分解を 260 回 → 2 回（重複 130 → 0）、GCR を 4,519 → 1,319 ステップへ削減。
   - 従来未収束だった **260 Pa 細格子（9,030 節点）〜 300 Pa 昇降圧全点・325 Pa まで数値認証通過**（350/400 Pa は排気部低温端の C2 有効分岐下限到達により停止）。
   - ※ **残課題**: 低圧 `E2` では `core/coupled_nonlinear.hpp` の `guarded()` が Anderson 候補棄却時に同一 `plain` 状態を計 3 回 `evaluate()` しており速度悪化あり（→ Phase S3 で局所補修）。
2. **Track 2 — Phase 3B-4（GUI / REST / MCP 5段階状態統合）**:
   - `extraordinaryfem/api.py`, `extraordinaryfem/mcp_server.py`, `gui/src/` を統合し、GUI プロダクションビルド（`gui/dist`）も更新済み。
3. **Track 3 — Phase 4B-1（2D EM P2 プロトタイプ & 3D 設計仕様）**:
   - `core/em_p2.hpp`, `tests/phase4b_em_p2.cpp`, `docs/architecture_3d_interfaces.md`, `docs/external_benchmark_protocol.md` を統合。Case 4 ICP で `0.1% L2(Q)` 精度に対し単独 EM では P1 比 11.42 倍高速（ただし連成全体では EM 比率 4–8% のため Amdahl 上限 3.8–7.9%）。
4. **リポジトリ軽量化とローカル成果物の扱い**:
   - 計 約 25 MB 超の履歴生ダンプ（`validation/phase*_results.json` および `phase*_baseline.json`）を Git 管理から外し、主要数値指標のみを `validation/historical_phase_summary.json`（約 13 KB）に保存済み。
   - `tests/test_phase4b_em_p2.py` が参照する `validation/phase4b_em_p2_results.json` と全実験参照データ（`yasaka*`, `kang_2011*`, `shin_2022*`, `pic_comparison.json`, `reference/`）は保持済み。
   - `.cache/` およびローカル生成 HTML モノグラフ（`docs/ExtraordinaryFEM_*.html`）は `.gitignore` 指定により GitHub へ上げずローカル保持。
   - 隔離ワークツリー群（`phase3a-gui-mcp` 〜 `phase4b1-em-p2-spec`、計 7 本）はマージ完了済みのため、Phase S4 で `git worktree remove` により整理可能。

---

## 2. 第三者レビュー総括・コード実態監査と戦略転換（分離ラダー型）

3 件の第三者レビューと実コード・検証データの突合により、現行の課題と C++ ソルバ構造を正確に整理しました：
- [docs/architecture_and_practicality_review_2026-12-17.md](docs/architecture_and_practicality_review_2026-12-17.md)
- [docs/practical_readiness_review_2026-12-17.md](docs/practical_readiness_review_2026-12-17.md)
- [docs/review_2026-12-17.md](docs/review_2026-12-17.md)

### 実コード・検証データで確認された現実の課題
1. **C++ 2D 軸対称ドライバの 3 系統分断**:
   - **系統 A (`core/plasma.cpp` / `kernel.discharge`)**: SWP 全種（`yasaka_2013`, `swp_*`, `nagatsu_1999`）、Ar/N₂ ICP（`kang_2011`, `shin_2022`, `icp_300mm`）、CCP、DC グロー。
   - **系統 B (`core/general_plasma.cpp` / `kernel.general_plasma`)**: 電気陰性 Ar/O₂ ICP（`icp_ar_o2` の既定経路）。
   - **系統 C (`core/coupled_driver.cpp` / `kernel.coupled_plasma`)**: SiH₄/Ar PECVD（`icp_sih4_ar`）および Ar/O₂ ICP（`coupled=True` 経路）。
   - したがって **SWP の検証だけでは `general_plasma` / `coupled_driver` 系統は検証されない**ため、COMSOL 交差検証には必ず Ar/O₂ ICP（COMSOL 6.4 `icp_argon_oxygen` 準拠）を含める。
2. **実験ベンチマークの実態と根本原因候補（事実訂正済み）**:
   - **`Kang 2011` 純 Ar 条件（`N2_percent=0`, 20 / 50 / 200 mTorr, 160 W）**: 圧力上昇に伴い実測 $T_e$ は `2.74 → 2.22 → 1.39 eV` と単調低下するのに対し、現行計算 $T_e$ は **`3.20 → 3.57 → 3.60 eV` と逆方向に上昇**し、$n_e$ は `-31%`〜`-61%` 過小評価（既定 `coulomb="off"` による高電離度域 EEDF 高エネルギー裾枯渇、`electron_transport="einstein"`、$\mathrm{Ar}_m \to \mathrm{Ar}_r$ 電子衝突混合消光の欠落などを Phase S1-A で切り分け）。
   - **`Yasaka 2013`（2.45 GHz Ar SWP）**: 平均イオン飽和電流は `103.8` vs 実測 `103.4 A/m²` だが **径方向 CV は `19.74%` vs 実測 `0.99%`**。3D 離散スロットを 8 本の全周環状開口（$m=0$ モード、軸上 $r=0$ に $J_0$ 極大）へ置換した不整合により `matching="automatic"` 下で `strong_matching`（循環電力 $>10\times$）が発火し、**内側入射電力 290→450 W（+160 W）時に給電空洞内の導体壁損＋反射が 59→135 W（+76 W）も増加**して均一性トレンドを逆転させている。
   - **`Shin 2022`（純 $\mathrm{N}_2$ ICP, 10/20/30 mTorr, 400–800 W）** ※旧版の「純 Ar ICP」は誤記であり実態は `gas={"N2": 1.0}`: 10 mTorr で $T_e$ は 2–4% 一致する一方、結合効率 100% 仮定（`absorbed_W ≈ input_W`）により $n_e$ が約 3 倍過大。さらに 20–30 mTorr では既定 `vibration_model="off"` による超弾性 $\mathrm{e}\text{--}\mathrm{V}$ 加熱欠落のため $T_e$ が `1.10 eV`（`-54%`）へ急落している。
   - **`SiH₄/Ar PECVD`**: 合成断面積（`synthetic_ci`）のため L0 状態（COMSOL・実測比較なし）。
3. **メタ報酬ハッキング・認証肥大化の是正**:
   - `extraordinaryfem/silane_certification.py` の 40 項目契約と `research_only` 失格判定が探索の足枷になっているが、`mcp_server.py`・`gui/src/`・`tests/test_phase3b*.py` に計 30 箇所以上結合しているため、Phase S3 で後方互換を保った非ブロック 2 層 `trust_summary` へ段階移行する。
   - 「対 COMSOL 100 倍高速化」を追う前に、**まず COMSOL 6.4 / v2027 との同一条件精度一致と公正な等精度速度・Peak RSS 比を確立すること**を優先する。

### 新セッションで徹底する 4 つの開発鉄則
1. **Validation Gate 突破まで新物理・新機能フリーズ**: 新規ガス系・新規放電モード・3D 実装・新ドライバ追加は、分離ラダー（S1・S2）の完了まで行わない。
2. **メタ報酬ハッキング禁止**: 新たな `certification_status` キー、過去オラクル互換分岐、数 MB 級生ベンチ JSON のコミットを禁止する。
3. **フィッティング禁止・変更前監査**: 実験データへの経験的係数合わせを行わず、コア方程式・既定値改変前には非破壊アブレーションとホールドアウト検証・別モデル監査を通す。
4. **COMSOL 環境（6.4 / v2027）+ Sol 6.2 との 1 往復分離ラダー連携**: 別途存在する COMSOL 環境（Plasma, RF, AC/DC, 電熱, 流体流れ, 化学種輸送 等を保有）との手動 1 往復で原因分離を完結させるため、**「固定導電率 EM → 固定吸収電力の単純円筒 Ar ICP / 単一同軸 Ar SWP → Ar/O₂ ICP」** の自動スクリプト＋GUI 手順両対応パックを整備する。

---

## 3. 改訂ロードマップ（分離ラダー型：Phase S1 → S4）

### Phase S1（完了・ローカル非破壊根因分解）：`validation/diagnose_s1_physics.py`
- **実行済み・確定診断**（詳細は [docs/s1_physics_diagnosis_2026-12-18.md](docs/s1_physics_diagnosis_2026-12-18.md) および `validation/s1_root_cause_summary.json` を参照）：
  - **S1-A（純 Ar 基礎：`Kang 2011` `N2=0%`）**: `eedf="maxwellian"` + `electron_transport="eedf"` で $T_e(p)$ 単調減少が回復し中央値誤差 **`60.7% → 6.3%`**（10 倍改善）。`coulomb="ee_ei"` でも単調減少回復を確認。副次発見として `rate_cache="adaptive"` + `coulomb="ee_ei"` の純 Ar 低 $T_e$ 域で `local_rates.py` の Landau 反復停滞を検知。
  - **S1-B（2.45 GHz Ar SWP：`Yasaka 2013`）**: `net=True` で勾配トレンド符号が実測一致へ回復。`matching="automatic"`（循環電力 29–68 kW、空洞壁損 40–92 W、中心集中 `grad=-0.359`）と `matching="off"`（壁損 3.7 W、外周集中 `grad=+0.203`、CV `14.4%`）が実測（`grad=+0.003`）を両側から挟む構造を実証。`wave_refinements=1, wave_pressure=3` の影響は `0.1%` 未満であり共鳴層分解不足が主因ではないことを棄却。
  - **S1-C（純 $\mathrm{N}_2$ ICP：`Shin 2022`）**: `vibration_model="transport"` + `electron_transport="eedf"` で 600 W 中央値 $T_e$ 誤差が **`26.2% → 8.7%`** へ回復。単一固定効率 $\eta_{\mathrm{RF}}=0.40$ で全 9 条件収束・中央値誤差 **$T_e$ `10.7%` / $n_e$ `29.7%`**（既定 `96.1%` から大幅改善）。

### Phase S2（完了：Round 1 `C0` ＋ Round 4 `B2` / `B3a` / `argon_gec_icp` 交差検証達成）：`benchmarks/comsol_pack/`
`docs/external_benchmark_protocol.md`（B0–B5 規約）に準拠し、**Sol 6.2 向け自動スクリプト（`comsol_java/*.java`）＋ GUI 手順書（`SOL_6_2_INSTRUCTIONS.md`）の両対応パック**を構築・EFEM ベースライン全点収束（計 20 秒・Peak RSS 157.33 MB、`pytest` 全通過）を完了。
- **Round 1（2026-12-22 完了・[docs/comsol_c0_cross_validation_2026-12-22.md](docs/comsol_c0_cross_validation_2026-12-22.md)）**: COMSOL `v2027 build 310`（32 thr, MUMPS, P2）から `comsol_results/comsol_bundle.json`（5.91 KB）を受領し、**`C0_icp` コイル抵抗差 `+0.18%`（径方向 $E_{\mathrm{rms}}$ `0.73% L2`）・`C0_swp` $|S_{11}|$ 差 `0.009%`（臨界未満）/`-0.22%`（臨界超え・軸方向 $E_{\mathrm{rms}}$ `1.43% L2`）** で合格（L1）。
- **Round 2–3（2026-12-22 完了）**: カスタム Java C1–C3 連成モデルが COMSOL 側で `t ~ 5–26 ns` で時間刻み潰れ／自動スケール異常（`V=7.5e12`）に陥ったため、Astra 6.3 セカンドオピニオンと方針再点検を経て、**COMSOL で確実に収束する標準モデル（`argon_gec_icp`）＋純粋 1D 輸送/シース（`B3a`）で EFEM モデルを検証するバリデーション優先方針**へピボット。
- **Round 4（2026-12-22 完了・[docs/comsol_round4_cross_validation_2026-12-22.md](docs/comsol_round4_cross_validation_2026-12-22.md)）**: COMSOL `v2027 build 310`（12 thr, PARDISO）から `comsol_results/comsol_round4_bundle.json` を受領し、[`run_round4_validation.py`](benchmarks/comsol_pack/run_round4_validation.py) で 3 段階の直接照合を完結：
  - **B2（`iaa-2023` Maxwell 速度係数積分, $T_e=3.0\text{ eV}$）**: `Ar_ion` **`-0.0450%`**、`Ar_meta` **`-0.0425%`**、`Ar_step`/`Ar_pool` **`0.0000%`**（L1 合格）。
  - **B3a（1D スラブ定常 DD + Poisson + シース）**: EFEM の SG-FVM 離散化演算子を同一 PDE・壁条件へ適用すると $n_e(0)$ **`-0.127%`**・$\phi(0)$ **`-0.023%`**・シース厚 **`+0.021%`**・11 点 $L^2(n_e)$ **`0.156%`**（L1 合格）。さらに EFEM 整合 Bohm シースとの比較により、バルク両極性曲率は **`+0.001%`** 一致する一方、COMSOL 純粋 DD はイオン慣性欠如で壁面 $v_i = 13.39\,u_B$ となり密度が低めに出る物理クロージャ差を厳密定量化。
  - **`argon_gec_icp`（2D 軸対称 Ar ICP, 20 mTorr, $P_{\mathrm{abs}}=1206.24\text{ W}$）**: EFEM **`0.21–0.37 s` / RSS `104.5 MB`** vs COMSOL `53.94 s` / `1,590.3 MiB`（**145–258 倍高速・15 倍省メモリ**）、$\phi_{\mathrm{center}}$ **`+3.1%`**、電子電力保存残差 `-9.29e-9`。$T_e$・$n_e$ の差分は B3a の壁損失クロージャ差＋LJ $\mathrm{Ar}^+$ 拡散で定量説明された。
  - **$\mathrm{e}+\mathrm{Ar}^*\to\mathrm{e}+\mathrm{Ar}$ 消光反応の非破壊アブレーション（[validation/diagnose_arm_quenching.py](validation/diagnose_arm_quenching.py)）**: `k_q = 2e-13 m^3/s` は Maxwellian 低圧 ICP（`Kang 2011` `med|dTe| 6.3%→3.9%`・`argon_gec_icp`）を改善する一方、既定 `two_term` 系（`Kang 200 mTorr` `-90%`・`Ar/N2` 混合悪化・`Yasaka` `mean_J -15.6%→-43.4%`）を大幅悪化させるため **`BUILTINS` への無条件導入は棄却**。理由：$2\times 10^{-13}$ は $4s_m \leftrightarrow 4s_r$ 混合速度であり、$4s_r$ 追跡＋Holstein 放射閉じ込めなしに不可逆シンク化すると 2 段階電離を過度に破壊するため（将来拡張課題として記録）。
  - **結論**: COMSOL 側カスタム C1–C3 連成の追加デバッグは打ち切り、Validation Gate（C0 + B2 + B3a + `argon_gec_icp`）通過として Phase S4（ドライバ整理・巨大ファイル分割・旧ワークツリー整理）へ移行可能。
- **Case C0（固定複素導電率 EM：`B1-icp` & `B1-swp`）**: 13.56 MHz 4 ターン ICP（`Wave::te` / `em_p2`）と 2.45 GHz 単一同軸 SWP（臨界密度未満・超えの解析的 $\sigma_p(r,z)$、`subcell=True/False`）で電磁場離散化差を純粋分離。
- **Case C1（単純円筒 13.56 MHz 純 Ar ICP・固定吸収電力）**: $R=0.15\text{ m}, H=0.08\text{ m}$, `p=20/50 mTorr`, `P_abs=100/300 W`, 同一 `iaa-2023` Ar 断面積（Maxwellian & Two-term EEDF）。`core/plasma.cpp` を直接検証。
- **Case C2（単一同軸給電 2.45 GHz 単純円筒 純 Ar SWP・固定吸収電力）**: 50 Ω 単一同軸導波管＋石英窓＋単純円筒（$R=0.15\text{ m}, H=0.10\text{ m}$）, `p=20/50 mTorr`, `P_abs=200/400 W`, 同一 `iaa-2023` Ar 断面積。8 スロット共振アーティファクトを排除して `core/plasma.cpp` + `Wave::tm` を検証。
- **Case C3（13.56 MHz 電気陰性 Ar/O₂ ICP）**: COMSOL 6.4 `icp_argon_oxygen` 準拠（`icp_ar_o2`）。`core/general_plasma.cpp` および `core/coupled_driver.cpp` の正負イオン・電気陰性フロントを直接検証。
- **Case C4（任意・診断仕様のみ）**: `yasaka_2013` 2D 環状仕様と `icp_sih4_ar` 元素収支・輸送仕様（L0・非ブロッキング）。
- 返却契約: ライセンス保護データや `.mph` 本体は返却不要。`comsol_results/*.csv, *_summary.json` とモデリング差分所見のみを受領し、`compare_with_comsol.py` で $2\pi r$ 重み付き $L^2$ 差・電力収支・等精度時間/Peak RSS 比を自動集計する。

### Phase S3（完了：純 Ar Landau 修正・非ブロック 2 層 `trust_summary`・`auto_continue`・`E2` 補修）
- **S3-1（純 Ar Landau 反復停滞解消）**: `core/swarm.cpp` の順問題 Landau 反復を、負の $\beta \in [-500, 1.5]$（強 e–e 極限の近単位固有値温度モード）まで対応する正値保存 Anderson-1＋適応緩和へ刷新し、`rate_cache="adaptive"` + `coulomb="ee_ei"` の純 Ar 収束を確立。
- **S3-2（非ブロック 2 層信頼性 UX ＆ 自動継続）**:
  - `extraordinaryfem/result.py` に全ガス系共通の非ブロック 2 層 `Result.trust` / `summary()["trust_summary"]`（`numerical_health` 4 項目＋`provenance`：`data_source`, `validation_tier` `L0`–`L3`, `advisories`）を追加（既存 `assessment` / GUI / MCP 契約は完全後方互換）。
  - `extraordinaryfem/project.py` に `Project.solve(auto_continue=True)`（圧力・粗細格子自動継続ラダー）と `Project.with_lxcat(...)`（ローカル BOLSIG+/LXCat 簡易取込）を追加。
- **S3-3（低圧 `E2` Anderson 棄却時オーバーヘッド削減）**: `core/coupled_flow.cpp` / `core/coupled_nonlinear.hpp` の `guarded()` に残差専用評価（`solve_update=false`）を導入し、候補審査時の不要な中性種・気体温度線形求解（棄却時 30→10 回、採択時 20→10 回）を除去。`tests/test_phase_s3.py` を含む回帰テスト 58/58 通過、`r1_physical` + `maxwell_stefan` 低圧ケース 8.94 秒（`seconds_neutrals=1.70 s`）・`numerical_certified=True` を確認。

### Phase S4（完了：旧ワークツリー整理・ドライバ構造監査・巨大ファイル分割）
- **S4-1（旧ワークツリー／ブランチ整理）**: マージ済み旧ワークツリー 7 本（`phase3a-gui-mcp`〜`phase4b1-em-p2-spec`）とローカルブランチ 7 本を全撤去（`main` のみへ整理）。
- **S4-2（C++ 3 系統ドライバ監査・[docs/driver_architecture_s4_2026-12-22.md](docs/driver_architecture_s4_2026-12-22.md)）**: `core/coupled_driver.cpp` の `solver.stage`（`tests/test_phase4a.py` が現役検証中）および `if constexpr(silane)`（コンパイル時特殊化）を監査し、現役回帰契約を保ったまま将来統合の共通境界を文書化。
- **S4-3（巨大ファイル責務分割・100% 後方互換）**（行数は S4 時点の記録。以後の変更で増減している）:
  - `extraordinaryfem/mcp_server.py`（1,743 → 1,253 行）→ `mcp_diagnostics.py`（406 行）・`mcp_schemas.py`（143 行）へ分離。
  - `extraordinaryfem/config.py`（821 → 687 行）→ `templates.py`（148 行）へ全 26 プリセットを分離。
  - `gui/src/Controls.tsx`（797 → 476 行）→ `controlWidgets.tsx`（104 行）・`StudyAndChemistryForms.tsx`（252 行）へ分離し `gui/dist` を再ビルド（`tsc --noEmit && vite build` 0 エラー）。
- **S4-4（S1 既定値反映・マルチコア CPU 並列化・OpenCL/WebGL2 GPU 活用）**:
  - **S1 テンプレート既定値反映**（`extraordinaryfem/templates.py`）：`shin_2022`（`vibration_model="transport"`, `electron_transport="eedf"`）、`kang_2011`（`electron_transport="eedf"`, `relaxation=0.18`）、`yasaka_2013`（`microwave_reference="net"`）。
  - **マルチコア CPU 最適化**：3/4/6 スレッド上限撤廃（物理コア自動検出・最大 32T：`__init__.py`, `jobs.py`, `cli.py`, `local_rates.py`, `front.cpp`, `plasma.cpp`, `coupled_driver.cpp`, `coupled_flow.cpp`）、`parallel_front=True`・`ordering="auto"` 既定化、`core/block.hpp` 消去木葉部分木並列因子分解（ビット完全一致・再利用スクラッチ）、`core/general_plasma.cpp` `local(i)` OpenMP 並列化（lookup 約 5 倍高速化、`icp_300mm` 14.8k 節点 `1.78×`、`icp_ar_o2` 9.2k 節点 `1.42×` 高速化）。
  - **GPU 描画＆解析**：GUI の `WebGLRenderer.ts` / `Solid.tsx` へ `powerPreference: "high-performance"` と `Viewport.tsx` GPU 描画ステータス表示を追加。解析側は `core/gpu_opencl.hpp`（`OpenCL.dll` 動的ロード・SDK 不要・NVIDIA/AMD/Intel 自動検出＆CPU 自動フォールバック）と `compute_device="auto"|"cpu"|"gpu"` を実装し、RF シースイオン軌道モンテカルロ（`core/ions.cpp`）の OpenCL FP64 GPU 実行（50,000 イオンで Intel UHD 630 iGPU でも 6 コア CPU 比 `1.59×` 高速・誤差 `0.7%`）および `_core.gpu_info()` / `_core.gpu_benchmark()` を追加。
- **S4-5（GUI 使い勝手向上・GPU メッシュ描画・Astra 6.3 助言に基づく多コア本格対応）**:
  - **GUI 機能追加＆高速化**（`gui/dist` 再ビルド・Playwright E2E 検証済み）：
    - `物理条件 → 数値設定` に **`計算デバイス`**（`auto` / `gpu` / `cpu`）セレクタと検出 CPU スレッド数・OpenCL GPU 名のライブ表示を追加（`gui/src/controlWidgets.tsx`, `Controls.tsx`）。
    - **`メッシュ表示` の GPU WebGL2 高速化**：従来の CPU Canvas2D 全三角形ループ（毎フレーム重複描画）を撤廃し、`gui/src/WebGLRenderer.ts` でメッシュ読込時に無向辺を重複排除して GPU バッファへ 1 回転送、専用ラインシェーダ `gl.LINES` で描画（Canvas2D フォールバックも重複排除辺を使用）。
    - **カラープロット手動スケール**：`Viewport.tsx` に `範囲` トグルと `最小`/`最大`/`自動` 入力バーを追加（線形・Log 両対応、不正値ガード、2D/3D/凡例へ即時反映、物理量切替時に自動リセット）。
  - **多コア CPU スケーリング本格改善（Astra 6.3 監査ベース・全点ビット再現性維持）**：
    - `core/block.hpp`（`Blocks<N>::factor_impl`）および `core/numerics.hpp`（`Sym<T>::factor`）を、平坦な葉並列＋直列セパレータ方式から **決定的消去木 DAG スケジューラ**（原子依存カウンタ＋最重クリティカルパス優先ディスパッチ＋再利用スクラッチ）へ刷新し、中間セパレータ群も並列因子分解。
    - `core/front.cpp` の上位セパレータパネル後続 Schur 更新（`A22 -= L21 D11 L21^T`）を列タイル単位で OpenMP 並列化、`work/16` 分割粒度および `use_nd` 自動閾値を 8,000 節点へ引下げ（`numerics.hpp`, `transport.cpp`, `coupled_flow.cpp`）。`Wave::te` の `factor_seconds` 計測漏れを補修（`electromagnetics.cpp`）。
    - `core/general_plasma.cpp` の独立 4 中性種方程式の並列化と `general_plasma.cpp`/`coupled_charge.cpp` の決定的 GCR 内積・ベクトル更新並列化、`spacecharge.cpp` の `A.split` 閾値分離。
    - `extraordinaryfem/local_rates.py` の残存 6 ワーカー上限撤廃（`BUDGET["scratch"]` 256 MiB）、`silane.py`/`oxygen.py` の witness 直接 Boltzmann 求解並列化、`studies.py` の独立スイープケース並列プロセス実行（`ProcessPoolExecutor` + 物理コア割当 + 決定的順序保証 + `_core.set_omp_threads`）、`jobs.py`/`environment.ps1`/`build.py` のスレッド制御整理。

---

## 4. 新規トラック：Ar/N₂ キネティクス高度化（実装完了）

> §4.1–4.2 は 2026-12-22 時点の設計記録（当時の「次セッション実行対象」「コード未着手」の表記を含む）として残す。現在の実装状態は §4.3 を参照。

Phase S1–S4（COMSOL 交差検証・安定化・軽量化・多コア/GPU 化）がすべて完了したため、ユーザーの主用途である **Ar/N₂ ICP/SWP（主領域：10–60 Pa、副領域：2–3 Torr = 267–400 Pa）** に向けた物理モデル高度化へ移行する。

### 4.1 一次論文コーパス（全 20 本ローカル保持済み）と合意設計書（設計記録・2026-12-22 時点）
- **ローカル PDF（20 本、`docs/references/*.pdf` は `.gitignore` 除外でローカル保持）**:
  - ユーザー提供 15 本：`kimura2010`, `thorsteinsson2009`, `singh2000`, `henriques2002_part1/2`, `bogaerts2009_ar_n2/ar_o2`, `zhu2010`, `siepa2014`, `viggiano1993`, `kato1996`, `kato1998`, `kolts1977`, `pintassilgo2017`, `bohringer1982`
  - オープンアクセス取得 5 本：`klages2020`, `guerra2003`, `guerra2004`, `kato2005`, `schmalzried2023_thesis`
- **必読ドキュメント（新セッション開始時に必ず読むこと）**:
  - **[docs/ar_n2_kinetics_design_2026-12-22.md](docs/ar_n2_kinetics_design_2026-12-22.md)**：Antigravity と Astra 6.3 による全 20 本精読・2 ラウンド議論の最終合意仕様書（全方程式・反応速度係数・誤差幅・エネルギー収支・検証計画を網羅）。
  - **[docs/references/README.md](docs/references/README.md)**：全 20 本の文献カタログと優先順位サマリ。

### 4.2 確定した主要設計合意（設計記録・2026-12-22 時点。当時はコード未着手。実装は §4.3 で完了）
1. **前期解離復元（Phase 1A）**: `iaa-2023.txt.gz` の `N2/17` は Cosby (1993) から Table 11.6 全前期解離成分を差し引いて作成されているため、`legacy` / `core4` / `iaa_full`（`N2/20` $a\,^1\Pi_g$ に $\ge 9.7537\text{ eV}$、`N2/19` $C\,^3\Pi_u$ に $\ge 12.14\text{ eV}$ の物理ゲート付き）を実装し、`iaa_full` を目標物理構成とする。`singh2000` Table II・`kang_2011` で $\gamma_N \in \{0.001, 0.005, 0.01, 0.05, 0.10, 0.20\}$ との要因検証を必ず併走する。
2. **$\mathrm{N}^+$ 既存バグ修正 ＆ 双方向電荷移動（Phase 1B・1D）**:
   - `core/plasma.cpp` 既存の `n_charge_transfer = 1e-16`（$\mathrm{N}^+ + \mathrm{N}_2 \to \mathrm{N} + \mathrm{N}_2^+$）は **1.05 eV 吸熱方向**のため物理設定で `0.0` に無効化し、発熱方向 R25（$\mathrm{N}_2^+ + \mathrm{N} \to \mathrm{N}_2 + \mathrm{N}^+$、`7.2e-19*(Tg/300)`）＋励起種経由 R26 ($v=4\text{–}6$) / R27 ($\mathrm{N}_2(A)$) を導入。`Ar+ + N` は `viggiano1993` p.3527 に従い熱ベースラインから除外。
   - `vibration.py::charge_transfer()` の $v\ge 4$ 中心値を `viggiano1993` Fig. 3 に合わせて `1.0e-16`（感度幅 `0 / 1.2e-17 / 1.0e-16 / 7.6e-16`）へ整理。
   - `kato1996`/`kato1998` 準拠の**正規化スケール 2 群 冷/熱 $\mathrm{N}_2^+$ クロージャ**（$A'=S_h+n_i U, B'=S_c+n_i D, \delta'=n_i(L_h-L_c)$、$\beta_{e,\mathrm{proxy}} = 1 - 0.917 p_0 - 0.083 p_1$）を Phase 1D で `core/vibration.hpp`・`core/plasma.cpp`・`core/spacecharge.cpp` へ導入。
3. **$\mathrm{Ar}_m + \mathrm{N}_2$ 分岐 ＆ ガス加熱（Phase 1C・3A）**:
   - `Ar_m + N2 -> Ar + 2N` は `klages2020` に基づきデフォルト**不採用**。総クエンチ `3.2e-17` を維持して `Ar_to_C = 1.60e-17` / `Ar_to_B = 1.60e-17` の 50:50 分割（`kolts1977`）、`Ar_to_B.gas_heat_ev` は `0.52 / 2.10 / 4.197 eV` の段階比較。
   - $\mathrm{N}_2(A)$ プーリング発熱は `pintassilgo2017`（`4.0 / 0.4 eV` + $v=2$ 振動注入）を主案、`guerra2004`（`2.0 / 0.4 eV` + $v=8/2$）を比較案。
   - 既存 16 準位ラダーへの詳細釣合付き非調和 V–V ガス加熱 $H_{VV}(T_g, T_v)$ は Phase 3A のオプトイン中間モデルとし、2–3 Torr 定量主張前にオフライン 46 準位 state-to-state VDF（Phase 3B）で Treanor との乖離を検証する。
4. **$\mathrm{Ar}(4s)$ 共鳴準位 2 準位分離（Phase 2A）＆ クラスタイオン事前スクリーニング（Phase 3B → 4）**:
   - `Ar_res4`（$1s_4$, `Ar/1`）と `Ar_res2`（$1s_2$, `Ar/2`）は光学的厚さ 4.07 倍・$\mathrm{N}_2$ クエンチ 6.7 倍差のため**最初から 2 準位分離**＋連続脱出因子 $\eta(\tau_j)$ で実装。
   - $\mathrm{N}_3^+$（`singh2000` Table II で 4 Pa でも 5–8%）および $\mathrm{N}_4^+$（2–3 Torr 900 K では $\mathrm{N}_2(a')$ 会合電離が鍵）は、まず `chem_model.py`＋解後フィールド診断でスクリーニング（$\xi_{\mathrm{Ar}}$, $T^{-1.64}$ vs $T^{-3.8}$, C51 vs R29 解離法則）し、影響が 5–10% を超える場合に Phase 4 の C++ 汎用多イオン輸送へ進む。
   - `ArN` / `ArN+` / `ArN2+` は 0.1–850 Pa の主要モデルいずれでも不要のため**見送り**。

### 4.3 実装完了状況（現在の状態：Ar/N₂ Phase 0–4 / Waves 1–7 完了）
全フェーズ（Phase 0〜4）が `main` に統合・Astra High Advisor 監査済・回帰テスト通過済。**既定 `Model()` / `Mechanism()` はビット一致で完全維持**し、`from extraordinaryfem import ar_n2_physics`（または `Project.with_ar_n2_physics(level=...)`）で段階的に有効化可能：

- `level="validated"`（Waves 1–2）: `iaa_full` 前期解離、`fix_n_plus`（R25–R27）、50:50 `Ar_to_B/C` + Pintassilgo 4.0/0.4 eV プーリング（`vib_energy_ev`・`unresolved_energy_ledger`）、正規化 2 群 `N₂⁺`（`vib_ct_v4_rate=1e-16`）。
- `level="full"`（Waves 1–3 + 5）: 上記＋`Ar(4s)` 2 状態 `Blocks<3>` 強結合＋連続捕獲、`N(²D,²P)/N₂(a′)`（Kimura Table III `k43/k44`、`12.15/10.96 eV` 実エネルギー差・`(1-γ_N)` 壁帰還）、改訂 SSH V–V 加熱（`ssh_suppressed`）。
- `level="high_pressure"`（Phase 4, Waves 6–7, 60 Pa–3 Torr 向け opt-in）: 上記＋ネイティブ C++ 汎用正イオン輸送 `Blocks<5|6|7>`（`cluster_ions="n3_n4"`：`N₄⁺`/`N₃⁺` 連成・両極性ブロック解法・`StageCache` 空因子防御済）＋2 群振動モデル V4 `Blocks<2>`（`vibration_vdf="two_moment"`、537 KB 1D テーブル・シンプレックス実行可能領域・`< 1e-3` 厳密認証）。
- **検証サマリ JSON（全 7 ファイル `< 40 KB`）**: `ar_n2_phase0_baseline.json`, `ar_n2_phase1a_factorial.json`, `ar_n2_wave2_validation.json`, `ar_n2_wave3_validation.json`, `cluster_ion_screening_summary.json`, `vdf_46level_summary.json`, `ar_n2_phase4_final_validation.json`（21/21 収束）。
- **Phase 4 終了時点の課題**は `docs/ar_n2_kinetics_design_2026-12-22.md` §10 に記録。低温端拡張の採用条件は [915 MHz の収束比較](docs/convergence_915.md)、振動解離と励起配分の検証は上記 Phase 5 を参照。
