# ExtraordinaryFEM セッション引き継ぎ書（Strategic Reset 版）

- **更新日**: 2026-12-18
- **作業ルート**: `E:\Projects\ExtraordinaryFEM\ExtraordinaryFEM`（ブランチ: `main`）
- **GitHub リモート**: `https://github.com/sakusakushiitake/ExtraordinaryFEM`
- **Python 実行環境**: `.\.runtime\Scripts\python.exe`（`PYTHONUTF8=1` 推奨、一時ファイルは `runs\` へ逃がして最後に削除）
- **GUI / ビルド**: `.\Build.cmd`（全ビルド） / `cd gui; npm.cmd run build` / デスクトップ起動 `.\ExtraordinaryFEM.cmd` / ブラウザ GUI `.\efem.cmd serve --browser`

---

## 1. 現在の確定到達点（3 トラック統合済み・リポジトリ軽量化済み）

前セッションまでに並列開発していた 3 本のトラックはすべて `main` に統合済みです：

1. **Track 1 — Phase 4A + C4c-3（高圧収束突破＋高速化基盤）**:
   - `core/coupled_prepare.hpp`, `core/coupled_nonlinear.hpp`, `extraordinaryfem/silane_certification.py` へ責務を分離。
   - `signed260` の荷電因子分解を 260 回 → 2 回（重複 130 → 0）、GCR を 4,519 → 1,319 ステップへ削減。
   - 従来未収束だった **260 Pa 細格子（9,030 節点）〜 300 Pa 昇降圧全点・325 Pa まで数値認証通過**（350/400 Pa は排気部低温端の C2 有効分岐下限到達により停止）。
   - ※ **残課題**: 低圧 `E2` では Anderson 候補検査が不要な中性線形求解まで回っており速度悪化あり（→ Task 3 で対処）。
2. **Track 2 — Phase 3B-4（GUI / REST / MCP 5段階状態統合）**:
   - [api.py](extraordinaryfem/api.py), [mcp_server.py](extraordinaryfem/mcp_server.py), [gui/src/](gui/src) を統合し、GUI プロダクションビルド（`gui/dist`）も更新済み。
3. **Track 3 — Phase 4B-1（2D EM P2 プロトタイプ & 3D 設計仕様）**:
   - [core/em_p2.hpp](core/em_p2.hpp), [tests/phase4b_em_p2.cpp](tests/phase4b_em_p2.cpp), [docs/architecture_3d_interfaces.md](docs/architecture_3d_interfaces.md), [docs/external_benchmark_protocol.md](docs/external_benchmark_protocol.md) を統合。Case 4 ICP で `0.1% L2(Q)` 精度に対し単独 EM では P1 比 11.42 倍高速（ただし連成全体では EM 比率 4–8% のため Amdahl 上限 3.8–7.9%）。
4. **リポジトリ軽量化とローカル成果物の扱い**:
   - 計 約 25 MB 超の履歴生ダンプ（`validation/phase*_results.json` および `phase*_baseline.json`）を Git 管理から外し、主要数値指標のみを [validation/historical_phase_summary.json](validation/historical_phase_summary.json)（約 13 KB）に保存済み。
   - `tests/test_phase4b_em_p2.py` が参照する [validation/phase4b_em_p2_results.json](validation/phase4b_em_p2_results.json) と全実験参照データ（`yasaka*`, `kang_2011*`, `shin_2022*`, `pic_comparison.json`, `reference/`）は保持済み。
   - `.cache/`（過去の解・再起動データ等）は削除せずローカルに保持している。また以下のローカル生成 HTML モノグラフは `.gitignore` 指定により GitHub へは上げずローカルディスクに残置している：
     - [docs/ExtraordinaryFEM_highlights_2026-12-17.html](docs/ExtraordinaryFEM_highlights_2026-12-17.html)
     - [docs/ExtraordinaryFEM_scientific_report_2026-12-17.html](docs/ExtraordinaryFEM_scientific_report_2026-12-17.html)
     - [docs/ExtraordinaryFEM_technical_report_2026-12-16.html](docs/ExtraordinaryFEM_technical_report_2026-12-16.html)（既存レポート）
   - 隔離ワークツリー群（`phase3a-gui-mcp` 〜 `phase4b1-em-p2-spec`）はマージ完了済みのため、次セッションで `git worktree remove` 等により任意で整理可能。

---

## 2. 第三者レビュー総括と開発戦略転換（Strategic Reset）

ユーザー取得の 3 件の第三者レビューをリポジトリに収録し、方針を再設計しました：
- [docs/architecture_and_practicality_review_2026-12-17.md](docs/architecture_and_practicality_review_2026-12-17.md)
- [docs/practical_readiness_review_2026-12-17.md](docs/practical_readiness_review_2026-12-17.md)
- [docs/review_2026-12-17.md](docs/review_2026-12-17.md)

### 直面している現実の課題（実測値）
1. **実験バリデーションの遅れ**:
   - `Yasaka 2013`（2.45 GHz Ar SWP）: 平均イオン飽和電流は `103.8` vs 実測 `103.4 A/m²`（差 0.35%）だが、**径方向 CV は `19.74%` vs 実測 `0.99%`**（中心集中）。現行 [yasaka.json](validation/yasaka.json) は内側反射電力（100–150 W）を引かない `net=False` 条件で実行されており、`nonlocal`・`strong_matching` 警告も未解明。
   - `Shin 2022`（Ar ICP）: $T_e$ 誤差 2.3% (10 mTorr) → 54.1% (30 mTorr)、**$n_e$ 誤差 74–172%**。`Kang 2011`（Ar/N₂ ICP）: **$n_e$ 中央値誤差 52.9%**。
   - `SiH₄/Ar PECVD`: 合成断面積（`synthetic_ci`）のため L0 状態（COMSOL・実測比較なし）。
2. **メタ報酬ハッキング・認証肥大化の是正**:
   - [extraordinaryfem/silane_certification.py](extraordinaryfem/silane_certification.py) の 40 項目契約や `research_only` 失格判定が、ユーザーの物理パラメータ探索や拡張の足枷になっている。
   - [core/coupled_driver.cpp](core/coupled_driver.cpp) 内に過去オラクルハッシュ一致用分岐（`solver.stage`）や種名ハードコード（`if constexpr(silane)`）が堆積している。
   - 「対 COMSOL 100 倍高速化」を目標値として追う前に、**まず COMSOL 6.4 / v2027 との同一条件精度一致と公正な実測速度比を確立すること**を優先する。

### 新セッションで徹底する 4 つの開発鉄則
1. **Validation Gate 突破まで新物理・新機能フリーズ**: 新規ガス系・新規放電モード・3D 実装・新ドライバ追加は、SWP 実験原因特定と COMSOL 交差検証の完了まで行わない。
2. **メタ報酬ハッキング禁止**: 新たな `certification_status` キー、過去オラクル互換分岐、数 MB 級生ベンチ JSON のコミットを禁止する。
3. **Astra 6.3 のスコープ制御＋別モデル監査**: Astra には原因特定・バグ修正・整理を発注し、物理改変は Claude または Gemini がクロスチェックする。
4. **COMSOL 環境（6.4 / v2027）との 1 往復バッチ連携**: 別途存在する COMSOL 環境（Plasma, RF, 電熱, 流体流れ, 化学種輸送, AC/DC, 音響, 構造力学, 数学 を保有）と向こうのエージェント（**Sol 6.2**）は手動往復になるため、GitHub 経由でそのまま渡せる自己完結型パックを整備する。

---

## 3. 次セッションで着手する優先タスク（案 B：2.45 GHz / 2 GHz SWP 主軸）

ユーザー合意済みの優先順位です（**第1軸＝マイクロ波 SWP**、第2軸＝ICP / PECVD）。

### Task 1（Phase R1-SWP・最優先）：COMSOL 交差検証パック `benchmarks/comsol_pack/` の作成と GitHub Push
- `benchmarks/comsol_pack/` に設計仕様・同一形状/条件表・EFEM 出力スクリプト `run_efem_baselines.py`・Sol 6.2 用指示書 `SOL_6_2_INSTRUCTIONS.md`・自動比較集計 `compare_with_comsol.py` を一式作成する：
  - **Rung 1（最優先）— 2.45 GHz / 2 GHz Ar SWP（Microwave Plasma）**:
    - (1a) `yasaka_2013` 準拠（2.45 GHz 同軸・スロット励起＋石英窓、RF + Plasma 連成）
    - (1b) 簡潔な 2 GHz 円筒 SWP（同一 IAA-2023 Ar 断面積、同一境界・吸収電力規定でコード対コード差と Wall-clock 時間・Peak RAM を公正比較）
  - **Rung 2 — 13.56 MHz 純 Ar ICP**（単純円筒 20/50 mTorr, 100/300/500 W、IAA-2023 統一）
  - **Rung 3 — 13.56 MHz Ar/O₂ ICP**（COMSOL 6.4 `icp_argon_oxygen` 準拠）
  - **Rung 4（調査枠）— SiH₄/Ar ICP-PECVD**（COMSOL 6.4 `icp_pecvd_sih4_ar` 準拠の反応・境界・Si 供給収支照合）
- Sol 6.2 にはライセンス保護データそのものではなく、同一スキーマの `comsol_results/*.csv, *_summary.json` とモデリング差分所見のみを返却させる契約にする。
- 完成後に `git push origin main` し、ユーザーが別環境の COMSOL + Sol 6.2 へ引き渡せる状態にする。

### Task 2（Phase R2-SWP・ローカル並列）：実験ベンチマークの根因解明（フィット禁止）
- **最優先：`Yasaka 2013` 径方向 CV `19.74%` vs `0.99%` の分解調査**（`validation/yasaka.py` 周辺）
  - 仮説 A：内側反射電力（100–150 W）未控除（`--net`）の影響切り分け
  - 仮説 B：同軸スロット給電・導波管整合・窓誘電率平均（`strong_matching` 警告の由来）
  - 仮説 C：非局所電子熱伝導・両極性輸送／プローブ換算式（`0.61 e n_i c_s`、`nonlocal` 警告の由来）
  - 目的：内側電力 290→450 W の均一性トレンドが実測と整合する物理原因を突き止めること。
- **次点：`Shin 2022`（純 Ar ICP）& `Kang 2011`（Ar/N₂ ICP）の要因分解**
  - RF 結合効率 $\eta_{\mathrm{RF}}$（コイル入力 vs プラズマ吸収電力）、$\mathrm{Ar}^*$ 多段電離、ガス温度 $T_g$ 希薄化、プローブ位置勾配を切り分け、ホールドアウト条件でのスケーリング精度を確認する。

### Task 3（Phase 4A-2・局所性能補修）：低圧 `E2` の速度回帰解消
- [core/coupled_nonlinear.hpp](core/coupled_nonlinear.hpp) の Anderson 候補検査が、真残差チェック時に次回更新用の不要な中性線形求解まで実行していた箇所を残差専用評価へ分離する。
- 260–325 Pa の高圧収束を壊さずに低圧 `E2` の実行時間を回復させ、`.\.runtime\Scripts\python.exe validation\phase4a_validate.py --isolated-bench` で記録・確認する（生ベンチ出力は `.gitignore` 済みなので git にはサマリーのみ記録）。

### Task 4（Phase R3）：認証制度の軽量 2 層化 ＆ 実用 UX 整備
- [extraordinaryfem/result.py](extraordinaryfem/result.py) と [extraordinaryfem/silane_certification.py](extraordinaryfem/silane_certification.py) の肥大化した 40 項目契約および `research_only` 失格ルールを廃止し、全ガス系共通の**非ブロック型 2 層表示**へ刷新する：
  - **Layer 1（数値健全性 4 項目）**: `converged`, `conservation_ok`, `mesh_checked`, `branch_status`
  - **Layer 2（来歴・検証水準バッジ）**: `data_source` (`verified_literature` / `user_supplied` / `synthetic_demo`), `validation_tier` (`L0`–`L3`), `advisories`
  - R1 専用の詳細不変量チェックはランタイムから外し `tests/` へ移管する。
- 高圧・細格子を 1 回の `solve()` で自動段階継続する `auto_continue=True`（手動シード不要化）と、ローカル LXCat 断面積テキストの簡易取込 UX を整える。

### Task 5（Phase R4・Task 1〜2 の物理確定後）：コード整理・負債返済
- 物理方程式と境界条件の正解が確定した段階で、`core/coupled_driver.cpp` の `solver.stage` 互換分岐・種名ハードコード（`if constexpr(silane)`）を撤去。
- 巨大ファイル分割（`extraordinaryfem/mcp_server.py` 96 KB、`config.py` 56 KB、`gui/src/Controls.tsx` 69 KB）、`tests/` の機能ドメイン別再編、マージ済み旧ワークツリー（`phase3a-gui-mcp` 〜 `phase4b1-em-p2-spec`）のクリーンアップを実施する。
