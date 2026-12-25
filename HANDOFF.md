# ExtraordinaryFEM 引き継ぎ書（現在の状態）

最終更新 2026-12-26。このページが最新の入口です。旧版の経緯は
[2026-12-24 の開発引き継ぎ書](docs/handoff_2026-12-24.md) と Git 履歴を参照してください。
以下で「合格」「収束」は数値検査に限ります。実験検証は未確立であり、
全記録で `experimentally_validated` は `false` です（`recommendation_eligible` と `trust_summary` は廃止済み）。
未収束・未検証の結果を設計推奨に使わないでください。

## 1. 現在地（Waves 1〜5 リファクタリング完了）

| 項目 | 状態 |
|---|---|
| ブランチ / 基点 | `main`（`dbc5c04` 以降の Waves 1〜5 完了コミット群） |
| コミット列 | `1bab92e` (W1) → `9f549f1` (W2) → `134309a` (W3A) → `fc25929` (W3B) → `e38fa40` (W4A+B) → `bc6a2ff` (W4E-1) → `36fd326` (W4C) → `e127b0f` (W4D-1) → `5088879` (W4D-2) → `aef6011` (W5A) → `2636d1e` (W5B) → Wave 5C |
| 結果形式 / 評価 | HDF5 `RESULT_VERSION = 3`、正準 5 フィールド `Result.assessment`（`converged`, `balances`, `warnings`, `verification`, `provenance`） |
| 試験件数・階層 | 全 **1,261** 件（既定の高速層 **827** 約 68 秒、`slow` **402**、`perf` **32**）。`dbc5c04` の全件 2,540 秒から高速フィードバックが約 37 倍に短縮 |
| ベースライン一致 | Wave 4D-2 以降、主要 15 ケース + R1 高圧 2 ケースの **全 17 ケースで `fields_sha256` 完全一致**（`e2_he_h2_90_9.84375pa` は既定どおり `oxygen_audit` 不合格を表示） |
| GUI・記録確認 | `tsc --noUnusedLocals --noUnusedParameters` 0 エラー、`vite build` 成功、`scripts/test_gui.py` 全 6 モード順次 rc=0、`arn2-phase4-final-v2` 合格 |

保護対象の未追跡ファイル 6 件（`docs/comsol_reproducibility.md`、
`docs/references/{files,requests,survey}_20261223.{csv,html,md}`）は別作業のものです。
追加・変更・削除しないでください。

## 2. リファクタリング後の構成

### C++ コア（`core/`）
- **共有演算子・境界**: `charged_face.hpp`（固定サイズ面輸送・ヤコビアン・仕事/加熱。GP/R1 の丸め順序と対流処理を厳密保持）、`block_charge_solver.hpp`（作業領域と共通補助のみ。両ドライバの GCR 方針は独立）、`boundary_patch.hpp`（`wall - window` と誘電窓の 2 寄与分解を保持）。
- **R1 シラン**: QSSA `CoupledDriver<6>` / `Charge<7>` と `CoupledDriver<5>` を廃止し、陽的 H₂⁺ の単一 `CoupledDriver`（`Charge<8>`、`Y7`–`Y15`）に統合。
- **GeneralPlasma**: `plasma.hpp` に `GeneralPlasma` 宣言とコピー独立な `PhysicalState` / `StepContext`（物理 `inv_dt` と擬似時間 `pseudo_inv_dt` を分離）を整備。非定常リクエストは次フェーズ実装まで明示的に拒否する。誤解を招く内部名（`feed` / `gamma` / `nitrogen` / `nitrogen_bound` / `nitrogen_flux`）は改名済み（ネイティブ辞書キー `fraction_n2` / `gamma_O` は境界に維持）。
- **Ar/N₂**: `plasma.cpp` を同一翻訳単位・同一匿名名前空間のまま `plasma_rates.hpp`、`plasma_state.hpp`、`anderson.hpp`、`plasma_vibration.inl` に機械分割（`CMakeLists.txt` のソース構成変更なし、`tests/phase0.cpp` の直接 `#include` を維持）。

### Python パッケージ（`extraordinaryfem/`）
- 基盤と層分離: `primitives.py`、`resolved.py`（凍結 `ResolvedModel`・`DRIVERS`）、循環インポートゼロ。
- 物理データベース: `physics/{models,catalog,store,resolve,provenance}.py` に分割し、`collision_registry.py` を `silane_collisions.py` 経由で統合。R1 物理ダイジェストは有効反応・表面・正規化衝突マニフェストを含む。
- ドライバ・継続・評価: `general_plasma.py`、`drivers.py`、`continuation.py`、`field_metadata.py`、`r1_audit.py`。`Result.load()` は受動的ロード、`Result.verify()` は明示実行。`config.py` から全 `exclude_if` を撤去し、`Model.native()` を JSON 省略規則から分離。
- パルススケジューラ: `pulse.py` に `_advance_interval()`（普通の callable 渡し、ロールバック・予算・左優先分割・受理後通知を保証）を抽出。

### GUI（`gui/src/`）
- `types/`・`controls/`・`diagnostics/` にドメイン分割、`main.tsx` の派生スタディ状態を `activeStudy` タグ付き共用体に統合。
- `R1_DEFAULTS` / `r1Value` を撤去。R1（SiH₄）/ PIC では汎用 `PhysicsDatabase.tsx` からの直接適用・上書きを無効化し、専用衝突データ選択へ誘導。

## 3. 次の物理課題（最優先から着手）

**リファクタリングはここで停止します。** 次は物理課題の実装へ進んでください。

1. **パルス He/N₂ `GeneralPlasma`（仕様: [docs/pulsed_general_plasma_contract.md](docs/pulsed_general_plasma_contract.md)）**
   - 基盤整備済み: `GeneralPlasma::PhysicalState`、`StepContext`（`accepted`, `inv_dt`, `time_s`）、`pulse.py::_advance_interval()`、コピー独立性/ロールバック試験。
   - 残りの物理実装: `core/mixture.hpp` の非定常元素等価閉包（保存量は `y` 単独ではなく `W * y`）、真の backward-Euler 蓄積項、蓄積込み残差正規化、OFF 状態の電磁場バイパス、実物理ステップによる平衡確認、時間刻み検証。
2. **NH₃ の LoKI-B 同一入力比較**
3. **SiH₄ 合成断面積の実測・評価済みデータへの置換**
4. **混合角とシースの物理モデル見直し（E2 9.84375 Pa 節点 1307 の `boundary_model_applicability_limit`）**
5. **全周期 3D 化と輸送格子の精緻化（E1 3 mm 確認を含む）**

## 4. Phase E の主要知見（参考）

| 記録 | 要点 |
|---|---|
| E1 915 MHz（`runs/phase6/operating_map.json`） | 局所 → 縦波（線形）`D_Q`: 5 mm で 8.17%/8.26%、4 mm で 15.32%/15.48%。3 mm は 300 s 制限で未完了 |
| E2 He/H₂ 混合角（`runs/phase8/h2_limit_diagnosis.json`） | 9.6875 Pa は収束・収支合格。9.84375 Pa は節点 1307 の電位下限で停止（`boundary_model_applicability_limit`） |
| E3 CW 電磁場寄与（`runs/phase7/cw_em_isolation.json`） | 4.5 mm 輸送格子固定で電磁場のみ細分化。平均イオン束 −1.425%（全体の 33.40%、`transport_dominated`） |
| E4 ガス別適格性（`runs/phase8/gas_qualification_matrix.json`） | 7 系統の根拠・収束件数・データセット・感度を集計 |

## 5. 主要コマンドと運用メモ

```text
# ビルド（fastsh では scripts/build.py を直接呼ぶ）
PYTHONUTF8=1 .runtime/Scripts/python.exe scripts/build.py -j 4
PYTHONUTF8=1 .runtime/Scripts/python.exe scripts/build.py -j 4 --skip-gui
npm.cmd run build --prefix gui

# 試験（既定は高速層 827 件、約 68 秒）
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONUTF8=1 .runtime/Scripts/python.exe -m pytest -q
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONUTF8=1 .runtime/Scripts/python.exe -m pytest -q -m slow
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONUTF8=1 .runtime/Scripts/python.exe -m pytest -q -m perf
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONUTF8=1 .runtime/Scripts/python.exe -m pytest -q -o addopts= -p no:cacheprovider --basetemp=runs/pytest-full

# 静的確認・記録確認
.runtime/Scripts/ruff.exe check --select E9,F401,F811,F841,F821 extraordinaryfem tests examples scripts
gui/node_modules/.bin/tsc.cmd -p gui/tsconfig.json --noEmit --noUnusedLocals --noUnusedParameters
PYTHONUTF8=1 .runtime/Scripts/python.exe validation/run_ar_n2_phase4_validation.py --check-existing
```

- **GUI 試験**は `.cache/ui/` を共有するため、`scripts/test_gui.py` の `--quick`、`--phase6`、`--arn`、`--process`、`--newton`、`--waves` を 1 つずつ順次実行する。
- **Karyl リモート検証**は `AGENTS.md` に従い `node scripts/karyl.mjs deploy` の後に `test` を実行する（同時 1 ジョブ）。`scripts/karyl.py` の未追跡許可リストに `.inl` を追加済み。ただし `build/phase0.exe`・`gui/dist/`・`.git` は転送されないため、`test_phase0.py`・`test_gui_*`・`test_registry_roundtrip` は Anemone で実行する（Karyl 側では `-k "not test_gui_ and not test_registry_roundtrip and not test_phase0"`）。
- **ゴールデンベースライン**: `runs/refactor_baseline/verify_wave.py`（15 ケース、`e2_seed_9.375pa_w4d2.h5`）および `verify_r1_hp.py`（2 ケース、`r1_hp_seed_w4d2.h5`）が `wave4d2.json` / `r1_hp_wave4d2.json` と `fields_sha256` を比較する。
- **操作・詳細**: [README.md](README.md)、[docs/agent.md](docs/agent.md)、[validation/README.md](validation/README.md)。削除済みの旧レポート・統括スクリプトは `354cb16~1` などの過去コミットから参照する。
