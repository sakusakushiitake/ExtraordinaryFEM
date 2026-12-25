# ExtraordinaryFEM 引き継ぎ書（現在の状態）

最終更新 2026-12-25。このページが最新の入口です。旧版の経緯は
[2026-12-24 の開発引き継ぎ書](docs/handoff_2026-12-24.md)（第10節が Phase E）と
Git 履歴を参照してください。以下で「合格」「収束」は数値検査に限ります。
実験による検証はなく、`experimentally_validated` と `recommendation_eligible` は全記録で `false` です。
未収束・未検証の結果を設計推奨に使わないでください。

## 1. 現在地

| 項目 | 状態 |
|---|---|
| ブランチ / HEAD | `main` / `dbc5c04`（Phase E 完了と最終監査修正を反映） |
| Phase E | 完了。コミット列 `b7836ce` → `23e219e` → `9ae4a6d` → `5446afe` → `dcaf454` → `d758d8c` → `ca92939` → `afa3a7d` → `dbc5c04` |
| 回帰試験の基準 | `dbc5c04` で全件 `pytest` **1,295 passed**、失敗・エラー・スキップ 0、警告 1（FastAPI/Starlette の `httpx` 非推奨）。42 分 19 秒、`runs/phase6/pytest-phasee.xml` |
| GUI | `tsc -p gui` 0 エラー、`npm run build` 成功、`scripts/test_gui.py` 全 6 モードが順次終了コード 0 |
| 記録の再現 | 比較レポート ZIP（81 メンバー）の SHA-256 `7bfd177b…d4e17d1` が `runs/` と `validation/` からの再構築で一致。`run_ar_n2_phase4_validation.py --check-existing` 合格（`arn2-phase4-final-v2`） |
| リファクタリング | Waves 1〜5 を進行中（下記第3節）。各 Wave の後に全件回帰で基準と比較する |

保護対象の未追跡ファイル 6 件（`docs/comsol_reproducibility.md`、
`docs/references/{files,requests,survey}_20261223.{csv,html,md}`）は別作業のものです。
追加・変更・削除しないでください。

## 2. Phase E の主要な知見

| 記録 | 結論 |
|---|---|
| E1 915 MHz 運転マップ（`runs/phase6/operating_map.json`） | 局所 → 縦波（線形）の `D_Q` は 5 mm で 8.17%・8.26%、4 mm で 15.32%・15.48%。4 mm 凍結背景の振幅継続で継続可能（`R_min` ≥ 0.1）な最大は SWP 50 Ω が 320 W（H7、`R_min` 0.123）、リングが 340.3 W（H5、0.107）。3 mm（H5、281.25 W）は外部の 300 s 制限で未完了 |
| E2 He/H₂ 混合角（`runs/phase8/h2_limit_diagnosis.json`） | H₂ 90%・He 系の階段継続で 9.6875 Pa は収束・収支合格。9.84375 Pa は入口と窓の混在角（節点 1307）の電位下限で停止。`boundary_model_applicability_limit` であり放電限界ではない |
| E3 CW 電磁場の寄与（`runs/phase7/cw_em_isolation.json`） | 4.5 mm 輸送格子を固定し電磁場格子のみ細分化。平均イオン束 −1.425% は観測変化 −4.267% の 33.40%。`transport_dominated`（輸送格子が主因） |
| E4 ガス別の適格性（`runs/phase8/gas_qualification_matrix.json`） | 7 系統の根拠・収束件数・PhysicsDB データセット・感度を集計。パルス GeneralPlasma の仕様は [docs/pulsed_general_plasma_contract.md](docs/pulsed_general_plasma_contract.md) |

縦波が吸収を一定割合下げると断定しないでください。3・4 mm の非線形計算には
強変調と高調波打切りの不確かさが残ります。

## 3. リファクタリング（Waves 1〜5、進行中）

物理挙動と既定値は変えず、構造と保守性を整理します。Wave ごとに全件回帰を実行し、
件数の増減は削除した試験で説明できることを確認します。

- **Wave 1（安全な整理）**
  - 2026-12-16 の静的技術レポートを廃止した。`docs/ExtraordinaryFEM_technical_report_2026-12-16.html`、
    `scripts/report/`、`GET /v1/report`・`GET /report`、GUI ガイドのリンクを削除した。
  - 参照されていない大きな検証ダンプ（`validation/*_profiles.csv`、`ghz.json`、`report_*`、`design*.csv`）を削除した。
  - 過去の Phase 1 ベンチ統括スクリプト（`bench_phase1*.py`）と `phase2b_3a.py`、`phase2b_4a2.py`、
    `phase4_baseline.py`、`phase4a_validate.py`、`_historical.py`、`scripts/profile_phase0.py` を削除した。
  - 現役スクリプトが使う補助関数は `validation/helpers.py` に、試験専用の補助関数は `tests/support/` に移した。
  - `tests/` の未使用インポート（ruff F401）を解消した。
  - 削除した試験はレポート配信 1 件と過去入力の事前検査 17 件。`test_physics_db::test_real_order` を 2 つに分けた。
    収集される全件数は **1,279**（既定の高速層 825、`slow` 422、`perf` 32）。
  - 試験を 2 層と `perf` に分けた（`pyproject.toml` の `addopts` と `markers`、`tests/conftest.py`）。
    既定の `pytest` は `not slow and not perf` だけを実行する（約 68 秒）。
  - 試験は Git 管理外の `validation/phase1_baseline.json` を読まない。
- **Wave 2 以降**　互換再エクスポートの整理などを順に行います。範囲と順序は作業計画に従ってください。

過去の計測値は [validation/historical_phase_summary.json](validation/historical_phase_summary.json) を参照してください。
削除したスクリプトは `354cb16~1` などの過去のコミットから隔離チェックアウトで復元します。
現行コードで基準を再生成し、過去の性能目標と比べないでください。

## 4. 次の物理課題（未着手、優先順）

1. 仕様書に沿ったパルス GeneralPlasma の実装。
2. NH₃ について LoKI-B と同一入力での比較。
3. SiH₄ の合成断面積を実測・評価済みデータに置き換える。
4. 混合角とシースの物理モデルの見直し（E2 の適用限界）。
5. 全周期の 3D 化と輸送格子の精緻化（E1 の 3 mm 確認を含む）。

## 5. 作業環境と主要コマンド

- ルートは `E:\Projects\ExtraordinaryFEM\ExtraordinaryFEM`（Anemone、Windows）。手順は `AGENTS.md` に従ってください。
  コマンドは `fastsh` で実行し、長時間処理には `session` を使います。
- Python は `.runtime\Scripts\python.exe`、`PYTHONUTF8=1`。`runs/` は Git 管理外です。
- Karyl でのリモート検証は `AGENTS.md` の手順（`node scripts/karyl.mjs …`）に従います。同時に複数のジョブを実行しないでください。

### 記録の確認

```text
git status --short --branch
git -c core.safecrlf=false diff --check
PYTHONUTF8=1 .runtime/Scripts/python.exe validation/run_ar_n2_phase4_validation.py --check-existing
PYTHONUTF8=1 .runtime/Scripts/python.exe -m validation.response_report validation runs/review-next --from-records --zip runs/review-next.zip
.venv/Scripts/ruff.exe check extraordinaryfem tests --isolated --select F401,F811,F841
```

### ビルドと試験

```text
Build.cmd -j 4
Build.cmd --skip-gui -j 4
npm.cmd --prefix gui run build
PYTHONUTF8=1 .runtime/Scripts/python.exe -m pytest -q tests
PYTHONUTF8=1 .runtime/Scripts/python.exe -m pytest -q -m slow tests
PYTHONUTF8=1 .runtime/Scripts/python.exe -m pytest -q -m perf tests
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONUTF8=1 .runtime/Scripts/python.exe -m pytest -q -o addopts= -p no:cacheprovider --basetemp=runs/pytest-next tests --tb=short --junitxml=runs/pytest-next.xml
PYTHONUTF8=1 .runtime/Scripts/python.exe scripts/test_gui.py --quick
```

- 1 行目は既定の高速層（約 68 秒、`not slow and not perf`）、2・3 行目は `slow` と `perf` だけ、
  4 行目が全件回帰です。`-o addopts=` で既定の層指定を外します（`-m ""` でも全件を選べます）。
- `tests/test_phase0.py` は `build/phase0.exe` を使います。先に Anemone で `Build.cmd --skip-gui` を実行してください。
  Karyl の `deploy` はまだ `phase0.exe` を転送しません。
- GUI 試験は `.cache/ui/` を共有するため、`--quick`、`--phase6`、`--arn`、`--process`、`--newton`、`--waves` を 1 つずつ順に実行します。
- C++ の変更後は、`_core.pyd` を読み込んでいる Python と GUI を終了してから再ビルドします。
- AI 向けの解析手順は [docs/agent.md](docs/agent.md) を参照してください。
  `.\efem.cmd agent examples\agent.json` で 2 条件の動作を確認できます。

### 参照先

- 操作と API は [README.md](README.md)、検証スクリプトと再生成手順は [validation/README.md](validation/README.md) にあります。
- 各 Phase の記録は `docs/phase5.md`〜`docs/phase10.md` と `validation/phase{5..10}_summary.json` にあります。
- Ar/N₂ 反応系の設計は [docs/ar_n2_kinetics_design_2026-12-22.md](docs/ar_n2_kinetics_design_2026-12-22.md)、
  C++ ドライバの構成は [docs/driver_architecture_s4_2026-12-22.md](docs/driver_architecture_s4_2026-12-22.md) にあります。
- 第三者レビューは [docs/project_review_2026-12-23.md](docs/project_review_2026-12-23.md) にあります。
