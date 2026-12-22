# ExtraordinaryFEM × COMSOL 6.4 / v2027 交差検証パック（分離ラダー版）

[docs/external_benchmark_protocol.md](../../docs/external_benchmark_protocol.md)（B0–B5 公平性規約）に基づき、ExtraordinaryFEM と COMSOL Multiphysics（6.4 / v2027）の間で **同一形状・同一公開断面積（`iaa-2023`, CC BY 4.0）・同一電力基準面・同一 $2\pi r$ 積分規約** による 1 往復交差検証を行うための自己完結型パックです。

## 構成

- [cases_spec.json](cases_spec.json): `C0`〜`C4` 全ケースの厳密な形状座標・物性・条件・プローブ仕様
- [SOL_6_2_INSTRUCTIONS.md](SOL_6_2_INSTRUCTIONS.md): 別環境エージェント **Sol 6.2** 向け作業指示書（MCP 不要・Java サーバー経由実行＋**超軽量 1 ファイル `comsol_bundle.json`（5〜15 KB）**返却仕様）
- [SOL_6_2_ROUND2_INSTRUCTIONS.md](SOL_6_2_ROUND2_INSTRUCTIONS.md): Round 2 指示書（`C0` 合格を受け、`C1`〜`C3` 連成プラズマ向けの `Frequency-Transient`・LJ パラメータ・Two-term 準安定割当設定）
- [SOL_6_2_ROUND3_INSTRUCTIONS.md](SOL_6_2_ROUND3_INSTRUCTIONS.md): Round 3 指示書（壁面境界層メッシュ・Segregated ソルバ・グローバル電力制約廃止の固定 `I_coil`/`P_inc` による代表 3 アンカー集中収束版）
- [SOL_6_2_ROUND4_INSTRUCTIONS.md](SOL_6_2_ROUND4_INSTRUCTIONS.md): Round 4 指示書（**検証優先ピボット**：COMSOL で確実に収束する付属 `argon_gec_icp`・純粋荷電輸送 `B3a` を最優先取得し、カスタム C1/C2 診断は時間厳守の 1 回限りに限定）
- [export_pack_inputs.py](export_pack_inputs.py): 内蔵公開データ `iaa-2023` から COMSOL 互換断面積ファイルおよび `C0` 解析的固定導電率サンプル表を `inputs/` へ出力
- [run_efem_baselines.py](run_efem_baselines.py): ExtraordinaryFEM で `C0`〜`C3` のベースラインを実行し、`efem_results/` へ軽量 CSV と要約 JSON を出力
- [compare_with_comsol.py](compare_with_comsol.py): `comsol_results/comsol_bundle.json`（または個別 CSV/JSON）受領後に $2\pi r$ 重み付き $L^2$ 誤差・スカラー差・時間/Peak RSS 比を自動集計
- `comsol_java/`: COMSOL Java API 自動構築テンプレート（`C0_FrozenEM.java` 〜 `C3_ArO2ICP.java`）
- `inputs/`: SHA-256 固定済みの公開断面積・検証入力
- `efem_results/`: EFEM 側の比較基準 CSV・サマリー JSON
- `comsol_results/`: Sol 6.2 側の返却結果格納先

## ローカル実行コマンド（EFEM 側）

```powershell
$env:PYTHONUTF8="1"
.\.runtime\Scripts\python.exe benchmarks/comsol_pack/export_pack_inputs.py
.\.runtime\Scripts\python.exe benchmarks/comsol_pack/run_efem_baselines.py --workdir runs/comsol_pack_work
.\.runtime\Scripts\python.exe benchmarks/comsol_pack/compare_with_comsol.py
```
