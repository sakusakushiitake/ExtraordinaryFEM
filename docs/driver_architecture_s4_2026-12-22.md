# Phase S4: C++ 2D 軸対称ドライバ構造監査とモジュール分割記録

- **更新日**: 2026-12-22
- **前提**: Phase S1（物理根因分解）・Phase S2（COMSOL v2027 C0 / B2 / B3a / `argon_gec_icp` 交差検証）・Phase S3（純 Ar Landau 修正・2 層 `trust_summary`・低圧 E2 残差専用評価）完了後。

---

## 1. C++ 2D 軸対称ソルバ 3 系統の構造監査結果

現行 `core/` には 3 つの 2D 軸対称プラズマドライバが並存している：

| 系統 | 実装ファイル | 対象放電・ガス系 | 主な結合・特徴 |
|---|---|---|---|
| **系統 A** | `core/plasma.cpp` (1,878 行) | SWP（`yasaka_2013`, `nagatsu_1999`, `swp_*`）、Ar/N₂ ICP（`kang_2011`, `shin_2022`, `icp_300mm`）、CCP、DC グロー | Picard/Anderson 分離、整合 Bohm シース、Ar/N₂ 振動・準安定、`Wave::te/tm` |
| **系統 B** | `core/general_plasma.cpp` (750 行) | 電気陰性 Ar/O₂ ICP（`icp_ar_o2` 既定経路） | 負イオン `O-`・電気陰性フロント、`ChargeSolve` + `GeneralPlasma` |
| **系統 C** | `core/coupled_driver.cpp` (832 行) + `coupled_prepare.hpp` / `coupled_nonlinear.hpp` / `coupled_flow.cpp` | SiH₄/Ar PECVD（`icp_sih4_ar`）および Ar/O₂ ICP（`coupled=True`） | `Coupled<Cn>`（`Cn=5`: Ar/O₂, `Cn=7`: SiH₄/Ar）、Stokes 流れ＋表面被覆率＋要素収支 |

### `core/coupled_driver.cpp` における `solver.stage` / `if constexpr(silane)` の監査判定
- `solver.stage`（`1..4`）は `tests/test_phase4a.py` の `test_prepare_identical`（stage 1 vs 2 の `solution_id` 完全一致検証）および `test_final_certificate` で現役の回帰契約として検証されている。
- `if constexpr(silane)` は `Coupled<Cn>` テンプレートのコンパイル時特殊化であり実行時オーバーヘッドはない。
- **判定**: Phase S4 では現役テスト契約を破壊する拙速な C++ 全面統合は行わず、`test_phase4a.py` の不変条件を保持したまま、将来の 3 系統統合に向けた共通境界（① `ChargeSolve` SG-FVM 演算子、② `moment::Provider` 速度係数キャッシュ、③ `ReactingGas` 中性輸送）を明確化する。

---

## 2. Phase S4 で実施したクリーンアップ・モジュール分割

1. **マージ済み旧ワークツリー・ブランチ整理**:
   - `phase3a-gui-mcp`, `phase3a-hardening`, `phase3b-gui-mcp`, `phase3b2-pecvd-gui-mcp`, `phase3b3-r1-gui-mcp-parity`, `phase3b4-gui-mcp`, `phase4b1-em-p2-spec` の計 7 ワークツリーおよびローカルブランチを安全確認のうえ全撤去。
2. **巨大ファイルの責務分割（公開 API・インポート 100% 後方互換）**:
   - `extraordinaryfem/mcp_server.py`（1,743 行）→ 診断・判定ロジックを `extraordinaryfem/mcp_diagnostics.py`、スキーマ検証・コスト推定・例外型を `extraordinaryfem/mcp_schemas.py` へ分離。
   - `extraordinaryfem/config.py`（821 行）→ 26 種のチャンバ／放電テンプレートプリセット定義を `extraordinaryfem/templates.py` へ分離。
   - `gui/src/Controls.tsx`（797 行）→ 共通ウィジェット・R1 定数を `gui/src/controlWidgets.tsx`、反応・探索フォーム群を `gui/src/StudyAndChemistryForms.tsx` へ分離し、`gui/dist` を再ビルド。
