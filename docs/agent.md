# MCP なしで ExtraordinaryFEM を操作する

セットアップ済みのリポジトリ直下で実行する。初回のビルドは [README](../README.md) を参照。
実行環境にはローカルコマンドまたは Python と、計算用の子プロセスを起動する権限が必要。

## 最初の実行

```powershell
.\efem.cmd agent examples\agent.json
.\.runtime\Scripts\python.exe -m examples.agent_search
```

1 行目は平行平板の 50 V と 100 V を比較する。静電エネルギーの比は約 4。
2 行目は初回のエネルギーから目標 30 nJ に対応する電圧を推定し、再計算と格子収束確認を行う。
電圧の二乗則はこの線形静電場の例に限る。

## 条件を調べる

```powershell
.\efem.cmd capabilities
.\efem.cmd agent --schema
.\efem.cmd validate swp_300mm --set pressure=10
```

`capabilities` はテンプレート一覧、モデルの JSON Schema、警告、単位系を返す。
`agent --schema` は計画の JSON Schema を返す。`changes` のキーはモデルに応じて検証する。
Python で初期値と制約を調べるには次のようにする。

```python
from extraordinaryfem import Project

model = Project.from_template("swp_300mm").model
for section in (model.parameters, model.geometry, model.mesh):
    schema = type(section).model_json_schema()["properties"]
    for key in ("pressure", "microwave_power", "size"):
        if key in schema:
            print(key, getattr(section, key), schema[key])
```

圧力は Pa、電力は W、長さは m。電子エネルギーは eV、流量は sccm、位相は度。
モデル JSON を使う場合は `Project.load("model.json").model` を渡す。

## 解析して次の条件を選ぶ

```python
from extraordinaryfem.agent import Experiment

budget = {"max_jobs": 4, "timeout_s": 900, "memory_mb": 4096, "max_nodes": 120000}
with Experiment("swp_300mm", budget=budget) as exp:
    candidates = []
    for pressure in (5, 10, 20):
        row = exp.run({"changes": {"pressure": pressure}, "reason": "圧力による均一性の比較"})
        if row["state"] != "completed":
            break
        a = row["assessment"]
        if row["ok"] and a["design_eligible"] and a["within_model_applicability"]:
            cv = row["wafer"].get("ion_flux", {}).get("cv")
            if cv is not None:
                candidates.append((cv, pressure))
    else:
        if candidates:
            cv, pressure = min(candidates)
            check = exp.run({"changes": {"pressure": pressure}, "refine_levels": 3,
                             "reason": "候補のメッシュ依存性を確認"})
            print(check)
    print(exp.path)
```

各条件は同じ初期モデルから独立して開始する。目的関数、探索範囲、停止条件は依頼に合わせる。
消滅・無給電や低フラックスの見かけの均一性に注意し、必要な最低フラックスも確認する。
多経路の比較や設計最適化には既存の `efem.cmd sweep` と `efem.cmd optimize` も使える。

## JSON 計画と予算

[計画例](../examples/agent.json) の `model` はテンプレート名またはモデル全体のオブジェクト。
`cases` を順番に処理する。CLI と Python の `run_plan(plan)` は全条件の入力検証後に計算を開始する。

| 指定 | 既定値と意味 |
|---|---|
| budget.max_jobs | 8。再試行を含むワーカー起動回数。細分化は複数格子を計算しても 1 ジョブ |
| budget.timeout_s | 1800 秒。実験全体で共有し、各ワーカーに残り時間を渡す |
| budget.memory_mb | 8192 MiB。子プロセスを含むワーカーのメモリを定期監視。瞬間的な超過はあり得る |
| budget.max_nodes | 120000。モデルの mesh.max_nodes と小さい方を使用。上限は出力・保存する格子の節点数に適用する。1 次元スラブの PIC は `2 × (pic_cells + 1)`、RF 流体は `2 × (rf_cells + 1)` で、超える条件はワーカー起動前の入力検証で拒否する |
| cases[].retry_iterations | 既定は無効。単一解析でソルバーが未収束なら、明示したより大きな反復上限で最初から 1 回だけ再計算 |
| cases[].refine_levels | 既定は通常解析。2〜9 で格子収束を確認。再試行との併用不可 |

再試行で後続条件の予算を使う場合がある。`Experiment.run` は予算切れで `BudgetExhausted` を送出する。
監視対象は計算ワーカー。親 Python の入力検証やファイル操作への強制制限はない。

## 結果の判断と再現

CLI は標準出力に JSON を返す。終了コード 0 は数値収束（細分化時は格子収束も必要）、
3 は計算完了・未収束、2 は入力エラーまたは計画の中断。入力エラーは標準エラーを、
中断時は `stop_reason` と実行済みの `results` を確認する。

- `ok` は収束の判定。警告、`assessment.failed_balances`、`power_balance`、`mesh` を確認する。
  `null` は未評価として扱う。
- 候補の比較には `design_eligible` とモデル適用範囲を確認する。
  `recommendation_eligible` が偽なら、未検証項目を明記し設計推奨を避ける。
- `trust_summary.provenance.data_source` は断面積・係数表の出所。`verified_literature`（同梱の文献データ）、
  `user_supplied`（登録データ）、`synthetic_demo`、`not_applicable`（放電なし）、`unknown`（出所不明）。
- Python の `Project.solve(auto_continue=True)` は要求した圧力と格子に到達できないと
  `AutoContinuationError` を送出する。`partial_result` は途中段の解で、警告
  `continuation_incomplete` と `metadata["auto_continuation"]` の要求・到達条件を確認する。
  要求条件の結果として扱わない。
- `runs/agent/<実験ID>/` に実行条件 `plan.json` と全試行 `history.json` が残る。
  一括実行の元の計画は `input.json`。再実行には `.\efem.cmd agent <計画ファイル>` を使う。
  結果は毎回別ディレクトリに保存される。
- 各ジョブの `request.json`、`status.json`、`process.log` を調査できる。
  完了時は `summary.json` と `result.h5` を保存する。詳細な場は
  `extraordinaryfem.Result.load(row["result"])` で読める。
