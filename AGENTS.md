# Plan モードでの調査

Plan モード中のリポジトリ内の調査に限り、fastsh 優先ルールの例外とする。
ファイル一覧、検索、閲覧には標準の読み取り専用ツールを優先する。
標準ツールがない場合は、通常の権限で実行できる単純な読み取りコマンドを使う。
fastsh が必要な場合は、独立した読み取りを可能な範囲で run_batch にまとめる。
承認が必要な任意の調査は省き、必須の確認は目的をまとめて依頼する。
承認の拒否を別のツールで回避しない。実装開始の確認と通常モードの手順は維持する。

# MCP なしで解析する

ローカル解析は [AI 向け操作ガイド](docs/agent.md) を参照。
リポジトリ直下で `.\efem.cmd agent examples\agent.json` を実行すると
2 条件の動作確認ができる。適応探索は `examples/agent_search.py` を参照。
依頼の範囲内で計算予算を設定し、結果の assessment と警告を確認する。
未収束や未検証の結果を設計推奨として扱わない。

# Karyl でのリモート検証

Anemone を編集元にする。Karyl での検証を依頼されたら、Anemone のリポジトリ直下で
fastsh から以下を実行する。長時間の処理は fastsh の session を使う。

- 接続先は Tailscale 経由の Paseo `100.99.142.93:6767`、ワークスペースは
  `EFEM-Verify`、作業先は `D:\Project\ExtraordinaryFEM`。SSH は不要。
- Anemone の SDK がない時は `npm install --prefix .cache/paseo --ignore-scripts --no-audit --no-fund @getpaseo/client@0.21.6` を使う。
- Karyl では既存の uv、専用の `.runtime` と `.tools` 内のツールを使う。
  グローバル導入、永続 PATH 変更、管理者権限、セキュリティ除外は行わない。
  オフライン時は強制起動しない。警告や接続エラーを報告する。
- 各コマンドは実行前に Git 追跡ファイルの作業中の内容と削除を反映する。
  未追跡は core、extraordinaryfem、tests、scripts、gui/src 配下の対象ソースのみ。
  新しい入力データなどは対象に含まれるか確認する。秘密情報を含む場合は送らない。
  リモートで直接編集しない。競合したら上書きせず確認する。

```text
node scripts/karyl.mjs sync
node scripts/karyl.mjs check
node scripts/karyl.mjs deploy
node scripts/karyl.mjs install
node scripts/karyl.mjs test tests/test_api.py
node scripts/karyl.mjs test
node scripts/karyl.mjs solve swp_300mm --set pressure=10
node scripts/karyl.mjs gui --quick
node scripts/karyl.mjs collect <karyl-から始まるジョブID>
```

通常は Anemone で C++ をビルドし、deploy で Karyl の専用コピーの _core.pyd を更新する。
C++ 変更後は Anemone で Build.cmd --skip-gui を実行してから deploy する。
Python 依存関係や GUI 変更後は install で依存関係を更新し GUI をビルドする。
test と solve は再ビルドしない。check は CPU と空きメモリを確認する。
Karyl 上で CMake を実行中に Norton CyberCapture の表示と PC 全体の不調があった。
因果関係は未確認。現地ビルドの build --setup は自動で再試行しない。
同時に複数のジョブを実行しない。切断後は collect で実行済みジョブの結果を回収する。
ログと終了コードは両 PC の `runs/<ジョブID>/` に保存する。solve が成功した時は
result.h5 も回収する。実行ホストと終了コードを確認して報告する。
