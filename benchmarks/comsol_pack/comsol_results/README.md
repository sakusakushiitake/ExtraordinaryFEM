# `comsol_results/`（Sol 6.2 返却格納ディレクトリ）

帯域制約（数 KB〜数十 KB）に対応するため、**1 ファイルの超軽量バンドル JSON** のみを返却・配置してください：

- **`comsol_bundle.json`**（推奨・目安 **5〜15 KB**、等間隔 11 点・有効数字 4 桁・スキーマは `../SOL_6_2_INSTRUCTIONS.md` §3 を参照）

※ 帯域に余裕がある場合は、従来形式の個別 `<case_id>_summary.json` ＋ 1D プロファイル CSV も `compare_with_comsol.py` でそのまま読み込めます。

**禁止**: COMSOL 許諾保護断面積ファイル・`.mph` バイナリ本体・数 MB 級の生 2D メッシュダンプは配置しないでください。
