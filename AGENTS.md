# MCP なしで解析する

ローカル解析は [AI 向け操作ガイド](docs/agent.md) を参照。
リポジトリ直下で `.\efem.cmd agent examples\agent.json` を実行すると
2 条件の動作確認ができる。適応探索は `examples/agent_search.py` を参照。
依頼の範囲内で計算予算を設定し、結果の assessment と警告を確認する。
未収束や未検証の結果を設計推奨として扱わない。
