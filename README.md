# ExtraordinaryFEM

軸対称（r–z）電磁場と低温プラズマの連成有限要素ワークベンチです。マイクロ波表面波（SWP）・ICP・CCP・DC グロー放電と、静電場・静磁場・導電・共振器などの線形問題を、C++20 の計算核（`core/`）、Python の API（`extraordinaryfem/`）、ブラウザ／デスクトップ GUI（`gui/`）で扱います。

> **研究用ソフトウェアです。** 「収束」は離散方程式の数値判定であり、実測との一致を意味しません。実験検証は未確立です（[物理範囲と制限](#物理範囲と制限)）。

詳細な定式化・数値手法・検証記録は **[技術レポート (2026-12-16)](docs/ExtraordinaryFEM_technical_report_2026-12-16.html)** を参照してください（単独の HTML で、オフラインで開けます。GUI ではガイド ⓘ →「技術レポートを開く」）。

915 MHz SWP の加熱分布を調べるには [縦波の比較と高圧 Ar/N₂ の検証](docs/phase5.md) を参照してください。固定負荷と再連成、入射電力一定と吸収電力一定を分けて比較できます。

| 追加の研究機能 | 使い方 |
|---|---|
| [非線形加熱・共鳴層・Ar–N 候補種](docs/phase6.md) | `wave_response="nonlinear"` で吸収電力を固定して連成。`wave_pressure_levels` は縦波優先の格子分割、`arn_ions` は 8 イオン反応輸送の感度計算 |
| [マイクロ波のパルス](docs/phase7.md) | `Project.solve_pulsed(...)` または「パルス」で波形、過渡応答、周期平均、同じ平均電力の連続波を比較 |
| [He・酸素・水素の SWP と混合電子分布](docs/mixtures.md) | 新規の `swp_he`、`swp_he_n2`、`swp_ar_o2`、`swp_he_o2`、`swp_ar_h2`、`swp_he_h2` を選択。He・H₂ は外部の断面積表を使用 |
| [NH₃ の時間変化とシラン系 SWP](docs/phase9.md) | `MixtureStudy(mode="ammonia", ...)` で 0D の気相・壁反応を積分。`swp_sih4_ar` で Ar/SiH₄ の 2D 加熱と元素収支を検査 |
| [純 Ar ICP の大域 Newton 法と要素次数の比較](docs/phase10.md) | `kang_2011_ar` で Newton–GMRES を使用。`ar_newton=false` で通常反復を比較 |

[保存記録から比較画面を再生成](validation/README.md#phase-610)できます。新規の非線形連成、過渡解、混合ガスの研究モデルは設計推奨の対象外です。非線形のポート応答、真空からの点火、NH₃ の空間輸送、実機での成膜予測は対象に含みません。

SWPの3組成・5圧力・5電力をまとめて計算するには、GUIの「探索」→「Ar/N₂ 一括（可逆回転）」または [rotation-sweep](docs/rotation_sweep.md) を使います。最初から全点を可逆回転で独立に解きます。

N₂を含むSWPで未収束となる場合は [電子温度下限の診断と可逆回転の比較](docs/convergence_915.md) を参照してください。GUIまたは `rotation-compare` で、元の入力を維持したまま回転の順方向のみと可逆の結果を比較できます。

## セットアップ（Windows）

必要なもの: [uv](https://docs.astral.sh/uv/) と Node.js（`npm`）。C++ ツールチェーン（WinLibs MinGW-w64 GCC、Eigen、AMGCL、MFEM）は `Setup.cmd` が SHA-256 を検証して `.tools` に取得し、CMake / Ninja は `.runtime` に入ります。マシン全体の設定は変更しません。

```powershell
.\Setup.cmd        # .runtime（Python 3.12）を作成し、requirements.lock を導入してビルド
.\Build.cmd        # C++ 計算核（extraordinaryfem\_core.pyd）と GUI（gui\dist）の再ビルド（--skip-gui, --no-avx2 など）
```

Python は常に `.\.runtime\Scripts\python.exe` を使います（`efem.cmd` が `PYTHONPATH`・`PYTHONUTF8` を設定します）。

## 起動

| 目的 | コマンド |
|---|---|
| デスクトップアプリ（WebView2） | `.\ExtraordinaryFEM.cmd` |
| ブラウザ GUI ＋ ローカル HTTP API | `.\efem.cmd serve --browser` |
| HTTP API のみ（既定 127.0.0.1:8094） | `.\efem.cmd serve --port 8094 --workers 2` |
| AI エージェント向けローカル解析（MCP 不要） | `.\efem.cmd agent examples\agent.json` |
| AI エージェント向け MCP サーバー（stdio） | `.\efem.cmd mcp` |

API はループバックのみで待ち受け、起動ごとに生成されるトークン（`runs\endpoint-<port>.json`）による Bearer 認証が必要です。

## AI エージェントからの直接操作

Python またはコマンドを実行できれば、GUI・サーバーを起動せずに解析できます。
[操作ガイド](docs/agent.md) に計算予算、診断、再実行方法をまとめています。
[Python の探索例](examples/agent_search.py) では、初回の計算結果から次の電圧を決めてメッシュ収束を確認します。

## コマンドライン

```powershell
.\efem.cmd capabilities                                   # テンプレート・単位・警告分類
.\efem.cmd new swp_300mm model.json                       # テンプレートからプロジェクト作成
.\efem.cmd validate model.json --set pressure=10          # 検証のみ
.\efem.cmd species swp_he_n2                             # 輸送種・反応・外部データの状態
.\efem.cmd mixture examples\mixture_load.json -o load.json
.\efem.cmd pulse swp_50ohm --settings examples\pulse.json --set size=0.008 --set inner_power_fraction=1 --set tm_basis=radial -o pulse.h5
.\efem.cmd mesh swp_300mm --set size=0.004 -o mesh.json   # メッシュのみ（品質を出力）
.\efem.cmd solve swp_300mm --set pressure=10 --set microwave_power=600 -o result.h5 --progress
.\efem.cmd export result.h5 result.vtu                    # .h5 / .xdmf / .vtu / .vtk / .csv / .json
.\efem.cmd refine model.json --levels 4 -o refined.h5     # 格子収束（細分化）解析
.\efem.cmd sweep sweep.json -o study                      # Sweep JSON（多経路で分岐確認）
.\efem.cmd optimize optimize.json -o design               # Optimization JSON（設計変数のみ）
```

終了コード: `0` 成功、`2` 入力・実行エラー、`3` 未収束（または適格な候補なし）。

## GUI

- 左: 物理条件・形状・材料・反応・メッシュ・探索。中央: 断面ビュー（WebGL2）と下段の解析タブ。右: 結果診断。
- ヘッダー直下の **信頼性バー** は `assessment` の直交した指標を表示します: 数値収束・保存則（未評価を区別）・格子検証・モデル適用性・分岐確認・実験検証・設計適格、計算精度（`FP64` / `FP32因子`）と注意事項の件数（クリックで一覧）。
- 断面ビューは WebGL2 で描画します（カラーマップ・対数表示・左右展開・パン／ズームを GPU で処理）。WebGL2 が使えない環境では自動的に CPU 描画に切り替わります（`localStorage["efem-renderer"]="cpu"` で強制）。カーソル位置の値は格子バケット索引で検索するため、大規模メッシュでも即時に表示されます。

## HTTP API（`/v1`、Bearer 認証）

| エンドポイント | 内容 |
|---|---|
| `GET /v1/capabilities` | テンプレート、スキーマ、警告分類、変数分類、上限 |
| `POST /v1/projects` / `validate` / `mesh` | テンプレート生成・検証・メッシュ |
| `POST /v1/species` | モデルから種・気相反応・壁面反応・断面積の版を取得 |
| `POST /v1/results/{id}/nonlinear-layer` / `axis-harmonics` / `arn-screen` / `vibration-tail` | 保存した解を初期状態とする局所解析ジョブ。掃引の各解は `?case=n` で指定 |
| `POST /v1/results/{id}/pulse` / `mixture` | 包絡線の実時間積分、指定組成での電子輸送と電磁場の評価 |
| `POST /v1/jobs` / `sweeps` / `optimizations` / `refinements` | 隔離ワーカーで実行（時間・メモリ上限付き） |
| `GET /v1/results/{id}[?case=n]` | 従来形式の全データ JSON（後方互換） |
| `GET /v1/results/{id}?summary=true` | 要約のみ（診断・電力収支・警告・`assessment`） |
| `GET /v1/results/{id}/series` | プロジェクトと 1D 系列（ウェハ分布・EEDF・RF 波形など） |
| `GET /v1/results/{id}/mesh.bin` | メッシュのみのバイナリ（下記） |
| `GET /v1/results/{id}/field/{nodes\|cells}/{name}.bin` | 1 つの場を float32 LE で返す（`X-EFEM-Count/Min/Max/Unit/Dtype`） |
| `GET /v1/results/{id}/surface[?names=a,b&patch=wafer,side]` | PECVD（`icp_sih4_ar`）の境界ガウス点データ（HDF5 `surface/` のみ。堆積速度・被覆率・入射エネルギーなど）。`surface/` が無い結果は 404。ソフト・外部リンク、外部・仮想データセットは拒否 |
| `GET /v1/report` | 技術レポート（読み取り専用。ブラウザ用の別名 `/report`） |

`mesh.bin`（`X-EFEM-Mesh-Format: EFEMMSH1`）はリトルエンディアンで、32 バイトのヘッダー（`"EFEMMSH1"`, `uint32` version, n_points, n_triangles, n_boundary, boundary_cols, reserved）の後に `float32 points[2n]`（r, z [m]）、`int32 triangles[3m]`、`int32 material[m]`、`int32 boundary[b×cols]` が続きます。各区間は 4 バイト境界で、そのまま TypedArray として参照できます。単位ヘッダーは UTF-8 のパーセントエンコードです。GUI は要約 → メッシュ＋系列 → 表示中の場だけ、の順に取得し、結果 ID ごとにキャッシュします。

## MCP サーバー（AI エージェント連携）

外部依存のない JSON-RPC 2.0 / MCP stdio サーバーです（プロトコル 2024-11-05・2025-03-26・2025-06-18。改行区切り JSON、`Content-Length` 形式も可）。stdout にはプロトコルのフレームだけを書き、ログは stderr に出します。

```powershell
.\efem.cmd mcp --root E:\work\efem --max-nodes 120000 --timeout 1800 --memory-mb 8192
```

MCP クライアントの設定例（`.cmd` を直接起動できないクライアント向けに Python を指定）:

```json
{
  "mcpServers": {
    "extraordinaryfem": {
      "command": "E:\\Projects\\ExtraordinaryFEM\\ExtraordinaryFEM\\.runtime\\Scripts\\python.exe",
      "args": ["-m", "extraordinaryfem.cli", "mcp", "--root", "E:\\Projects\\ExtraordinaryFEM\\ExtraordinaryFEM"],
      "env": {"PYTHONPATH": "E:\\Projects\\ExtraordinaryFEM\\ExtraordinaryFEM", "PYTHONUTF8": "1"}
    }
  }
}
```

| ツール | 用途 |
|---|---|
| `efem_capabilities` | テンプレート、単位、`warning_categories`、`variable_classes`、バックエンド、上限 |
| `efem_validate_model` | 検証と事前見積り（節点数・メモリ／時間の目安）。`include_species=true` で反応種と外部ファイルの状態を取得 |
| `efem_estimate_cost` | メッシュ生成のみで節点数・メモリ・時間区分を見積もる |
| `efem_solve` | 節点数・時間・メモリ上限付きで求解し、`convergence`・`assessment`・`execution_profile`・電力収支・ウェハ均一性・警告・主要指標を返す（節点配列は返さない）。`output` は `<root>/runs` 以下の `.h5` のみ |
| `efem_sweep` | 有界の掃引。`paths` で複数初期値・往復掃引による分岐確認 |
| `efem_wave_sensitivity` | SWP の縦波比較。固定負荷と再連成の差、格子差、警告、判定保留の理由を取得 |
| `efem_nonlinear_layer` / `efem_axis_harmonics` | 共鳴層の 1 次元流体・運動論と、固定した基本波に対する 2 次元高調波を評価 |
| `efem_arn_screen` / `efem_vibration_tail` | Ar–N の反応感度と N₂ 高振動準位を後処理 |
| `efem_pulse` | `job_id` と `study` を指定してパルスを積分。両時間格子の合計試行数を制限 |
| `efem_mixture` | 指定した組成の電子分布、固定負荷、He/N₂ 体積平均を評価 |
| `efem_optimize` | 設計・運転変数のみの最適化（`edge_exclusion`・`size`・`tolerance`・`mechanism.*` などは既定で拒否）。`best`・`pareto` を返す |
| `efem_inspect_result` | 既存 `.h5` の要約・均一性・電力収支・点サンプル・線上分布（件数上限あり）。`include=["deposition"]` で PECVD の堆積速度（Å/min）、Si/H/Ar 元素収支、データ品質、衝突データのハッシュ、ウェハ・側壁・窓ごとの境界ガウス点の要約を返す（配列・ローカルパス・断面積表は返さない） |

リソース: `efem://capabilities`、`efem://templates`。重い計算は REST API と同じ隔離ワーカー（`extraordinaryfem.jobs`）で実行し、キャンセル（`notifications/cancelled`）と進捗通知（`_meta.progressToken`）に対応します。ファイル参照はワークスペース root 内に限定されます。

SiH₄/Ar ICP PECVD（`icp_sih4_ar`、CoupledDriver）の結果は `diagnostics.pecvd`（`deposition_A_min`・`deposition_cv`・`Si_utilization`・Si 収支誤差など）と `data_fidelity` を返します。反応系・断面積は合成データ（`data_fidelity=synthetic`）のため `recommendation_eligible` は常に `false` です。`film_density` は校正変数、`gas.SiH4` は運転変数です。GUI では Ar/SiH₄ 混合比と膜密度を編集でき、右パネルに PECVD 成膜・Si 元素収支（メタデータの値のみ）を表示します。

R1（C4b-2/2.1）: PECVD の応答（`efem_solve`・`efem_inspect_result` の全 `include`・`efem_sweep`・`efem_optimize`）には必ず `decision`（`numerical_certified`、`stationary_residual_passed`・`element_balance_passed`・`strict_utilization_passed`・`utilization_bound_resolved`、`operating_point_valid`、`physics_validated`、`recommendation_eligible`、`comparison_level`、`blocking_reasons`、`model_limitations`）が付きます。`diagnostics.pecvd` はスカラー統計（入口・排気の順逆流量、`gas_re`、`Kn_inlet_max`、`element_local_error` など）、`diagnostics.pecvd_r1` と `include=["deposition"]` の `r1` は公称・実 Si 供給上限、`eta_nominal`/`eta_actual` と 1 からの超過量、逆流比、H₂⁺ QSSA、高次シラン指標、生成エンタルピー監査、忠実度の各軸、`effective_parameters` を返します。`wafer.general` はウェハ境界ガウス点を保存済みの求積重み（`series.area`）で積分し、`pecvd.uniformity`・`silane.deposition` と一致します。`link_*`・`port_*`・`inlet_*`・`exhaust_*` はウェハ系列として扱いません。R1 の `chemistry_profile`・`abstraction_rate`・`silyl_*`・`inlet_bc`・`deposition_wall`・`outlet_backflow_policy`（不確かさ変数）と `r1_linear_tolerance`（数値変数）は最適化変数として拒否されます（`--strict-design-only` では常に拒否）。GUI は SiH₄ プロジェクトで R1 の反応系・境界条件を編集でき、R1 が固定・拒否する設定は「R1 固定」として理由付きで表示します。右パネルは通常運転の可否と阻害要因、分割した認証、公称・実の供給上限と利用率（100 % 付近と超過時は小数 8 桁）を先頭に表示します。

`--strict-design-only` を付けると `efem_optimize` の `allow_non_design=true` を常に拒否します（既定は従来どおり許可）。`max_nodes` は `min(サーバー上限, 要求値, model.mesh.max_nodes)` としてワーカーへ渡す全モデル（`seed_mesh`・`via`・最適化範囲の角を含む）に適用され、1 リクエストの最大求解回数は `--max-solves`（既定 64）で制限されます。設計候補の `branch_checked`・`multiple_solutions`・`recommendation_eligible` を確認し、分岐未確認・複数解の「最良」を唯一の最適解とみなさないでください。

## 構成

```
core/                 C++20 計算核（FEM 組立、直接・反復解法、電磁場、輸送、化学、PIC/MCC、イオン軌道）
extraordinaryfem/     Python API
  project.py          Project: テンプレート → 検証 → メッシュ → 求解
  result.py           Result: HDF5 入出力、要約、assessment、サンプリング
  studies.py          Sweep / Optimization（変数分類と設計ポリシー）
  jobs.py, worker.py  隔離ワーカープロセス（時間・メモリ上限、チェックポイント）
  api.py              FastAPI（ループバック、Bearer 認証、バイナリ結果配信）
  mcp_server.py       MCP stdio サーバー
  cli.py              efem コマンド
gui/                  React + Vite（WebGL2 断面ビュー、three.js 3D 回転表示）
validation/           比較・ベンチマーク用コードと数値記録
docs/                 技術レポートと物理モデルの補足（waves / nonlocal / transport / edge）
tests/                回帰試験（pytest）、scripts/test_gui.py は Playwright による UI 試験
```

## 物理範囲と制限

- 軸対称（m = 0）の 2D 解析。スロットは等価な環状開口、3D 表示は周方向の回転表示です。
- 準中性の両極性拡散またはバルクの Poisson（Scharfetter–Gummel）輸送、周期電流シースの近似回路、希薄反応種、二項近似または Maxwell 分布の EEDF、定常 Stokes 流れを仮定します。低圧・厚いシース・強い整合条件では適用性に注意してください（警告の `model_applicability` 分類）。
- **実験検証は未確立です**（`experimentally_validated` は常に未検証）。2.45 GHz の公開実験に対する半径分布の誤差は 18.6〜21.8%。混合ガスのウェハ面の絶対束は実験と照合していません。
- 商用・OSS ソルバーとの同等精度、全連成での高速化率・メモリ削減率は確認されていません。
- 設計判断には `assessment.design_eligible` に加え、格子検証（`efem refine`）と分岐確認（多経路の `sweep`）を行ってください。

## 試験

```powershell
$env:PYTHONUTF8 = "1"
.\.runtime\Scripts\python.exe -m pytest -q tests\test_phase3a.py tests\test_api.py tests\test_phase1_3b.py
cd gui; npm run build; cd ..
.\.runtime\Scripts\python.exe scripts\test_gui.py          # Playwright（Edge ヘッドレス）、--quick で短縮
```
