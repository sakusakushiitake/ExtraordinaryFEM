# ExtraordinaryFEM プロジェクトレビュー

2026-12-23 ｜ 対象 `main` の `82a31d1` ｜ ローカルのコード・検証記録・選択回帰試験に基づく

## 結論

最初に直すべき箇所は、**バルク計算で追加したイオン種を後処理が黙って除外する経路**である。5種のうち3種で混合分布を作っても積分は1になり、正規化だけを検査するテストは通る。同じように、計算が終了したこと、指定した条件を計算できたこと、実験と一致したことを別々に判定する必要がある。

Ar/N₂の主要な機能は実装されている。残る課題は、高圧域の物理モデルの接続、適用範囲の検証、Python・C++・GUI間で重複する条件の管理に集中している。全面的な書き換えより、次の順で小さく修正する方が既存の数値再現性を保ちやすい。

| 優先度 | 項目 | 影響 | 確認方法 |
|---|---|---|---|
| 高 | A. クラスタイオンが軌道追跡から脱落 | 混合エネルギー・角度分布と熱流束が一部の種だけで計算される | 実行再現 |
| 高 | B. 自動継続が中間条件の解を返す | 100 Paを依頼して50 Paの未収束解が返り得る | 実行再現 |
| 中 | C. PICで節点予算を超過 | 上限256に対し1,026節点の結果を保存できる | ワーカーで再現 |
| 中 | D. 同梱データの出典を誤分類 | Beckerの同梱表を利用者提供と表示する | 実行再現 |
| 中 | E. Phase 4の検証条件と判定が限定的 | 21件の収束から高圧域全体の適用性を判断できない | スクリプトと保存結果 |
| 中 | F. 履歴ベンチマークの入力欠落 | 新しいチェックアウトから旧性能比較を開始できない | 例外再現・依存関係確認 |

「高」は計算結果の解釈に直結する項目、「中」は再現性、運用、検証範囲に影響する項目。研究計画の未達項目は別表にまとめた。ファイル位置は対象コミットの行番号を示す。

## 1. 実行で確認した問題

### A. 5種のウェハ入射束から3種の混合分布を作っている

[core/plasma.cpp](../core/plasma.cpp#L22) は Ar⁺、N₂⁺、N⁺、N₄⁺、N₃⁺を定義し、2779–2780行で総束と有効な全種の束を出力する。[project.py](../extraordinaryfem/project.py#L410) は `ion_samples` とシース波形があれば後処理を呼ぶ。一方、[ions.py](../extraordinaryfem/ions.py#L8) の `IONS` は先頭3種に固定され、87–93行でその3種だけを追跡し、108–145行で追跡した種の和を分母にして混合する。熱流束の加算対象も同じ。ネイティブの [ions.cpp](../core/ions.cpp#L87) も `species < 3` を要求する。

次の条件をCPUで実行した。保存済みのPhase 4最終検証にあるSWP条件に軌道追跡を追加したもの。

```python
from extraordinaryfem import Project

p = Project.from_template("swp_300mm").with_ar_n2_physics(
    "high_pressure", pressure=30.0, gas={"Ar": 0.8, "N2": 0.2},
    gas_heat=True, size=0.008, max_iterations=800, relaxation=0.12,
    ion_samples=256, compute_device="cpu",
)
r = p.solve()
s = r.series
omitted = (s["area"] @ (s["N4_plus_flux"] + s["N3_plus_flux"])) / (s["area"] @ s["ion_flux"])
print(omitted, [k for k in s if k.endswith("_iedf")], s["iedf"] @ s["iedf_width"])
```

- N₄⁺が0.3053%、N₃⁺が1.3827%。**入射粒子束の1.6880%**が軌道追跡の対象外だった。出力された種別分布は3種のみで、混合IEDFの積分は1.0だった。熱流束の誤差率はこの比率からは求められない。
- 数値収束・保存則判定は通過した。格子と実験は未検証で、`within_model_applicability=False`、`recommendation_eligible=False`。警告は `thick_sheath`、`nonlocal`、`strong_matching`、`ion_return`、`ion_mix`、`resonance_thin`、`transit_kick`。`ion_mix` は衝突断面積と電荷移行の近似を伝える警告で、除外種を知らせない（[result.py 73–76行](../extraordinaryfem/result.py#L73)）。
- [edge.py 43行](../extraordinaryfem/edge.py#L43) と [EdgePanel.tsx 199行](../gui/src/EdgePanel.tsx#L199) にも同じ3種の制約がある。こちらはコードで確認した範囲。高圧ICPの保存値を今回のSWPの誤差に転用していない。

**修正と合格条件**　まず非対応種の正の入射束を検知し、混合量の出力を止めるか、対象種と除外束の割合を付けた部分結果にする。続いて質量・衝突モデル・対応する計算経路を種別に定義する。[既存の分布試験](../tests/test_ions.py#L37) に、追跡対象の積分束と全種の積分束の照合、非対応種がある場合の挙動、HDF5再読込後の表示を加える。従来3種の結果も固定する。

### B. 自動継続に失敗すると要求条件が返却結果から失われる

[project.py 141–186行](../extraordinaryfem/project.py#L141) は直接計算が失敗すると段階計算に移る。175–177行では途中の未収束解をそのまま返す。

```python
p = Project.from_template("kang_2011").set_parameters(pressure=100., size=.006, max_iterations=1)
r = p.solve(auto_continue=True)
print(p.model.parameters.pressure, r.model.parameters.pressure, r.metadata["auto_continuation"])
```

意図的に反復を1回に制限した。要求100 Paに対し、結果のモデルは50 Pa、`completed=False`、`design_eligible=False`。未収束と `power_ledger` の警告は出る。圧力は結果側に正しく50 Paと記録されるが、要求圧力が継続履歴に残らず、呼び出し側が依頼順に並べると異なる条件を対応付けてしまう。粗格子での失敗にも同じ問題がある。

また、直接計算時の3種類の例外を154–155行で捨て、171行の段階計算には `fields` と `checkpoint` を渡さない。粗細格子のサイズが同じ場合は184行でその段階の解が最終結果になる。

**修正と合格条件**　要求圧力・格子、実到達条件、失敗理由を別々に保存する。途中失敗には専用例外と診断用の中間解を返すか、明示的に中間解と識別できる戻り値を用意する。最終段にだけ本来の出力オプションを引き渡す。[test_phase_s3.py 65–74行](../tests/test_phase_s3.py#L65) の成功例に、上記の中断例と粗細格子が等しい例を追加する。

### C. PICの格子生成でエージェントの節点上限が効かない

[agent.py 40–54行](../extraordinaryfem/agent.py#L40) は予算をモデルに転記する。[geometry.py 154行](../extraordinaryfem/geometry.py#L154) の見積もりは面積と `size` に基づく。一方、[Project.mesh](../extraordinaryfem/project.py#L106) と [pic.slab](../extraordinaryfem/pic.py#L27) は1次元格子を表示用に半径方向へ複製する。PICでは実際の出力節点数が `2 × (pic_cells + 1)` で決まる。

| 指定箇所 | 再現条件 |
|---|---|
| `run_plan` | `model="pic_ar_20pa"`、1ケース |
| `budget` | `max_jobs=1, timeout_s=30, max_nodes=256` |
| `changes` | `size=.02, pic_cells=512, pic_cycles=2, pic_average=2, pic_particles=1000` |

事前検査は有効、ワーカーは終了コード0で完了し、`mesh.nodes=1026` を報告した。表示用の複製前でも軸方向513点が上限を超える。短い試験のため数値未収束で、エネルギー収支も不合格。ここで確認したのは予算の挙動だけである。

**修正と合格条件**　[操作ガイドの上限](agent.md#L83) が出力節点と計算点のどちらに適用されるかを明記し、PICと同じ `slab` を使うRF流体を含めて生成前に必要数を検査する。[MCPの事前検査](../extraordinaryfem/mcp_server.py#L496) と共通化し、上限ちょうどと1点超過を各入口で試験する。RF流体の超過は今回未実測。

### D. 同梱のBecker表が利用者提供と表示される

`Project.from_template("rf_becker_20pa").set_parameters(max_iterations=1).solve()` の `trust["provenance"]["data_source"]` は `user_supplied` だった。[becker.py 11–17行](../extraordinaryfem/becker.py#L11) は同梱CSVのダイジェストを確認し、[project.py 238–242行](../extraordinaryfem/project.py#L238) はその出典を渡している。

[result.py 251–259行](../extraordinaryfem/result.py#L251) の分類がURL内の特定の2文字列に依存し、Becker表のDOIがどちらにも一致しない。逆に出典が空でも既定で `verified_literature` になる。1反復の結果は未収束で、出典の確認にだけ使った。

**修正と合格条件**　読み込み時点で同梱・利用者登録・合成・不明の区分とデータIDを記録する。既存HDF5に対してだけ従来の値を補完し、Becker、IAA、ローカル登録、出典欠落、合成データの表示を検査する。

## 2. 計画と実装の照合

[Ar/N₂設計書の受入条件](ar_n2_kinetics_design_2026-12-22.md#L194)、[完了報告と残課題](ar_n2_kinetics_design_2026-12-22.md#L226)、[引き継ぎ書](../HANDOFF.md#L145) を照合した。Phase 0–4の機能が順次導入されたことはコードから確認できる。`validated` は設定名であり、個別条件の実験検証を保証しない。

| 計画項目 | 現状と根拠 | 次の確認事項 |
|---|---|---|
| Ar/N₂段階設定、正イオン拡張、V4振動モデル | **実装済み**。[config.py 701–741行](../extraordinaryfem/config.py#L701) に3段階の設定、[plasma.cpp 1884行](../core/plasma.cpp#L1884) に2モーメント解法がある。[result.py 643–648行](../extraordinaryfem/result.py#L643) は継続時に追加種と高準位側エネルギーを引き渡す | 後処理までの一貫性は項目Aを参照 |
| V4上端解離による窒素原子生成 | **接続未実装**。[vibration.hpp 138–169行](../core/vibration.hpp#L138) の `diss_rate` は同ヘッダ内でエネルギーに換算される。[plasma.cpp 1951–1953行](../core/plasma.cpp#L1951) と2014行にエネルギーの減算と記録があるが、1625行からの `heavy()` にこの事象から生じる2個のN原子の項がない | 同じ事象数からN₂消費・N生成・エネルギーを計算し、他の解離過程と重複しないことを確認する。保存記録の2 Torr・N₂ 50%では `Q_diss_W=0.050536`。N密度への影響は未評価 |
| V4の状態別電子・振動励起 | **未実装**。[plasma.cpp 853–863行](../core/plasma.cpp#L853) で電子側は低側の `u.ev` を参照し、V4再構成には `u.ev_hi` も使う。1952行で電子の正味励起は低側に入る | 高側分布を変えた参照計算と比較し、状態別速度係数の必要範囲を決める |
| 低温端拡張と高圧条件 | **一部未達**。設計書§10.3は2 Torr・N₂ 90%と3 Torr・N₂ 50%を未認証としている。固定表の下限は [chemistry.py 551–558行](../extraordinaryfem/chemistry.py#L551) が呼ぶ [local_rates.py 49–55行](../extraordinaryfem/local_rates.py#L49) で、組成に応じた0.25または0.55 eVとガス温度項の最大値。電子温度更新側には0.06 eVの下限がある（[plasma.cpp 1312行](../core/plasma.cpp#L1312)） | 既存の低温拡張処理と表の定義域を区別し、範囲外節点数・位置・再評価結果を両条件で保存する |
| 純Arの100–200 mTorr向け大域Newton法 | **研究課題**。[plasma.cpp 2829行以降](../core/plasma.cpp#L2829) は外側にAnderson加速と復帰処理を使う。局所のNewton法や純Arの収束例はすでにある | 同じ初期値・格子・残差精度で反復数と分岐を比較し、導入価値を判断する |
| Henriques・Kimura実験との照合 | **部分検証**。[Wave 2記録](../validation/ar_n2_wave2_validation.json#L1) はKangのICP形状を代用した傾向比較と明記。[参照CSV試験](../tests/test_ar_n2_phase0.py#L74) は観測量と圧力の収録を検査する | 実験条件との差、391.4 nm発光の代理量と測定量の対応、許容差を記録する。代用形状の結果を実機精度の根拠に使わない |
| 非軸対称3D、高次行列フリーFEM | **将来構想**。[3D仕様書§3–4](architecture_3d_interfaces.md#L379) はPhase 4B後の計画とし、現行2D核の全面移植を対象外にしている。[現行P2試験](../tests/test_phase4b_em_p2.py#L1) は軸対称の独立試作 | 現フェーズの欠陥件数に算入しない。GUIの回転表示との区別は[README](../README.md#L135)に記載済み |

### E. 「21/21収束」を再現可能な合否判定にする

[保存JSON](../validation/ar_n2_phase4_final_validation.json#L1) は21件の収束と終了後検査の失敗0件を記録している。[実行スクリプト](../validation/run_ar_n2_phase4_validation.py#L104) の内訳は、Singh・Kangの3設定比較6件、純Ar 3件、10–60 Paの4件、2 Torrの7件、SWP 1件。**2 Torrの7件はすべてKang形状、N₂ 50%で、SWPは30 Paの1件**。設計書§8のPhase 4受入項目「2–3 Torr SWP」に相当する条件は、この21件に含まれない。

[同スクリプト178–195行](../validation/run_ar_n2_phase4_validation.py#L178) は収束件数を集計し、出力サイズを検査して保存する。未収束件数が増えても、それだけでプロセスを失敗にする条件がない。モデルの適用警告や `assessment` 全体も保存しない。記録のコア識別値 `a64c78aee93e5eb3` と今回使用した `_core.pyd` の `3d56b04ffdb17549` は異なる。これはバイナリの差を示すだけで、計算結果の劣化を意味しない。

**提案**　既存の比較集計と合否判定を分け、必須ケースの欠落・未収束・終了後検査失敗・収支逸脱で非ゼロ終了する試験を加える。未認証の探索条件は別枠にして失敗理由を残す。結果には圧力・組成・形状・格子・実行版・警告を記録する。これで収束した範囲と、実験に照らして検証した範囲を追跡できる。

## 3. 肥大化と責務の混在

Git追跡対象の `.py`、`.cpp`、`.hpp`、`.ts`、`.tsx` は307ファイル、73,087行。うち計算核23,887行、Pythonパッケージ16,474行、GUI 4,307行、テスト12,768行、検証用12,635行。空行とコメントを含む。以下は機能変更の際に複数の処理を同時に追う必要がある箇所を優先した。

| 箇所 | 保守上の問題 | 最初の分割案 |
|---|---|---|
| [core/plasma.cpp](../core/plasma.cpp#L477) 2,972行 | `Plasma` だけで477–2808行。波動励起、エネルギー、荷電・中性種、振動、反復制御、診断が同じ状態を更新する。解離の生成と会計が離れている | 1884–2108行のV4処理から、1セルの生成消滅項と収支集計を切り出す。場の更新順・積算順は維持し、収支と既定解の一致を試験する |
| [project.py の _single](../extraordinaryfem/project.py#L188) 238行、[config.py の composition](../extraordinaryfem/config.py#L379) 180行 | モード選択、ガス別の禁止条件、継続、結果の加工が別の場所で判断される。項目Aでは許可される組み合わせと後処理の対応種が食い違った | ガス別に選択可能な処理と対応種を定義し、入力検査と結果加工の両方から参照する。継続処理は目標条件と経過を管理する |
| [mcp_server.py](../extraordinaryfem/mcp_server.py#L106) 1,253行 | 診断・スキーマの分割後も、通信、予算、ジョブ実行、成果物の公開、HDF5構造検査が同じ `Server` にある | まず879–1202行付近の結果検査と読み出しを独立させる。既存のインポートとツール応答を契約試験で保護する |
| [Controls.tsx](../gui/src/Controls.tsx#L16) 477行、[Diagnostics.tsx](../gui/src/Diagnostics.tsx#L379) 519行 | Controlsの19行目だけで624文字。モード・ガス・加熱・輸送の切替に伴う初期化が集中する。Pythonの制約と二重管理になる。GUIにAr/N₂の3段階設定を選ぶ専用操作は確認できない | 更新処理を独立した関数にし、設定切替後にPython側の検証を通すテストを追加する。GUIへのプリセット追加は利用要件に応じて判断する |

[3系統のドライバ](driver_architecture_s4_2026-12-22.md#L8) は対象ガスと連成条件が異なる。共通化は、種名・単位・利用可能な後処理など、すでに食い違いが見つかった境界から始める。計算アルゴリズムの統合は、同じ物理条件で比較できる範囲を確定してから進める。

## 4. レガシーコードと整理対象

### F. 削除済みの生データに依存する実行経路

[引き継ぎ書24–25行](../HANDOFF.md#L24) にある軽量化で、旧基準ファイルがコミット `354cb16` で管理対象から外れた。[履歴要約](../validation/historical_phase_summary.json) は22ファイルの概要を残している。旧ベンチマークは依然として個別ケースの実データを読む。

- [bench_phase1.py 164–179行](../validation/bench_phase1.py#L164) の `run()` は開始時に `phase1_baseline.json` を読み、現環境では167行で `FileNotFoundError` が発生した。出力先に同名ファイルを指定することも禁止される。[bench_phase1_2a.py](../validation/bench_phase1_2a.py#L110) はさらに `phase1_1_results.json` を必要とする。
- [phase4_baseline.py 244行](../validation/phase4_baseline.py#L244) は `phase2b_4c2_results.json` を、[phase4a_validate.py 113行](../validation/phase4a_validate.py#L113) は `phase4_baseline.json` を読む。前段に生成スクリプトはあるが、現チェックアウトに両ファイルはない。現行版で再生成した値を過去版との比較基準に使うと、回帰を見逃し得る。

**提案**　過去の実行手順として保存するものと、現行版で継続する試験を区分する。前者には元コミット・必要ファイル・取得手順、後者には比較に必要な最小限の数値と出典を残す。入力不足なら計算開始前に不足ファイルと復元手順を一括表示する。生ダンプの一括復活は不要。

### 削除候補と維持対象

| 判定 | 具体例 | 対処 |
|---|---|---|
| 整理候補 | [Controls.tsx 4行](../gui/src/Controls.tsx#L4) の未使用 `Chart`、[pecvd.py 347行](../extraordinaryfem/pecvd.py#L347) の未使用 `rho`、[api.py 732行](../extraordinaryfem/api.py#L732) の関数内未使用import | 必要な入力検査が暗黙に含まれていないか確認して削除。必要な検査は明示化する |
| 文書の更新漏れ | [HANDOFF.md 118–130行](../HANDOFF.md#L118) は「次セッション実行対象」「コード未着手」、[145–152行](../HANDOFF.md#L145) は完了と残課題を記載。S4時点の `plasma.cpp` 1,878行、`config.py` 687行は現在それぞれ2,972行、831行 | 設計決定時の記録と現在の状態に日付・対象コミットを付け、冒頭に最新の残課題をまとめる |
| 維持対象 | [core/coupled_prepare.hpp 6行](../core/coupled_prepare.hpp#L6) の `solver.stage`、[coupled_driver.cpp 557–602行](../core/coupled_driver.cpp#L557) の段階分岐 | [test_phase4a.py](../tests/test_phase4a.py#L49) が段階間の解の一致を検証している。廃止には同等の比較手段が必要 |
| 維持対象 | 既定3種の計算経路、[mcp_server.py 47行以降](../extraordinaryfem/mcp_server.py#L47) での一部の再公開 | [既定解のビット一致試験](../tests/test_cluster_ions_native.py#L47) がある。`DECISION_KEYS` などは[別モジュールの試験](../tests/test_phase3b3.py#L36)から明示的にimportされている。公開名を明記した上で不要なものを選別する |

## 5. 確認範囲と次の作業順

1. **出力の誤解を防ぐ。** A・Bの再現例を回帰試験にし、非対応種の除外と中間解を利用者が識別できるようにする。C・Dは小規模な入力とメタデータの試験で修正できる。
2. **モデル拡張の合否を固定する。** Eに2–3 Torr SWPの未達項目を明示し、V4の窒素原子源の接続前後で同じ粒子・エネルギー収支を比較する。Fの履歴基準を整備する。
3. **変更の波及範囲を狭める。** 上記の回帰試験を維持しながら、種ごとの対応表、V4の生成消滅項、継続処理、MCPの結果検査の順に分割する。

### 実施した検査

ローカルWindows、`.runtime` のPython 3.12.16と既存の `_core.pyd` を使用した。Ninjaのドライランは更新対象なし。最初のpytest実行では既定の一時領域へのアクセス拒否が起きたため、キャッシュを無効化し、作業ディレクトリ内の新規一時領域で再実行した。

| 検査 | 結果 |
|---|---|
| pytest 第1群 | 70件成功。エージェント、S3、Ar/N₂基準、V4、クラスタイオン、Phase 4A、設計探索、API |
| pytest 第2群 | 37件成功。イオン、エッジ、並列・GPU関連、V4とBoltzmann、KangとPIC、Phase 4BのP2試作 |
| GUI | `node gui/node_modules/typescript/bin/tsc -p gui/tsconfig.json --noEmit` は成功。追加の `--noUnusedLocals --noUnusedParameters` で3件の指摘（Controls 4行、Diagnostics 454行、EdgePanel 144行） |
| Python静的検査 | `.venv/Scripts/ruff.exe check extraordinaryfem --isolated --select F401,F811,F841 --statistics` で未使用import候補39件、未使用ローカル変数1件。互換用の再公開を含む |

両群でStarletteのテストクライアントによるhttpx利用の非推奨警告が各1件あった。再実行時は次の各群を `PYTHONUTF8=1` の環境で `.runtime/Scripts/python.exe -m pytest -q -p no:cacheprovider --basetemp=<群ごとの新規専用ディレクトリ>` に続けて指定する。

```text
tests/test_agent.py tests/test_phase_s3.py tests/test_ar_n2_phase0.py tests/test_vibration_v4.py tests/test_cluster_ions_native.py tests/test_phase4a.py tests/test_design.py tests/test_api.py

tests/test_ions.py tests/test_edge.py tests/test_parallel_and_gpu.py tests/test_perf_v4_boltzmann.py tests/test_perf_w2_kang_pic.py tests/test_phase4b_em_p2.py
```

**範囲の限界**　選択した14ファイルの107件を実行した。全試験、GUIのブラウザ操作、GPU実機ごとの性能比較、Phase 4全21ケースの再計算、外部ソルバー・実験の再検証は実施していない。追跡対象のソースを中心に調査し、作業中の未追跡スクリプトは行数集計と判定から除いた。今回の変更はこのレポートの追加だけで、実装と既存の作業ファイルは変更していない。
