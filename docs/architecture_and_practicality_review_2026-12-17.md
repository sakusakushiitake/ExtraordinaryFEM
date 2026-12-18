# ExtraordinaryFEM 現状レビュー・実用性評価 (2026-12-17)

- 評価日: 2026-12-17
- 対象リポジトリ状態: `HEAD` = `87b7851` + Phase 4A 未コミット作業ツリー（`core/` 約 2.0 万行・`extraordinaryfem/` 約 1.4 万行・`gui/src/` 約 4,350 行）

---

## 総評

率直に言うと、**「AI に作らせたシミュレータ」と聞いて普通想像するレベルを遥かに超えていて、数値計算の中身は本物です。**

その上で「実用的なシミュレータに仕上がりそうか？」への答えは、**「2D 軸対称の低温プラズマ研究・装置概念検討ツールとしては十分に実用レベルへ仕上がる。ただし、ここから先は『物理データの本物化』と『継ぎ足し構造の整理』をやらないと途中で詰まる」**という見立てです。

---

## 1. 率直に「すごい」「本物だ」と思う点

- **C++20 の計算核がガチの数値解析になっている**
  - [`core/electromagnetics.cpp`](../core/electromagnetics.cpp) の冷プラズマ共鳴層に対する複素 $1/\varepsilon$ の解析積分（`mean_inverse`）、Leontovich 壁損、2 ポート干渉の Hermitian 損失形式、MFEM 参照演算子との照合など、表面的な実装ではありません。
  - [`core/coupled_driver.cpp`](../core/coupled_driver.cpp) と [`core/coupled_flow.cpp`](../core/coupled_flow.cpp) では、電磁場・適応 EEDF モーメントキャッシュ・正負イオンの Scharfetter–Gummel 輸送・解析的 IFT シース微分・変数密度 Stokes・Chapman–Enskog 物性・9 種 Maxwell–Stefan 拡散・境界ガウス点での表面サイト反応と Stefan 流まで自己無撞着に連成しています。
- **計算速度・精度の足腰が現実的**
  - [`validation/phase4a_results.json`](../validation/phase4a_results.json) では、約 4 万節点（ガス 2.25 万節点）の SiH₄/Ar PECVD フル連成が 6 スレッドで約 130〜170 秒・メモリ約 1 GB 程度で収束しています。
  - 1D PIC/MCC も [`validation/pic_comparison.json`](../validation/pic_comparison.json) で Becker ベンチマークと相対 $L^2$ 誤差 2.5〜5.8% で合っており、基礎ソルバの健全性が高いです。
- **科学的誠実さ（ごまかさない設計）が一貫している**
  - 「収束＝実測一致ではない」と [`README.md`](../README.md) や GUI の信頼性バー、さらに [`extraordinaryfem/silane_certification.py`](../extraordinaryfem/silane_certification.py) の独立監査で明示し、合成断面積の間は `recommendation_eligible=False` に固定しています。
  - 2 GHz の双安定分岐（同一条件での 2 解）や、入口境界条件の違いによる Si 利用率パラドックスまで検出している点は、並の研究室コードよりはるかに誠実です。
- **器（UX / 自動化基盤）が最初から現代的**
  - Windows で再現可能なビルド（[`CMakeLists.txt`](../CMakeLists.txt) / [`Setup.cmd`](../Setup.cmd)）、バイナリ配信 REST API、WebGL2 断面ビュー、隔離ワーカー、AI 連携用の MCP サーバーまで一式揃っています。

---

## 2. 実用化に向けて率直に気になる「4つの壁」

### ① 最大の壁：物理データと実験・外部ソルバ比較（L2/L3）がまだ未達

- SiH₄/Ar PECVD は現状 [`extraordinaryfem/silane.py`](../extraordinaryfem/silane.py) 内の合成断面積（`data_fidelity=synthetic`）で動いており、高次シラン流出警告や熱化学未完も残っています。
- 既にある実験比較も、Ar/N₂ ICP の [`validation/kang_2011_summary.json`](../validation/kang_2011_summary.json) で電子密度 $n_e$ 中央値誤差 53%、[`validation/shin_2022_summary.json`](../validation/shin_2022_summary.json) で 96%、2.45 GHz SWP 半径分布も約 20% 乖離しています。
- 低温プラズマ流体モデルで実験の絶対値を合わせる難しさは商用ソフトでも同じですが、**「実プロセスの定量予測」を狙うなら、これ以上細部の物理オプションを足す前に、許諾済み LXCat 実断面積の投入＋COMSOL 等の外部コード・実測との突き合わせ**を通す必要があります。

### ② 設計・保守の壁：「フェーズ継ぎ足し」によるソルバ乱立と巨大ファイル化（AI 開発特有の負債）

コードを読んで**一番危うい**と感じた点です。

- `core/` に計算ドライバーが複数系統並立しています（[`core/plasma.cpp`](../core/plasma.cpp) 91 KB、[`core/general_plasma.cpp`](../core/general_plasma.cpp) 36 KB、[`core/coupled_driver.cpp`](../core/coupled_driver.cpp) 43 KB、[`core/rf_fluid.cpp`](../core/rf_fluid.cpp) 41 KB、[`core/glow.cpp`](../core/glow.cpp) 25 KB、[`core/pic.cpp`](../core/pic.cpp) 25 KB）。
- [`core/coupled_driver.cpp`](../core/coupled_driver.cpp) の中には、O₂ 系と SiH₄ 系が `if constexpr(silane)` で同居しつつ、`"k/SiH4/5"` や `"Ar_plus"` のような種名ハードコード、さらに**過去フェーズのオラクルと数値軌跡を一致させるための分岐**（`solver.stage`、legacy refactorization schedule 等）が深く埋まっています。
- Python / GUI 側も同様に肥大化しています（[`extraordinaryfem/mcp_server.py`](../extraordinaryfem/mcp_server.py) 96 KB / 1,500 行、[`extraordinaryfem/silane.py`](../extraordinaryfem/silane.py) 61 KB、[`extraordinaryfem/result.py`](../extraordinaryfem/result.py) 57 KB、[`extraordinaryfem/config.py`](../extraordinaryfem/config.py) 56 KB、[`gui/src/Controls.tsx`](../gui/src/Controls.tsx) 69 KB、[`gui/src/Diagnostics.tsx`](../gui/src/Diagnostics.tsx) 49 KB）。
- このまま別ガス系（例：SiN/SiO₂ PECVD やハロゲン系エッチング）を足そうとすると、**「汎用シミュレータ」ではなく「特定ケース（R1）専用に焼き付いた巨大な特注コード」**になって変更が効かなくなるリスクが高いです。

### ③ 収束範囲と対象物理の限界

- 高圧域では [`validation/phase4a_results.json`](../validation/phase4a_results.json) の `explore350` / `explore400`（350–400 Pa）が 6 反復で未収束になっており、しかも高圧や細格子へ行くには認証済み親解からの手動シード継続に頼る場面が多いです。実用ツールとしては「条件を少し振ったら落ちる」「手動で親解を繋がないといけない」が一番のストレスになります。
- 前提が「2D 軸対称（$m=0$）・定常」なので、3D 非対称（排気偏り・シャワーヘッド孔・コイル給電端・周方向モード）や 2D パルス放電は射程外です。形状も [`extraordinaryfem/geometry.py`](../extraordinaryfem/geometry.py) でカスタム CSG / DXF は作れますが、実態はテンプレート前提の作りになっています。

### ④ 「監査・認証コード」に開発エネルギーが寄りすぎている兆候

- AI 開発でのハルシネーションや数値ごまかしを防ぐ上で、厳密な認証ゲート（`certification_status` や何十もの契約チェック）は非常に有効に機能しています。
- 一方で、最近は「エンドユーザーが新しい反応系や形状を楽に試せること」より、「特定ベンチマーク（R1）の何十項目もの契約フラグや過去オラクルとの厳密互換を保つこと」にコードと労力がかなり吸われている印象を受けます。

---

## 3. 実用シミュレータとして仕上げるためのおすすめ順

すでに一番難しい「保存則を守る連成 C++ コア＋GUI/API/MCP の基盤」はできているので、**ゴールを「300 mm 軸対称チャンバーの高速パラメトリック検討・傾向把握・AI 最適化ワークベンチ」と明確に置けば、かなり強い実用ツールになります**。次の 3 つを意識すると一段上がります。

1. **実データ（LXCat）と外部比較（COMSOL / 実験）を最優先で通す**  
   合成データのまま物理機能をさらに積むより、まず実断面積での妥当性確認（L2/L3）を通し、どの程度の誤差で何が予測できるツールなのかを確定させるのが最優先です。
2. **「1 本の汎用連成コア」に向けたリファクタリングを一度挟む**  
   旧フェーズのオラクル再現用分岐や種名ハードコード（`SiH4` / `O2` 分岐）を剥がし、`CoupledDriver` / `GeneralPlasma` / `plasma.cpp` の役割分担と巨大ファイル（`mcp_server.py`, `Controls.tsx`, `config.py` 等）を整理しないと、次のガス系追加で破綻します。
3. **「ユーザーが何も考えずに収束させられる」自動継続・プリセット体験**  
   圧力・電力・格子を自動で段階継続するロバストなドライバと、ユーザーが自分の反応機構・断面積・形状を持ち込むためのシンプルなワークフローを整えると、「研究者の実験場」から「実用シミュレータ」へ一段上がります。

---

## 結論

**「素材と技術力はめちゃくちゃ高い。あとは『検証フェーズの遺産整理』と『実データでの定量検証』を乗り切れば、ちゃんと戦えるシミュレータになる」**
