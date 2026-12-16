# ExtraordinaryFEM 開発引き継ぎ

2026 年 12 月 16 日 09 時 23 分（日本時間）　利用者の指示により中断。開発用に開始した 8 件の計算を停止し、該当する実行プロセスが残っていないことを確認した。再開の指示があるまで追加計算を行わない。以下の再開コマンドは中断後には実行していない。

## 保存場所と到達点

- 作業ルートは `E:\Projects\ExtraordinaryFEM\ExtraordinaryFEM`。`.cache` に計算結果、再開ファイル、検証時のパッケージのコピーがある。`.runtime`、`.tools`、`build` および `gui/dist` とともに保持する。これらはバージョン管理の除外対象であり、ソースのコピーだけでは引き継げない。
- [技術報告書 HTML](docs/ExtraordinaryFEM_technical_report_2026-12-16.html) は単独で開ける。Edge のオフライン表示・数式の切替・目次・A4 印刷 19 ページを確認した。TeX 原稿は [manuscript.md](scripts/report/manuscript.md)。図表の抽出元と SHA-256 一覧は報告書第 17 節にある。HTML の SHA-256 は `8d5e22887849a6167a6aa04746e4bf848bf9fe15ed7ccfa4bc8728293a9e68cf`。再集計で数値が変わるので現報告書は保存する。
- `ExtraordinaryFEM.cmd` で Windows デスクトップを起動できる。Python は `.\.runtime\Scripts\python.exe` を使用する。`.\efem.cmd serve --browser` でローカル GUI と HTTP API を起動する。入口は `extraordinaryfem/project.py`、`cli.py`、`api.py`、`gui/src/main.tsx`。`core` に C++20 連成計算、`validation` に比較コードと数値記録、`tests` に回帰試験がある。
- 物理モデルの補足は [マイクロ波](docs/waves.md)、[縦波応答](docs/nonlocal.md)、[電子輸送](docs/transport.md)、[ウェハ端部](docs/edge.md) を参照。
- 報告書の 915 MHz・13.56 MHz 同時駆動例は `.cache/adRing6.h5`。`swp_50ohm` を基にした幅 8 mm の同電位リング付き、Ar 90%・N₂ 10%、10 Pa、入射 500 W、バイアス 50 W、224,094 節点の解。プラズマ吸収 446.106 W、全面の変動係数は総イオン束 9.93%、N 原子束 18.03%。`swp_300mm` の起動条件は給電と整合の設定が異なる。
- この結果は研究用の数値解である。基準格子と直前の格子では主要 21 指標の最大差 1.69%。混合ガスのウェハ面の絶対束は実験未検証。2.45 GHz の公開実験との半径分布誤差 18.6～21.8%。全連成での対 COMSOL・OSS 同等精度、100 倍高速化、ピークメモリ削減は未確認。単独の電子群演算で得た速度比を全体には適用しない。

## 中断した計算

以下はすべてプロジェクト直下の PowerShell で再開する場合の手順。大規模計算には数時間を要する。`.cache` を退避してから作業すれば元データを保持できる。

### 平行平板 Ar の PIC/MCC 3 件

`.cache/r3/pic20.npz`、`pic40.npz`、`pic80.npz` は、順に 300/800、200/1,100、100/1,400 RF 周期までの状態。停止後に各ファイルの ZIP 検査および周期値を確認した。親データは `.cache/r2fine`。各 99,000 粒子、499 セル、6,144 刻み/周期。`--resume` を外すと親データから初期化し直す。モデルの既定値が変わった場合には、実行時のパッケージが `.cache/snapshots/p3_1_20`、`p3_1_40`、`p3_1_80` にある。

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
.\.runtime\Scripts\python.exe -m validation.pic_transfer --pressure 20 --resume
.\.runtime\Scripts\python.exe -m validation.pic_transfer --pressure 40 --resume
.\.runtime\Scripts\python.exe -m validation.pic_transfer --pressure 80 --resume
```

### 軸対称連成の格子細分化 3 件

停止時点の反復値はメモリ上にのみ存在した。前段の収束済み HDF5 は保存されている。下表の次段は開始からやり直す。`.cache/adMixture7.h5` の別系列は既に計算済み。

| 系列 | 前段の HDF5 | 次段の出力名 | 実行時パッケージの保管名 |
|---|---|---|---|
| 915 MHz リング付き | adRing6.h5 | adRing7.h5 | adRing7 |
| 2 GHz 二開口 | adGHzA5.h5 | adGHzA6.h5 | ghza6 |
| 振動輸送・イオン慣性 | v3_ad5.h5 | v3_ad6.h5 | adVib6 |

以下の Python 例は上表の一行分に相当する。実行前に入出力名を選択し、既存の出力を上書きしないこと。

```python
from pathlib import Path
from extraordinaryfem import Project, Result
from extraordinaryfem.refinement import Refinement, next_mesh

prev = Result.load(".cache/adRing6.h5")
target = Path(".cache/adRing7.h5")
if target.exists():
    raise FileExistsError(target)
spec = Refinement(model=prev.model)
case = Project(prev.model).set_parameters(**next_mesh(prev, spec), max_nodes=500000)
out = case.solve(initial=prev)
out.export(target)
print(out.convergence, out.warnings)
```

`validation.coupled` の `--load` は保存済み格子を集計する。例えばリング系列が第 7 段まで揃った後は `.\.runtime\Scripts\python.exe -m validation.coupled --name ring --levels 8 --results .cache --load --out runs\updated`。他の二系列は `ghz_a`、`vibration` ともに `--levels 7`。`--load` を省くと初段から再計算される。

### 最適化候補の再検査 2 件

探索自体は完了し、`validation/design.json` と `validation/design_wide.json` に結果がある。格子・初期値を変える追加検査は `.cache/robust1` の候補 11 が 12 件中 10 ファイル、`.cache/robust_wide` の候補 19 が 12 件中 7 ファイル保存済み。未収束の保存結果を含む。`--check-only` は保存済みの検査ファイルを読み、欠けた条件のみ計算する。

```powershell
.\.runtime\Scripts\python.exe -m validation.design --check-only --out .cache\robust1\verified.json
.\.runtime\Scripts\python.exe -m validation.design --wide --check-only --out .cache\robust_wide\verified.json
```

## 再開時の確認項目

1. `.\Build.cmd`、`.\.runtime\Scripts\python.exe -m pytest -q` と GUI 試験 `scripts/test_gui.py`、`scripts/test_desktop.py` で現版を確認する。最終の断面積チャンネル選択機能の追加後は対象単体試験のみ実施し、全回帰と GUI の再確認は未実施。
2. 評価では格子間差と実験との差を区別する。特に高周波共鳴層、電子群のドリフト速度、電極端でのイオン軌道、給電・電力基準面の不確かさを残した。収束しない候補を設計推奨条件に含めない。
3. 再開前の段階では配布用オフラインパッケージ、総合 README、GUI 内の技術報告書へのリンクは未作成。報告書の閲覧にアプリの起動は不要。
