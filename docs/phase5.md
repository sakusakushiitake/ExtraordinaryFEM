# 915 MHz SWP の縦波比較と Ar/N₂ 高圧検証

[計算結果と判定の記録](phase5_results.md) に入射500 Wの格子依存性と高圧6条件の判定をまとめました。

## 固定負荷と再連成を使い分ける

`Project.wave_sensitivity()` はゲインや整合器を最適化せず、局所応答から電子圧力を含むモデルへ変えたときの差を調べます。入力は入射電力が正の SWP、整合は固定またはなしとします。入力プロジェクトは変更しません。

```python
from extraordinaryfem import Project

p = Project.from_template("swp_50ohm").set_parameters(
    microwave_power=500, microwave_reference="incident", matching="off",
    pressure=10., gas={"Ar": .9, "N2": .1}, max_iterations=840,
)
study = p.wave_sensitivity(
    closures=["local", "kinetic4"], levels=0, coupled=False,
    references=["incident", "absorbed"], progress=print,
)
for row in study["rows"]:
    if "effect" in row:
        print(row["reference"], row["effect"]["absorbed"], row["issues"])
```

- `levels=0` では輸送格子と電磁場の1段細分化を比較します。既定は1段と2段です。最大で7段と8段まで指定できます。元の `wave_refinements` をこの比較の段数で置換します。
- 固定負荷では、基準解の実効 Drude 密度、衝突周波数、実効電子温度を共通化します。各段で4極近似を含む場合は4極、含まない場合は断熱応答で細分化した同一格子を全応答に使います。輸送・化学は更新しません。再連成では各応答の電力分布に従い格子を細分化し、輸送も再計算します。
- 全比較で `tm_basis="radial"` に統一します。既定の `auto` は局所応答と電子圧力ありで基底が異なります。分散モデルの詳細は [縦応答](nonlocal.md) を参照してください。
- 入射一定の目標は指定した入射電力です。吸収一定の目標は最初の局所応答の吸収電力です。吸収一定では、入射・反射電力、加熱重心、粒子束、均一性を比較してください。吸収電力差は設定上ほぼゼロになります。
- 比較は局所、等温、断熱、4・8・10極の6モデルです。部分集合を指定する場合は先頭を `local` とします。既定の `coupled=True` は固定負荷と再連成の両方を実行します。初期値の確認は局所応答の初期電子密度を半減、輸送格子の確認は代表寸法を0.75倍にします。全ての分岐の探索は行いません。

### 結果の読み方

`rows` は負荷、電力基準、応答、細分化段数ごとの記録です。`values` は吸収・反射・位相混合電力（W）、加熱重心・共鳴層の面積重み付き位置（m）、密度（m⁻³）、最高電子温度（eV）、ウェハ面平均束（m⁻² s⁻¹）と変動係数を収録します。存在しない量は省略します。

`contrast.relative` は同じ条件の局所応答に対する符号付きの変化率です。`grid` は同じ応答を細分化した際の変化を示します。`effect.uncertainty` は、両応答それぞれの格子変化率と、モデル間変化率の格子間差の最大値です。これは数値感度の目安です。統計的信頼区間や実験誤差を表しません。

| 判定 | 絶対変化率 |
|---|---|
| small | 5% 未満 |
| medium | 5% 以上 15% 未満 |
| large | 15% 以上 |
| unresolved | 数値感度以下、未検査、未収束、収支・格子・線形近似などに問題あり |

主要量の格子差2%、ウェハ分布の重み付き相対 L² 差5%、縦波の解像度不足領域での吸収1%を上限とします。最大密度変調率が20%を超えると線形性に注意が必要です。粗い計算だけの差、警告を伴う差、未収束の診断値を設計推奨に使わないでください。`wave_nonlinear` は警告であり、高調波を解いたことを意味しません。波動モデルの実験検証は未完了です。

### 操作方法

- GUI は SWP 解の「電磁場格子」から比較します。既定は固定負荷で局所と4極を比較します。「連成も再計算」と「全6モデル」を選ぶと計算時間が増えます。比較表は細かい側を表示し、詳細は JSON 保存で取得します。
- CLI は `efem.cmd wave-sensitivity swp_50ohm --levels 0 --frozen-only --closures local kinetic4 -o waves.json` で実行します。
- REST は `POST /v1/results/{key}/wave-sensitivity` に `{"levels":0,"closures":["local","kinetic4"],"coupled":false}` を渡します。選んだ結果のモデルから再計算し、通常のジョブと同様に進捗を監視します。完了時は結果 JSON の `report` を参照します。
- MCP は `efem_wave_sensitivity` に `{"template":"swp_50ohm","study":{"levels":0,"closures":["local","kinetic4"],"coupled":false}}` を渡します。サーバーの節点数、ケース数、求解数、時間、メモリ上限が適用されます。

## 高圧 Ar/N₂ の振動モデル

```python
p = Project.from_template("swp_50ohm").with_ar_n2_physics(
    "high_pressure", pressure="2 Torr", gas={"Ar": .5, "N2": .5},
    gas_heat=True, cold_rates="extended", triplet_solver="coupled",
    vibration_products=True, vibration_pumping="state_resolved",
    size=.006, max_iterations=800,
)
r = p.solve()
print(r.assessment, r.warnings)
```

- `vibration_products=True` は開放上限での V–T と V–V の脱出事象数から N(⁴S) を2個生成します。N₂(X) は分子換算の元素インベントリから原子密度の半分を引いて回収します。同じ反応を別の分子消滅項に加えると二重計上になります。従来の `False` はエネルギーだけを計上します。
- 新設定を使うと `vibration_reconstruction` が適用性の警告に追加されます。`vibration_N_share` は、壁から戻る原子を除いた体積N生成に対する振動解離由来の割合です。
- `vibration_diss_rate`（m⁻³ s⁻¹）と `q_vibration_diss`（W/m³）は局所値です。全域の `vibration_escape_s` と `vibration_diss_W` は基底状態分子密度で積分します。`vibration_N2_loss_s` と `vibration_N_source_s` は生成物の連成時だけ出力します。
- `vibration_pumping="state_resolved"` は46準位の各初期状態について上向き・下向きの全エネルギーと高準位エネルギーの速度係数を別々に積分します。v=0からの断面積を準位差で平行移動し、励起初期準位 v では 1/(1+0.15v) を掛け、逆過程を詳細釣合いから求めます。0.025〜100 eV の Maxwell 分布の表を使い、再構成した準位分布で重み付けします。v=7→8 では低準位から E₇ が減り、高準位に E₈ が入ります。
- 電子式の総励起・超弾性電力は既存 EEDF 表に合わせます。高準位を含む電力配分の感度解析であり、46準位と非 Maxwell 電子分布を同時に解くモデルは未実装です。既定の `"low"` は正味の電力を低準位へ入れます。どちらの新設定も `two_moment` 専用です。

## 再現手順

リポジトリ直下でビルド後、プロジェクトの Python で実行します。各コマンドは独立しており、長時間の計算を含みます。新規の出力ディレクトリを使用してください。

```text
python validation/run_ar_n2_phase4_validation.py --check-existing
python -m validation.phase5_waves runs/phase5/paired
python -m validation.phase5_waves runs/phase5/mesh4 --cases 4 --mesh-size .004
python -m validation.phase5_waves runs/phase5/deep2 --cases 1 0 --levels 2 --closures local kinetic4
python -m validation.phase5_waves runs/phase5/deep5 --cases 1 0 --levels 5 --frozen-only --closures local adiabatic kinetic4 kinetic8 kinetic10
python -m validation.phase5_waves runs/phase5/probes --cases 13 14 15 16 17 18 --levels 4 --frozen-only --closures local kinetic4
python -m validation.phase5_waves runs/phase5/retry --cases 14 15 --absorbed-seed 400 --levels 4 --frozen-only --closures local kinetic4
python -m validation.phase5_waves runs/phase5 --ring-restart
python -m validation.phase5_resolution runs/phase5/resolution
python -m validation.phase5_report runs/phase5 runs/phase5/map
python -m validation.phase5_pressure runs/phase5/pressure-grid.json
python -m validation.phase5_pressure runs/phase5/pressure-em.json --wave-levels 2
python -m validation.phase5_clusters runs/phase5/clusters.json
python -m validation.phase5_references runs/phase5/references.json
python -m validation.phase5_summary runs/phase5 runs/phase5/summary.json
```

- `phase5_pressure` は2 TorrのN₂ 50%、90%と3 Torrの50%をSWPとKang ICPで比較します。基準は6 mmで、別初期値、4.5 mm、必要なら3.375、2.53125 mmまで調べます。格子・初期値の判定には主要量2%、密度・温度とウェハ束の相対 L² 差5%を使います。基準解で振動解離率が最大となる節点について、局所46準位解とその低・高エネルギーからのV4再構成を照合します。局所解とチャンバー解には輸送、壁、電子分布の違いもあります。
- `phase5_branch` は吸収電力を変えて入射電力の目標に戻す初期値探索です。`python -m validation.phase5_branch runs/phase5/continuation --index 4` では入射500 Wの再計算に成功した場合のみシードを保存します。今回の純Ar・5 mmではこの経路でも目標に到達できなかったため、4 mmの別試行を記録しました。
- `phase5_clusters` は弾性衝突回数を使い、1衝突当たりの電荷移行・解離確率を仮定して親イオンが残る割合を評価します。確率は感度解析用で、娘イオンと中性粒子の軌道は追跡しません。
- `phase5_references` は既存の実験参照 CSV から発光分布の形状を照合します。Kimura は Kang ICP の平均N₂⁺密度、Henriques は915 MHz・入射500 Wと仮定したSWPの積分N₂⁺/電子数を代理量とします。各系列の最大で規格化します。測定形状・電子密度・衝突放射過程は一致していません。
