# マイクロ波の伝搬と吸収

[縦波の影響度を比較する手順](phase5.md) に、同一格子での固定負荷比較と電力基準別の再連成をまとめています。

## 何を入力して何を比べるか

`swp_50ohm` は 915 MHz 用に探索した空気同軸 2 系統の試作形状です。`swp_915_ring` は外周 8 mm の同電位電極を含む設計例、`swp_2ghz` は 3 本の環状開口を含む 2 GHz 用の設計例です。いずれも実機の測定形状ではありません。計算値を採用する前に、実機の給電断面、窓の誘電特性と温度、反射、壁面の状態を確かめてください。

時間依存性を $\exp(i\omega t)$、電圧と電磁場の複素振幅をピーク値とします。`E_rms` と `H_rms` は実効値です。独立電源では各単位入力に対する複素場を解き、強度と時間平均電力を加算します。位相差は無効です。`coherent=True` で両者を複素加算し、外側に `phase_deg` を与えます。非干渉の場に総合位相は定義しません。`Er_inner_re` などは各電源の入射 1 √W あたりの応答です。

| 入力 | 振幅を規定する位置 |
|---|---|
| `microwave_reference="incident"` | 発振器基準面での進行電力の和 |
| `"net"` | 上記から反射と他の終端への通過を除いた電力 |
| `"absorbed"` | 電子が受け取る電力 |

`inner_power_fraction` はいずれも入射振幅を定める前の電力比です。`net` と `absorbed` の場合は、現在の負荷で各電源の振幅を同じ比率で拡大または縮小します。個別ポートの正味入力比を強制しません。実機で発振器出力と反射が既知の場合は両方を記録し、反射を二重に差し引かないでください。給電部に電力計があるときは `forward_inner`、`forward_outer` と対応する逆進行波も見ます。

`matching="automatic"` は整合器を理想的な相反・無損失 2 ポートとして、負荷の対角 S 要素の共役から反射係数を決めます。結合の強い給電では完全整合を保証できません。`matching_limit` は反射係数の大きさの上限です。外部の入射が数百 W でも、循環する進行電力 `feed_forward` が数十 kW になる解があります。電圧耐量やアークの有無を判定するモデルは含みません。標準形状 `swp_300mm` から始める場合は特に `strong_matching` に注意してください。

## 軸対称 Maxwell 方程式

無磁場、等方媒質、方位モード $m=0$ でマイクロ波給電は $H_\phi,E_r,E_z$ を解きます。コイル励起には $A_\phi$ による別の偏波を使います。離散スロットの角度方向の高次モードや、経路ごとに異なる方位依存の位相はありません。非軸対称のスロットを環に置き換えると開口率と結合が変わります。

局所導電率 $\sigma$ に対する比誘電率は $\epsilon=\epsilon_b+\sigma/(i\omega\epsilon_0)$ です。`subcell=True` では、節点から線形補間した複素誘電率に対する $1/\epsilon$ の三角形面積平均を $z\log z$ の 2 階差商で計算します。正の減衰を持つ受動媒質を対象とします。積分は要素有効値に用います。熱源の要素内分配、円筒重み、場の積は別途 7 点積分するため、急峻な層では細分化が必要です。追加減衰 `nonlocal_broadening` は既定値 0 です。値を変えた場合は `broadening` に記録します。

- `tm_basis="tem"` では通常要素で $rH_\phi$ を一次補間し、軸上で正則となる補正を行います。
- `tm_basis="radial"` では三角形の重心座標を $N_i$ として、$rH_\phi=\sum_{ij}H_iN_iN_j\,2r_i r_j/(r_i+r_j)$ を用います。分母ゼロの項はゼロです。軸外で $1/r$、全域で $r$ に比例する $H_\phi$ を再現し、節点数は増えません。境界質量、ポート固有モード、窓での接続に同じ補間を用います。
- `tm_basis="auto"` は圧力応答が有効な場合に `radial`、それ以外では `tem` です。

吸収、誘電体損失、導体損失、外向き電力は同じ離散場から計算します。`em_error` は全電力収支、`linear_residual` は線形方程式、`s_reciprocity` はポート相反性の残差です。これらは実験値とのずれを測る量ではありません。

## 電子圧力による縦波

`wave_pressure` は高周波応答に使う圧力係数 $\gamma$ です。0 は従来の局所応答、1 は等温、3 は一方向断熱の感度試験を意図します。圧力を含める場合は次の方程式を使います。$T_e$ は eV、$q$ は素電荷、$n_0$ は定常電子密度です。

$$
 k_s^2=\frac{q n_0}{\epsilon_0 \gamma T_e},\qquad
 \mathbf J=\sigma(\mathbf E+\nabla\chi),\qquad
 \nabla\cdot\mathbf J=i\omega\epsilon_0 k_s^2\chi .
$$

プラズマの端で高周波電子電流の法線成分をゼロとします。圧力を表すスカラー電位 $\chi$ を用いるため、不均一な温度と密度に対する圧力勾配は局所エンタルピー勾配で閉じています。境界での電子の出入りやシース内の GHz 変動、Landau 減衰はこの式では扱いません。電子衝突周波数に経験的な加算をする場合も別途指定してください。[Hiremath らの流体 Drude モデル](https://arxiv.org/abs/1201.1527)は空間分散を扱う関連手法です。材料と未知量の取り方は異なります。[COMSOL の波動加熱の説明](https://doc.comsol.com/6.4/doc/com.comsol.help.plasma/plasma_ug_plasma.09.61.html)は局所導電率との比較に利用できます。

$C H=(-\partial_z H_\phi,\partial_r H_\phi+H_\phi/r)$、$x=\omega\epsilon_0\chi$、$\alpha=1-\epsilon_b/\epsilon$ と置きます。$E,J$ を消去して、$H_\phi$ と $x$ に対する複素対称系を組みます。試験関数を $F,y$ とし、積分に $2\pi r$ を含めたとき、体積項は

$$
 \int\left[
 \frac{CF\cdot CH}{\epsilon}-k_0^2\mu_r F H
 -i\alpha(CF\cdot\nabla x+\nabla y\cdot CH)
 +\alpha\epsilon_b\nabla y\cdot\nabla x+k_s^2yx
 \right]dV .
$$

実電力での仕事は `q_em_work`、衝突加熱は `q_mw` です。前者は $\frac12\operatorname{Re}(\mathbf J\cdot\mathbf E^*)$、後者は $\frac12\operatorname{Re}(\sigma)|\mathbf E+\nabla\chi|^2$ です。両者は局所的には異なり、上記境界条件下では体積積分が等しくなります。電子エネルギー式には非負の衝突加熱を渡します。`pressure_flux_r,z` は $-\frac12\operatorname{Re}(\chi\mathbf J^*)$ で、電磁 Poynting ベクトルに加える電子側のエネルギー流束です。`pressure_redistribution_W` は両発熱密度のセル平均差の絶対値を積算した量の半分です。

- `wave_modulation` は $\chi_\mathrm{rms}/(\gamma T_e)$ です。最大が 0.2 を超えると線形近似を見直す目安として警告します。この閾値は実験で確定した限界ではありません。
- `pressure_coarse_fraction` は伝搬性の縦波に対し、局所波長あたり最長辺が 10 分割に届かない要素で計算した吸収の割合です。1% 超で警告します。減衰域の分解能はこの指標に含めません。
- 一様な電子密度、単一 Drude 緩和時間では $k_L^2=(\omega^2-i\omega\nu-\omega_p^2)/(\gamma qT_e/m_e)$ です。[独立検証](../validation/longitudinal.py)では既知の磁気電流源、半径方向に線形な磁場と、端面の電流ゼロ条件から導いた正弦関数の解を照合しています。[相対誤差の表](../validation/longitudinal.json)は非一様な実機の精度保証には使えません。

指定負荷の `microwave` 解析では、気相節点の `ne`、`nu`、必要に応じて `Te` を渡せます。`Te` の省略時は `te_initial` が使われます。固定負荷での周波数掃引では密度、温度、衝突係数を固定して場を解き直します。窓の応答行列による形状探索は局所応答に対応します。電子圧力を含める場合は `screening="full"` を指定します。


## 電磁場だけを細分化する

`wave_refinements` を 1～8 にすると、元の輸送格子に対して電磁場格子を段階的に細分化します。計算時間とメモリに余裕がある場合でも、まず 1～2 段で変化を確認してください。定常連成では各段で一度収束させ、シース位置が変わったときは新しい形状で再び電磁場格子を作ります。`max_iterations` は細分化の全段を含む内側の連成反復上限です。

指標は要素の吸収電力に、比誘電率の相対変化や縦波の要素内位相差が大きいほど重くなる係数を掛けたものです。電場の二乗積分と辺長に応じた指標も加えます。`wave_fraction` は指標の合計に対して上位から選ぶ割合です。物理量の事後誤差とは区別してください。選択要素の 3 辺の中点を新設し、隣接要素の最長辺への伝播で整合する三角形に分割します。`mesh.max_nodes` の範囲に収まらない場合は分割を打ち切り、`wave_budget` を出します。

電子密度、緩和周波数、必要な場合は温度の実効 Drude パラメーターを中点に線形補間します。補間行列を $P$、軸対称の節点体積を対角成分に持つ行列を $V$、吸収電力密度を $Q$ とし、$V_c Q_c=P^\top V_f Q_f$ で熱源を戻します。$c$ は輸送格子、$f$ は細かい電磁場格子です。総電力と位置の一次モーメントが保存されます。`wave_transfer_error` は総量の相対差です。

```python
from extraordinaryfem import Project
p = Project.from_template("swp_50ohm")
p.set_parameters(wave_refinements=2, wave_fraction=0.7, max_iterations=420)
r = p.solve()
print(r.series["wave_level_nodes"], r.series["wave_level_absorbed"])
print(r.stats["wave_transfer_error"])
r.export("coupled.h5")
field = r.wave_solution()
field.export("resolved-wave.vtu")
```

`r.nodes` の磁場と圧力電位は元の頂点での値です。`r.cells` の素子量は体積平均で、実効値は二乗平均平方根、`longitudinal_step` は伝搬する縦波に対する要素内位相差の最大値です。位相の異なる複素場を平均すると局所ピークが小さくなるので、共鳴面や境界の詳細には `r.wave_solution()` を使います。保存した分割履歴を再生して細かい電磁場格子で再計算します。結果の `series["wave_marks"]` を破棄したり、元の要素の順序を変えると再構成できません。

`r.wave_solution(additional_levels=2)` は電子と気体の状態を固定し、追加の細分化による感度を評価します。`r.spectrum(...)` も分割済みの格子を用います。`r.microwave.scan(...)` は同じ給電部に対する複素応答行列を再利用します。電力の基準を変更するときは `reference="incident"` のように明示してください。省略すると元の `microwave_reference` を引き継ぎます。周波数を変えたり、プラズマの変化まで反映したりする際は必要に応じて連成系を解き直します。

[運動論的な縦応答と位相混合](nonlocal.md) で、圧力の近似次数を変えた比較と適用範囲を説明します。
