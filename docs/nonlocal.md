# 共鳴層と電子の縦応答

このモデルは伝搬する縦波の圧力応答を扱う研究用オプションです。周波数領域の微小な摂動を仮定します。電磁場を高精度に解いても、電子の捕捉や非線形な波の崩壊、シースを横切る運動、実際の非 Maxwell 分布をこの近似で記述できるとは限りません。

## 使用例

```python
from extraordinaryfem import Project

cold = Project.from_template("swp_50ohm").solve()
if not cold.convergence["converged"]:
    raise RuntimeError(cold.warnings)

# 同一の密度、電子温度、衝突周波数で応答だけを比較する
for poles in [0, 4, 8]:
    wave = cold.wave_solution(wave_pressure=3, pressure_poles=poles,
                              additional_levels=2)
    print(poles, wave.stats["absorbed"], wave.stats.get("phase_mixing_W"),
          wave.stats["wave_modulation_max"], wave.warnings)
    wave.export(f"frozen-{poles}.h5")

# 化学、輸送、RF回路も解き直す
model = Project(cold.model).set_parameters(wave_pressure=3, pressure_poles=6,
    wave_refinements=2, max_iterations=600)
coupled = model.solve(initial=cold)
print(coupled.convergence, coupled.warnings)
```

`pressure_poles=0` のときは [純流体の圧力応答](waves.md) を使います。`wave_pressure=0` で圧力項自体を無効にします。4、6、8、10 のいずれかを指定すると、長波長極限が `wave_pressure=3` に一致する補助方程式を使います。このときの 3 は衝突のない一次元の高周波極限です。

## 一様な気体での基準

電子熱速度を $v_t=\sqrt{eT_e/m_e}$、$y=(k v_t/\omega)^2$、$\zeta=1/\sqrt{2y}$ とします。$T_e$ は eV での数値です。[Fitzpatrick の分散関数](https://farside.ph.utexas.edu/teaching/plasma/lectures/node92.html) と [Maxwell 分布の縦誘電率](https://docs.plasmapy.org/en/latest/api/plasmapy.formulary.dielectric.permittivity_1D_Maxwellian.html) を基準にします。$\exp(+i\omega t)$ 規約に合わせ、正の実周波数に対して $R=1+\zeta Z(\zeta)^*$ を使います。誘電率の電子項は $\chi_L=(\omega_p/\omega)^2 R/y$ です。無衝突の圧力応答を $F(y)$、圧力電位を $\chi$、密度に比例する量を $\xi=F(y)\chi$ と書くと、同じ応答を表すには

$$
-\frac{1}{1-y/F(y)}=\frac{R}{y},
\qquad F(y)=\frac{yR}{R+y}
$$

となります。長波長で $F(0)=1/3$、短波長で $F(\infty)=1$ です。実際の計算では運動量式の Drude 緩和を残します。圧力の応答関数は無衝突のままです。衝突性 Vlasov 方程式の厳密解を与えるものではありません。高い圧力や強い非平衡での利用時はこの仮定を点検してください。

## 局所的に非負な不可逆加熱

以下はこのプロジェクトの近似です。実対称三重対角行列 $B$ と実ベクトル $\ell$ に対して

$$
T=B+i\ell\ell^\top,\quad
b=\sqrt{2/3}\,e_1,\quad
F_N(y)=1-b^\top(I-yT)^{-1}b .
$$

$B_{11}=1$ と $\ell_1=0$ を固定し、$F_N(0)$ と一次の係数を一致させます。[係数ファイル](../validation/longitudinal_fit.json) は $N-1$ 個ずつ、$B$ の 2 番目以降の対角、上側の隣接成分、$\ell$ の 2 番目以降を格納します。[生成コード](../validation/pole_table.py) で複素分散関数との差を評価し、重み付き非線形最小二乗による再調整と C++ の定数生成を行えます。チャンバーの実験値は係数調整に使っていません。

$D=e n_e/(\epsilon_0 T_e)$、$a=Dv_t^2/\omega^2$ とし、$M$ は重み $D$ の質量行列、$A$ は係数 $a$ の剛性行列です。軸対称の体積重みを両者に含めます。空間的に変化する背景に対して、次の弱形式を採用しました。

$$
(I\otimes M - T\otimes A)z=(b\otimes M)\chi,\qquad
\xi=\chi-b^\top z,\qquad
\nabla\cdot {\bf J}=i\omega\epsilon_0 D\,\xi .
$$

補助場の境界には自然境界条件、電子電流には法線成分ゼロを課します。一様領域では余弦展開の各モードに $F_N$ を適用した解と比較できます。非一様な背景、特に大きな密度勾配の近くでは、演算子の係数配置と境界条件がモデル仮定になります。`conductivity_model="eedf"` の有効慣性が 1 と異なるときは $D$ を保持しながら Drude 密度と温度をともに有効慣性で割ります。

複素共役を含む内積を取ると、圧力によるエネルギー輸送の発散を除いた不可逆加熱は

$$
Q_\mathrm{mix}=\frac{\omega\epsilon_0}{2}\,a\,
\left|\nabla(\ell^\top z)\right|^2\ge0
$$

です。波の複素振幅をピーク値で表しています。非同期入力では独立な寄与を加算し、同期時には複素振幅の和を取ってから絶対値を二乗します。`q_mw` に通常の衝突による加熱と `q_phase_mixing` を合算し、電子の平均エネルギー式に渡します。`phase_mixing_W`、`collisional_mw_W` を別々に記録します。`pressure_global_error` は全気相での電磁場の仕事とこの合計の相対差です。運動論的な加熱の空間配分にはこの弱形式を用いているため、非局所的に運ばれたエネルギーの最終的な熱化位置まで確定するものではありません。

## 解法と誤差の読み方

`pressure_solver="direct"` は $T$ を複素直交変換で対角化してから全未知量の行列を組み立てます。各格子点でまとめた順序に並べ替え、複素対称 LDLᵀ 分解を使います。`"schur"` では各極のヘルムホルツ行列を別々に分解し、圧力ブロックだけに有理関数作用素を適用します。GCR で補正し、元の連立方程式のうち電磁場と圧力の残差を再評価します。補助方程式は各回の直接解で満たします。前処理にだけ使う複素シフトは物性値に加えません。`pressure_iterations`、`pressure_restart`、`pressure_residual` を確認できます。反復が停止したときは一括解法のメモリを見積もったうえで切り替えてください。

[検証コード](../validation/kinetic_pressure.py) は、半径 0.8 mm、高さ 1.2 mm の円筒で、側面の磁場と体積の磁気電流を指定します。電子温度は 3 eV、電子密度は臨界密度の 60%、緩和周波数は角周波数の 8% です。半径に比例する $H_\phi$ と端面の電子電流ゼロ条件から、$z$ 方向の余弦級数を直接評価します。

[計算記録](../validation/kinetic_pressure.json) で `*_discretization` は同じ有理関数の余弦級数との差、`*_maxwellian` は分散関数を用いた余弦級数との差です。下表は 10 極、半径 128 分割、軸方向 256 分割での後者の相対誤差です。場は軸対称体積重み付き L²、位相混合は積分値を比較しています。

| 周波数 | 磁場 | 圧力電位 | 密度変調 | 位相混合 |
|---|---:|---:|---:|---:|
| 915 MHz | 0.00302% | 0.02648% | 0.03064% | 0.00306% |
| 2 GHz | 0.00098% | 0.01482% | 0.03759% | 0.01964% |
| 2.45 GHz | 0.00100% | 0.01658% | 0.04247% | 0.00704% |

振幅は線形応答を比較するための規格値です。実機の電力や密度には換算しません。無次元波数 $kv_t/\omega$ が 0.005～1.5 での $F_N$ の最大相対誤差は 4 極で約 2.44%、6 極で約 0.61%、8 極で約 0.097%、10 極で約 0.019% です。200 まで広げると 10 極でも約 1.94% に達します。小さな虚部の相対誤差はこれらを超えることがあります。位相混合の寄与が問題になるときは `phase_mixing_W` の極数・格子依存性を併せて調べてください。

```powershell
.\.runtime\Scripts\python.exe -m validation.pole_table
.\.runtime\Scripts\python.exe -m validation.kinetic_pressure
.\.runtime\Scripts\python.exe -m pytest -q tests/test_pressure.py
```
