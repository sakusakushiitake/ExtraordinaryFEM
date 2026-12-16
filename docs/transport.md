# 電子衝突と電子群の輸送

## 再計算するには

```python
import numpy as np
from extraordinaryfem.chemistry import CrossSections, KB
from extraordinaryfem import SwarmStudy

gas = {"Ar": 0.9, "N2": 0.1}
N = 10 / (KB * 300)
omega_n = 2 * np.pi * 915e6 / N
xs = CrossSections(tg=300, n=4800, max_ev=240)
b = xs.solve(gas, [500, 900, 1600], omega_n)
print(b["energy_ev"], b["mobility_N"], b["rates"]["N2_diss"])

# 直流の電子群を追跡する。電界は E/N の Td 表示
s = SwarmStudy(field_td=100, gas=gas, seed=237).solve()
print(s["two_term"]["flux_velocity"], s["stats"]["flux_velocity"])
print(s["stats"]["bulk_velocity"], s["stats"]["se_bulk_velocity"])
```

`.\efem.cmd swarm examples\swarm.json` と HTTP の `POST /v1/swarms` からも `SwarmStudy` と同じ項目を指定できます。交流では `frequency` を Hz で指定します。電界は実効値です。`duration` を省略したときの標本区間は $6\times10^{15}/N$ 秒です。交流では標本区間を整数周期に合わせ、観測回数と周期数を互いに素にします。`burn_frames` の区間を除外し、最初と最後の平均エネルギー差が大きければ `swarm_nonstationary` を付けます。初期分布には二項解を使います。独立に初期条件を選ぶには `launch_temperature` を eV で指定します。

## データから係数へ

[出典、改変内容、ライセンスとハッシュ](../extraordinaryfem/data/README.md)を確認してください。[Schmalzried の公開データ](https://doi.org/10.5281/zenodo.8192503)から気体と初期条件に応じて 153 ブロックを読みます。ここでのブロック数には同一過程に見える原典のラベルを含みます。

| 標的 | 弾性または実効 | 回転 | 励起・解離 | 電離 |
|---|---:|---:|---:|---:|
| Ar | 1 | 0 | 30 | 1 |
| N₂ | 1 | 72 | 35 | 1 |
| N | 1 | 0 | 10 | 1 |

- エネルギー $u$ を eV とし、入力点間で断面積を線形補間します。弾性と実効は両端値で外挿、非弾性は区間外と閾値未満でゼロにします。十分なエネルギー上限と閾値を分解できる間隔の両方が必要です。
- Ar と N の運動量移行には弾性断面積に非弾性過程を加えます。N₂ の実効断面積はそのまま使い、反跳とモンテカルロの弾性分には非弾性の和を引いた非負部分を用います。低エネルギーで負になる原データの組合せは、この処理によって両者の運動量移行が完全には一致しません。
- N₂ の回転励起は $J=0\ldots23$ の初期準位の縮重度と気体温度を使った Boltzmann 重みです。回転脱励起を個別に追跡しません。高温で打切りの影響が増えます。振動励起は `vibration_model="off"` でも電子エネルギー損失に入ります。
- N₂ の電離断面積を親イオン N₂⁺ と解離性電離 N⁺ + N に配分します。[部分断面積フィットの式 4 と表 V](https://www.osti.gov/servlets/purl/1543898)の比だけを使い、各エネルギーで総断面積を保存します。N⁺ の出現閾値を 24.23 eV とします。
- Ar の 13.84 eV に同じ 3d 準位の表記が二つあります。元のコメントが別の研究に言及し断面積にも差があるため、読み込み時の自動削除は行いません。重複の可能性は未解決です。実験への適合を確認する際に感度を調べてください。

```python
from extraordinaryfem import Project
from extraordinaryfem.chemistry import load, metadata, register

key = register("licensed-Ar-N2-N.txt", source="出典のURL", license_name="利用条件",
               version="配布版の識別子")
print(metadata(key), [c.info for c in load(key)])
p = Project.from_template("swp_50ohm")
p.model.chemistry = key
p.validate()
```

読み込み先は `EFEM_HOME` の下の `chemistry` です。API ではファイル本体と出典をローカルサーバーに渡します。結果には識別子が残り、再計算には同じデータが必要です。ファイルは UTF-8 の BOLSIG 形式のうち `ELASTIC`、`EFFECTIVE`、`IONIZATION`、`EXCITATION`、同梱形式の `ROTATION` が対象です。イオン付着・負イオンは扱いません。標的名は Ar、N2、N に限ります。標的ごとに運動量移行データが一組必要です。過程ラベルで反応を振り分けるため、独自のファイルでは `channels_on_grid` と `rates` を確認してください。[LXCat](https://lxcat.net/) の各配布者の条件に従い、未許諾のデータは登録先から配布しないでください。

## 二項解と複素応答

等方成分 $F$ は $\int\sqrt{u}F(u)\,du=1$ で規格化した EEPF です。確率密度 EEDF は $\sqrt{u}F$ で、電子温度は分布の平均エネルギーの 2/3 です。$g=\sqrt{2e/m_e}$ とおくと、反応速度係数は $k_j=g\int u\sigma_j F\,du$ です。`rates` は m³/s、`*_loss` は eV m³/s、移動度と拡散係数には中性粒子数密度 $N$ が掛かっています。イオン化で残るエネルギーを二電子に等分します。

定常な等方成分と基本波の一次角度成分を用います。等間隔のエネルギーセルで Scharfetter–Gummel 流束を組み、散乱後の電子を隣接するエネルギーへ粒子数保存で分配します。上端からの漸化式と時間増殖率の固有値反復を使います。超弾性衝突があるときは上向き遷移が存在する区間を行列で解きます。電界ゼロでの冷却と交流電界の加熱を同時に扱います。`omega_n` は角周波数を $N$ で割った値です。$S=\sigma_m+(\nu_\text{growth}+i\omega)/(Ng\sqrt u)$ に電子イオン衝突の有効断面積を必要に応じて加え、次式を積分します。

$$
N\mu=-\frac{g}{3}\int \frac{u}{S}\partial_u F\,du,\qquad
ND=\frac{g}{3}\int\frac{u}{S}F\,du .
$$

$\exp(+i\omega t)$ の規約です。`conductivity_model="eedf"` はこの交流移動度の逆数から Drude 形の衝突周波数と有効慣性を求めます。ゼロ周波数で計算した慢変動の輸送係数と分けて保存します。`rate_model="inlet"` は入口組成・温度を使い、`rate_model="local"` は局所の気体温度、窒素元素の比率、解離度を使います。電子温度のほか、必要に応じて振動エネルギーと電離度にも依存します。`result.metadata["rate_axes"]` で各軸を確認できます。テーブル外の端点使用、冷たい分布の外挿、切り捨てられた振動準位の警告に注意してください。

`coulomb="ee"` は等方成分に Landau 演算子を追加します。[Le と Cambier の式 9](https://arxiv.org/pdf/1711.05946)に基づく対称なエネルギー対の流束を、部分和で O(n) に評価します。Chang–Cooper 型の重みで Maxwell 分布を保持します。`"ee_ei"` は一次角度成分に電子イオン衝突を加えます。[Hagelaar らの式 5](https://plasma.szfki.kfki.hu/~zoli/pdfs/PRL_2019_Hagelaar_Coulomb_logarithm.pdf)に沿って Debye 長と電子密度で Coulomb 対数を決めます。一次角度成分の電子間衝突を省略しており、強電離では再検討が必要です。電子温度を与えた逆問題では増殖率と換算電界の二乗を Newton 法で同時に更新します。

## 独立な電子群計算

`SwarmStudy` は空間的に一様な電界で、自由飛行中の変位、速度、電界から受けた仕事、交流の直交成分を解析的に積分します。衝突候補は総頻度の上限に対する指数分布から発生させます。衝突の断面積はエネルギービン中心値で、実エネルギーが閾値未満の過程は棄却します。運動量移行は気体の Maxwell 速度を用いた弾性散乱、散乱方向は等方です。電離の際は出生後の全状態から無作為に一つを取り除き、標本数を一定にします。このとき持ち去られるエネルギー分を `dilution_ev_s` に含めます。

`flux_velocity` は電子の速度の平均、`bulk_velocity` は電子群の重心の移動速度です。速い粒子が先行して電離すると両者は異なります。直流の移動度は仕事から、交流では実効電界との同相成分と直交成分から計算します。電子群の分散の成長率は観測開始から終了までの差分で評価します。特に拡散を扱う場合は観測時間の感度を確認してください。`se_*` は独立に初期化した粒子群間の標準誤差です。断面積やモデルの不確かさ、有限標本での系統差は含みません。

### 数値解と観測の比較

1. [BOLOS](https://github.com/aluque/bolos) と同じ衝突表、120 eV・3,000 セルで DC 場の 30、60、100、200 Td を評価しました。純 Ar、Ar 90% + N₂ 10%、純 N₂ の [12 試行の計算結果](../validation/swarm.csv) で BOLOS に対する最大絶対相対差は平均エネルギー 0.131%、移動度 0.343%、拡散係数 0.111%、電離の速度係数 0.546% です。BOLSIG+ 実行ファイルとの直接比較は未実施です。
2. [電子群と二項近似の比較](../validation/drift.json) は 10 Pa、240 eV・9,600 セル、16 群 × 2,048 個の電子を使用します。DC の純 Ar 6 点で平均流速の差は最大 0.56% です。N₂ では電離頻度の差がはるかに大きくなります。混合ガスの 915 MHz、2 GHz、2.45 GHz で、同相移動度の差は各 1.04% 以内でした。これらの値は気体に空間分布がないときの相互比較です。
3. 測定値との比較には電子群の重心の速度を使います。Ar は [Korolov らの表 A1 と A3](https://plasma.szfki.kfki.hu/~zoli/pdfs/JPD_2016_Korolov_drift_tube_measurements.pdf#page=10) の 30.78～298.7 Td、293 K です。速度の絶対相対差は中央値 11.86%、最大 24.69% で、論文の推定誤差 3% を超えています。N₂ は [Dahl らの表 2](https://doi.org/10.1088/0022-3727/45/48/485201) の 45～172.5 Td、実験の温度範囲の中点 296.5 K で中央値 3.21%、最大 8.43% です。それぞれ 6 点を選び、二体衝突の相似則で E/N を合わせました。実際の測定圧力への一致や、電離の全機構の一致は仮定していません。
4. [Ar の 8 通りの感度比較](../validation/argon_swarm.json) は 12 群 × 1,024 個、乱数種 823 です。`ar_replacements` に `"elastic"`、`"excitation"`、`"ionization"` の任意の組合せを指定します。[Becker の比較条件](https://doi.org/10.1088/1361-6595/aa5cce) で使う [Phelps と Petrović の近似](https://doi.org/10.1088/0963-0252/8/3/201) に全て変更した場合の速度差は中央値 11.85%、最大 21.98% です。各設定の結果は混在するデータの整合性を保証しません。電子群検査用の設定は自動的にはチャンバー計算に適用されません。

```powershell
.\.runtime\Scripts\python.exe -m validation.swarm
.\.runtime\Scripts\python.exe -m validation.drift
.\.runtime\Scripts\python.exe -m validation.argon_swarm
.\.runtime\Scripts\python.exe -m validation.argon_levels
```

## 重複候補の比較

GUI の「反応」→「断面積」で重複候補の番号を押すと、同じ表記をまとめて表示できます。「比較用に除外」を押して計算を実行すると、同じ内容の元ファイルを残したまま選択された過程を外します。少なくとも一つは残してください。`selection_id` は元ファイル ID とゼロ始まりの除外位置の組合せです。GUI の表示番号は 1 始まりです。

```python
from extraordinaryfem import chemistry, Project

groups = chemistry.duplicate_groups(chemistry.load())
assert groups == [[128, 129]]
p = Project.from_template("swp_50ohm")
p.model.chemistry = chemistry.select(chemistry.BUILTIN, [128])
r = p.solve()
print(r.metadata["chemistry"], r.convergence)
```

[比較記録](../validation/argon_levels.json) では、混合ガスの同じ平均エネルギーに対する EEDF と速度係数、ならびに給電と RF バイアスを含む二種類のチャンバー計算を比較しています。`metadata["chemistry"]["sha256"]` は元データのハッシュです。`omitted` は元のチャンネル一覧に対する位置です。二つのレコードの重なりが独立の計測で解消されたわけではありません。
