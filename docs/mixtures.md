# He・酸素・水素のマイクロ波放電

`Project.solve()` の新規テンプレートは、915 MHz の二重同軸 50 Ω 形状で電磁場と反応輸送を双方向に連成します。ガスを追加するときは、混合比の相手になる希釈ガスをテンプレートで選択します。初期値と電力基準に強く依存する研究用モデルです。[保存した計算記録](../validation/phase8_summary.json)には未収束条件も残しています。

| テンプレート | 既定供給組成 | 主な輸送種 | 外部ファイル |
|---|---|---|---|
| `swp_he` | He | He⁺、He₂⁺、He(2³S) | He |
| `swp_he_n2` | He 90%・N₂ 10% | 上記と N₂⁺、N⁺、N、N₂(A)、N₂(B) | He |
| `swp_ar_o2` | Ar 90%・O₂ 10% | Ar⁺、Ar*、O₂⁺、O⁺、O⁻、O、O₂(a)、O(¹D) | 同梱のみ |
| `swp_he_o2` | He 80%・O₂ 20% | He⁺、He(2³S) と上記の酸素種 | He |
| `swp_ar_h2` | Ar 90%・H₂ 10% | Ar⁺、Ar*、ArH⁺、H₂⁺、H⁺、H₃⁺、H⁻、H、H₂(v=1,2) | H₂ |
| `swp_he_h2` | He 90%・H₂ 10% | He⁺、He(2³S)、HeH⁺ と上記の水素種 | He、H₂ |

純 He のテンプレートは N₂ の入口比率を厳密に 0 にします。He/O₂ と He/H₂ は希釈ガスの二量体を省略した別の反応系です。純ガス端での比較には、反応系と拡散係数の両方を記録してください。

## 衝突データ

Ar・O・O₂・N・N₂ はプロジェクト同梱の [IAA 2023](https://doi.org/10.5281/zenodo.8192503) を使います。He・H₂・NH₃ では LoKI-GM の特定版にある LXCat 入力を使います。利用条件と引用情報は各ファイルのヘッダーを参照してください。外部の断面積表はリポジトリに再配布していません。計算時に自動取得する機能もありません。

| 元の入力ディレクトリ | 必要ファイル | ヘッダーにあるデータベース名 |
|---|---|---|
| [Helium](https://github.com/LoKI-Suite/LoKI-GM/tree/789b2fbfdde25cfcb950b111b03b61159b5c6ce4/Code/Input/Helium) | `He_LXCat.txt` | IST-Lisbon |
| [Hydrogen](https://github.com/LoKI-Suite/LoKI-GM/tree/789b2fbfdde25cfcb950b111b03b61159b5c6ce4/Code/Input/Hydrogen) | `H2_LXCat.txt`、`H2_rot_LXCat.txt` | Alves の試験表 |
| [Ammonia](https://github.com/LoKI-Suite/LoKI-GM/tree/789b2fbfdde25cfcb950b111b03b61159b5c6ce4/Code/Input/Ammonia) | `NH3_LXCat.txt`、`NH3_rot_LXCat.txt` | IST-Lisbon |

既定の参照場所はリポジトリ直下の `.cache/phase8` です。`EFEM_MIXTURE_DIR` を設定すると別のディレクトリを使えます。GUI やサーバーは起動時の環境を引き継ぎます。ファイル名、改行を含む原本の SHA-256、反応チャネル、しきい値、反応の元素数と電荷を検査します。確認用の識別子は [mixtures.py](../extraordinaryfem/mixtures.py) の `PINS` にあります。ハッシュの一致はその版を読み込んだことを示します。断面積の実験精度は別途検証が必要です。

```text
.\efem.cmd species swp_he_n2
.\efem.cmd solve swp_ar_o2 -o oxygen.h5
.\efem.cmd solve swp_he_n2 --set gas.N2=0.1 -o helium.h5
.\efem.cmd solve swp_he_h2 --set wall_h_recombination=0.02 -o hydrogen.h5
```

```python
from extraordinaryfem import Project

p = Project.from_template("swp_he_n2")
print(p.species_catalog()["external"])
r = p.solve()
print(r.assessment, r.warnings)
if r.assessment["numerical_converged"] and r.assessment["conservation_passed"]:
    print(r.stats["penning_electron_source_fraction"])
    print(r.wafer.uniformity("N_flux"))
    print(r.eedf_at(.05, .04)["targets"])
    frozen = r.wave_solution(wave_pressure=3.)
```

GUI の「反応」では対象種で体積・壁面反応を絞り込み、質量、電荷、生成エネルギー、出典を参照できます。未登録のエネルギーは空欄です。`species_catalog()` の `scope` は `compiled` が連成反応表、`mass_action_subset` が従来の Ar/N₂ の追加反応、`reference_topology` が R1 の基準構成です。

## 二次元の輸送とエネルギー

`GeneralPlasma` で荷電粒子・電位・電子エネルギーを連成し、各反復で局所温度・組成から二項近似の分布関数を評価します。複素交流移動度から得た導電率で TM 場を解き、制御体積に分配した吸収電力を電子エネルギー式へ戻します。半径方向のガス境界、誘電体窓、接地金属、ウェハでは局所的に粒子束と電流を評価します。負イオンを含むときはイオンの符号をシース感受率、電流、電場の仕事に反映します。

混合気体を閉じるため、希釈ガスの原子数と添加元素の原子数の半分をそれぞれ輸送・集計します。He₂⁺ は He 原子 2 個、H₃⁺ は H 原子 3 個、HeH⁺ と ArH⁺ は両方の元素を運びます。`wave_solution()` で固定負荷に戻せるよう、有効電子慣性と交流緩和率を保存します。再構成時には元の電子分布を固定するため、大幅な周波数変更には再連成が必要です。

これらのテンプレートではバイアスなし、固定シース、Poisson とドリフト拡散、固定の共通空間格子、局所適応係数表を使います。線形圧力応答と運動論的な極近似を選択できます。自己無撞着の格子比較では輸送格子自体を細かくします。パルス、非線形加熱、粒子軌道のフィードバックとの同時使用は現在の対象外です。`auto_continue=True` で入射・正味電力の直接解が得られない場合、吸収電力を固定した補助解で初期化してから要求した電力基準に戻します。途中解と失敗は `auto_continuation` に記録します。

### ヘリウムと窒素

He(2³S) と N₂ の Penning 電離係数 `he_penning` の既定値は [パルス放射線分解の測定](https://www.sciencedirect.com/science/article/pii/0009261476850798) を参照した 6.8×10⁻¹⁷ m³/s です。[He 系の反応表](https://arxiv.org/pdf/2105.05742#page=35) と [Kelly らの表 I](https://doras.dcu.ie/22950/1/kelly_atomic_oxygen_patterning.pdf#page=7) をもとに、二量体生成、準安定種同士の反応、解離性再結合、電荷移行を含めました。電子再結合係数の基準温度は 300 K です。N₂(A,B) の失活と放射には[既存の反応表](../extraordinaryfem/network.py)を使っています。振動輸送、共鳴光の再吸収、生成電子が持ち込む運動エネルギーを省略しています。

### 酸素

Ar/O₂ は既存の `icp_ar_o2` と気相・壁面過程を共有します。He/O₂ では [He–酸素の反応表 A3](https://arxiv.org/pdf/2105.05742#page=36) を参照し、He⁺ の電荷移行、O⁻ との中和、He(2³S) による O・O₂ の電離を追加しました。O₃ と O₂⁻、負イオンの追加脱離経路、He₂⁺ を省略しています。`omitted_dimer_ratio` は会合と準安定種同士の反応から推定した二量体生成数を He⁺ 生成数で割った感度指標です。シース端の負イオン比が 1 を超えると `electronegative_edge` を表示します。

### 水素

H₂ には[分子衝突の資料](https://doi.org/10.1088/1361-6595/ae918a)に対応する外部表を使い、回転のオルト・パラ比を 3 対 1 とします。分子回転による交換は詳細釣り合いを保つエネルギー格子の面で評価します。Ar/H₂ と He/H₂ の 500、2,500 Td の照合では、回転遷移を個別に計算した場合との電子温度・電離・付着・交流移動度実部の差は最大 0.14% 未満でした。

- H の弾性運動量移行には [Le と Cambier の図 5](https://arxiv.org/pdf/1509.00927#page=22) の理論曲線から読み取った概算値を対数補間し、0.1–100 eV の外では端点を使います。励起と電離は [Janev、Reiter、Samm の式 4、5、14 と表 1–3](https://www.eirene.de/Documentation/report_4105.pdf#page=130) から計算します。
- H₂(v=0,1,2) の解離性付着は [同資料の式 124 と表 27](https://www.eirene.de/Documentation/report_4105.pdf#page=142) の低エネルギー共鳴を採用します。しきい値を含む電子エネルギー区間では、しきい値より高い部分に限って積分します。v=1,2 は超弾性過程を含む別々の輸送方程式で解きます。分布関数の形は基底種で決め、励起種の衝突をモーメントに加える希薄近似です。v≥3 の輸送や表面生成による H⁻ は含みません。
- H₂⁺・H₃⁺、HeH⁺・ArH⁺ の反応には [水素混合プラズマの表 I、II](https://doi.org/10.1063/1.5120180)、H⁻ の脱離には [電子衝突の式 58](https://www.eirene.de/Documentation/report_4105.pdf#page=23) と [300 K の会合性脱離測定](https://doi.org/10.1088/0004-637X/705/2/L172) を参照しました。H₂⁺・H₃⁺ との相互中和には[反応 R154、R155](https://medialibrary.uantwerpen.be/oldcontent/container2642/files/papers/jpcc2020plasmacatalytic-SI.pdf#page=7)を用い、他の正イオンへ共通の係数を仮定しています。
- He(2³S) の H₂ による[消失係数](https://dspace.cuni.cz/bitstream/handle/20.500.11956/184890/140112680.pdf?isAllowed=y&sequence=4#page=24)は全消失を指します。`he_h2_penning_fraction` は電離へ配分する仮定値で既定は 0、上限は 1 です。Ar* の H₂ 消光には[測定範囲](https://pubs.aip.org/aip/jcp/article-abstract/59/6/3323/778681/Quenching-cross-sections-for-electronic-energy)内の代表係数と、全て解離するという仮定を用いています。
- `wall_h_recombination` は壁で H 原子が再結合する確率です。既定の 0.1 を 0.02 に変えたとき、ウェハの H 原子入射束は Ar/H₂ で 4.43 倍、He/H₂ で 4.05 倍になりました。これは入射束であり、表面反応速度は壁の材質・温度・被覆状態にも依存します。

全ガス系の重粒子移動度は [NIST の分極率](https://cccbdb.nist.gov/pollistx.asp) と低電界の分極近似を使います。He の物性には [NIST 参照値](https://srd.nist.gov/jpcrdreprint/1.5036625.pdf) を参照しました。二成分拡散は全中性種に対する共通近似で、`binary_diffusion` は 300 K、1 atm 換算の m²/s です。流体の物性値と壁への戻り方は校正を要します。

## 計算記録の読み方

以下は 915 MHz、10 Pa、バイアスなし、吸収電力 500 W、8 mm 格子での数値例です。大きな反射のため必要な入射電力が高くなる条件があります。圧力と供給組成を固定しても、反射は格子に敏感です。

| 組成 | 電子エネルギー分割 | 必要な入射 W | 平均電子密度 m⁻³ | 体積平均電子温度 eV | 負イオン数 / 電子数 |
|---|---:|---:|---:|---:|---:|
| He | 1,200 | 6,142 | 9.95×10¹⁵ | 6.11 | — |
| He 90%・N₂ 10% | 1,200 | 3,082 | 1.50×10¹⁶ | 2.73 | — |
| Ar 90%・O₂ 10% | 2,400 | 531 | 6.53×10¹⁶ | 1.32 | 0.110 |
| He 80%・O₂ 20% | 2,400 | 845 | 1.80×10¹⁶ | 2.39 | 0.998 |
| Ar 90%・H₂ 10% | 2,400 | 549 | 6.18×10¹⁶ | 1.62 | 0.000246 |
| He 90%・H₂ 10% | 2,400 | 5,012 | 1.00×10¹⁶ | 4.15 | 0.000172 |

- He/N₂ の N₂ 10% では電子生成数の 9.16% が Penning 電離でした。分子への電離だけをゼロにすると、原子への電離が残り、電子密度は 1.70% 低下しました。N₂ 1% では独立初期値と純 He からの継続が同じ密度に到達しました。
- 酸素の格子比較は初期の 600 分割で行いました。Ar/O₂ で 600 から 1,200 分割に変えると平均電子密度が 10.22% 変わったため、SWP の標準を 2,400 分割にしました。2,400 から 4,800 分割での変化は電子密度が 1.50%、負イオン比が 2.50% です。
- 水素の付着断面積を区間内で積分したとき、2,400 から 4,800 分割での H⁻ 平均密度の差は He/H₂ で 0.0083%、Ar/H₂ で 0.059% です。H₂ 90% と純 H₂ は 10 Pa で電位がゼロ近傍になり停止しました。5 Pa、300 K 等温での別の試験では収束しました。
- 二成分拡散係数をそろえ、希釈ガスを 0% とした純 O₂ と純 H₂ を Ar 系と He 系の両方で計算しました。希釈ガスの各密度はゼロ、主要量の相対差は 10⁻¹² 未満でした。これは入力の切替と元素収支の検査です。
- 6 mm から 4.5 mm で必要入射電力の差が 2% を超えた系があります。空間格子やシース、断面積、仮定した反応分岐と壁損失による不確かさを含むため、全て研究用として扱います。

### 給電による差

入射電力を 500 W にそろえ、上表の放電状態を使って整合なしと理想的な自動整合を比較しました。最後の列では自動整合のまま化学反応と輸送まで解き直しています。

| ガス系 | 固定負荷・整合なし W | 固定負荷・自動整合 W | 再連成・自動整合 W |
|---|---:|---:|---:|
| He | 40.7 | 462.5 | 437.4 |
| He/N₂ | 81.1 | 465.6 | 495.5 |
| Ar/O₂ | 470.8 | 495.2 | 495.4 |
| He/O₂ | 295.8 | 496.8 | 495.4 |
| Ar/H₂ | 455.3 | 492.0 | 491.9 |
| He/H₂ | 49.9 | 468.4 | 未収束 |

純 He では再連成時の給電部の進行電力が 12.7 kW に達し、`strong_matching` が出ました。電源から見た入射電力と給電部の循環電力には差があります。表の He/H₂ は電子エネルギーの上限が 120 eV の場合です。無損失の理想整合器で得た値から実機に必要な電源容量は決められません。

[He 混合ガスのレーザー誘起蛍光実験](https://doi.org/10.1088/0022-3727/28/10/011) は平行平板 RF 放電後の He(2³S) の減衰と N₂⁺(B) 発光を扱います。ここでの定常 SWP の電子生成割合とは観測量が異なるため、係数を合わせ込んでいません。

### He/H₂ の高エネルギー側と圧力の検査

```python
from extraordinaryfem import Project

source = Project.from_template("swp_he_h2").set_parameters(
    matching="automatic", microwave_reference="incident", microwave_power=500.,
    h2_energy_max_ev=180., energy_cells=3600, max_iterations=1000)
result = source.solve()
print(result.assessment, result.warnings)
```

He 90%・H₂ 10%、10 Pa で吸収 440 W の共通初期解から入射 500 W に切り替えました。エネルギー刻みを 0.05 eV に固定し、120 eV で未収束だった条件が 180 eV で収束しました。最高電子温度は 10.23 eV で、その節点の 100 eV を超える電子の割合は 6.78×10⁻⁵ でした。上限は水素系 SWP に限り 120～240 eV、既定は 120 eV です。

| 比較 | 最大相対差 | イオン束分布の相対 L² 差 |
|---|---:|---:|
| 180 → 240 eV、刻み 0.05 eV | 0.000268% | 0.000299% |
| 240 eV、刻み 0.05 → 0.04 eV | 0.00425% | 0.00424% |
| 180 eV、8 → 6 mm | 1.43% | 0.981% |
| 180 eV、6 → 4.5 mm | 0.665% | 0.486% |

最大相対差は吸収電力、平均電子密度・温度、イオン束、H 原子束、負イオン数比、平均 H⁻ 密度の比較です。180 eV で初期値から計算した場合と吸収 500 W の解から継続した場合も、同じ主要量が一致しました。格子を細かくすると吸収は 493.32、493.28、493.00 W、給電部の進行電力は 3.41、3.82、4.21 kW となりました。進行電力の格子依存性が残っています。

H₂ 90% と純 H₂ では吸収 500 W、5 Pa の等温解からガス加熱を有効にし、圧力を変えました。反復と収支が合格した点だけを次の初期値とします。Ar/H₂ 90% と両方の純 H₂ は 6.875 Pa で合格、7.5 Pa で未収束、He/H₂ 90% は 9.375 Pa で合格、10 Pa で未収束でした。最後の組成の 9.375 Pa では最低電位が 0.0713 V です。未収束時は `potential_limit` と制約に達した位置を記録します。これらは電子反発シースと格子の検査が必要な条件です。実際の消弧圧力や逆シース発生の証拠にはなりません。

## 均一電子分布と体積平均の比較

```text
.\efem.cmd mixture examples\mixture_load.json -o load.json
.\efem.cmd mixture examples\helium_balance.json --set bias_mode=off --set microwave_reference=absorbed -o helium.json
```

`ElectronMixture` は He、Ar、N₂、O₂、H₂、NH₃ を任意の供給比率で扱います。`swarm` は指定 E/N での二項近似、`microwave` は均一電子密度とその複素導電率を与えた電磁場、`helium_balance` は He または He/N₂ の均一な粒子・エネルギー収支と二次元の電力積分を結ぶ簡易モデルです。これらの試験は 2D 輸送との独立比較に使います。

30 Pa、400 K、He 99%・N₂ 1%、入射 500 W の体積平均計算では、初期密度を変えると約 6.45×10¹⁵ と 8.51×10¹⁵ m⁻³ の異なる解が得られ、未収束の初期値もありました。安定性は未判定です。He/Ar/N₂ の三成分では均一電子分布までを扱い、三成分拡散と交差反応の空間輸送は未対応です。[NHₓ の時間積分と Ar/SiH₄ の SWP](phase9.md) は別の研究機能です。

### 実測した電子群との比較

`ElectronMixture` と `MixtureStudy` では `energy_grid="refined"` にすると、全分割数の 1/6 ずつを 0–0.5 eV、0.5–6 eV に割り当て、残りで高エネルギー側を表します。H₂ と NH₃ の回転遷移は、2 eV 以上の最初の格子面まで上下遷移を対にし、体積とエネルギー差を使って熱平衡での相殺を保ちます。高域は面を横切るエネルギー流束で評価します。既定の `"uniform"` は等間隔です。実効断面積から非弾性過程を引いて負になる入力は既定で拒否します。`effective_policy="raise_total"` は非弾性過程の和まで実効値を上げる感度試験です。変更箇所は `audit` に記録します。

```python
from extraordinaryfem import ElectronMixture

mix = ElectronMixture(gas={"H2": 1.}, frequency=0., temperature=300.,
                      pressure=10., bins=12000, max_ev=60., energy_grid="refined")
print(mix.prepare().swarm(50.)["solution"])
```

[Baghel ほかの図 6、12](https://doi.org/10.1088/1361-6595/ae918a) から測定点を読み取り、300 K の直流で比較しました。表の誤差は実測に対する絶対相対差の中央値、格子差は細分化格子の 6,000 と 12,000 分割の最大相対差です。

| ガス・物理量 | 測定点 | 等間隔の誤差 | 低域細分化の誤差 | 格子差 |
|---|---:|---:|---:|---:|
| H₂ 換算移動度 | 59 | 3.08% | 0.842% | 0.0100% |
| H₂ 特性エネルギー | 43 | 6.21% | 1.17% | 0.00073% |
| H₂ 換算電離係数 | 31 | 14.91% | 14.87% | 0.0522% |
| NH₃ ドリフト速度 | 40 | 16.98% | 19.83% | 0.0225% |
| NH₃ 特性エネルギー | 7 | 29.15% | 31.51% | 0.0667% |
| NH₃ 換算電離係数 | 12 | 18.59% | 18.68% | 0.0194% |
| NH₃ 換算付着係数 | 27 | 38.44% | 38.41% | 0.177% |

測定点に合わせた係数調整は行っていません。時間成長を仮定した電子群の粒子束に基づく速度は電子群の重心移動速度と異なる場合があります。電離・付着は速度係数をドリフト速度で割った近似量で、定常 Townsend 実験での空間成長は解いていません。図からの読取誤差の目安と点ごとの警告を記録しています。NH₃ は格子差より実測との差が大きく、反応・成膜の実験認証には使えません。
