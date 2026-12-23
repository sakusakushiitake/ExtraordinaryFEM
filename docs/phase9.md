# NH₃ と Ar/SiH₄ の計算

窒素・水素の反応は電子エネルギー分布を固定した **0D の短時間試験**、シラン系の放電はマイクロ波を解き直す **2D の数値試験**です。[計算記録](../validation/phase9_summary.json) と [再実行手順](../validation/README.md) を参照してください。装置での成膜予測と条件推奨はできません。

## 窒素・水素の気相反応と壁面被覆

[衝突データの配置](mixtures.md#衝突データ) に従って、H₂ と NH₃ の入力ファイルを両方用意してください。初期組成にないガスが反応で生成する場合も必要です。

```text
.\efem.cmd mixture examples\ammonia.json -o exposure.json
```

```python
from extraordinaryfem import AmmoniaExposure, MixtureStudy

case = MixtureStudy(
    mode="ammonia", gas={"Ar": .97, "NH3": .03},
    pressure=8., temperature=350., frequency=915e6, field_td=1500., ne=5e16,
    energy_grid="refined", bins=3200,
    exposure=AmmoniaExposure(
        duration_s=1e-7, steps=128, verify_timestep=True,
        ion_wall_s=1e4, area_per_volume=25., sites_m2=1e19,
        initial_coverage={"H": .1, "NH2": .1}))
out = case.run()
print(out["converged"], out["warnings"], out["inventory_errors"])
print(out["density_m3"]["NH4_plus"], out["surface_NH3_m3"])
```

`ElectronMixture(...).prepare().ammonia(field_td, ne, exposure=...)` でも同じ計算ができます。GUI は「混合ガス」で「NH₃・窒素水素 0D」を選びます。混合比と初期被覆は GUI で %、Python と JSON では 0～1 の値です。`history` に電子と重粒子の密度、被覆率、時刻を保存し、`reactions` と `sources` に係数と出典を記録します。

- 初めに中性ガスから二項近似で電子エネルギー分布を求めます。初期イオンの比率を供給組成と同じにし、中性種から同数を差し引きます。その後は定温・閉鎖系で電子数、粒子数と表面サイト数を同時に進めます。電子温度、換算電場 E/N、初期電離率の指定と仮定は装置の測定値と区別してください。
- 気相では NH、NH₂、NH₃、NH⁺、NH₂⁺、NH₃⁺、NH₄⁺ のほか、H₃⁺、N₂H⁺、ArH⁺、H⁻、NH₂⁻ などを扱います。電荷移行とプロトン移行は [Sode ほかの表 III–V](https://pure.mpg.de/pubman/item/item_2077094_8/component/file_2104796/Sode_measurement.pdf)、解離性再結合、水素引抜きと壁面反応には [van ’t Veer ほかの補足資料](https://medialibrary.uantwerpen.be/oldcontent/container2642/files/papers/jpcc2020plasmacatalytic-SI.pdf) の一部を使用しました。cm³/s の係数を m³/s に換算し、元の反応番号を残しています。
- [Baghel ほか](https://doi.org/10.1088/1361-6595/ae918a) の NH₃ 電子励起 E1–E6 は NH₂ + H、E7–E8 は NH + H₂ に進む分岐を仮定します。`dissociation_yield` はその割合です。励起後の速度過程と NH₂⁻ の全消失経路は未確定です。`changed_bath`、`strong_ionization`、`unresolved_negative_losses` はそれぞれ組成変化、電離率、負イオン蓄積の警告です。
- `ion_wall_s` は正イオンと電子を対で除き中性種を戻す一次の頻度です。`area_per_volume`（m⁻¹）と `sites_m2`（m⁻²）を同時に与えると、空きサイトへの吸着と入射粒子による反応を積分します。初期被覆分も原子数に含めます。表面確率は他の放電系からの仮定値です。`surface_NH3_m3` は壁での累積生成を体積当たりに換算した量、`NH3_change_m3` は気相の正味増減です。被覆がゼロでも有効面積があると時間とともに吸着します。
- `verify_timestep=True` は分割数を倍にして終状態と生成量の変化を調べ、細かい方の結果を返します。刻み半減を省略するには `False` とします。`timestep_verified` は未検査なら偽です。SWP の電磁場と空間輸送、シース電位、ガス加熱は計算しません。

### 100 ns の例

8 Pa、350 K、915 MHz、1,500 Td、初期電子密度 5×10¹⁶ m⁻³。気相のみ、イオン中和、未被覆壁、初期被覆あり、初期被覆ありで解離収率半減の 5 条件を 2 種類の電子格子で試しました。全 50 点で、刻み半減による主要量の最大差は 1.64%、元素・電荷・サイト収支の最大相対誤差は 6.27×10⁻¹⁵ 以下でした。下表は上の入力例と同じ壁・初期被覆と低域細分化を使い、組成だけを変えた結果です。

| 供給組成 | 電子温度 eV | NH₄⁺ 密度 m⁻³ | 気相 NH₃ 増減 m⁻³ | 壁面生成の体積換算 m⁻³ |
|---|---:|---:|---:|---:|
| Ar 97%・NH₃ 3% | 1.764 | 1.78×10¹³ | −1.07×10¹⁵ | 5.21×10⁸ |
| Ar 95%・NH₃ 5% | 1.649 | 4.91×10¹³ | −1.64×10¹⁵ | 7.62×10⁸ |
| NH₃ 100% | 0.775 | 1.47×10¹⁶ | −1.56×10¹⁶ | 4.21×10⁹ |
| N₂ 25%・H₂ 75% | 1.625 | 1.29×10⁴ | +1.04×10¹⁰ | 1.04×10¹⁰ |
| N₂ 25%・H₂ 70%・NH₃ 5% | 1.483 | 2.36×10¹⁴ | −2.29×10¹⁵ | 9.51×10⁹ |

N₂/H₂ の例で最初から壁に H と NH₂ を各 10% 置いています。これを未被覆の壁や定常状態での合成率と混同しないでください。[電子群の実験比較](mixtures.md#実測した電子群との比較) では NH₃ の輸送係数に大きな差が残っています。

## Ar/SiH₄ の 2D マイクロ波放電

```python
from extraordinaryfem import Project, Result

p = Project.from_template("swp_sih4_ar")
r = p.solve()
saved = Result.load(r.export("silane.h5"))
print(saved.warnings, saved.assessment)
if saved.assessment["numerical_certified"]:
    print(saved.wafer.uniformity("SiH3_flux"))
    wave = saved.wave_solution(microwave_reference="incident",
                               microwave_power=saved.stats["incident"])
    print(wave.stats["absorbed"], wave.stats["em_error"])
```

```text
.\efem.cmd solve swp_sih4_ar -o silane.h5
.\efem.cmd solve swp_sih4_ar --set size=0.0045 --set gas.SiH4=0 -o pure.h5
```

`swp_sih4_ar` は 915 MHz、吸収 100 W、10 Pa、30 sccm、Ar 90%・SiH₄ 10%、初期・壁温度 300 K です。マイクロ波の TM 電磁場を反復ごとに解き、局所組成・電子温度に応じた複素導電率とガス領域の体積加熱を交換します。`icp_sih4_ar` の ICP 加熱とは駆動を分けています。電力基準は吸収／入射、圧力波は `wave_pressure` と `pressure_poles` で選択できます。

- `r1_physical` の H₂⁺ 明示輸送、Chapman–Enskog の中性輸送、組成依存の電子衝突表を使用します。電場と輸送は同じ格子です。固定シース、バイアスなし、二次電子なしに限ります。局所 EEDF 再評価には元の衝突データが必要で、`eedf_at` は使えません。保存解の固定負荷解析では有効電子慣性、衝突周波数、温度を保持します。
- プロファイル名には `physical` が含まれますが、テンプレートの電子衝突は合成データで、重粒子反応も一部に合成データを含みます。`numerical_certified` は離散方程式、元素・電荷・電力、壁面、電子衝突の補間などの検査です。`deposition_prediction` と `recommendation_eligible` は偽のままです。成膜量、被覆率と固体への流入は収支の検査用です。He 希釈、SiH₄/NH₃ の混合反応、独立した壁反応データによる成膜の検証は未対応です。

### 組成・格子・電力の検査

以下は吸収電力を 100 W に揃えた 10% SiH₄ と、SiH₄ を 0 にした同じ反応系での数値試験です。純 Ar でも反応系と断面積は R1 のままです。基準解は 8 mm で数値検査が通り、初期密度を 1.5 倍にした結果と一致しました。480 → 960 → 1,920 分割で電子密度の変化は 0.705%、0.218% でした。全 24 条件中 22 条件で収束と収支に合格し、保存解からの加熱分布の復元差 \(\int|Q_{\rm TM}-Q|\,dV/P_{\rm abs}\) は最大 8.72×10⁻¹³ でした。

| 寸法 mm | 節点数 | 10% の入射 W | 10% の平均電子密度 10¹⁶ m⁻³ | 10% の平均イオン束 10¹⁸ m⁻²s⁻¹ | 純 Ar の入射 W |
|---:|---:|---:|---:|---:|---:|
| 8 | 1,727 | 176.94 | 2.641 | 4.207 | 未収束 |
| 6 | 2,486 | 203.57 | 2.659 | 4.183 | 未収束 |
| 4.5 | 3,750 | 202.47 | 2.682 | 4.209 | 208.91 |
| 3.375 | 5,784 | 207.29 | 2.705 | 4.197 | 216.99 |
| 2.53125 | 9,457 | 209.82 | 2.728 | 4.188 | 221.63 |
| 1.89844 | 15,942 | 210.90 | 2.756 | 4.162 | 223.23 |

4.5 → 3.375 mm の入射差は 10% が 2.38%、純 Ar が 3.87% でした。最終の格子対でそれぞれ 0.51%、0.72% に下がり、比較した主要量は全て 2% 以内、ウェハ束の相対 L² 差は 1% 以内でした。単一の格子対の合格だけでは収束の傾向を判断できません。

純 Ar の粗い格子では半径 156 mm、高さ −20 mm の節点で Ar⁺ 密度がほぼゼロとなり、電流収支の相対残差が約 1.27×10⁻⁵ で停滞しました。4.5 mm では独立初期値と 10% の解を引き継いだ場合の両方が合格し、Si・H を含む種の密度はゼロでした。同じ格子で 0.01% の SiH₄ を加えると、純 Ar からの変化は平均電子密度が −0.045%、平均イオン束が +0.026% でした。
