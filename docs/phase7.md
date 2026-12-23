# マイクロ波のパルスとアフターグロー

`Project.solve_pulsed` は、既に点いている軸対称 Ar/N₂ 放電のマイクロ波電力を変調します。周波数領域で搬送波を解き、その加熱を使って粒子とエネルギーを実時間で進めます。時間原点は ON の開始時刻です。真空からの絶縁破壊やバイアス電力のパルス化は扱っていません。

## 実行例

```python
from extraordinaryfem import Project, Result

p = Project.from_template("swp_50ohm").set_parameters(
    size=.008, inner_power_fraction=1., tm_basis="radial", max_iterations=400)
r = p.solve_pulsed(
    frequency=1.e5, duty=.5, power_on=500, power_off=400,
    cycles=12, steps_per_cycle=8, stop_when_periodic=True,
    verify_timestep=True, compare_cw=True)
r.export("pulse.h5")
print(r.metadata["pulse"]["last_cycle_mean"])
print(r.metadata["pulse"]["time_grid_change"])
print(r.wafer.uniformity("pulse_avg_ion_flux"))
print(r.assessment, r.warnings)
```

```text
.\efem.cmd pulse swp_50ohm --settings examples\pulse.json --set size=0.008 --set inner_power_fraction=1 --set tm_basis=radial --set max_iterations=400 -o pulse.h5
```

GUI では計算済みの SWP 解を開き、「パルス」で波形を指定します。表示中の解から積分し、時系列を CSV に保存できます。左右の空間分布と通常の電力欄は最終時刻の値です。消灯して終わると最終区間のマイクロ波設定は 0 W になります。周期平均は「パルス最終周期」に表示します。

| パラメータ | 意味 |
|---|---|
| `frequency` | 包絡線の繰返し周波数 Hz。搬送波は `microwave_frequency` に指定 |
| `duty` | 立上りと立下りを含む ON 時間の割合。Python と JSON では 0 より大きく 1 以下。GUI は % |
| `power_on` / `power_off` | ON 平坦部と OFF 中の W 値。電力基準はプロジェクトに従う |
| `rise_s` / `fall_s` | 電力が直線的に変化する時間 s。GUI は µs |
| `cycles` / `steps_per_cycle` | 最大周期数と 1 周期の基準分割数。波形の折れ点を必ず追加 |
| `edge_refinements` | 各折れ点直後の最初の区間を等比的に半分にする回数 |
| `max_subdivisions` | 収束しない区間を時間方向に再分割する深さ |
| `max_steps` | 試行総数の上限。刻み検証時は粗・細の両方を含む |
| `stop_when_periodic` | 3 周期連続で主要状態量の変化が 1% 未満なら停止 |
| `verify_timestep` | 各基準区間を二分して同じ初期状態・同じ周期数で再計算 |
| `compare_cw` | 同じ平均設定電力で連続波の定常解も計算 |
| `compare_0d` | 最終周期の温度とイオン壁損失頻度を使い、独立した 0D 反応系を積分 |
| `reuse_preconditioner` | 混合精度 Poisson 解法で直前の電荷行列の分解を前処理に利用。既定は無効 |

`initial` を省くと ON 電力での定常解から始めます。`initial=Result.load("pulse.h5")` で周期末から継続できます。初期解の形状・格子、ガス・圧力、輸送種・方程式を照合します。前回の周期数と判定は引き継がず、時刻を 0 から数えます。CLI は `--initial` と各時刻の HDF5 を保存する `--save-dir` に対応します。Python は `store(step, time_s, result)` で各受理時刻を取得できます。

固定シース・固定格子、`gas_model="reservoir"`、ドリフト拡散、固定係数表を使用し、MCC や別格子への細分化を併用しません。包絡線の 1 周期に搬送波が 20 周期以上入ることを事前に検査します。短いパルス端でこの近似の精度が保証されるわけではありません。非線形加熱との併用条件は [非線形応答](phase6.md) を参照してください。

## 計算と判定

各区間で電力の中点値を使い、折れ点をまたぐ平均を防ぎます。設定の平均値は \(P_\mathrm{off}+(P_\mathrm{on}-P_\mathrm{off})(D-f(t_r+t_f)/2)\) です。バイアスはプロジェクトの指定を維持します。マイクロ波と同時に止めたい場合は、実行前から `bias_mode="off"` に設定します。

- 後退 Euler 法でイオン、電子エネルギー、輸送中の中性種・準安定種、ガス熱、振動エネルギーに蓄積項を入れます。電子の蓄積は \(1.5e\Delta\int n_e T_e\,dV/\Delta t\) です。物理時刻の前の状態を固定し、内部の収束反復や再試行で上書きしません。
- 反復と保存則が成立した区間だけを受理します。再分割予算を使い切ったときや消炎したときは `PulseStepError` が時刻と直前の有効解を保持します。失敗した状態から再点火を模擬しません。
- 周期末と周期始点の各場を制御体積で重み付けした相対 L² 差で比較します。最も大きい変化が 1% 未満の周期を 3 回続けて確認します。一定電力で既に平衡にある場合は同じ定常解をそのまま用います。
- 時間刻みの判定では最終周期の平均量に加えて周期末電子密度を比較し、最大差が 2% 以下なら合格とします。早期停止は粗・細両方で周期定常に達した場合に限ります。確認していない項目は未判定です。`pulse_not_periodic` と `pulse_timestep` を区別して確認してください。空間格子と実験は別の検査です。

## 出力

- `r.series` の `pulse_time_s` は受理した区間の終了時刻です。`pulse_dt_s` の重みで積分します。`pulse_power_W`、`pulse_absorbed`、`pulse_ne`、`pulse_Te_mean`、`pulse_Ar_meta`、`pulse_N2_A`、`pulse_ion_flux_mean`、`pulse_N_flux_mean` などに対応する値が入ります。電子温度は電子数で重み付けします。
- `pulse_avg_ion_flux`、`pulse_avg_N_flux` などは最後の 1 周期を積分したウェハ上の平均分布です。時間軸を持つ配列と区別します。
- `r.metadata["pulse"]` に `cycles`、`cycle_errors`、`last_cycle_mean`、`periodic`、`timestep_verified`、`retries`、`continuous` などを保存します。`pulse_absorbed_J` は最終周期の吸収エネルギーです。
- `restart_delay_s` は周期始点から ON 中の電子密度上昇量の 10% に達するまで、`afterglow_efold_s` は 0 W への切替から切替時密度の \(1/e\) に達するまでを、受理時刻間で線形補間した値です。到達しなければ `null` です。絶縁破壊の点火遅れや一定の反応速度を意味しません。
- `pulse_reference_ne` は OFF 直前の壁損失頻度と再結合係数を固定した 0D 式 \(\dot n=-\nu_w n-\alpha n^2\) の解です。比較用の値で、2D 積分には使いません。

### 0D の独立な反応積分

`r.pulse_kinetics(cycle=None, substeps=2)` で、指定した 1 周期について Ar/N₂ の 3 イオン反応系を閉じた容器で解き直せます。初期状態はその周期の始点です。電子温度とガス温度、イオンの壁損失頻度を 2D の各時刻から与えます。容器内の電離、解離、励起、電荷移行、再結合は平均温度から再計算します。壁へ到達したイオンを電子と対で中性化し、励起種の消光と N 原子の再結合を含めます。流入・流出、振動輸送、クラスタ、追加の輸送種を省いた比較です。

`compare_0d=True` では `reactor_time_s`、`reactor_ne`、`reactor_N` などを HDF5 に保存します。GUI の時系列 CSV では同じ時刻の行に 0D の値を並べ、最終周期より前は空欄にします。`metadata["pulse"]["reactor"]` で計算の可否と元素・電荷収支を確認できます。反応速度を温度の空間平均で近似するとどれほど変わるかを調べる用途で、電磁場の独立予測には使えません。

## 1 kHz の計算例

[計算記録](../validation/phase7_summary.json) と [再現手順](../validation/README.md) を参照してください。915 MHz、10 Pa、Ar 90%・N₂ 10%、単一給電、RF バイアス 50 W、8 mm 格子です。入射 500 W と 0 W を交互に 0.5 ms ずつ与えました。最初の 12 周期では残留密度の刻み差が 8.27% でした。さらに 13 周期進め、同じ状態から 4 周期を粗・細の両方で積分しました。最終周期の状態変化は 0.463%、刻み差の最大値は 1.37% でした。

| 評価量 | パルスの最終周期平均 | 入射 250 W 連続波 |
|---|---:|---:|
| マイクロ波吸収 W | 206.03 | 224.61 |
| 電子密度 m⁻³ | 2.794×10¹⁶ | 2.730×10¹⁶ |
| 電子温度 eV | 0.777 | 1.007 |
| ウェハ平均イオン束 m⁻²s⁻¹ | 1.314×10¹⁸ | 2.061×10¹⁸ |
| ウェハ平均 N 束 m⁻²s⁻¹ | 3.302×10²⁰ | 3.634×10²⁰ |

周期末密度は 6.46×10¹⁵ m⁻³、周期吸収エネルギーは 0.206 J です。密度の 10% 回復は約 12.7 µs、消灯後の \(1/e\) 到達は約 168 µs でした。非局所輸送、共鳴層の薄さ、厚いシースに関する警告があります。これらの結果は設計推奨から除外します。

同じ 1 kHz の条件で 6 mm 格子から独立に開始し、24 周期の後に刻みを細かくして 4 周期を比較しました。周期末変化 0.52%、刻み半減時の最大差 1.32% です。8 mm から 6 mm への変更で平均吸収は −1.15%、平均電子密度は +0.42% でした。平均イオン束は −6.01%、イオン束分布の相対 L² 差は 6.43%、残留電子密度は +2.47% で空間格子の基準を満たしません。両格子の数値を併記します。

同じ 8 mm の波形・温度履歴を使った閉じた 0D 反応系では、最終周期の平均電子密度が 1.72×10¹⁶ m⁻³ でした。各区間の分割を 2 から 4 に増やした差は 0.44% です。2D との差には非一様な加熱に加え、流量、壁での戻り方、均一とした温度・組成の仮定が影響します。

比較候補の [Ar パルスマイクロ波実験](https://doi.org/10.1088/0963-0252/24/1/015015) は 2.45 GHz、内径 6 mm の石英管を用いた純 Ar 放電です。圧力域や測定位置も今回とは異なります。実験での電子温度の減衰と、ここで出力する体積平均電子密度の減衰を直接比較していません。
