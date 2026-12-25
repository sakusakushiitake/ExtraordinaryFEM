# ExtraordinaryFEM と COMSOL の物理モデル・計算手法の再現性

**電磁場、流体プラズマ、反応輸送の比較は、COMSOL の既製インターフェースから始められる。** 最初にそろえるべきものは電力の定義、壁での粒子損失、反応・輸送データである。保存済みの Ar ICP 比較では、固定導電率でコイル抵抗の差が 0.18% でも、放電を連成した別ケースでは最大電子密度に約 2.6 倍の開きがある。

電子圧力による縦波、非線形高調波、独自シースまで合わせるには追加の方程式が要る。さらに要素内部の積分、粒子更新、前処理まで同じにする用途では、EFEM を参照ソルバーとして残すのが合理的である。

## 1. 判定の読み方

| 評価 | 再現のために必要な作業 |
|:---:|---|
| 🟢 A | 標準インターフェースまたは標準の解法設定を使う |
| 🟡 B | 物性表、反応網、境界式、回路や大域制約を設定する |
| 🟠 C | 独自の場・境界方程式、弱形式、外部制御を組み込む |
| 🔴 D | EFEM 固有の計算手順を再実装する。外部計算核の併用も検討する |

- **現象**を再現する難度と、**方程式**を同じ近似・境界条件で解く難度は異なる。第3〜5節は各行に書いた対象を評価する。例えば CCP 放電は A、EFEM の周期シース回路は C となる。**離散化・反復手順**まで合わせる難度は第6節に分けた。
- 評価は移植工数の見積もりであり、結果の精度や収束の保証ではない。D も原理的な不可能を意味しない。第2節以外の項目は、本資料では COMSOL との数値一致を未確認とする。
- 対象は [EFEM の物理範囲](../README.md#物理範囲と制限)に沿った軸対称 r–z、方位角モード m = 0 と、個別の 0D・1D モデル。スロットは等価環状開口とする。実形状の三次元スロットを解析すると比較条件が変わる。
- COMSOL の必要な追加製品を利用できる前提で、公式公開資料（主に 6.4）から機能を確認した。保存結果の版表記は `v2027 build 310`。この版の実機、ライセンス構成、既定値は今回確認していない。新規モデルの作成・再計算は行っていない。
- 表のファイル名は [core/](../core/) が起点。`.py` は特記のない限り [extraordinaryfem/](../extraordinaryfem/) が起点。

## 2. 保存結果が示す一致範囲

数値は [C0 報告](comsol_c0_cross_validation_2026-12-22.md)、[Round 4 報告](comsol_round4_cross_validation_2026-12-22.md)、[Round 4 集計 JSON](../benchmarks/comsol_pack/efem_results/round4_cross_validation_summary.json) による。符号付き差は COMSOL 基準。L² は比較点での相対ノルムで、局所最大誤差とは区別する。

| 条件 | 比較値（EFEM、COMSOL の順） | 読み取れる範囲 |
|---|---|---|
| C0 固定負荷 ICP、13.56 MHz、最細 1.5 mm | コイル抵抗 1.8002 / 1.797 Ω（+0.18%）。径方向実効電場 0.73% L² | 11 点、2πr 重み。EFEM P1 と COMSOL P2 でコイル結合が近い |
| C0 固定負荷 SWP、2.45 GHz、最細 2 mm | 反射係数の絶対値は臨界未満 +0.009%、臨界超え −0.22%。臨界超えの軸上実効電場 1.43% L² | 臨界超えの軸上加熱密度は **7.58% L²**。反射だけでは加熱分布を判定できない |
| B2 Ar、Maxwell 分布、電子温度 3 eV、同じ iaa-2023 表 | 直接電離速度係数 2.056335 / 2.057261 × 10⁻¹⁶ m³/s（−0.045%）、準安定励起 −0.0425% | この温度・分布の積分を確認。二項近似や混合ガスへの外挿は未検証 |
| B3a Ar、80 mm、20 mTorr、3 eV、同一のドリフト拡散壁条件 | 11 点の電子密度 0.156% L²、電位 0.049% L² | [比較用 Python 実装](../benchmarks/comsol_pack/run_round4_validation.py) の SG 有限体積法と COMSOL の比較。製品側の整合シースとは別条件 |
| 連成 Ar ICP、20 mTorr、13.56 MHz、吸収 1206.24 W、Maxwell 分布 | A1 既定の中心電子温度 **2.58 / 3.59 eV**、最大電子密度 **3.79 / 1.47 × 10¹⁸ m⁻³** | 同じ吸収電力でも粒子・エネルギー収支が異なる。全連成の同等性は未確立 |

### 差を切り分ける三つの確認

1. **共鳴層の格子収束**。臨界超え SWP の吸収電力は 5 → 3 → 2 mm で EFEM が 34.34 → 28.53 → 26.84 W、COMSOL が 28.80 → 26.87 → 25.64 W。最細でも EFEM の要素内補正を切ると 24.73 W になる。両者とも格子依存が残り、25.64 W を真値とは置けない。
2. **壁でのイオン損失**。B3a の純粋なドリフト拡散と、一定イオン移動度の整合 Bohm シースを比較すると、後者の中心電子密度は前者に対して約 46% 高い。電離源が同じでも、壁流束だけの一致では密度分布を拘束できない。この比率を 2D ICP の補正係数に使わない。
3. **反応と輸送の入力**。Ar ICP で Ar* の電子衝突消光と弱電界の Ar⁺ 移動度を採用した A3 は 2.74 eV、2.93 × 10¹⁸ m⁻³。差は縮むが残る。2 条件を同時に変更したため個別の寄与は分離できない。断面積の非公開部分、壁反射、外周段差の形状も一致未確認である。

## 3. 電磁場・放電・給電

標準機能の根拠は [AC/DC Module](https://www.comsol.com/acdc-module)、[RF Module](https://doc.comsol.com/6.4/doc/com.comsol.help.rf/RFModuleUsersGuide.pdf)、[Plasma Module](https://www.comsol.com/plasma-module) と[放電方式別の追加製品](https://doc.comsol.com/6.4/doc/com.comsol.help.plasma/plasma_ug_intro.04.3.html)。以下の Plasma、RF、AC/DC は各 Module を指す。

| 対象・実装 | 評価 | COMSOL での設定と照合点 |
|---|:---:|---|
| 静電場、静磁場、定常導電（`fields.hpp`、`electromagnetics.cpp`） | 🟢 A | AC/DC の Electrostatics、Magnetic Fields、Electric Currents。電荷源、電流源、接地・絶縁、材料係数をそろえる |
| 軸対称 Maxwell 方程式、共振器（`electromagnetics.cpp`、`cavity.cpp`） | 🟢 A | RF の Electromagnetic Waves、Frequency Domain / Eigenfrequency。TE の Eφ、TM の Hφ、軸上正則性、導体壁、固有モードを照合 |
| 同軸・円形導波管、S パラメータ（`guide.cpp`） | 🟢 A | RF の Port とモード解析。基準面、進行方向、TEM 等のモード、電力規格化を固定。離散的な開口応答演算子の一致は別途必要 |
| 局所 Drude 応答（`electromagnetics.cpp`） | 🟢 A | RF の複素材料式または Plasma + RF。exp(+iωt) で σ = nₑe²/[mₑ(ν + iω)]。衝突周波数と実効値・振幅の換算を統一し、損失の二重計上を避ける |
| ICP の誘導電場とジュール加熱（`electromagnetics.cpp`、`reactor.cpp`） | 🟢 A | Plasma + AC/DC の Inductively Coupled Plasma。巻数・電流と吸収電力を区別。固定負荷での照合後に密度を連成 |
| 平板 CCP の周期放電（`rf_fluid.cpp`） | 🟢 A | Plasma の Capacitively Coupled Plasma、周期定常または時間依存。印加波形、電極間隔、粒子束と周期平均電力を比較 |
| DC グロー、陰極降下（`glow.cpp`） | 🟢 A | Plasma の DC 放電。EFEM の二荷電種・局所電界近似に合わせ、二次電子放出と外部直列抵抗も設定 |
| 表面波プラズマ SWP（`guide.cpp`、`electromagnetics.cpp`） | 🟡 B | Plasma + RF の Microwave Plasma。誘電体窓、開口、給電モードを移植。Re(ε) = 0 付近を細分化し反射・吸収・局所加熱を別々に評価 |
| 整合回路・給電制御（`electromagnetics.cpp`） | 🟡 B | RF のポート、AC/DC の Electrical Circuit、大域方程式を組み合わせる。入射一定と吸収一定を分離し、反射・透過・誘電体損を含める |
| [パルス・アフターグロー](phase7.md)（`pulse.py`、`pulse_kinetics.py`） | 🟡 B | Plasma + RF の周波数・時間連成。搬送波に対する包絡電力を与え、波形の折れ点、バイアス、初期種密度を一致させる。EFEM の区間中点電力・後退 Euler と時間刻み依存を比較。真空からの点火は対象外 |

## 4. 粒子・エネルギー輸送、反応、壁

Plasma の基本構成は粒子収支 ∂nₛ/∂t + ∇·Γₛ = Sₛ、電子エネルギー収支、静電場。ドリフト拡散（DD）では電場による移動と密度勾配による拡散を流束に含める。Poisson 方程式 −∇·(ε∇φ) = ρ を解く場合と、準中性を仮定して電場を消去する場合では、壁近傍を記述できる範囲が変わる。

| 対象・実装 | 評価 | COMSOL での設定と照合点 |
|---|:---:|---|
| DD、Poisson、電子エネルギー（`spacecharge.cpp`、`transport.cpp`、`rf_fluid.cpp`） | 🟢 A | Plasma の電子・重粒子輸送と静電場。移動度、拡散、電子の仕事・非弾性損失、壁エネルギー束をそろえる。空間電荷層を解く場合は層内の格子を検査 |
| 準中性・両極性拡散（`plasma.cpp`、`ions.cpp`） | 🟡 B | Plasma の輸送係数または本体の係数形式 PDE で有効拡散を指定。準中性条件と壁損失を課す。多種の電場消去式を独自に連成する場合は C |
| Maxwell 分布、二項近似、断面積積分（`electron.cpp`、`boltzmann.hpp`、`rate_moments.hpp`） | 🟢 A | Plasma の電子エネルギー分布関数（EEDF）と Boltzmann Equation, Two-Term Approximation。k = ⟨σv⟩ のしきい値、単位、エネルギー範囲、分布の規格化を合わせる |
| Ar*、段階電離、プーリング（`plasma.cpp`、`reaction_network.hpp`） | 🟡 B | Plasma の電子衝突・重粒子反応。どの励起を準安定種生成と数え、どれをエネルギー損失だけにするかを明示。消光と壁失活を区別 |
| [Ar/N₂、He、O₂、H₂ 混合系](mixtures.md)（`mixture.hpp`、`mixtures.py`） | 🟡 B | Plasma に各組成の断面積・生成消滅反応を入力し EEDF を再計算。He・H₂ の外部データ、混合比、背景温度を記録 |
| 負イオン、多イオン、Ar–N 8 イオン（`electronegative.hpp`、`positive_ions.hpp`、`arn_ions.hpp`） | 🟡 B | Plasma の各種輸送式に付着、脱離、再結合、電荷移行を設定。電荷保存と種別壁流束を検査。8 イオン系は感度検討用 |
| [N₂ 可逆回転](convergence_915.md)（`reversible.hpp`） | 🟡 B | 順方向励起と逆方向の超弾性衝突を対にし、電子エネルギーの授受を逆符号で計上。正味損失と低温域の挙動を比較 |
| N₂ 振動準位・帯域間結合（`vibration.hpp`、`vibration_v4_cell.hpp`） | 🟠 C | 準位別反応の入力は B。EFEM の縮約を合わせるには Plasma に帯域別の収支式を追加。v = 7 → 8 のような境界越えで両帯域のエネルギーを追跡 |
| [NH₃ 生成・壁被覆](phase9.md)（`ammonia.py`） | 🟡 B | Plasma の Global Model と表面反応または大域 ODE。体積、壁面積、サイト密度、初期被覆率を指定。0D のため空間分布は比較対象外 |
| [Ar/SiH₄ 放電](phase9.md)（`silane.py`、`silane_physics.py`、`surface_kinetics.cpp`） | 🟡 B | Plasma + RF に気相・壁反応を設定。吸収分布、Si・H の元素収支、壁損失を比較。実機の成膜速度は未検証 |
| Stokes 流れ、熱・化学種輸送（`reacting_flow.cpp`、`reacting_flow_2d.cpp`） | 🟢 A | Laminar Flow の慣性項を省き、Heat Transfer in Fluids、Transport of Diluted Species と連成。低 Mach 数の混合気体で質量補正や流出条件まで合わせる場合は B |
| 整合 Bohm シース（`spacecharge.cpp`、`sheath.hpp`） | 🟠 C | Plasma のバルク端でイオン流束を Bohm 速度と整合し、シース電圧降下・電子損失を境界式で返す。シースを格子で解く設定との重複を避ける |
| 周期電流シース・RF バイアス（`bias.hpp`、`edge_sheath.cpp`） | 🟠 C | バルクの伝導・変位電流を非線形の電極電荷収支と接続。境界 ODE と回路で一周期の電荷、自己バイアス、電力を照合 |

参照資料に [二項近似と Global Model の連成例](https://doc.comsol.com/6.4/doc/com.comsol.help.models.plasma.boltzmann_global_model_argon/boltzmann_global_model_argon.html) と[流体・熱・化学種輸送の製品構成](https://doc.comsol.com/6.4/doc/com.comsol.help.chem/chem_ug_intro.06.4.html) がある。基本の流体・熱・希薄種輸送は本体にも含まれ、混合物の輸送モデルによっては Chemical Reaction Engineering や CFD などの追加製品を検討する。

## 5. 縦波・非線形応答・運動論

ここでは局所導電率だけで決まらない電流や、異なる周波数間のエネルギー移動を扱う。COMSOL の [Weak Form PDE と Equation View](https://doc.comsol.com/6.3/doc/com.comsol.help.comsol/comsol_ref_equationbased.32.013.html) を用い、まず密度・温度・衝突周波数を固定して追加した方程式を検査する。

| 対象・実装 | 評価 | 移植方法・限界 |
|---|:---:|---|
| [線形圧力応答](waves.md)（`hydrodynamic.cpp`） | 🟠 C | RF の TM 場に補助場 χ を加える。EFEM は J = σ(E + ∇χ)、∇·J = iωε₀kₛ²χ、気体境界で J·n = 0。圧力係数をそろえ、一様媒質の縦波分散と圧力ゼロの極限を確認 |
| [非局所・多極近似](nonlocal.md)（`hydrodynamic.cpp`、`pole_table.inc`） | 🟠 C | 空間分散を複数の補助 PDE で表現。極と係数を移し、4・6・8・10 極で吸収と分散の収束を比較。0 極は流体応答であり、圧力無効化は別指定。微小摂動の範囲に限定 |
| [非線形電子流体](phase6.md)（`harmonic_tm.cpp`、`harmonic_tm.py`） | 🟠 C | 基本波・高調波の複素場、電子連続式、ポテンシャル流の運動量式、直流電位を連成。次数間の積を明示し、密度変調と打切り残差を確認。電子捕捉・波の破壊は扱わない |
| [高調波の放射とポート](handoff_2026-12-24.md)（`harmonic_tm.cpp`、`guide.cpp`） | 🟠 C | RF の各次数にモード境界を置く。基本波での有効 Drude 係数を共有し、入射一定で基本波反射・透過、高調波流出、吸収を合算。吸収固定の解とは分ける。EFEM 側にも細格子での未収束例がある |
| 1D1V Vlasov–Poisson/BGK（`longitudinal_kinetic.cpp`） | 🔴 D | 局所スラブの独立参照計算。位置と速度の平面で分布関数を移流し、速度積分から Poisson 場を更新、BGK 緩和を加える。方程式の試作は C、同じ流束制限・時間更新まで求める場合は D |
| 自己無撞着 PIC/MCC（`pic.cpp`） | 🔴 D | [Particle Tracing Module](https://www.comsol.com/particle-tracing-module) は荷電粒子追跡・モンテカルロ衝突・双方向連成を提供。EFEM と同じ電荷割当、場更新、移動の半ステップ間での null collision、電離粒子生成まで合わせるには専用ループが必要。密度・壁束は統計幅も比較 |

## 6. 離散化・解法・自動化

同じ名前の計算法でも、基底、残差の規格化、行列の組み立て順や停止条件は異なり得る。表の負荷・安定性は移植時に検査する項目で、実測した速度差ではない。COMSOL の[反復解法の設定例](https://doc.comsol.com/6.4/doc/com.comsol.help.cfd/cfd_ug_fluidflow_single.06.129.html)は Newton、GMRES、代数的マルチグリッドの併用例であり、プラズマ解析の既定設定を示すものではない。

| EFEM の手法・実装 | 評価 | COMSOL での代替と確認事項 |
|---|:---:|---|
| P1/P2、軸対称積分（`em_p2.hpp`、`electromagnetics.cpp`） | 🟢 A | 要素次数と 2D Axisymmetric を指定。2πr の二重適用を避ける。次数を上げると自由度が増える。TM の独自基底 Nᵢrᵢ/r まで一致させるには弱形式や空間の再構成が必要 |
| 定常・時間依存・周波数領域、パラメータ掃引（[操作例](agent.md)） | 🟢 A | Stationary、Time Dependent、Frequency Domain、Parametric Sweep を選ぶ。時間刻みと前解の引継ぎを記録し、異なる定常枝への収束を検査 |
| Newton、GMRES、マルチグリッド（`numerics.cpp`、`amg.cpp`） | 🟢 A | 標準の非線形・反復ソルバーを使用。スケーリングと許容値を調整し、物理残差、反復数、メモリを併記 |
| 電力一定制約（`electromagnetics.cpp`） | 🟡 B | 大域方程式で励振振幅を未知数にする。負荷損失が小さいと悪条件になるため、設定値と実現電力を別々に記録 |
| 電磁場・輸送の分離反復（`coupled_driver.cpp`、`coupled_nonlinear.hpp`） | 🟡 B | Segregated Solver で変数群と緩和を設定。強連成時は反復数と停滞を監視。EFEM の履歴混合・正値条件まで合わせる場合は C |
| Scharfetter–Gummel（SG）有限体積法（`spacecharge.cpp`、`mesh.hpp`） | 🟠 C | 標準の安定化 FEM と比較し、急勾配での非負性・面流束・局所保存を検査。同じ SG 流束には節点間の電位差に基づく指数適合と制御体積の定義が必要 |
| 共鳴層の要素内積分（`electromagnetics.cpp`） | 🔴 D | 局所細分化と高次求積で代替すると自由度・求積費が増える。線形複素係数 z に対し z log z の差商で 1/z を積分する処理まで合わせるには要素演算を実装 |
| 縦波用の局所細分化（`submesh.cpp`） | 🟠 C | 標準適応格子を出発点に、未解像電力と追加要素数による選別、積分した負荷の保存的な粗格子への転送を追加。総電力とピーク位置を比較 |
| Schur 補完・ブロック前処理（`schur.hpp`、`block.hpp`、`amg.cpp`） | 🔴 D | 標準のブロック分割・AMG を代用。電位と粒子の消去、混合精度、右前処理付き FGMRES の手順までの一致は外部実装向き。元の倍精度方程式で残差を検査 |
| [大域 Newton–GMRES](phase10.md) と解析的方向微分（`harmonic_tm.cpp`） | 🟠 C | 標準 Jacobian から開始。独自の残差に対する方向微分は有限差分と照合し、組立メモリ、線探索失敗、収束枝を確認 |
| 高調波の行列分解再利用（`harmonic_tm.cpp`） | 🔴 D | 同一行列の複数右辺をまとめる。次数別にどの係数変更で再分解するかを厳密に制御する場合は専用処理。保持メモリと再分解回数を比較 |
| 反応速度キャッシュ（`moment_cache.hpp`） | 🔴 D | 補間表の利用は B。対数値を含む曲線の共有・保持・破棄を同じにするには別途実装。表の低温端の補間誤差と反復時の再計算量を確認 |
| 適応探索・分岐確認・自動判定（[探索例](../examples/agent_search.py)、[判定ガイド](agent.md)） | 🟠 C | Java API 等で初期値、正逆掃引、再試行、計算予算、保存・除外判定を制御。単純な一方向掃引では多重解を見落とし得る |

## 7. 比較目的別の使い分け

| 目的 | 最初の比較 | 次に確認すること |
|---|---|---|
| 装置の電磁場・給電を比較する | C0 と同様に導電率分布を固定し、形状・ポート・規格化を一致させる | 反射、吸収、空間分布のすべてで格子依存を確認。臨界層では加熱ピークも保存 |
| 放電密度・壁流束の差を調べる | B2 の速度係数を温度範囲に広げ、B3a で壁条件を統一 | 壁、移動度、消光、形状を一つずつ変更。中心温度、最大密度、粒子・電力収支を対で記録 |
| 縦波や高調波の寄与を調べる | 同じ平均プラズマに対し局所、流体、多極、非線形の順に比較 | 固定負荷と再連成を分離。格子、極数、次数を変え、未収束・適用範囲外を明記 |
| 実装・性能を検証する | EFEM の専用計算核と COMSOL の標準解法を独立に残す | 精度目標、自由度、ハードウェア、スレッド数、初期化と再利用範囲をそろえて時間・メモリを比較 |

**判断の限界**。コード間の一致だけでは実験精度を保証できない。混合ガスの絶対壁束、実機の成膜、新規の非線形・過渡モデルは設計推奨に用いない。比較時は [外部比較手順](external_benchmark_protocol.md) と [EFEM の検証記録](../validation/README.md) を参照し、収束、保存則、格子・時間刻み依存、適用範囲を別々に報告する。
