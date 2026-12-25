"""Simulation results. Data arrays retain SI units and original mesh ordering."""
from __future__ import annotations
import csv
import json
import math
from pathlib import Path
import os
from uuid import uuid4
from xml.sax.saxutils import escape
import numpy as np
from .config import Model
from .mesh import Mesh
from . import field_metadata

RESULT_VERSION = 2

WARNINGS={
    "pulse_timestep":"時間刻みを半減したときの主要な周期平均量または残留密度の変化が2%を超えました。",
    "pulse_envelope":"マイクロ波包絡線の過渡計算です。空間分布は最終時刻、周期平均は最後の完了周期の値です。点火破壊や高周波位相を直接解くモデルは含みません。",
    "pulse_not_periodic":"連続3周期で状態変化が1%未満という基準を満たしていません。周期定常解として扱えません。",
    "nonlinear_swp":"吸収電力を固定し、流体の非線形応答による加熱分布を連成しました。反射・給電特性は基本波の線形計算です。高調波の放射、電子捕捉、波の破壊は含みません。",
    "maxwell_harmonics":"入射電力を固定し、高調波の放射と加熱をポテンシャル流近似で解きます。各次数での衝突周波数の変化、磁気力、電子捕捉、波の破壊は含みません。",
    "nonlinear_incomplete":"非線形応答または輸送との反復が未収束です。表示値は最後の中間解です。",
    "arn_sensitivity":"ArN⁺・ArN₂⁺・Ar₂⁺を連成する感度計算です。未指定の生成・解離経路、反応熱、シース内の分解は含みません。仮定した係数・移動度での結果です。",
    "argon_dimer":"純 Ar で Ar₂⁺ の生成と解離性再結合を輸送に連成します。移動度と準安定種への分岐は仮定値です。三体電子再結合、反応熱、シース内解離は未考慮です。",
    "silane_swp":"Ar/SiH₄ のマイクロ波連成を検査する研究モデルです。独立な表面反応データと実機照合が不足しています。堆積量と被覆率は数値試験専用です。",
    "post_finish_check_failed":"最終状態の再評価が保存則または内部収束の条件を満たしませんでした。",
    "mixture_limited":"混合気体の成分比に範囲制限が適用されました。",
    "thermal_limited":"ガス温度に範囲制限が適用されました。",
    "rf_profile":"周期シースの電荷分布が収束しませんでした。",
    "resonance_thin":"臨界密度面で推定した共鳴層幅を3分割できていない領域があります。通過加熱の指標と電磁場の細分化結果を確認してください。",
    "transit_kick":"臨界密度面で線形近似による電子の速度変化が熱速度の20%を超える領域があります。固定場の電子軌道と比較してください。", 
    "inverse_sheath":"逆シースのため電子減速障壁条件が成立しません。",
    "electronegative_edge":"シース端の負イオン比が1以上です。複数の音速遷移を局所Bohm条件では判別できません。",
    "oxygen_transport":"低電界分極移動度と縮約酸素反応系による推定です。高電界輸送・準安定種反応の適用性を要確認。",
    "helium_oxygen":"He 準安定三重項の Penning 電離を含みます。He₂⁺、準安定種からの段階電離、生成電子の初期エネルギーは省略しています。",
    "helium_nitrogen":"He⁺、He₂⁺、He 準安定三重項と窒素種の縮約反応系です。共鳴放射輸送、振動輸送、生成電子の初期エネルギーは省略しています。",
    "hydrogen_transport":"H₂(v=1,2) と H⁻ を含む感度モデルです。高振動準位、表面での H⁻ 生成、反応分岐、輸送係数と壁損失は未検証です。",
    "hydrogen_excitation":"H₂(v=1,2) の体積積分数が全 H₂ の5%を超えました。励起種を希薄とした電子エネルギー分布への影響を確認してください。",
    "potential_limit":"電位がゼロ近傍で反復が止まりました。電子反発シースを前提とする境界条件の適用範囲を確認してください。",
    "power_ledger":"電力収支に1%を超える残差があります。制御領域ごとの入出力と反復残差を確認してください。",
    "vibration_thermal":"N₂(X)の振動準位分布をボルツマン分布で近似しました。高準位の断面積、電荷移行および壁面緩和への感度を確認してください。",
    "vibration_tail":"最高振動準位の割合が1%を超えました。振動準位の打ち切りと解離率への影響に注意してください。",
    "vibration_reconstruction":"V4 の高準位分布は2つの振動エネルギーから推定しています。46準位の参照計算と解離率が大きく異なる場合があります。N原子の生成割合と励起配分への感度を確認してください。",
    "cold_eedf":"局所電界で実現できる最低電子温度を下回る表の成分を使用しました。分布を平均エネルギーに合わせて外挿しています。eedf_extrapolation で影響範囲を確認してください。",
    "mesh_unconverged":"格子の収束を確認できませんでした。各段の相対変化と終了理由を確認してください。",
    "hybrid_clipped":"局所係数と粒子平均の比に上限または下限を適用しました。補正範囲を確認してください。",
    "hybrid_iteration":"MCC係数の外部反復が未収束です。流体の反復残差とは別に評価してください。",
    "hybrid_invalid":"打ち切り・追跡不能な電子が存在するため、係数への反映を停止しました。",
    "mcc_power":"電子MCCが受けたマイクロ波の仕事とMaxwell吸収が20%以上異なります。空間・時間分解能と非局所応答を確認してください。",
    "pic_planar":"平行平板の1次元PIC/MCCです。表示は径方向に一様で、ウェハ面の均一性を評価できません。",
    "pic_periodic":"PIC平均期間の密度変化、生成消失数、または入射統計が周期判定基準を満たしていません。",
    "pic_resolution":"PICの時間・空間分解能を要確認。ステップ数と格子数を増やし、統計的な収束を確認してください。",
    "pic_energy_balance":"粒子と静電場のエネルギー収支誤差が1%を超えています。時間刻み・イオンの更新間隔を小さくしてください。",
    "mcc_empty":"計測期間に電子が残りませんでした。追跡時間・初期分布を見直してください。",
    "mcc_noise":"電子MCCの電離率または計測区間の高周波加熱の標準誤差が15%を超えるか、独立した標本群が4組未満です。",
    "mcc_dc_step":"電子の静電場の仕事と軌道に沿った電位差のずれが吸収の1%を超えています。電子の時間刻みを短くして確認してください。",
    "mcc_recovery":"接線電場の連続性とファラデーの法則を満たすために、給電基底の電場を体積加重ノルムで10%を超えて補正しました。",
    "mcc_sparse":"電子軌道または電離イベントが少ないため、標本数を増やして結果を確認してください。",
    "mcc_truncation":"電子の追跡範囲、エネルギー上限または分岐上限に達した軌道があります。",
    "mcc_timestep":"衝突周波数と時間刻みの積が大きいため、時間刻み依存性を確認してください。",
    "mcc_transient":"追跡中に電子数が25%以上変化しました。過渡的な試験粒子分布です。",
    "mcc_frozen":"電子MCCは固定した電磁場と周期的な壁電位障壁での有限時間追跡です。シース内の電子運動は含みません。",
    "ion_sampling":"イオンの到着数が少ないか、打ち切った軌道が0.5%を超えています。粒子数または追跡ステップ上限を増やしてください。",
    "ion_return":"5%を超えるイオンがシースからバルクに戻りました。到着分布の注入位置依存性を確認してください。",
    "ion_missing":"入射種の一部が時間内に到着しなかったため、混合分布を出力できません。",
    "ion_species_omitted":"ウェハ入射イオン束の一部が軌道追跡の対象外種のため、混合エネルギー・角度分布とイオン熱流束の出力を停止しました。metadata['ion_transport'] を確認してください。",
    "continuation_incomplete":"自動継続が要求された圧力または格子サイズに到達する前に中断した中間解です。metadata['auto_continuation'] の要求条件と到達条件を確認してください。",
    "ion_mix":"イオンの窒素関連衝突には一定断面積を使用し、異種間電荷移行を軌道追跡に含めていません。",
    "lossless_cavity":"固有値解析ではPEC壁を仮定し、導電率と誘電損失を無視しています。",
    "eigen_convergence":"固有値が未収束です。探索周波数を変更してください。",
    "charge_residual":"電流連続・Poisson・イオン輸送方程式のいずれかに1%を超える局所残差があります。",
    "em_balance":"電磁場の電力収支誤差が 0.5% を超えています。",
    "witness_unavailable":"最終電子衝突モーメントの直接照合は未実施です。",
    "rate_cache_accuracy":"電子輸送モーメントの直接照合または再構築精度が基準外です。",
    "rate_grid":"局所ガス状態が反応係数表の範囲外です。端点値を使用しました。rate_grid_outside と温度・組成・解離率の設定を確認してください。",
    "mode_conversion":"戻り電力に別の伝搬モードが含まれます。次数別の電力と遮断周波数を確認してください。",
    "port_non_tem":"ポートに高次モード成分があります。給電路を延長して再評価してください。",
    "nonlocal":"電子の平均自由行程またはエネルギー緩和長がギャップの10%を超えています。非局所輸送を要検証。",
    "thick_sheath":"推定シース幅がギャップの10%を超えています。バルク近似の適用性を要検証。",
    "sheath_collapse":"RF周期中にシース崩壊が発生しました。低電圧で線形化したモデルを使用しています。",
    "rf_time_resolution":"RF回路の収支誤差が1%を超えています。RF位相分割を増やしてください。",
    "reservoir_limited":"中性基底種の枯渇で密度制限が働きました。希薄近似の適用範囲外です。",
    "ar_newton_fallback":"純 Ar の大域 Newton 法で目標残差に到達せず、最後に受理した状態から通常反復に戻りました。",
    "not_converged":"反復上限に到達しました。残差履歴を確認し、緩和係数や初期密度を調整してください。",
    "dc_lfa":"DC局所電界近似です。電子エネルギー分布は局所電界で決め、陽イオンを1種に集約します。中性ガスは等温です。",
    "weak_ionization":"弱電離近似が破綻したため解析を停止しました。結果は無効です。",
    "dc_floor":"弱電界でのDC移動度・拡散係数に下限換算電界を適用しました。係数依存性を要検証。",
    "dc_range":"電離源の1%以上で係数の適用範囲を超えています。外挿またはテーブル端点を使用しました。",
    "dc_step":"DCの陰的積分が進みません。陰極近傍の要素寸法、電圧、直列抵抗を確認してください。",
    "unpowered":"主電源とバイアスの入力がゼロのため定常放電はありません。",
    "open_load":"消炎状態ではコイルへの実電力指定を適用できません。無励振の結果です。",
    "extinction":"維持可能な電離源がなく、消炎判定となりました。",
    "ionization_range":"局所電離度が衝突テーブルの上限 0.003 を超え、端点値を使用しました。",
    "rf_ion_time":"イオンのシース通過時間がRF周期より短く、周期平均の運動量近似に注意が必要です。",
    "sheath_displaced":"ウェハシースを電子欠乏層と仮定しました。端での横方向の束と層内の体積反応は含みません。",
    "sheath_iteration":"シース端位置が未収束です。厚さとギャップ、各反復の状態を確認してください。",
    "rf_harmonics":"RF電源電圧の未解像の高調波成分が3%を超えています。高調波次数と位相分割を増やしてください。",
    "electron_floor_residual":"電子温度の下限にある節点だけで局所エネルギー残差の許容値に達しています。符号付きの不足電力、回転損失、加熱と輸送の内訳を確認してください。",
    "rotation_uniform_grid":"可逆回転の低温側の交換量は一様エネルギー格子の分割幅に敏感です。低エネルギーを細分化した格子でも比較してください。",
    "rotation_restart":"RF 連成の停滞後に同じ初期条件から Anderson 履歴を短くして再計算しました。物理設定と総反復上限は同じです。",
    "coupling_restart":"RF 連成の残差が大きいため、緩和係数を変えて同じ初期状態から再計算しました。物理設定と総反復上限は同じです。",
    "rate_range":"電子温度が反応係数テーブルを外れ、端点値を使用しました。",
    "wave_nonlinear":"高周波の電子密度変動が局所密度の20%を超える箇所があります。線形応答近似を確認してください。",
    "wave_pressure":"波動に電子圧力の線形応答を含めました。プラズマ境界で高周波電子電流の法線成分をゼロとする流体近似です。",
    "kinetic_pressure":"一様なMaxwell分布の縦応答を有理関数で近似しています。位相混合は線形近似で、壁での電子反射や非線形捕捉は含みません。",
    "wave_budget":"電磁場の局所細分化が節点上限に達しました。max_nodes を増やして格子依存性を確認してください。",
    "longitudinal_resolution":"縦波の波長を10分割できないセルが全吸収の1%超を占めます。非線形連成時は基本波と再配分後の両方を確認し、臨界密度層の両側を細分化してください。",
    "broadening":"指定した実効衝突周波数の増分をマイクロ波吸収に使用しました。",
    "sealed":"入口または出口がないため流量を適用できません。",
    "mesh_transmissibility":"負の拡散係数が生じる辺を除外しました。メッシュを改善してください。",
    "flow_inertia":"流れの慣性が無視できない可能性があります。Stokes近似を要確認。",
    "outside_range":"主要な検討範囲から外れています。",
    "thin_window":"誘電体窓が粗いメッシュです。窓の近傍を細分化してください。",
    "low_pressure":"低圧で局所的な流体近似の精度が低下する可能性があります。",
    "rf_planar":"平行平板の1次元・周期分解流体です。Ar直接電離と一定ガス温度を仮定し、径方向の均一性は評価できません。",
    "rf_becker":"300 Kの純Ar向け公開係数表を使用。イオンの移動度と壁面の離散化は参照論文と異なります。",
    "rf_regularization":"希薄部の輸送係数の補間、エネルギー拡散の追加または絶対許容誤差を使用。係数を下げて結果の感度を確認してください。",
    "rf_time_refined":"Newton 反復の失敗時に時間刻みを分割しました。波形と周期平均は元の出力刻みの値です。",
    "rf_background":"設定された背景対生成を含みます。生成率に占める割合と感度を確認してください。",
    "rf_periodic":"RF周期の始点・終点または粒子収支が許容値を超えています。周期数を増やしてください。",
    "rf_eedf_clipped":"RF周期中に平均エネルギーが係数表を外れました。表の端の値を使った区間を含みます。",
    "rf_conservation":"電荷・粒子・エネルギー収支のいずれかが1%を超えています。位相分割と収束を確認してください。",
    "high_incident_power":"正味・吸収電力を保つのに指定の10倍を超える入射電力が必要です。反射と整合条件を確認してください。",
    "strong_matching":"給電部の循環電力が入射の10倍を超えています。理想整合器の仮定を確認してください。",
    "geometry_approximation":"方位方向の離散構造は環状に等価化されます。",
    "scalar_amg_fallback":"浮遊境界があるため直接法を使用しました。",
    "overlap":"シース幅が放電空間を超えています。この電圧予測は適用範囲外です。",
    "powered_ring":"周辺リングはウェハと面一の同電位導体として電極に含めています。リングの絶縁膜、隙間、段差と端部でのイオン軌道の曲がりはモデル外です。",
    "high_frequency_ccp":"バイアスに対する集中定数近似を要確認。",
    "synthetic_plasma":"合成断面積・縮約機構を含む数値検証用の解です。設計・実験予測には使用できません。",
    "r1_extrapolation":"R1 の温度・圧力が出典条件から外れています。",
    "higher_silane_outflow":"ジシラン流出または未解像の高次シラン反応が有意です。",
    "feed_flux_mismatch":"入口の実元素流束が公称供給と一致しません。",
    "utilization_bound_unresolved":"シリコン利用率と上下限との差が数値分解能以下です。",
    "silicon_budget":"定常シリコン利用率を認証できません。",
    "inlet_backflow":"入口から流体が逆流しています。",
    "outlet_backflow":"圧力出口で逆流が発生しました。",
    "surface_nonunique":"サイト方程式が特異です。被覆率の履歴依存性を確認してください。",
    "knudsen_transition":"中性ガスが遷移流域に入っています。",
    "knudsen_invalid":"連続体近似または局所勾配の評価範囲外です。",
    "knudsen_slip":"すべり境界条件への感度を確認してください。",
    "underresolved":"局所スケールに対してメッシュが粗い可能性があります。細分化で収束性を確認してください。"
}

# Eligibility is for numerical screening. Applicability, mesh, branch and
# experimental evidence remain independent, and are never inferred from exit 0.
WARNING_GROUPS = {
    "numerical_invalid": frozenset("""
        feed_flux_mismatch silicon_budget inlet_backflow outlet_backflow surface_nonunique
        not_converged inverse_sheath post_finish_check_failed mesh_unconverged power_ledger em_balance
        charge_residual rate_range rate_grid rate_cache_accuracy witness_unavailable ionization_range mesh_transmissibility
        mixture_limited thermal_limited reservoir_limited overlap rf_periodic rf_time_resolution
        weak_ionization hybrid_invalid hybrid_iteration ion_missing longitudinal_resolution
        wave_nonlinear wave_budget sheath_iteration eigen_convergence dc_range dc_step
        pic_periodic pic_resolution pic_energy_balance rf_conservation rf_eedf_clipped
        mcc_empty mcc_truncation mcc_dc_step mcc_timestep rf_profile
        ion_species_omitted continuation_incomplete electron_floor_residual nonlinear_incomplete pulse_timestep potential_limit
    """.split()),
    "model_applicability": frozenset("""
        utilization_bound_unresolved r1_extrapolation higher_silane_outflow
        knudsen_transition knudsen_invalid knudsen_slip
        nonlocal thick_sheath low_pressure flow_inertia resonance_thin transit_kick helium_oxygen helium_nitrogen hydrogen_transport hydrogen_excitation
        synthetic_plasma silane_swp electronegative_edge oxygen_transport strong_matching powered_ring sheath_displaced cold_eedf high_frequency_ccp
        underresolved vibration_thermal vibration_tail vibration_reconstruction hybrid_clipped mcc_power mcc_noise nonlinear_swp maxwell_harmonics pulse_envelope pulse_not_periodic arn_sensitivity argon_dimer
        mcc_recovery mcc_sparse mcc_transient ion_sampling ion_return ion_mix port_non_tem
        sheath_collapse dc_floor rf_ion_time rf_harmonics broadening sealed outside_range
        thin_window rf_regularization rf_background high_incident_power rotation_uniform_grid
    """.split()),
    "advisory": frozenset("""
        geometry_approximation scalar_amg_fallback pic_planar rf_planar lossless_cavity
        mcc_frozen mode_conversion dc_lfa unpowered open_load extinction wave_pressure
        kinetic_pressure rf_becker rf_time_refined rotation_restart coupling_restart ar_newton_fallback
    """.split()),
}
WARNING_CATEGORY = {code: group for group, codes in WARNING_GROUPS.items() for code in codes}
if set(WARNING_CATEGORY) != set(WARNINGS) or sum(map(len, WARNING_GROUPS.values())) != len(WARNINGS):
    raise RuntimeError("Each warning must have exactly one classification")


def warning_category(code):
    # Unrecognized diagnostics require review before ranking.
    return WARNING_CATEGORY.get(code, "numerical_invalid")


BALANCE_LIMITS = dict(em_error=.005, rf_charge_error=1.e-5, worst_power_error=.01,
    energy_error=.01, gas_energy_error=.01, rf_balance_error=.01, particle_error=.01,
    N_balance_error=.01, element_error=.01, element_local_error=.01, vibration_error=.01,
    poisson_error=.01, current_divergence=.01, ion_local_error=.01, arn_balance_error=.01)
BALANCE_WARNINGS = {"em_balance","charge_residual","power_ledger","rf_time_resolution",
                    "rf_conservation","pic_energy_balance"}


NON_DISCHARGE_MODES = frozenset(("electrostatic", "conduction", "magnetic", "microwave", "edge",
                                 "cavity_tm", "cavity_te", "surface_mode"))
# chemistry["origin"] -> provenance data_source
DATA_ORIGINS = {"bundled_literature": "verified_literature", "user_registered": "user_supplied",
                "mixed_literature": "external_pinned",
                "synthetic": "synthetic_demo", "not_applicable": "not_applicable"}


def _provenance(metadata, mode):
    chemistry = metadata.get("chemistry") or {}
    if not isinstance(chemistry, dict):
        chemistry = {}
    physics = metadata.get("physics_provenance") or {}
    source = None
    if physics:
        from .physics_db import data_source
        source = data_source(physics)
    if metadata.get("data_fidelity") in ("synthetic", "hybrid_unvalidated"):
        source = "synthetic_demo"
    elif not source:
        origin = chemistry.get("origin")
        source = DATA_ORIGINS.get(origin, origin if origin in DATA_ORIGINS.values() else None)
    if not source and metadata.get("collision_dataset_id"):
        source = "user_supplied"
    if not source:
        source = "not_applicable" if mode in NON_DISCHARGE_MODES else "unknown"
    ids = [d.get("key") for d in physics.get("effective_datasets", [])]
    ids.extend([chemistry.get("id"), chemistry.get("dataset_id"), metadata.get("collision_dataset_id"),
                (metadata.get("collision_library") or {}).get("dataset_id")])
    datasets = sorted({v for v in ids if isinstance(v, str) and v and "/" not in v and "\\" not in v and ":" not in v})
    return dict(data_source=source, datasets=datasets,
                experimentally_validated=source != "synthetic_demo" and metadata.get("experimentally_validated") is True)


def assessment(convergence, warnings, stats, metadata, mode=None):
    codes = {w["code"] if isinstance(w, dict) else w for w in warnings}
    codes.update(k for k in ("thermal_limited", "mixture_limited", "reservoir_limited",
                             "post_finish_check_failed") if stats.get(k))
    if any(stats.get(k, 1) != 1 for k in ("rf_exact_at_exit", "bias_field_exact",
                                         "energy_exact_at_exit", "transport_exact_at_exit")):
        codes.add("post_finish_check_failed")
    residuals = {k: float(stats[k]) for k in BALANCE_LIMITS if stats.get(k) is not None}
    failed = {k for k, value in residuals.items() if abs(value) > BALANCE_LIMITS[k]}
    failed.update(codes & BALANCE_WARNINGS)
    checked = bool(residuals)
    for key in ("r1_audit", "oxygen_audit", "pecvd_audit"):
        audit = metadata.get(key) or {}
        residuals.update(audit.get("residuals", {}))
        failed.update(audit.get("failed", []))
        codes.update(audit.get("warnings", []))
        if audit.get("passed") is False and not audit.get("failed"):
            failed.add(key)
        checked |= bool(audit.get("checks") or audit.get("residuals"))
    pulse = metadata.get("pulse") or {}
    timestep = pulse.get("timestep_verified")
    if timestep is False or "pulse_timestep" in codes:
        timestep = False
        codes.add("pulse_timestep")
    mesh = convergence.get("mesh_converged")
    if mesh is None:
        mesh = metadata.get("mesh_converged")
    if mesh is False:
        codes.add("mesh_unconverged")
    if convergence.get("sheath_domain_converged") is False:
        codes.add("sheath_iteration")
    def status(value):
        return "unchecked" if value is None else "passed" if value else "failed"
    branch = ("multiple" if metadata.get("multiple_solutions") is True else
              "unique" if metadata.get("branch_checked") is True else "unchecked")
    return dict(
        converged=bool(convergence["converged"]),
        balances=dict(passed=False if failed else True if checked else None,
                      failed=sorted(failed), residuals=residuals),
        warnings={group: sorted(k for k in codes if warning_category(k) == group) for group in WARNING_GROUPS},
        verification=dict(mesh=status(mesh), timestep=status(timestep), branch=branch),
        provenance=_provenance(metadata, mode),
    )


def balances_passed(assess) -> bool:
    return assess["balances"]["passed"] is not False


def numerically_acceptable(assess) -> bool:
    return bool(assess["converged"] and assess["balances"]["passed"] is not False
                and "post_finish_check_failed" not in assess["warnings"]["numerical_invalid"])


def usable_for_step(result) -> bool:
    assess = result.assessment
    return (assess["converged"] and assess["balances"]["passed"] is True
            and not result.convergence.get("extinct") and not result.convergence.get("unpowered")
            and not assess["warnings"]["numerical_invalid"])


def update_metadata(path, updates, study=None):
    """Merge finalized metadata into a stored result file without touching
    its arrays. The stored summary (and with it the assessment) is rebuilt,
    so Result.load and every export see the same flags. The file is replaced
    atomically from a temporary sibling."""
    import shutil
    import h5py
    path = Path(path)
    tmp = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    shutil.copyfile(path, tmp)
    try:
        with h5py.File(tmp, "r+") as h:
            if h.attrs.get("version") != RESULT_VERSION:
                raise ValueError("Unsupported result version")
            summary = json.loads(h.attrs["summary"])
            meta = dict(summary.get("metadata") or {})
            meta.update(updates)
            if study:
                meta["study"] = dict(meta.get("study") or {}) | study
            summary["metadata"] = meta
            summary["assessment"] = assessment(summary["convergence"], summary.get("warnings", []),
                                               summary.get("stats", {}), meta, summary.get("mode"))
            h.attrs["summary"] = json.dumps(summary, ensure_ascii=False)
        for retry in range(40):
            try:
                os.replace(tmp, path)
                break
            except PermissionError:
                if retry == 39:
                    raise
                import time
                time.sleep(.005 * (retry + 1))
    finally:
        if tmp.exists():
            tmp.unlink()
    return summary

def _surface_weights(x):
    """Area of each radial P1 basis function on the surface."""
    h=np.diff(x)
    if len(x)<2 or any(h<=0.):raise ValueError("Expected an ordered nonzero radial interval")
    a=np.zeros_like(x)
    a[:-1]+=np.pi*h*(2.*x[:-1]+x[1:])/3.
    a[1:]+=np.pi*h*(2.*x[1:]+x[:-1])/3.
    return a


def _split_ring(result):
    """Keep a common interface sample with separate half-face areas.

    The RF circuit sees the whole powered area. Only r <= wafer_radius
    contributes to wafer uniformity and ion sampling weights.
    """
    s=result.series
    g=result.model.geometry
    if not g.powered_ring_width or "r" not in s or "ring_r" in s:return
    order=np.argsort(s["r"])
    r=s["r"][order]
    if abs(r[-1]-g.powered_radius)>1.e-9 or r[0]>1.e-9:
        raise ValueError("The powered ring requires a connected planar driven surface")
    inside=r<=g.wafer_radius+1.e-10
    outside=r>=g.wafer_radius-1.e-10
    if np.count_nonzero(inside & outside)!=1:
        raise ValueError("Include a mesh vertex at the wafer-ring junction")
    wafer_weight=_surface_weights(r[inside])
    ring_weight=_surface_weights(r[outside])
    total=_surface_weights(r)
    if not np.allclose(total,s["area"][order],rtol=1.e-6,atol=1.e-13):
        raise ValueError("Inconsistent powered surface weights")
    for key in list(s):
        if key=="area" or not (key in ("r","N_recombined") or key.endswith("_flux")):continue
        array=s[key][order]
        s[key]=array[inside]
        s["ring_"+key]=array[outside]
    s["area"]=wafer_weight
    s["ring_area"]=ring_weight
    s["electrode_area"]=total
    s["electrode_r"]=r
    result.stats.update(wafer_area=float(wafer_weight.sum()),ring_area=float(ring_weight.sum()),
                        powered_area=float(total.sum()))
    if "ion_flux" in s:
        wafer=float(s["ion_flux"]@wafer_weight)
        ring=float(s["ring_ion_flux"]@ring_weight)
        result.stats.update(ring_ions_s=ring,wafer_ions_s=wafer,ring_ion_fraction=ring/max(1.e-30,wafer+ring))
    result.metadata["powered_ring"]=dict(width_m=g.powered_ring_width,
        model="Flush equipotential conductor sharing the wafer surface physics and RF terminal")
    if "powered_ring" not in result.warnings:result.warnings.append("powered_ring")

# Particle flux per square metre per second. Below one arrival on a
# square metre in one second a relative uniformity is not actionable.
FLUX_ABS=1.0

def gauss_uniformity(r,area,values,edge,floor=False):
    """Use physical Gauss weights; only re-integrate the cut facet."""
    if not math.isfinite(edge) or edge<0:raise ValueError("Invalid edge exclusion")
    if not (len(r)==len(area)==len(values)):raise ValueError("Inconsistent Gauss trace")
    order=np.argsort(r,kind="stable")
    r=np.asarray(r,dtype=float)[order];w0=np.asarray(area,dtype=float)[order];u0=np.asarray(values,dtype=float)[order]
    if not len(r) or len(r)%2:raise ValueError("Wafer trace requires two Gauss points per facet")
    if np.any(np.diff(r)<=0) or np.any(w0<=0):raise ValueError("Invalid wafer quadrature")
    ends=[(.5*(a+b),.5*math.sqrt(3.)*abs(a-b)) for a,b in r.reshape(-1,2)]
    stop=max(c+h for c,h in ends)-edge
    if stop<=0:raise ValueError("Edge exclusion exceeds wafer radius")
    weights=[];samples=[]
    for f,(c,h) in enumerate(ends):
        if c-h>=stop:continue
        t=r[2*f:2*f+2];u=u0[2*f:2*f+2]
        if edge==0 or c+h<=stop:
            weights.extend(w0[2*f:2*f+2]);samples.extend(u)
        else:
            a=c-h;half=.5*(stop-a)
            x=a+half*(1.+np.array([-1.,1.])/math.sqrt(3.))
            weights.extend(2*math.pi*x*half)
            samples.extend(u[0]+(u[1]-u[0])*(x-t[0])/(t[1]-t[0]))
    w=np.array(weights);v=np.array(samples)
    peak=float(np.max(np.abs(v)))
    unit=v/peak if peak else v
    avg=float(w@unit/w.sum());std=float(np.sqrt(w@(unit-avg)**2/w.sum()))
    tiny=bool(floor and float(np.max(np.abs(u0)))<FLUX_ABS)
    lo,hi=float(v.min()),float(v.max())
    return dict(mean=avg*peak,minimum=lo,maximum=hi,std=std*peak,cv=std/abs(avg) if not tiny and avg else None,
                underflow=tiny,nonuniformity=(hi-lo)/(hi+lo) if hi+lo else None,integral=float(w@v),
                area_m2=float(w.sum()),edge_exclusion_m=edge)


class Wafer:
    def __init__(self,series,edge,*,discretization="nodal_p1"):
        if discretization not in ("nodal_p1","boundary_gauss_quadrature"):
            raise ValueError("Unknown wafer discretization")
        self.discretization=discretization
        self.edge=edge
        ids=np.argsort(series.get("r",[]))
        self.data={k:v[ids] for k,v in series.items() if not k.startswith("ring_") and (k.endswith("_flux") or k in ("r","area","N_recombined"))}
        if discretization=="boundary_gauss_quadrature":
            for k in ("deposition_rate","Si_atoms_m2_s","a_Si_H_rate","H_film_atoms_m2_s","theta_H_ads","theta_vacant"):
                if k in series:self.data[k]=series[k][ids]
    def __getitem__(self,name):return self.data[name]
    def uniformity(self,name="ion_flux",edge_exclusion=None):
        """Annular quadrature of a piecewise-linear radial trace. Fractions, not percent."""
        if name not in self.data:raise ValueError(f"No wafer series: {name}")
        x=self.data["r"];y=self.data[name]
        edge=self.edge if edge_exclusion is None else edge_exclusion
        if self.discretization=="boundary_gauss_quadrature":
            return gauss_uniformity(x,self.data["area"],y,edge,name.endswith(("_flux","_m2_s")))
        stop=x[-1]-edge
        if edge<0 or stop<=x[0]:raise ValueError("Invalid edge exclusion")
        if np.any(np.diff(x)<=0):raise ValueError("Wafer must be a single-valued radial curve")
        r=np.r_[x[x<stop],stop]
        # Two-point Gauss quadrature is exact through r*f(r)^2 on each segment.
        half=np.diff(r)/2
        mid=r[:-1]+half
        sample=np.concatenate((mid-half/np.sqrt(3),mid+half/np.sqrt(3)))
        w=2*np.pi*sample*np.tile(half,2)
        yq=np.interp(sample,x,y)
        f=np.interp(r,x,y);ymin=float(f.min());ymax=float(f.max())
        scale=max(abs(ymin),abs(ymax))
        unit=yq/scale if scale else yq
        center=float(np.average(unit,weights=w))
        mean=float(np.average(yq,weights=w))
        std=scale*math.sqrt(float(np.average((unit-center)**2,weights=w)))
        # Determine the physical floor on the full trace. Changing the
        # reporting edge must not toggle the classification of a species.
        tiny=name.endswith("_flux") and (float(np.max(np.abs(y)))<FLUX_ABS or scale==0.)
        return dict(mean=mean,minimum=ymin,maximum=ymax,std=std,cv=std/abs(mean) if mean and not tiny else None,
                    underflow=bool(tiny),
                    nonuniformity=(ymax-ymin)/(ymax+ymin) if ymax+ymin else None,
                    integral=float(yq@w),edge_exclusion_m=edge)
    def summary(self,edge_exclusion=None):
        if self.discretization=="boundary_gauss_quadrature":
            # Keep the nodal summary contract: the common area is already
            # in wafer_deposition and remains available on uniformity().
            return {k:{metric:value for metric,value in self.uniformity(k,edge_exclusion).items()
                       if metric!="area_m2"} for k in self.data if k not in ("area","r")}
        return {k:self.uniformity(k,edge_exclusion=edge_exclusion) for k in self.data if k.endswith("_flux") or k=="N_recombined"}

class Result:
    def provenance(self,db=None):
        from .physics_db import provenance_report
        return provenance_report(self,db=db)

    def export_citations(self,fmt="markdown",db=None):
        from .physics_db import export_citations
        return export_citations(self,fmt,db=db)

    def __init__(self,model,mesh,raw,metadata=None):
        self._verification_pending=False
        self.model=model;self.mesh=mesh
        self.nodes=raw["nodes"];self.cells=raw["cells"];self.series=raw["series"];self.stats=raw["stats"]
        self.warnings=list(dict.fromkeys(raw["warnings"]))
        self.metadata=metadata or {}
        self.surface=raw.get("surface",{})
        for block in (self.nodes,self.cells,self.series,self.surface,self.stats):
            for key,value in block.items():
                if not np.isfinite(value).all():
                    exc=FloatingPointError(f"Non-finite result: {key}")
                    if "O2" in model.parameters.gas:
                        # No non-finite fields may be serialized or used as a seed.
                        self.stats.update(converged=0.,post_finish_check_failed=1.)
                        self.stats["post_finish_failed_"+key]=1.
                        exc.diagnostics={k:v for k,v in self.stats.items() if k.startswith("post_finish_")}
                    raise exc
        _split_ring(self)
        if "SiH4" in model.parameters.gas and "patch" in self.surface:
            mask=self.surface["patch"]==2
            self.metadata["wafer_discretization"]="boundary_gauss_quadrature"
            self.wafer=Wafer({k:v[mask] for k,v in self.surface.items() if k in self.series},
                             model.parameters.edge_exclusion,discretization="boundary_gauss_quadrature")
        else:
            self.wafer=Wafer(self.series,model.parameters.edge_exclusion)
        self.ring=Wafer({k[5:]:v for k,v in self.series.items() if k.startswith("ring_")},0.)
        if self.ring.data:
            # Both surfaces have the same, state-independent probability of
            # loss per arrival, including the series diffusion resistance.
            for key in list(self.stats):
                if not key.endswith("_wafer_loss_s"):continue
                name=key.removesuffix("_wafer_loss_s")
                wall=name+"_powered_loss_s"
                flux=name+"_flux"
                if wall in self.stats or flux not in self.ring.data:continue
                total=self.stats[wall]=self.stats[key]
                a=self.wafer["area"]@self.wafer[flux]
                b=self.ring["area"]@self.ring[flux]
                self.stats[key]=float(total*a/(a+b)) if a+b else 0.
                self.stats[name+"_ring_loss_s"]=total-self.stats[key]
    @property
    def convergence(self):
        s=self.stats
        fluid=bool(s.get("solver_converged",s.get("converged",True)))
        sheath=bool(s["sheath_domain_converged"]) if "sheath_domain_converged" in s else None
        return dict(converged=bool(fluid and s.get("hybrid_converged",True) and (sheath is not False)),
                    sheath_domain_converged=sheath,
                    mesh_converged=bool(s["mesh_converged"]) if "mesh_converged" in s else None,
                    fluid_converged=fluid,hybrid_error=s.get("hybrid_error"),extinct=bool(s.get("extinct")),unpowered=bool(s.get("unpowered")),
                    iterations=int(s.get("iterations",1)),residual=s.get("residual",s.get("linear_residual",0)))
    @property
    def power_balance(self):
        return {k:self.stats[k] for k in ("power_setpoint","incident","net_power","reflected","transmitted","absorbed","dielectric_loss","conductor_loss","em_error",
                "generator_net_power","coil_terminal_power","field_drive_power","coil_current_rms","coil_loss","matching_loss","wall_loss","volume_conductor_loss","terminal_power","ballast_power","supply_power","ion_power","bias_power","bias_bulk","bias_external_loss","bias_secondary","bias_to_electrons","bias_to_ions","bias_stochastic","rf_balance_error","rf_harmonic_error","electron_input","electron_volume_loss",
                "electron_wall_loss","energy_error","combined_energy_error","combined_energy_residual_W","worst_power_error") if k in self.stats}
    @property
    def power_ledger(self):
        from .power import ledger
        return ledger(self.stats) if self.model.parameters.mode in ("swp","icp","ccp") else {}
    @property
    def assessment(self):
        return assessment(self.convergence, self.warnings, self.stats, self.metadata, self.model.parameters.mode)

    @property
    def electron_energy(self):
        """Final absolute imbalance and contribution from temperature-limited nodes."""
        from .rotation import energy_diagnostics
        return energy_diagnostics(self.stats)

    def summary(self):
        return dict(assessment=self.assessment,
                    electron_energy=self.electron_energy,
                    name=self.model.name,mode=self.model.parameters.mode,stats=self.stats,
                    convergence=self.convergence,power_balance=self.power_balance,power_ledger=self.power_ledger,wafer=self.wafer.summary(),wafer_full=self.wafer.summary(0.),
                    ring=self.ring.summary(),warnings=[dict(code=w,category=warning_category(w),message=WARNINGS.get(w,w)) for w in self.warnings],
                    mesh=self.mesh.quality,metadata=self.metadata,
                    fields={k:{name:field_metadata.units(name) for name in v} for k,v in [("nodes",self.nodes),("cells",self.cells),
                            *([("surface",self.surface)] if self.surface else [])]})
    def as_dict(self,include=None):
        return self.summary()|{"mesh":self.mesh.json(),"project":self.model.model_dump(mode="json"),
            "series":{k:v.tolist() for k,v in self.series.items()}}|(
            {"surface":{k:v.tolist() for k,v in self.surface.items()}} if self.surface else {})|{k:{name:v.tolist() for name,v in a.items()
            if include is None or name in include} for k,a in (("nodes",self.nodes),("cells",self.cells))}
    def solution_id(self):
        """Content identifier of the model, mesh and calculated fields.

        Excludes timing and iteration histories. HDF5 round trips preserve
        this ID. It identifies stored data, not a proof of uniqueness.
        """
        import hashlib
        digest=hashlib.sha256()
        digest.update(self.model.frozen_kinetics().model_dump_json().encode())
        digest.update(self.mesh.digest.encode("ascii"))
        for group in [self.nodes,self.cells,self.series,self.surface]:
            for name,data in sorted(group.items()):
                if name.startswith("history_"):continue
                digest.update(name.encode()+bytes(1))
                digest.update(np.ascontiguousarray(data,dtype="<f8").view("u1"))
        return digest.hexdigest()

    def origin(self):
        p=self.model.parameters
        return dict(solution_id=self.metadata.get("solution_id") or self.solution_id(),
                    mesh=self.mesh.digest,mode=p.mode,inner_power_fraction=p.inner_power_fraction,
                    pressure_pa=p.pressure,frequency_hz=p.microwave_frequency,
                    incident_w=self.stats.get("incident"),absorbed_w=self.stats.get("absorbed"),
                    dc_bias_v=self.stats.get("dc_bias"),ne_m3=self.stats.get("ne_avg"))

    def initial_state(self,mesh=None,*,new_height=None):
        """Return gas-local arrays for a continuation solve on the same domain."""
        if self._verification_pending:
            self.verify()
        if (not self.convergence["converged"] or self.stats.get("post_finish_check_failed")
                or self.convergence["mesh_converged"] is False or self.convergence["sheath_domain_converged"] is False
                or self.model.parameters.mode not in ("swp","icp","ccp")):
            raise ValueError("A converged RF or microwave discharge is required")
        cols={k:k for k in ("Ar_plus","N2_plus","N_plus","Te","Tg","N","Ar_meta","N2_A")}
        if "SiH4" in self.model.parameters.gas:
            from .silane import SpeciesLayout
            layout=SpeciesLayout()
            cols={k:k for k in (*layout.fields,"potential","Te","Tg",*(f"Y{i}" for i in layout.neutral))}
        if "O2" in self.model.parameters.gas:
            noble="He" if "He" in self.model.parameters.gas else "Ar"
            cols={k:k for k in ("ne","potential","Te","Tg",noble+"_plus","O2_plus","O_plus","O_minus",
                                 "O",noble+"_meta","O2_a","O_D","O2_equivalent")}
        elif "H2" in self.model.parameters.gas:
            from .hydrogen import names
            gas=names(self.model.parameters)
            cols={k:k for k in (*gas[:7],*gas[9:],"potential","Te","Tg","H2_equivalent")}
        elif "He" in self.model.parameters.gas:
            cols={k:k for k in ("ne","potential","Te","Tg","He_plus","N2_plus","N_plus","He2_plus",
                                 "N","He_meta","N2_A","N2_B","N2_equivalent")}
        if "vibration_energy" in self.nodes:cols["vibration_energy"]="vibration_energy"
        cols.update({k:k for k in ("N4_plus","N3_plus","ArN_plus","ArN2_plus","Ar2_plus") if k in self.nodes and "SiH4" not in self.model.parameters.gas
                     and "O2" not in self.model.parameters.gas})
        if "vibration_energy_hi" in self.nodes:cols["vibration_energy_hi"]="vibration_energy_hi"
        if "N2_equivalent" in self.nodes:cols["N2_equivalent"]="N2_equivalent"
        cols.update({x.name:x.name for x in self.model.mechanism.states if x.name in self.nodes})
        if "space_charge" in self.nodes:
            cols.update(electron="ne",phi_bulk="potential")
        if mesh is None or mesh.digest==self.mesh.digest:
            gas=self.mesh.kernel.gas_nodes
            return {k:self.nodes[name][gas] for k,name in cols.items()}
        new=mesh.points[mesh.kernel.gas_nodes].copy()
        if new_height is not None and new_height!=self.model.geometry.sheath_height:
            g=self.model.geometry
            old=g.sheath_height
            # Put the new boundary at the old boundary during interpolation.
            on=new[:,0]<=g.powered_radius+1.e-10
            mask=on&(new[:,1]>=new_height-1.e-10)
            new[mask,1]=old+(new[mask,1]-new_height)*(g.gap-old)/(g.gap-new_height)
            if new_height>0:
                skirt=on&~mask&(new[:,1]>=0.)
                new[skirt,1]*=old/new_height
        data=self.sample(new,["nodes."+k for k in cols.values()],material=0)
        if np.any(data["cell"]<0):
            raise ValueError("Continuation mesh extends outside old gas region")
        return {k:data["nodes."+name] for k,name in cols.items()}

    def recover_electric(self):
        """Tangentially conforming TM reconstruction for electron trajectories.

        Applies in the gas. Use direct phasor amplitudes per sqrt W at the
        centroid plus turn * (-(z-z_c),r-r_c) in each element.
        """
        if self.model.parameters.mode not in ("swp","microwave") or "Hphi_inner_re" not in self.nodes:
            raise ValueError("Expected TM fields")
        if "wave_marks" in self.series:
            raise ValueError("Call wave_solution() first to restore the field mesh")
        node={k:v for k,v in self.nodes.items() if k.startswith("Hphi_")}
        cell={k:v for k,v in self.cells.items() if k.startswith(("Er_","Ez_"))}
        return self.mesh.kernel.recover_tm(self.model.native(),node,cell)

    def electron_mcc(self,**options):
        from .kinetics import run
        if any(not k.startswith("electron_") and k!="random_seed" for k in options):
            raise ValueError("Use electron transport controls or random_seed")
        return run(self,**options)

    def screen_launchers(self,additional=(),*,progress=None,**options):
        """Optimize coaxial geometry at equal, independent incident powers.

        Significant changes in absorption require a new coupled solution.
        additional holds other SWP results at the same frequency and with
        the same gas domain. Lengths in LauncherOptions use mm.
        """
        from .launcher import LauncherStudy,search
        return search(LauncherStudy(model=self.model,**options),[self,*additional],progress)

    def edge_sheath(self,*,progress=None,**options):
        """Resolve a frozen RF edge sheath and trace ions. See EdgeStudy for options."""
        from .edge import EdgeStudy,solve
        return solve(self,EdgeStudy(**options),progress)

    def ion_impacts(self,**options):
        from .ions import impacts
        return impacts(self,**options)

    def sample(self,coords,fields=None,material=None):
        """Piecewise affine nodal fields and cell constants on the simulation mesh.

        Returns an array per field. Missing points are NaN with cell=-1.
        A name shared by node and cell fields selects the cell value unless
        prefixed by nodes. (e.g. nodes.q_mw).
        """
        coords=np.asarray(coords,dtype=float)
        elements,w=self.mesh.locate(coords,material)
        good=elements>=0
        out={"r":coords[:,0],"z":coords[:,1],"cell":elements}
        for key in fields or tuple(dict.fromkeys((*self.nodes,*self.cells))):
            name=key.removeprefix("cells.").removeprefix("nodes.")
            y=np.full(len(coords),np.nan)
            if name in self.cells and not key.startswith("nodes."):
                y[good]=self.cells[name][elements[good]]
            elif name in self.nodes and not key.startswith("cells."):
                values=self.nodes[name][self.mesh.triangles[elements[good]]]
                y[good]=(w[good]*values).sum(axis=1)
            else:raise ValueError("Unknown result field "+key)
            out[key]=y
        return out

    def line(self,start,end,fields=None,count=201,material=None):
        if not 2<=count<=100000:raise ValueError("Choose 2–100000 line points")
        points=np.linspace(start,end,count)
        out=self.sample(points,fields,material)
        out["distance"]=np.linalg.norm(points-points[0],axis=1)
        return out

    def vibration_tail(self, node=None, *, radius_m=.05):
        """Compare the two-moment reconstruction to conditional upper-level kinetics."""
        from .vibration_tail import diagnose
        return diagnose(self, node, radius_m=radius_m)

    def screen_arn(self, rates=None, *, fields=False):
        """Screen additional Ar-N carrier flux on this fixed gas mesh."""
        from .arn import screen
        return screen(self, rates, fields=fields)

    def pulse_kinetics(self, *, cycle=None, substeps=1):
        """Closed 0D comparison forced by the 2D temperatures and ion wall frequency."""
        from .pulse_kinetics import compare
        return compare(self,cycle=cycle,substeps=substeps)

    def nonlinear_swp(self, *, fields=False, **settings):
        """Solve longitudinal harmonics with a fixed drive or with radiating Maxwell ports."""
        from .axis_harmonics import AxisStudy, analyze
        return analyze(self, AxisStudy(**settings), fields=fields)

    def nonlinear_response(self, **settings):
        """Local nonlinear layer at an existing resonance, without changing the source."""
        from .nonlinear import LayerStudy, from_result
        return from_result(self, LayerStudy(**settings))

    def wave_solution(self,*,additional_levels=0,**overrides):
        """Reconstruct the actual TM mesh and re-solve its frozen effective load.

        Additional levels refine only the EM solution. Electron transport
        and chemistry remain frozen. The returned result exposes the fields
        on the final fine mesh for inspection or export.
        """
        from .spectra import resolve
        return resolve(self,additional_levels,overrides)

    def spectrum(self,frequencies,*,retune=False,progress=None):
        """Re-solve the wave field with frozen effective Drude coefficients."""
        from .spectra import Spectrum,scan
        return scan(self,Spectrum(frequencies=frequencies,retune=retune),progress)

    @property
    def microwave(self):
        """Two-port response of the frozen final microwave load."""
        from .microwave import MicrowaveResponse
        return MicrowaveResponse(self)

    def eedf_at(self,r,z):
        """Re-solve the selected homogeneous closure at a sampled gas point.

        Coordinates in m. Uses the local Ar / N2 / N composition, electron
        temperature and gas temperature, even for a run using an inlet
        table. Not a measurement of the nonlocal trajectory distribution.
        """
        from .chemistry import CrossSections,KB,excited_options
        p=self.model.parameters
        if p.mode not in ("swp","icp","ccp") or "Te" not in self.nodes:
            raise ValueError("A sustained microwave or RF fluid discharge is required")
        if "SiH4" in p.gas:
            raise ValueError("Use the stored EEDF averages; local evaluation requires the original collision manifest")
        if {"O2","He","H2"} & p.gas.keys():
            from .general_plasma import local_eedf
            return local_eedf(self,r,z)
        vibr="Tv" in self.nodes
        data=self.sample([[r,z]],fields=["Te","ne","Ar","N2","N","Tg"]+(["Tv"] if vibr else []),material=0)
        if data["cell"][0]<0:raise ValueError("Specify a point in the plasma")
        T,Tg,ne=(float(data[k][0]) for k in ("Te","Tg","ne"))
        neutral=p.pressure/(KB*Tg)
        Tv=float(data["Tv"][0]) if vibr else None
        from .physics_db import rate_key
        xs=CrossSections(rate_key(self.model),Tg,n=p.energy_cells,vibrational_temperature=Tv,
                         n2_predissociation=p.n2_predissociation,**excited_options(p))
        mixture={k:float(data[k][0]) for k in ("Ar","N2","N") if data[k][0]>0.}
        total=sum(mixture.values())
        mixture={k:v/total for k,v in mixture.items()}
        f=p.bias_frequency if p.mode=="ccp" else p.microwave_frequency
        omega_n=2*np.pi*f/neutral
        field=None
        cold=False
        if p.eedf=="maxwellian":
            F=xs.maxwell([T])
            rates=xs.coefficients(F)
        else:
            cold_table=self.model.kinetic_options()["cold_rates"]=="extended"
            try:
                sol=xs.inverse(mixture,[T],[ne/neutral if p.coulomb!="off" else 0.],
                               neutral,omega_n,p.coulomb=="ee_ei",cold_extension=vibr or cold_table,
                               zero_anchor=cold_table)
            except RuntimeError as e:
                raise ValueError(f"Local fixed-energy EEDF unavailable at Te={T:.4g} eV: {e}") from e
            F,rates=sol["F"],sol["rates"]
            cold=bool(sol["cold_extension"][0])
            if not cold:field=float(sol["field_td"][0])
        y=np.sqrt(xs.u)*F[0]
        return dict(r_m=r,z_m=z,Te_eV=T,Tg_K=Tg,Tv_K=Tv,cold_extension=cold,ne_m3=ne,targets=mixture,
                    closure=p.eedf,coulomb=p.coulomb,reduced_field_Td=field,
                    energy_ev=xs.u,energy_width_ev=xs.widths,eedf=y,integral=float(y@xs.widths),
                    mean_energy_ev=float((y*xs.u)@xs.widths),
                    rates_m3_s={k:float(v[0]) for k,v in rates.items() if not k.endswith("_loss")},
                    losses_ev_m3_s={k:float(v[0]) for k,v in rates.items() if k.endswith("_loss")})

    def save(self,file):
        """Save through the same atomic HDF5 path used by export()."""
        return self.export(file)

    def export(self,file):
        path=Path(file)
        path.parent.mkdir(parents=True,exist_ok=True)
        suffix=path.suffix.lower()
        if suffix in (".h5",".hdf5",".xdmf"):
            import h5py
            h5=path.with_suffix(".h5") if suffix==".xdmf" else path
            tmp=h5.with_name(h5.name+"."+uuid4().hex+".tmp")
            with h5py.File(tmp,"w") as h:
                h.attrs["model"]=self.model.frozen_kinetics().model_dump_json()
                h.attrs["summary"]=json.dumps(self.summary(),ensure_ascii=False)
                h.attrs["version"]=RESULT_VERSION
                sections=dict(mesh=self.mesh.arrays(),nodes=self.nodes,cells=self.cells,series=self.series)
                if self.surface:sections["surface"]=self.surface
                for section,block in sections.items():
                    obj=h.create_group(section)
                    for k,a in block.items():
                        obj.create_dataset(k,data=a,compression="lzf",shuffle=True).attrs["unit"]=field_metadata.units(k)
            os.replace(tmp,h5)
            self._xdmf(h5)
        elif suffix in (".vtk",".vtu"):
            import meshio
            meshio.write_points_cells(path,np.column_stack((self.mesh.points,np.zeros(len(self.mesh.points)))),
                [("triangle",self.mesh.triangles)],point_data=self.nodes,
                cell_data={k:[v] for k,v in (self.cells|{"material":self.mesh.material}).items()})
        elif suffix==".csv" and self.ring.data:
            keys=list(self.wafer.data)
            with path.open("w",newline="",encoding="utf-8-sig") as f:
                writer=csv.writer(f)
                writer.writerow(["surface",*keys])
                for name,table in (("wafer",self.wafer),("ring",self.ring)):
                    for i in range(len(table["r"])):
                        writer.writerow([name,*[table[k][i] if k in table.data else "" for k in keys]])
        elif suffix==".csv":
            block=self.wafer.data or dict(r=self.mesh.points[:,0],z=self.mesh.points[:,1])|self.nodes
            with path.open("w",newline="",encoding="utf-8-sig") as f:
                writer=csv.writer(f);writer.writerow(block);writer.writerows(zip(*block.values()))
        elif suffix==".json":path.write_text(json.dumps(self.as_dict(),ensure_ascii=False,allow_nan=False),encoding="utf8")
        else:raise ValueError("Choose .h5, .xdmf, .vtu, .vtk, .csv or .json")
        return path
    def _xdmf(self,h5):
        n,c=len(self.mesh.points),len(self.mesh.triangles)
        name=escape(h5.name)
        items=['<?xml version="1.0" encoding="UTF-8"?>','<Xdmf Version="3.0"><Domain><Grid Name="rz">',
               f'<Topology TopologyType="Triangle" NumberOfElements="{c}"><DataItem Dimensions="{c} 3" NumberType="Int" Precision="4" Format="HDF">{name}:/mesh/triangles</DataItem></Topology>',
               f'<Geometry GeometryType="XY"><DataItem Dimensions="{n} 2" NumberType="Float" Precision="8" Format="HDF">{name}:/mesh/points</DataItem></Geometry>']
        for key,location,size,f in [("nodes","Node",n,self.nodes),("cells","Cell",c,self.cells)]:
            for k in f:
                items.append(f'<Attribute Name="{k}" AttributeType="Scalar" Center="{location}"><DataItem Dimensions="{size}" NumberType="Float" Precision="8" Format="HDF">{name}:/{key}/{k}</DataItem></Attribute>')
        items.append("</Grid></Domain></Xdmf>")
        h5.with_suffix(".xdmf").write_text("\n".join(items),encoding="utf8")
    @classmethod
    def load(cls,path):
        """Decode stored fields and metadata without rerunning physical audits."""
        import h5py
        with h5py.File(path) as h:
            if h.attrs.get("version")!=RESULT_VERSION:raise ValueError("Unsupported result version")
            data=json.loads(h.attrs["summary"])
            def read(section):return {k:a[:] for k,a in h[section].items()}
            result=cls(Model.model_validate_json(h.attrs["model"]),Mesh(**read("mesh")),
                       dict(nodes=read("nodes"),cells=read("cells"),series=read("series"),surface=read("surface") if "surface" in h else {},stats=data["stats"],
                            warnings=[w["code"] for w in data["warnings"]]),data["metadata"])
        result._verification_pending=True
        return result

    @property
    def has_independent_audit(self):
        return self.model.discharge and bool({"SiH4","O2","He","H2"} & self.model.parameters.gas.keys())

    def verify(self):
        """Recheck applicable physical audits in place and return this result."""
        if self.has_independent_audit:
            if "SiH4" in self.model.parameters.gas:
                from .r1_audit import audit
                audit(self,loading=True)
            else:
                from .general_plasma import certify
                certify(self)
        self._verification_pending=False
        return self
