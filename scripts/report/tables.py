"""Numerical tables. The computations remain auditable without the archived HDF5 files."""
from html import escape
from statistics import median
import numpy as np
from figures import data,rows

def grid(headers,body,annotation=None,cls=""):
    th="".join(f'<th scope="col">{h}</th>' for h in headers)
    def row(label,*items):
        assert len(items)+1==len(headers)
        return f'<tr><th scope="row">{label}</th>'+''.join(f'<td>{v}</td>' for v in items)+'</tr>'
    content="".join(row(*values) for values in body)
    note=f'<div class="note">{annotation}</div>' if annotation else ""
    return f'<div class="table-scroll"><table class="{cls}"><thead><tr>{th}</tr></thead><tbody>{content}</tbody></table></div>{note}'

def sci(x,n=3):
    m,e=f"{x:.{n}e}".split('e')
    return f"{m} × 10<sup>{int(e)}</sup>".replace("-","−")

def pct(x):return f"{100*x:.2f}"

def wafer():
    p=data("coupled_ring")["history"][6]
    items=[]
    for k,label in [
        ("ion_flux","総イオン"),("Ar_plus_flux","Ar⁺"),("N2_plus_flux","N₂⁺"),("N_plus_flux","N⁺"),
        ("N_flux","N"),("Ar_meta_flux","Ar 準安定種"),("N2_A_flux","N₂(A)"),("N2_B_flux","N₂(B)"),("N2_C_flux","N₂(C)")]:
        v=p["full_wafer"][k]
        items.append([label,sci(v["mean"]),pct(v["cv"]),pct(v["nonuniformity"]),pct(p["wafer"][k]["cv"])])
    return grid(["粒子種","全面平均 / m⁻² s⁻¹","全面 CV / %","全面 U / %","3 mm 除外 CV / %"],items)

def levels():
    d=data("coupled_ring")["history"][:7]
    items=[]
    for i,v in enumerate(d):
        p=v["values"]
        items.append([f"{i}",f'{v["mesh"]["nodes"]:,}',f'{p["absorbed"]:.2f}',f'{p["ne_avg"]/1.e16:.3f}',
          f'{p["dc_bias"]:.1f}'.replace("-","−"),pct(v["full_wafer"]["ion_flux"]["cv"]),
          pct(v["full_wafer"]["N_flux"]["cv"]),pct(v["max_change"]) if i else "—"])
    return grid(["段","節点数","吸収 / W","⟨n<sub>e</sub>⟩ / 10¹⁶ m⁻³","V<sub>dc</sub> / V","CV<sub>i</sub> / %","CV<sub>N</sub> / %","δ<sub>max</sub> / %"],items)

def waves():
    d=data("wave_mesh")["records"]
    out=[]
    for name,label in [("swp_915_ring","915 MHz"),("swp_2ghz","2 GHz"),("yasaka_2013","2.45 GHz")]:
        v=max([k for k in d if k["case"]==name and k["tag"]=="extended"],key=lambda z:z["nodes"])
        k=v["levels"]
        a0,a1=k["wave_level_absorbed"][-2:]
        out.append([label,f'{v["nodes"]:,}',f"{a1:.2f}",f"{k['wave_level_phase_mixing_W'][-1]:.2f}",
                    f"{k['wave_level_wave_modulation_max'][-1]:.3f}",
                    f"{pct(k['wave_level_pressure_coarse_fraction'][-1])}",f"{100*abs(a1-a0)/abs(a1):.3f}"])
    return grid(["周波数","節点数","吸収 / W","位相混合 / W","最大変調比","粗格子 / %","δ<sub>P</sub> / %"],out)

def analytic():
    f=data("fields")
    body=[]
    def add(label,e):body.append([label,*[sci(v,2) for v in e]])
    c=("915","2000","2450")
    add("短絡同軸  |ΔS₁₁|・軸対称 TM",[f[f"coax_{v}MHz_tm"]["s11_abs_error"] for v in c])
    add("短絡同軸  |ΔS₁₁|・MFEM",[f[f"coax_{v}MHz_mfem"]["s11_abs_error"] for v in c])
    add("円形導波管  |ΔS₂₁|",[f[f"circular_TM0{m}_{v}MHz"]["s21_error"] for m,v in zip("112",c)])
    add("表面波固有密度  相対誤差",[f[f"surface_{v}MHz"]["error"] for v in c])
    return grid(["問題と評価量","915 MHz","2.000 GHz","2.450 GHz"],body)

def pic():
    fluid=data("rf_fluid")["cases"][-3:]
    ddan=data("ddan")["cases"][-3:]
    ref=data("pic_comparison")
    items=[]
    for d,f,a in zip(ref,fluid,ddan):
        p=d["parameters"]
        assert d["pressure_Pa"]==f["pressure_Pa"]==a["pressure_Pa"]
        assert a["grid_cells"]==f["grid_cells"]==240
        items.append([str(d["pressure_Pa"]),str(round(d["voltage_peak_V"])),f'{p["pic_steps"]:,}',f'{p["pic_cycles"]:,}',
            pct(d["pic_average"]["relative_l2"]),pct(f["comparison"]["Fluid-DDA53"]["relative_l2"]),
            pct(a["comparison"]["Fluid-DDAn"]["relative_l2"])])
    return grid(["p / Pa","V̂ / V","刻み/周期","総周期数","PIC / %","DDA53 / %","DDAn / %"],items)

def yasaka():
    def signed(x):return f"{x*100:+.2f}".replace("-","−")
    a=[]
    for d in data("yasaka")["cases"]:
        m=d["measurement"]
        p=d["prediction"]
        a.append([str(d["incident_inner_W"]),f'{m["mean_A_per_m2"]:.2f}',f'{p["mean_A_per_m2"]:.2f}',
                  signed(m['gradient']),signed(p['gradient']),pct(d["relative_L2"])])
    return grid(["内側 / W","実験平均","計算平均","G 実験 / %","G 計算 / %","相対 L² / %"],a)

def perf():
    m=data("performance_initial")
    out=[]
    for test,desc,left,right in (("coax","同軸・2 GHz","TM","MFEM"),("poisson","静電場","P1","scikit-fem"),("swarm","電子群・DC","二項法","BOLOS")):
        c=m["comparison"][test]
        assert c["checks"]
        a=m["observations"][test][c["engine"]]
        b=m["observations"][test][c["reference"]]
        def show(s):
            return f'{median(q["seconds"] for q in s):.5f}'
        def mem(s):
            return f'{median(q["peak_rss_bytes"] for q in s)/2**20:.1f}'
        out.append([desc,f"{left} / {right}",show(a),show(b),f'{c["speedup"]:.3g}',mem(a),mem(b),f'{c["peak_memory_ratio"]:.3f}'])
    return grid(["問題","本実装 / 参照","本実装 s","参照 s","S","本実装 MiB","参照 MiB","R"],out)

def variants():
    r=[]
    for name,mm in [("fixed",5),("ring",7),("mixture",8),("vibration",6),("ghz_a",6)]:
        cap={"fixed":"915・固定境界","mixture":"915・外周電極なし","ring":"915・基準条件",
          "vibration":"915・振動＋慣性","ghz_a":"2,000・イオン慣性"}[name]
        a=data("coupled_"+name)["history"][mm-1]
        r.append([cap,f'{a["mesh"]["nodes"]:,}',f'{a["values"]["absorbed"]:.1f}',pct(a["full_wafer"]["ion_flux"]["cv"]),
                  pct(a["full_wafer"]["N_flux"]["cv"]),pct(a['max_change'])])
    return grid(["条件（周波数 MHz）","節点数","吸収 / W","CV<sub>i</sub> / %","CV<sub>N</sub> / %","δ<sub>max</sub> / %"],r)

def design():
    a=[]
    for key,n in (("design","探索 1"),("design_wide","探索 2")):
        d=data(key)
        v=d["designs"][d["best_design"]]
        u=v["objectives"]
        a.append([n,f'{d["eligible_count"]} / {len(d["cases"])}',f'{d["feasible_design_count"]} / {len(d["designs"])}',
                 f'{v["parameters"]["microwave_power"]:.0f}',f'{v["parameters"]["inner_power_fraction"]:.3f}',
                 pct(u["wafer_full.ion_flux.cv"]),pct(u["wafer_full.N_flux.cv"]),pct(u["stats.efficiency"])])
    return grid(["系列","採用計算","適合候補","P / W","f","CV<sub>i</sub> / %","CV<sub>N</sub> / %","η / %"],a)

def render():
    return {k:f() for k,f in dict(wafer=wafer,levels=levels,waves=waves,analytic=analytic,pic=pic,yasaka=yasaka,
                                 perf=perf,variants=variants,design=design).items()}

if __name__=="__main__":
    print(render()["variants"])
