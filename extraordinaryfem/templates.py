"""Preset chamber and discharge templates for extraordinaryfem.config.Model."""
from __future__ import annotations

import math


def build_template_dict(obj: dict, name: str = "swp_300mm") -> dict:
    """Populate a freshly dumped default Model dict with the named preset."""
    g = obj["geometry"]
    p = obj["parameters"]
    if name=="kang_2011_ar":
        from .network import ar_n2_mechanism
        build_template_dict(obj,"kang_2011")
        p.update(pressure=200*.133322368421,gas={"Ar":1.},max_iterations=900,
                 ar_resonance_model="two_state",ar_newton=True,fmg=False)
        obj["mesh"].update(size=.006)
        obj["mechanism"]=ar_n2_mechanism(fix_n_plus=False,ar_bc_split=False,pooling_heat="legacy",
                                        ar_resonance=True).model_dump()
        obj["name"]="Kang 2011 · pure Ar"
        return obj
    if name=="swp_sih4_ar":
        build_template_dict(obj,"swp_50ohm")
        p.update(microwave_power=100.,microwave_reference="absorbed",bias_mode="off",
                 gas={"Ar":.9,"SiH4":.1},pressure=10.,tm_basis="radial",flow_sccm=30.,
                 energy_cells=480,tolerance=4.e-7,relaxation=.2,rate_cache="adaptive",
                 electron_transport="eedf",gas_model="mixture",rate_model="local",
                 charge_solver="mixed",secondary_emission=0.,ne_initial=1.e16,te_initial=2.5,
                 gas_temperature=300.,wall_temperature=300.,fmg=False,rf_harmonics=1,
                 sheath_model="composite",max_iterations=900)
        obj["mesh"].update(size=.008,generator="mapped",interface_spacing=.001,wafer_spacing=.001)
        obj["name"]="SWP SIH4 AR"
        return obj
    if name in ("swp_he","swp_he_n2","swp_ar_o2","swp_he_o2","swp_ar_h2","swp_he_h2"):
        build_template_dict(obj,"swp_50ohm")
        p.update(bias_mode="off",gas={"Ar":.9,"O2":.1},pressure=10.,gas_temperature=300.,
                 wall_temperature=300.,tm_basis="radial",microwave_reference="absorbed",
                 ne_initial=1.e16,te_initial=2.2,flow_sccm=100.,secondary_emission=0.,fmg=False,
                 max_iterations=800,energy_cells=2400,electron_transport="eedf",
                 rate_cache="adaptive",rate_model="local",gas_model="mixture")
        obj["mesh"].update(size=.008)
        if name=="swp_he_o2":
            p.update(gas={"He":.8,"O2":.2},binary_diffusion=7.29e-5)
        if name in ("swp_he","swp_he_n2"):
            x=0. if name=="swp_he" else .1
            p.update(gas={"He":1.-x,"N2":x},binary_diffusion=6.87e-5,energy_cells=1200,
                     te_initial=4. if not x else 2.5,ne_initial=5.e16 if not x else 2.e16)
        if name in ("swp_he_h2","swp_ar_h2"):
            helium=name=="swp_he_h2"
            p.update(gas={"He" if helium else "Ar":.9,"H2":.1},
                     binary_diffusion=1.5e-4 if helium else 8.3e-5,te_initial=3. if helium else 2.2)
        obj["name"]=name.replace("_"," ").upper()
        return obj
    if name in ("swp_300mm","swp_nested","swp_50ohm","swp_2ghz","swp_915_ring","ccp_300mm","icp_300mm"):
        p["rf_harmonics"] = 9
    if name in ("icp_300mm","kang_2011","shin_2022","icp_ar_o2","icp_sih4_ar"):
        p.update(mode="icp",microwave_frequency=13.56e6,wall_conductivity=0.)
        if name == "icp_sih4_ar":
            g.update(radius=.2,gap=.085,stage_height=.015,window=.018,shield_height=.05,
                     rings=[.035,.080,.125,.170],coil_width=.01,coil_height=.01)
            p.update(energy_cells=480,tolerance=4.e-7,relaxation=.58,rate_cache="adaptive",
                     electron_transport="eedf",gas_model="mixture",rate_model="local")
            p.update(microwave_power=50.,bias_mode="off",pressure=6.6661,gas={"Ar":.1,"SiH4":.9},
                     icp_power_plane="coil",charge_solver="mixed",flow_sccm=5.,secondary_emission=0.,
                     ne_initial=1.e16,te_initial=3.5,gas_temperature=300.,wall_temperature=300.,fmg=False)
            obj["mesh"].update(size=.0035,generator="mapped",interface_spacing=.001,wafer_spacing=.001)
        if name == "icp_ar_o2":
            g.update(radius=.30,gap=.15,stage_height=.05,window=.03,shield_height=.07,
                     rings=[.035,.080,.125,.170],coil_width=.01,coil_height=.01)
            p.update(microwave_power=500.,bias_mode="off",pressure=2.6664,gas={"Ar":.1,"O2":.9},
                     rate_cache="adaptive",rate_model="local",gas_model="mixture",
                     icp_power_plane="coil",electron_transport="eedf",charge_solver="mixed",flow_sccm=250.,secondary_emission=0.,ne_initial=2.e16,
                     te_initial=3.,gas_temperature=300.,wall_temperature=300.,fmg=False)
            obj["mesh"].update(size=.006,generator="mapped",interface_spacing=.00015,wafer_spacing=.002)
        if name == "kang_2011":
            g.update(radius=.100,wafer_radius=.080,guard=.004,outlet_width=.012,inlet_height=.006,
                     gap=.050,window=.010,rings=[.025,.050,.075],shield_height=.055)
            p.update(microwave_power=160.,bias_mode="off",pressure=50*.133322368421,
                     electron_transport="eedf",relaxation=.18,
                     gas_temperature=400.,wall_temperature=400.,gas_heat=False,flow_sccm=50.,
                     ne_initial=1.e17,te_initial=2.4,wall_n_recombination=.02,secondary_emission=0.)
            obj["mesh"].update(size=.003,interface_spacing=.0004,wafer_spacing=.0004)
        if name == "shin_2022":
            g.update(radius=.225,gap=.100,window=.015,rings=[.080,.160])
            p.update(microwave_power=600.,bias_mode="off",pressure=20*.133322368421,
                     gas={"N2":1.},vibration_model="transport",electron_transport="eedf",
                     flow_sccm=100.,ne_initial=5.e16,te_initial=2.5)
            obj["materials"][1].update(name="Ceramic (assumed)",epsilon_r=9.5,loss_tangent=.0004)
            obj["mesh"].update(size=.005,interface_spacing=.00065,wafer_spacing=.00065)
    elif name == "ccp_300mm":
        p.update(mode="ccp",ne_initial=5e15,microwave_power=0,bias_power=150,pressure=30)
        g.update(gap=.045)
    elif name in ("rf_argon_1torr","rf_becker_20pa","rf_becker_40pa","rf_becker_80pa"):
        g.update(gap=.0254,radius=.15,wafer_radius=.15)
        p.update(mode="rf_fluid",microwave_power=0.,bias_mode="voltage",bias_voltage=100.,voltage=0.,
                 gas={"Ar":1.},pressure=133.322,gas_heat=False,flow_sccm=0.,secondary_emission=.01,
                 ne_initial=4.e15,te_initial=3.,rf_samples=96,max_iterations=480,tolerance=2.e-7,
                 anderson=12,rf_blocking=True)
        if name.startswith("rf_becker_"):
            pressure = int(name.split("_")[-1][:-2])
            g.update(gap=.025)
            p.update(pressure=pressure,bias_mode="current",bias_voltage={20:90.,40:70.,80:60.}[pressure],
                     rf_current_density=10.9 if pressure==80 else 10.1,rf_blocking=False,
                     rf_seed="uniform",ne_initial={20:4.e14,40:6.e14,80:1.5e15}[pressure],
                     te_initial=3.88/1.5,rf_electron_model="dda53",rf_wall="drift_thermal",
                     rf_drag="frost",ion_transport="momentum",secondary_emission=0.,rf_stretch=.5)
    elif name in ("pic_ar_20pa","pic_ar_40pa","pic_ar_80pa"):
        pressure = int(name.split("_")[-1][:-2])
        g.update(gap=.025,radius=.15,wafer_radius=.15)
        p.update(mode="pic",bias_mode="voltage",bias_voltage={20:90,40:70,80:60}[pressure],voltage=0.,
                 pressure=pressure,gas={"Ar":1.},gas_temperature=300,te_initial=3.88/1.5,
                 microwave_power=0.,secondary_emission=0.,ne_initial=4.e15,flow_sccm=0.,gas_heat=False,
                 pic_steps=1024 if pressure==20 else 2048,pic_cycles={20:1000,40:1800,80:3000}[pressure],
                 electron_energy_bins=20000,electron_max_ev=200.,pic_ion_stride=8)
    elif name == "dc_glow":
        p.update(mode="dc_glow",dc_transport_floor_td=5.,transport_model="ambipolar",ne_initial=1e15,gas={"Ar":1.},microwave_power=0,bias_mode="off",voltage=-300,pressure=100)
        g.update(gap=.035)
        obj["mesh"].update(size=.003,wafer_spacing=1.e-4,wall_factor=.3)
    elif name == "parallel_plate":
        p.update(mode="electrostatic",bias_mode="off")
    elif name in ("swp_nested","swp_50ohm","swp_2ghz","swp_915_ring","yasaka_2013","nagatsu_1999"):
        g.update(feed_layout="coaxial",feed_radii=(.010,.026),cavity_height=.027,
                 inner_cavity_height=.010,window_standoff=.010,stage_height=.020)
        if name in ("swp_50ohm","swp_2ghz","swp_915_ring","nagatsu_1999"):
            # Air coax Z0 = eta0/(2*pi) ln(b/a). Slot and cavity dimensions
            # are from the 915 MHz design search, not measured apparatus.
            ratio = math.exp(50./59.9584916)
            a1 = .01875
            a2 = a1*ratio+.00225
            g.update(slot_radii=(.02925,.177),slot_width=.021,inner_cavity_height=.00325,
                     window_standoff=0.,cavity_height=.02525,divider=.12825,feed_length=.086,
                     feed_width=a1*(ratio-1),outer_feed_width=a2*(ratio-1),
                     feed_radii=(a1*(ratio+1)/2,a2*(ratio+1)/2))
            p.update(matching="off",sheath_model="periodic_ions",max_iterations=360,
                     tolerance=.0002,charge_solver="krylov")
            obj["mesh"].update(size=.005)
        if name in ("swp_50ohm","swp_915_ring"):
            p.update(charge_solver="mixed")
        if name == "swp_915_ring":
            g.update(powered_ring_width=.008)
            p.update(gas_model="mixture",rate_model="local",sheath_domain="mean",
                     sheath_tolerance=.004,tolerance=.00015)
        if name == "swp_2ghz":
            g.update(powered_ring_width=.008,slot_radii=(.0785,.21275),
                     rings=[.0785,.0955,.21275],slot_width=.0155,divider=.15,
                     inner_cavity_height=.00775,cavity_height=.01425,
                     feed_width=.013348613107891379,outer_feed_width=.03561620052825842,
                     feed_radii=(.016924306553945688,.04515671337202059))
            p.update(microwave_frequency=2.e9,gas_model="mixture",rate_model="local",
                     sheath_domain="mean",ion_transport="momentum",anderson=9,
                     relaxation=.12,max_iterations=500)
            obj["mesh"].update(size=.0035)
        if name == "nagatsu_1999":
            g.update(radius=.200,gap=.270,stage_height=0.,outlet_width=.025)
            p.update(gas={"Ar":1.},pressure=80*.133322368421,bias_mode="off",
                     flow_sccm=0.,microwave_reference="net",microwave_power=500.,
                     ne_initial=1.e17,te_initial=2.,matching="automatic",relaxation=.14)
            obj["mesh"].update(size=.005,interface_spacing=.0006)
        if name == "yasaka_2013":
            g.update(radius=.250,guard=.018,window=.032,plate=.004,slot_width=.008,
                     divider=.155,rings=[.105,.125,.145,.165,.185,.205,.225,.245])
            p.update(microwave_frequency=2.45e9,pressure=31*.133322368421,gas={"Ar":1.},
                     microwave_reference="net",microwave_power=470,inner_power_fraction=290/470,
                     bias_mode="off",flow_sccm=66,ne_initial=2e17,te_initial=2.,relaxation=.12)
            obj["mesh"].update(size=.004,interface_spacing=.0006)
    elif name == "cavity":
        p.update(mode="cavity_tm",microwave_frequency=1.2e9,wall_conductivity=0,microwave_power=0,bias_mode="off",ne_initial=0)
        g.update(radius=.1,wafer_radius=.1,gap=.08)
        obj["mesh"].update(size=.003)
    elif name == "circular":
        p.update(mode="microwave",inner_power_fraction=1.,wall_conductivity=0.,matching="off",ne_initial=0,bias_mode="off")
        g.update(radius=.15,wafer_radius=.15,gap=.09)
        obj["mesh"].update(size=.0015,wall_factor=1.)
    elif name == "coax":
        p.update(mode="microwave",inner_power_fraction=1.,wall_conductivity=0.,matching="off",ne_initial=0,bias_mode="off")
        g.update(gap=.10,feed_radii=(.02,.126),feed_width=.02)
        obj["mesh"].update(size=.002)
    elif name == "magnetic":
        p.update(mode="magnetic",bias_mode="off")
    elif name != "swp_300mm":
        raise ValueError("Unknown template")
    g["template"] = (
        "parallel_plate"
        if name.startswith(("pic_ar_","rf_becker_")) or name == "rf_argon_1torr"
        else {
            "icp_sih4_ar":"icp_300mm","icp_ar_o2":"icp_300mm","kang_2011":"icp_300mm",
            "shin_2022":"icp_300mm","magnetic":"icp_300mm","dc_glow":"ccp_300mm",
            "cavity":"parallel_plate","swp_nested":"swp_300mm","swp_50ohm":"swp_300mm",
            "swp_2ghz":"swp_300mm","swp_915_ring":"swp_300mm","yasaka_2013":"swp_300mm",
            "nagatsu_1999":"swp_300mm",
        }.get(name,name)
    )
    obj["name"] = name.replace("_"," ").upper()
    return obj
