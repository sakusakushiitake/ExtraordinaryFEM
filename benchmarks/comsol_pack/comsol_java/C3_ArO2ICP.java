// COMSOL 6.4 / v2027 Java API Template — Case C3 (13.56 MHz Electronegative Ar/O2 ICP)
// Aligned with COMSOL 6.4 built-in icp_argon_oxygen tutorial and EFEM icp_ar_o2 template.
// Cross sections: import benchmarks/comsol_pack/inputs/iaa2023_Ar_O2_O_bolsig.txt (CC BY 4.0).

import com.comsol.model.*;
import com.comsol.model.util.*;

public class C3_ArO2ICP {
    public static Model run() {
        Model model = ModelUtil.create("C3_ArO2ICP");
        model.label("C3_ArO2ICP.mph");

        model.param().set("f0", "13.56[MHz]");
        model.param().set("p_gas", "2.6664[Pa]");    // 20 mTorr
        model.param().set("P_coil", "500[W]");
        model.param().set("Tg", "300[K]");
        model.param().set("Tw", "300[K]");
        model.param().set("R_ch", "0.300[m]");
        model.param().set("R_wafer", "0.150[m]");
        model.param().set("H_ch", "0.150[m]");
        model.param().set("H_stage", "0.050[m]");
        model.param().set("t_win", "0.030[m]");
        model.param().set("H_sh", "0.070[m]");
        model.param().set("gamma_O", "0.2");

        model.component().create("comp1", true);
        model.component("comp1").geom().create("geom1", 2);
        model.component("comp1").geom("geom1").axisymmetric(true);

        // Main plasma cylinder + annular pumping channel below wafer stage
        model.component("comp1").geom("geom1").create("r_main", "Rectangle");
        model.component("comp1").geom("geom1").feature("r_main").set("size", new String[]{"R_ch", "H_ch"});
        model.component("comp1").geom("geom1").create("r_pump", "Rectangle");
        model.component("comp1").geom("geom1").feature("r_pump").set("size", new String[]{"R_ch - (R_wafer + 0.006)", "H_stage"});
        model.component("comp1").geom("geom1").feature("r_pump").set("pos", new String[]{"R_wafer + 0.006", "-H_stage"});
        model.component("comp1").geom("geom1").create("uni_plasma", "Union");
        model.component("comp1").geom("geom1").feature("uni_plasma").selection("input").set(new String[]{"r_main", "r_pump"});
        model.component("comp1").geom("geom1").feature("uni_plasma").set("intbnd", false);

        model.component("comp1").geom("geom1").create("r_quartz", "Rectangle");
        model.component("comp1").geom("geom1").feature("r_quartz").set("size", new String[]{"R_ch", "t_win"});
        model.component("comp1").geom("geom1").feature("r_quartz").set("pos", new String[]{"0", "H_ch"});

        model.component("comp1").geom("geom1").create("r_air", "Rectangle");
        model.component("comp1").geom("geom1").feature("r_air").set("size", new String[]{"R_ch", "H_sh"});
        model.component("comp1").geom("geom1").feature("r_air").set("pos", new String[]{"0", "H_ch+t_win"});

        double[] coilR = {0.035, 0.080, 0.125, 0.170};
        for (int k = 0; k < coilR.length; k++) {
            String tag = "r_coil" + (k + 1);
            model.component("comp1").geom("geom1").create(tag, "Rectangle");
            model.component("comp1").geom("geom1").feature(tag).set("size", new String[]{"0.010", "0.010"});
            model.component("comp1").geom("geom1").feature(tag).set("pos", new String[]{String.valueOf(coilR[k] - 0.005), "0.185"});
        }
        model.component("comp1").geom("geom1").run();

        // SOL 6.2 Setup Checklist:
        // 1. Base directly on COMSOL 6.4 icp_argon_oxygen or construct fresh Plasma (icp) with
        //    the 11 species in cases_spec.json and inputs/iaa2023_Ar_O2_O_bolsig.txt.
        // 2. Feed composition: 10% Ar / 90% O2, 20 mTorr, 250 sccm, P_coil = 500 W, gamma_O = 0.2.
        // 3. Export radial (z=0.075 m, 61 pts) and axial (r=0, 51 pts) profiles of
        //    ne, O_minus, O2_plus, Ar_plus, Te, potential + alpha_0 = O_minus(0,0.075)/ne(0,0.075).
        // 4. Do NOT return any COMSOL-proprietary cross-section files or .mph binaries.

        return model;
    }

    public static void main(String[] args) {
        run();
    }
}
