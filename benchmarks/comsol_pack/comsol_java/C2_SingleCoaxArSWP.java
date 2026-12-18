// COMSOL 6.4 / v2027 Java API Template — Case C2 (Clean Single-Coax 2.45 GHz Pure Ar SWP)
// Matches benchmarks/comsol_pack/cases_spec.json exactly.
// 3-rectangle axisymmetric geometry: eliminates 8-slot cavity divider & lossless stub artifacts.

import com.comsol.model.*;
import com.comsol.model.util.*;

public class C2_SingleCoaxArSWP {
    public static Model run() {
        Model model = ModelUtil.create("C2_SingleCoaxArSWP");
        model.label("C2_SingleCoaxArSWP.mph");

        model.param().set("f0", "2.45[GHz]");
        model.param().set("p_gas", "50*0.133322368421[Pa]"); // 20 mTorr or 50 mTorr
        model.param().set("P_abs", "200[W]");                // 200 W or 400 W absorbed power target
        model.param().set("Tg", "300[K]");
        model.param().set("Tw", "300[K]");
        model.param().set("R_ch", "0.150[m]");
        model.param().set("H_ch", "0.100[m]");
        model.param().set("t_win", "0.020[m]");
        model.param().set("a_coax", "0.010[m]");
        model.param().set("b_coax", "0.023[m]");
        model.param().set("L_coax", "0.060[m]");

        model.component().create("comp1", true);
        model.component("comp1").geom().create("geom1", 2);
        model.component("comp1").geom("geom1").axisymmetric(true);

        model.component("comp1").geom("geom1").create("s_plasma", "Rectangle");
        model.component("comp1").geom("geom1").feature("s_plasma").set("size", new String[]{"R_ch", "H_ch"});
        model.component("comp1").geom("geom1").create("s_quartz", "Rectangle");
        model.component("comp1").geom("geom1").feature("s_quartz").set("size", new String[]{"R_ch", "t_win"});
        model.component("comp1").geom("geom1").feature("s_quartz").set("pos", new String[]{"0", "H_ch"});
        model.component("comp1").geom("geom1").create("s_coax", "Rectangle");
        model.component("comp1").geom("geom1").feature("s_coax").set("size", new String[]{"b_coax-a_coax", "L_coax"});
        model.component("comp1").geom("geom1").feature("s_coax").set("pos", new String[]{"a_coax", "H_ch+t_win"});
        model.component("comp1").geom("geom1").run();

        // SOL 6.2 Setup Checklist:
        // 1. Add Plasma Module -> Microwave Plasma (mwpl: Plasma + emw, In-plane TM) on comp1.
        // 2. Import Cross Sections from inputs/iaa2023_Ar_bolsig.txt (identical to C1).
        // 3. Coaxial TEM Port at z=0.180 m, r in [0.010, 0.023] m.
        //    Adjust incident port power (or use COMSOL global constraint / parametric ramp)
        //    so total plasma absorbed power matches P_abs = 200 W (and 400 W at 50 mTorr).
        //    Report BOTH P_incident, P_reflected, and P_absorbed!
        // 4. Quartz window: eps_r = 3.78, tan_delta = 0.0002. Metal walls: PEC, phi=0, gamma_e=0.
        // 5. Note any numerical stabilization/broadening required at Re(eps)=0 in modeling_notes.
        // 6. Export radial (z=0.045 m, 61 pts, including Jis = 0.61*e*ni*sqrt(e*Te/M_Ar))
        //    and axial (r=0, 51 pts) CSVs + summary JSON.

        return model;
    }

    public static void main(String[] args) {
        run();
    }
}
