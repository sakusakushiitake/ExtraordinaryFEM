// COMSOL 6.4 / v2027 Java API Template — Case C0 (Frozen Analytical Drude EM: ICP + Single-Coax SWP)
// Matches benchmarks/comsol_pack/cases_spec.json exactly.
// Compile: comsolcompile C0_FrozenEM.java
// Run:     comsol batch -np 6 -inputfile C0_FrozenEM.class -outputfile C0_FrozenEM_out.mph
//
// NOTE FOR SOL 6.2:
//   Verify boundary selection IDs after geom1.run() if COMSOL version renumbers entities;
//   box selections (geom1.selection) are used below to keep selections version-invariant.

import com.comsol.model.*;
import com.comsol.model.util.*;

public class C0_FrozenEM {
    public static Model run() {
        Model model = ModelUtil.create("C0_FrozenEM");
        model.label("C0_FrozenEM.mph");

        // --- Parameters (SI) ---
        model.param().set("f_icp", "13.56[MHz]");
        model.param().set("omega_icp", "2*pi*f_icp");
        model.param().set("R_icp", "0.150[m]");
        model.param().set("H_icp", "0.080[m]");
        model.param().set("t_win_icp", "0.015[m]");
        model.param().set("H_sh_icp", "0.060[m]");
        model.param().set("ne0_icp", "2.0e17[1/m^3]");
        model.param().set("nu_icp", "5.0e7[1/s]");

        model.param().set("f_swp", "2.45[GHz]");
        model.param().set("omega_swp", "2*pi*f_swp");
        model.param().set("R_swp", "0.150[m]");
        model.param().set("H_swp", "0.100[m]");
        model.param().set("t_win_swp", "0.020[m]");
        model.param().set("a_coax", "0.010[m]");
        model.param().set("b_coax", "0.023[m]");
        model.param().set("L_coax", "0.060[m]");
        model.param().set("ne0_swp", "4.0e16[1/m^3]"); // Switch to 2.0e17[1/m^3] for overdense subcase
        model.param().set("nu_swp", "2.0e8[1/s]");
        model.param().set("P_inc_swp", "300[W]");

        // ============================================================
        // Component 1: C0_icp_frozen_em (2D Axisymmetric, AC/DC mf)
        // ============================================================
        model.component().create("comp1", true);
        model.component("comp1").geom().create("geom1", 2);
        model.component("comp1").geom("geom1").axisymmetric(true);

        model.component("comp1").geom("geom1").create("r_plasma", "Rectangle");
        model.component("comp1").geom("geom1").feature("r_plasma").set("size", new String[]{"R_icp", "H_icp"});
        model.component("comp1").geom("geom1").feature("r_plasma").set("pos", new String[]{"0", "0"});

        model.component("comp1").geom("geom1").create("r_quartz", "Rectangle");
        model.component("comp1").geom("geom1").feature("r_quartz").set("size", new String[]{"R_icp", "t_win_icp"});
        model.component("comp1").geom("geom1").feature("r_quartz").set("pos", new String[]{"0", "H_icp"});

        model.component("comp1").geom("geom1").create("r_air", "Rectangle");
        model.component("comp1").geom("geom1").feature("r_air").set("size", new String[]{"R_icp", "H_sh_icp"});
        model.component("comp1").geom("geom1").feature("r_air").set("pos", new String[]{"0", "H_icp+t_win_icp"});

        double[] coilR = {0.030, 0.060, 0.090, 0.120};
        for (int k = 0; k < coilR.length; k++) {
            String tag = "r_coil" + (k + 1);
            model.component("comp1").geom("geom1").create(tag, "Rectangle");
            model.component("comp1").geom("geom1").feature(tag).set("size", new String[]{"0.010", "0.010"});
            model.component("comp1").geom("geom1").feature(tag).set("pos", new String[]{String.valueOf(coilR[k] - 0.005), "0.100"});
        }
        model.component("comp1").geom("geom1").run();

        // Analytical Drude conductivity variable in plasma domain
        model.component("comp1").variable().create("var1");
        model.component("comp1").variable("var1").set("ne_icp",
            "ne0_icp*max(1e-3, besselj(0, 2.4048255577*r/R_icp)*sin(pi*z/H_icp))");
        model.component("comp1").variable("var1").set("sigma_icp",
            "ne_icp*e_const^2/(me_const*(nu_icp + j*omega_icp))");

        // Physics: Magnetic Fields (mf), Frequency Domain, 13.56 MHz
        model.component("comp1").physics().create("mf", "InductionCurrents", "geom1");
        // SOL 6.2: Assign sigma_icp to plasma domain, eps_r=3.78*(1-j*0.0002) to quartz,
        // J_phi = 1[A/m^2] (or scale to P_abs = 300 W) to the 4 coil rectangles,
        // and Magnetic Insulation (A_phi = 0) on all exterior conducting boundaries.

        // ============================================================
        // Component 2: C0_swp_frozen_em (2D Axisymmetric, RF emw TM)
        // ============================================================
        model.component().create("comp2", true);
        model.component("comp2").geom().create("geom2", 2);
        model.component("comp2").geom("geom2").axisymmetric(true);

        model.component("comp2").geom("geom2").create("s_plasma", "Rectangle");
        model.component("comp2").geom("geom2").feature("s_plasma").set("size", new String[]{"R_swp", "H_swp"});
        model.component("comp2").geom("geom2").feature("s_plasma").set("pos", new String[]{"0", "0"});

        model.component("comp2").geom("geom2").create("s_quartz", "Rectangle");
        model.component("comp2").geom("geom2").feature("s_quartz").set("size", new String[]{"R_swp", "t_win_swp"});
        model.component("comp2").geom("geom2").feature("s_quartz").set("pos", new String[]{"0", "H_swp"});

        model.component("comp2").geom("geom2").create("s_coax", "Rectangle");
        model.component("comp2").geom("geom2").feature("s_coax").set("size", new String[]{"b_coax-a_coax", "L_coax"});
        model.component("comp2").geom("geom2").feature("s_coax").set("pos", new String[]{"a_coax", "H_swp+t_win_swp"});
        model.component("comp2").geom("geom2").run();

        model.component("comp2").variable().create("var2");
        model.component("comp2").variable("var2").set("ne_swp",
            "ne0_swp*max(1e-3, besselj(0, 2.4048255577*r/R_swp)*sin(pi*z/H_swp))");
        model.component("comp2").variable("var2").set("epsr_swp",
            "1 - (ne_swp*e_const^2/(me_const*epsilon0_const))/(omega_swp*(omega_swp - j*nu_swp))");

        // Physics: Electromagnetic Waves, Frequency Domain (emw), In-plane TM (E_r, E_z, H_phi)
        // SOL 6.2: Add Coaxial Port at z=0.180 m, r in [0.010, 0.023] m with Pin = 300 W,
        // PEC on all other metal boundaries, quartz epsr = 3.78*(1 - j*0.0002),
        // and export radial (z=0.095 m, 61 pts) & axial (r=0.030 m, 51 pts) CSVs matching efem_results/.

        return model;
    }

    public static void main(String[] args) {
        run();
    }
}
