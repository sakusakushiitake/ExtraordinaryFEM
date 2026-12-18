// COMSOL 6.4 / v2027 Java API Template — Case C1 (Simple Cylindrical 13.56 MHz Pure Ar ICP)
// Matches benchmarks/comsol_pack/cases_spec.json exactly.
// Cross sections: import benchmarks/comsol_pack/inputs/iaa2023_Ar_bolsig.txt (CC BY 4.0 IAA-2023).

import com.comsol.model.*;
import com.comsol.model.util.*;

public class C1_PureArICP {
    public static Model run() {
        Model model = ModelUtil.create("C1_PureArICP");
        model.label("C1_PureArICP.mph");

        // --- Operating Parameters (sweep over cases_spec.json points) ---
        model.param().set("f0", "13.56[MHz]");
        model.param().set("p_gas", "20*0.133322368421[Pa]"); // 20 mTorr or 50 mTorr
        model.param().set("P_abs", "300[W]");                // 100 W or 300 W (absorbed power plane!)
        model.param().set("Tg", "300[K]");
        model.param().set("Tw", "300[K]");
        model.param().set("R_ch", "0.150[m]");
        model.param().set("H_ch", "0.080[m]");
        model.param().set("t_win", "0.015[m]");
        model.param().set("H_sh", "0.060[m]");

        model.component().create("comp1", true);
        model.component("comp1").geom().create("geom1", 2);
        model.component("comp1").geom("geom1").axisymmetric(true);

        // Identical 2D axisymmetric geometry to C0_icp_frozen_em
        model.component("comp1").geom("geom1").create("r_plasma", "Rectangle");
        model.component("comp1").geom("geom1").feature("r_plasma").set("size", new String[]{"R_ch", "H_ch"});
        model.component("comp1").geom("geom1").create("r_quartz", "Rectangle");
        model.component("comp1").geom("geom1").feature("r_quartz").set("size", new String[]{"R_ch", "t_win"});
        model.component("comp1").geom("geom1").feature("r_quartz").set("pos", new String[]{"0", "H_ch"});
        model.component("comp1").geom("geom1").create("r_air", "Rectangle");
        model.component("comp1").geom("geom1").feature("r_air").set("size", new String[]{"R_ch", "H_sh"});
        model.component("comp1").geom("geom1").feature("r_air").set("pos", new String[]{"0", "H_ch+t_win"});

        double[] coilR = {0.030, 0.060, 0.090, 0.120};
        for (int k = 0; k < coilR.length; k++) {
            String tag = "r_coil" + (k + 1);
            model.component("comp1").geom("geom1").create(tag, "Rectangle");
            model.component("comp1").geom("geom1").feature(tag).set("size", new String[]{"0.010", "0.010"});
            model.component("comp1").geom("geom1").feature(tag).set("pos", new String[]{String.valueOf(coilR[k] - 0.005), "0.100"});
        }
        model.component("comp1").geom("geom1").run();

        // SOL 6.2 Setup Checklist:
        // 1. Add Plasma Module -> Inductively Coupled Plasma (plas / mf) on comp1.
        // 2. Import Cross Sections from inputs/iaa2023_Ar_bolsig.txt (SHA-256 pinned).
        // 3. Configure species: e, Ar+, Ar* (Ar_meta = Ar/8 + Ar/9), Ar (mass constraint).
        //    Add stepwise ionization Ar* + e -> Ar+ + 2e (k = 6.8e-15 * Te^0.67 * exp(-4.20/Te) [m^3/s])
        //    and pooling 2 Ar* -> Ar+ + Ar + e (k = 6.2e-16 [m^3/s]).
        // 4. Power constraint: set Coil Power / Total Deposited Electron Power = P_abs (100/300 W)
        //    with zero coil resistance and PEC outer shield (matching EFEM icp_power_plane="absorbed").
        // 5. Wall BCs: Grounded metal walls at z=0 and r=0.150 m (phi=0, gamma_e=0);
        //    Dielectric Surface Charge Accumulation at z=0.080 m (quartz interface).
        // 6. Run first with Maxwellian EEDF (20mTorr/100W, 20mTorr/300W, 50mTorr/300W),
        //    then with Two-Term Boltzmann EEDF (20mTorr/300W, 50mTorr/300W).
        // 7. Export radial (z=0.040 m, 61 pts) and axial (r=0, 41 pts) CSVs + summary JSON.

        return model;
    }

    public static void main(String[] args) {
        run();
    }
}
