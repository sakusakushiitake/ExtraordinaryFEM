#pragma once
#include "reacting_domain.hpp"

namespace ef::chem {
// Atom counts/s, elementary charges/s, and kg/s. Independent projection
// from signed inventories, not from normalized nonlinear residuals.
struct ConservationAudit {
    const Network& net;
    std::map<std::string,std::vector<long double>> rows;
    explicit ConservationAudit(const Network& a):net(a){
        for(auto key:{"nominal","advective","diffusive","exhaust","backflow","wafer","chamber",
                      "gas_storage","ads_storage","external","electrode","wall_gas","bulk","species_defect"})
            rows[key].resize(net.nel+2);
    }
    void add(const std::string& key,int species,double count){
        auto& r=rows.at(key);
        for(int e=0;e<=net.nel;++e)r[e]+=net.invariants[e][species]*(long double)count;
        r.back()+=net.mass[species]*(long double)count;
    }
    void electrode(double charges){
        rows["electrode"][net.nel]+=charges;
        rows["electrode"].back()-=me*charges;
    }
    void finish(Fields& out){
        for(auto& [name,r]:rows)out["audit_"+name]=Vec(r.begin(),r.end());
        for(int e=0;e<net.nel+2;++e){
            auto a=[&](const char* k){return rows.at(k)[e];};
            auto input=a("advective")+a("diffusive")+a("external")+a("backflow");
            auto wall=a("wafer")+a("chamber")+a("ads_storage")+a("electrode");
            out["audit_residual"].push_back(double(input-wall-a("exhaust")-a("gas_storage")));
            // A second identity compares CV defects against the exterior
            // ledger even before the nonlinear iteration has converged.
            out["audit_identity"].push_back(double(input-wall-a("exhaust")-a("gas_storage")+a("species_defect")));
            out["audit_interface"].push_back(double(a("wall_gas")-wall));
        }
    }
};
} // namespace ef::chem
