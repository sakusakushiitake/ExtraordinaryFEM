#pragma once
#include "fields.hpp"

namespace ef {
constexpr double energy_goal=2.e-6, transport_goal=1.e-19;

// A small clipped update alone does not certify a solution. At the last
// allowed step the actual balance may already satisfy the requested accuracy.
inline bool energy_converged(double update,double residual,bool limit){
    return std::isfinite(update) && std::isfinite(residual) &&
           residual<energy_goal && (update<energy_goal || limit);
}

struct ActiveEquations {
    bool em,charge,gas,mixture,vibration,profile;
    double tolerance;
    bool two_moment_vdf=false;
};
inline double imbalance(const Vec& lhs,const Vec& rhs,double scale){
    double total=0.;
    for(size_t i=0;i<lhs.size();++i)total+=std::abs(lhs[i]-rhs[i]);
    return total/std::max(1.e-15,std::abs(scale));
}
inline void certify_final(Output& out,const ActiveEquations* mask=nullptr){
    auto& s=out.stats;
    s["post_finish_check_failed"]=0.;
    if(!get(s,"converged"))return;
    auto check=[&](const char* key,double bound){
        double value=get(s,key);
        if(!std::isfinite(value) || std::abs(value)>bound){
            s[std::string("post_finish_failed_")+key]=1.;
            s["post_finish_check_failed"]=1.;
        }
    };
    if(mask){
        auto mandatory=[&](const char* key,double bound){
            if(s.contains(key))check(key,bound);
            else {
                s[std::string("post_finish_missing_")+key]=1.;
                s["post_finish_check_failed"]=1.;
            }
        };
        for(auto key:{"energy_error","particle_error","N_balance_error","cost_error","rf_balance_error"})
            mandatory(key,.01);
        mandatory("energy_local_residual",energy_goal);
        mandatory("rf_charge_error",1.e-5);
        if(mask->em)mandatory("em_error",.005);
        if(mask->gas){mandatory("gas_energy_error",.01);mandatory("thermal_limited",0.);
            mandatory("gas_heat_local_residual",.01);}
        if(mask->charge)for(auto k:{"poisson_error","current_divergence","ion_local_error"})mandatory(k,.01);
        if(mask->mixture)for(auto k:{"element_error","element_local_error"})mandatory(k,.01);
        if(mask->vibration)mandatory("vibration_error",.01);
        if(mask->two_moment_vdf){
            for(auto key:{"vibration_error","vibration_lo_error","vibration_hi_error","gas_energy_error"})
                mandatory(key,std::nextafter(.001,0.));
        }
        if(mask->profile)mandatory("rf_profile_residual",mask->tolerance);
    }
    check("em_error",.005);
    check("rf_charge_error",1.e-5);
    for(auto key:{"energy_error","gas_energy_error","rf_balance_error","particle_error",
                  "N_balance_error","element_error","element_local_error","vibration_error",
                  "poisson_error","current_divergence","ion_local_error","arn_balance_error"})check(key,.01);
    check("thermal_limited",0.);
    for(auto key:{"energy_exact_at_exit","rf_exact_at_exit","bias_field_exact","transport_exact_at_exit"})
        if(get(s,key,mask?0.:1.)!=1.){
            s[std::string("post_finish_failed_")+key]=1.;
            s["post_finish_check_failed"]=1.;
        }
    if(s["post_finish_check_failed"]){
        s["converged"]=0.;
        out.warnings.emplace_back("post_finish_check_failed");
    }
}

} // namespace ef
