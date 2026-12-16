#pragma once
#include "kinetic.hpp"
#include "transport.hpp"

namespace ef::kinetic {
std::array<double,2> pic_ion_cross_sections(double lab,bool phelps_ion);
// Energy-resolved total and partial electron-neutral cross sections.
// Arrays have target order Ar, N2, N. The last two entries distinguish
// dissociative ionization and dissociation of molecular nitrogen.
using Densities=std::array<double,3>;
enum Channel {Momentum,Excitation,Metastable,Vibration,Rotation,Dissociation,Ionization,DissociativeIonization,Attachment};
struct ElectronEvent {
    int gas=0,type=0;
    double loss=0.;
    bool creates_ion()const{return type==Ionization || type==DissociativeIonization;}
};
struct ELevel {
    double total=0,ion=0,di=0,diss=0,meta=0,loss=0;
};
struct ETable {
    static constexpr Densities gas_mass={39.948*amu,28.0134*amu,14.0067*amu};
    bool forward;
    double de;
    int n;
    std::vector<std::array<ELevel,3>> partial;
    // Per-energy, per-gas cumulative distribution of collision channels.
    struct Choice {double sigma;ElectronEvent event;};
    std::vector<Choice> choices;
    Int start;
    Densities nu_max{};
    ETable(double step,const Int& gases,const Int& types,const Vec& thresholds,const std::vector<Vec>& xs,bool anisotropic=false);
    double bound(const Densities& density)const{
        return density[0]*nu_max[0]+density[1]*nu_max[1]+density[2]*nu_max[2];
    }
    int bin(double energy)const{
        return energy<n*de?static_cast<int>(energy/de):n-1;
    }
    // Select at most one physical event from one Poisson candidate.
    // Cross sections are constant inside a narrow energy bin. The true
    // relative electron speed determines the rate, not the bin centre.
    bool collide(const Densities& N,double tg,double upper,V3& v,V3& daughter,
                 Random& rng,ElectronEvent& event,bool opb=false)const;
};
// Independent homogeneous mixture. The rates are preweighted by target
// mole fraction, so the majorant scales with total neutral density only.
struct GasTable {
    int n;
    double de,max_rate=0.;
    Vec mass,ion,attachment;
    Int start;
    std::vector<ETable::Choice> choices;
    GasTable(double step,const Vec& masses,const Vec& fractions,const Int& gases,
             const Int& types,const Vec& loss,const std::vector<Vec>& cross);
    int bin(double energy)const{return std::min(int(energy/de),n-1);}
    bool collide(double density,double tg,double upper,V3& v,V3& child,
                 Random& rng,ElectronEvent& event,bool opb)const;
};
Output swarm_mc(const Values&,const GasTable&,const Vec&,const Vec&,const Vec&);
Output recover_tm(const Mesh&,const Values&,const Fields&,const Fields&);
Output swarm_mc(const Values&,const ETable&,const Vec&,const Vec&,const Vec&);
Output electron_mc(const Mesh&,const Values&,const Fields&,const Fields&,const Fields&,
                   const ETable&,const Vec&,const Vec&,const std::vector<Vec>&);
Output pic(const Values&,const Fields&,const ETable&,Progress);
}
