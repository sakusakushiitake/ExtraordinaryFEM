#pragma once
#include "numerics.hpp"

namespace ef {
struct Output{
    Fields nodes,cells,series;
    Values stats;
    std::vector<std::string> warnings;
    void split(Fields &target,const std::string& name,const CVec& z){
        auto &re=target[name+"_re"],&im=target[name+"_im"];
        for(C v:z){re.push_back(v.real());im.push_back(v.imag());}
    }
    void scalar(const std::string &name,C z){
        stats[name+"_re"]=z.real();stats[name+"_im"]=z.imag();
    }
};
struct Material {
    double er,tanD,sigma,mur,source;
};
using Media=std::vector<Material>;
double inward_z(const Mesh&,int tag);
struct Guide {
    Int nodes;
    std::vector<Vec> dual; // columns M u normalized by u^T M u=1
    Vec cutoff,amplitude;
    CVec beta,operator_values;
    Int addresses;
    bool annular=false;
    int selected=0;
    double k0=0,impedance=0;
    void setup(const Mesh&,const Pattern&,int tag,double wave_number,int index,bool radial);
    void assemble(Sym<C>&,CVec&)const;
    C project(int mode,const CVec&)const;
};
inline int pressure_fields(const Values& p){
    if(get(p,"wave_pressure")<=0.)return 0;
    int n=int(get(p,"pressure_poles"));
    require(n==0 || n==4 || n==6 || n==8 || n==10,"Expected 0, 4, 6, 8 or 10 pressure poles");
    require(n==0 || get(p,"wave_pressure")==3.,"The thermal kinetic response requires wave_pressure=3");
    return get(p,"pressure_schur")?1:1+n;
}
struct ReducedPressure;
struct Pole {
    C t,b,d;
};
const std::vector<Pole>& kinetic_poles(int n);
struct Wave {
    const Mesh &m;
    const Pattern &s;
    Sym<C> a;
    std::vector<std::array<double,6>> K,M;
    std::vector<std::array<int,6>> pos;
    Int fixed;
    std::array<Guide,2> guides;
    std::array<Vec,2> ports;
    std::array<double,2> norm;
    bool radial;
    Wave(const Mesh &, const Pattern&,bool tm_mode,bool radial=false);
    Vec screening,thermal_weight;
    const std::vector<Pole>* poles=nullptr;
    std::shared_ptr<ReducedPressure> reduced;
    double omega=0.;
    double integrated_weight(const Triangle&)const;
    bool thermal()const{return s.n>m.n;}
    void pressure(const Vec& n,const Vec& temperature,double closure);
    void pressure_blocks(const Triangle&,C relative,C background);
    void zero_pressure();
    // convention e^(+i wt). Plasma conductivity in S/m at each gas node.
    void assemble_tm(const Values&,const Media&,const CVec&,const std::array<C,2>&,CVec&,CVec&,
                     std::array<CVec,2>&,bool closed=false,const CVec* cell_sigma=nullptr);
    Output tm(const Values &p,const Media &mat,const CVec &sigma,bool full=true,
              const Vec* heat_shape=nullptr);
    Output cavity(const Values&,const Media&,bool tm_mode);
    Output te(const Values &p,const Media &mat,const CVec &sigma,bool full=true);
};
Output scalar_field(const Mesh&,const Pattern&,const Values&,const Media&,const Fields&);
#ifdef EFEM_MFEM
Output mfem_reference(const Mesh&,const Values&,const Media&);
#endif
} // namespace ef
