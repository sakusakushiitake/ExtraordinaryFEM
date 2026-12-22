#pragma once
#include "transport.hpp"

namespace ef {
// Auxiliary thermodynamic table, with a separate (finer) vibrational axis
// from the electron kinetic table. All energies are relative to N2(X,v=0).
struct Vibrations {
    struct Point {
        int index;
        double t;
        double operator()(const Vec& a,int start=0)const{
            return std::lerp(a[index+start],a[index+start+1],t);
        }
    };
    static Point locate(const Vec& grid, double x){
        int j=std::clamp(int(std::upper_bound(grid.begin(),grid.end(),x)-grid.begin())-1,0,int(grid.size())-2);
        return {j,std::clamp((x-grid[j])/(grid[j+1]-grid[j]),0.,1.)};
    }
    struct Local {
        double T=0.,p0=1.,last=0.,cx=0.,cx_energy=0.,vt=0.;
        double p1=0.,p46=0.,e46=0.,vv=0.;
    };
    bool active=false,level=false;
    bool vv_active=false;
    Vec phi_vv;
    double atom=1.,molecule=1.,inlet=0.;
    std::array<double,3> quench{};
    Vec T,Tv,E,p0,last,k_m,k_a,k_c,k_ce;
    double e1=.289;
    Vec p1_tab,p46_tab,e46_tab;
    std::vector<Local> gas;
    explicit Vibrations(int n,const Fields& data,const Values& p) {
        active=get(p,"vibration")!=0.;
        if(!active)return;
        level=get(p,"vib_charge")!=0.;
        quench={get(p,"vibration_wafer"),get(p,"vibration_wall"),get(p,"vibration_window")};
        atom=get(p,"vt_atoms",1.);
        molecule=get(p,"vt_molecules",1.);
        T=data.at("rx_vib_T");Tv=data.at("rx_vib_Tv");E=data.at("rx_vib_E");p0=data.at("rx_vib_p0");
        last=data.at("rx_vib_pmax");k_m=data.at("rx_vib_km");k_a=data.at("rx_vib_ka");
        k_c=data.at("rx_vib_ct");k_ce=data.at("rx_vib_ctv");
        auto optional=[&](const char* key,Vec& table){
            if(!data.contains(key))return;
            table=data.at(key);
            require(table.size()==E.size(),"Invalid vibrational moments");
        };
        optional("rx_vib_p1",p1_tab);
        optional("rx_vib_p46",p46_tab);
        optional("rx_vib_e46",e46_tab);
        if(data.contains("rx_vib_E1"))e1=data.at("rx_vib_E1").at(0);
        for(auto& a:{&T,&Tv,&E})require(a->size()>1 && std::is_sorted(a->begin(),a->end()),"Invalid vibration grid");
        for(auto& a:{&p0,&last,&Tv,&k_c,&k_ce})require(a->size()==E.size(),"Invalid vibration table");
        if(data.contains("rx_vib_v4")){
            double change=get(p,"vib_ct_v4_rate",1.2e-17)-data.at("rx_vib_v4").at(0);
            if(change!=0.)for(size_t i=0;i<E.size();++i){
                k_c[i]+=change*data.at("rx_vib_tail").at(i);
                k_ce[i]+=change*data.at("rx_vib_tail_energy").at(i);
            }
        }
        require(k_m.size()==E.size()*T.size() && k_a.size()==k_m.size(),"Invalid V-T rates");
        vv_active=get(p,"vv_heating")!=0.;
        if(vv_active){
            require(data.contains("rx_vib_phi_vv"),"Missing V-V heating table");
            phi_vv=data.at("rx_vib_phi_vv");
            require(phi_vv.size()==E.size()*T.size(),"Invalid V-V heating table");
        }
        inlet=locate(Tv,get(p,"gas_temperature"))(E);
        gas.resize(n);
    }
    void update(int i,double energy,double ar,double n2,double N,double Tg,double constant){
        auto t=locate(T,Tg),v=locate(E,energy);
        auto rate=[&](const Vec& k){
            return std::lerp(v(k,t.index*E.size()),v(k,(t.index+1)*E.size()),t.t);
        };
        auto& a=gas[i];
        a.T=v(Tv);a.p0=v(p0);a.last=v(last);
        a.vv=vv_active?(1./Tg-1./a.T)*rate(phi_vv):0.;
        if(!p1_tab.empty())a.p1=v(p1_tab);
        if(!p46_tab.empty())a.p46=v(p46_tab);
        if(!e46_tab.empty())a.e46=v(e46_tab);
        a.cx=level?v(k_c):constant;
        a.cx_energy=level?v(k_ce):constant*energy;
        a.vt=molecule*(ar+n2)*rate(k_m)+atom*N*rate(k_a);
    }
    double transfer(int i,double constant)const{return active?gas[i].cx:constant;}
};
} // namespace ef
