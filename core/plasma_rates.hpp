#pragma once
struct Coeff {
    double ion[3]{},loss[3]{},mt[3]{},elastic[3]{};
    double vibr=0.,super=0.,rot=0.,cold=0.,cold_rot=0.;
    double meta=0,diss=0,di=0,exc_A=0,exc_B=0,exc_C=0,step=0,ac=0,inertia=0,muN=0,DN=0,field=0,ei=0;
    // Phase 2A/2B rate-only product moments (no energy: the parent cost is
    // in loss[]) and native stepwise ionization of the resolved states.
    double res4=0,res2=0,n2d=0,n2p=0,n2ap=0,diss_2d=0,step4=0,step2=0,step_n2d=0,step_n2p=0;
};
// Stepwise ionization of resolved excited states [m^3/s], Te in eV.
// Ar(1s4,1s2): the rx_Ar_step prefactor and Te^0.67 law of Ar_meta with the
// state ionization energies 15.76-11.62=4.14 and 15.76-11.83=3.93 eV.
// N(2D,2P): Kimura & Kasugai (2010) Table III fits (default),
//   k43 N(2D)+e->N+ +2e = 1.7e-14 Te^0.5  exp(-13.07/Te),
//   k44 N(2P)+e->N+ +2e = 9.4e-15 Te^0.67 exp(-11.25/Te),
// times the hidden scale rx_N_step_scale (default 1, 0 disables). The fitted
// activation energies are not the energy given up by the electron: each
// event costs the physical threshold E=14.53-2.38=12.15 and 14.53-3.58=10.96
// eV (step_ev_n2d/n2p), which must match electron_loss/account. A
// non-negative legacy rx_N_step=A selects the former shared estimate
// A Te^0.5 exp(-E/Te) (Thorsteinsson & Gudmundsson 2009) with the same E.
constexpr double step_ev_res4=4.14,step_ev_res2=3.93,step_ev_n2d=12.15,step_ev_n2p=10.96;
constexpr double kimura_k43=1.7e-14,kimura_e43=13.07,kimura_k44=9.4e-15,kimura_e44=11.25;
void excited_steps(Coeff& c,double t,bool ar,bool nitrogen,double prefactor,double n_prefactor,double n_scale){
    if(ar){
        double a=prefactor*std::pow(t,.67);
        c.step4=a*std::exp(-step_ev_res4/t);c.step2=a*std::exp(-step_ev_res2/t);
    }
    if(nitrogen){
        if(n_prefactor>=0.){
            double b=n_prefactor*std::sqrt(t);
            c.step_n2d=b*std::exp(-step_ev_n2d/t);c.step_n2p=b*std::exp(-step_ev_n2p/t);
        }else{
            c.step_n2d=n_scale*kimura_k43*std::sqrt(t)*std::exp(-kimura_e43/t);
            c.step_n2p=n_scale*kimura_k44*std::pow(t,.67)*std::exp(-kimura_e44/t);
        }
    }
}
// Escape factor of a Doppler resonance line at line-centre optical depth tau.
// mode 0 continuous interpolation, 1 optically thin, 2 Holstein asymptote.
double escape_factor(double tau,int mode){
    if(mode==1)return 1.;
    if(mode==2)return std::min(1.,1.60/(std::max(tau,1.e-12)*std::sqrt(pi*std::log(std::max(tau,1.0001)))));
    return 1./(1.+tau*std::sqrt(pi*std::log(1.+tau))/1.60);
}
struct Rates{
    const Vec &T;
    Vec X={0.},gasT,fractions,dissociation,Ev;
    bool local=false;
    std::vector<Coeff> table;
    std::map<std::string,std::pair<int,const Vec*>> ledger;
    Rates(const Fields&data,const Values& p):T(data.at("temperature")){
        if(data.contains("ionization_grid"))X=data.at("ionization_grid");
        size_t rows=T.size()*X.size();
        if(data.contains("vibration_energy_grid")){
            Ev=data.at("vibration_energy_grid");
            require(Ev.size()>=2 && Ev.size()<=24 && std::is_sorted(Ev.begin(),Ev.end()),"Invalid vibration axis");
            rows*=Ev.size();
        }
        local=data.contains("tg_grid");
        if(local){
            gasT=data.at("tg_grid");fractions=data.at("fraction_grid");dissociation=data.at("dissociation_grid");
            for(const auto *a:{&gasT,&fractions,&dissociation}){
                require(!a->empty() && a->size()<=10 && std::is_sorted(a->begin(),a->end()),"Invalid gas table axis");
                rows*=a->size();
            }
        }
        require(T.size()>1 && T[0]>0 && std::is_sorted(T.begin(),T.end()),"Invalid temperature grid");
        require(!X.empty() && X.front()==0 && std::is_sorted(X.begin(),X.end()),"Invalid ionization grid");
        for(const auto &[name,v]:data)
            if(!name.starts_with("rx_") && name!="temperature" && name!="ionization_grid" &&
               name!="vibration_energy_grid" && name!="tg_grid" && name!="fraction_grid" && name!="dissociation_grid")
                require(v.size()==rows,"Inconsistent rate lengths");
        for(const auto& [key,rate]:data)if(key.ends_with("_loss")){
            int s=0;
            for(std::string gas:{"Ar_","N2_","N_"}){
                if(key.starts_with(gas) && key!=gas+"loss")ledger[key.substr(0,key.size()-5)]={s,&rate};
                ++s;
            }
        }
        bool ar_two_state=get(p,"ar_res_two_state")!=0.,n_resolved=get(p,"n_exc_resolved")!=0.;
        for(size_t i=0;i<rows;++i){
            Coeff c;
            auto f=[&](const std::string&name){auto it=data.find(name);return it==data.end()?0.:it->second[i];};
            int j=0;
            for(std::string gas:{"Ar","N2","N"}){
                c.ion[j]=f(gas+"_ion");c.loss[j]=f(gas+"_loss");
                c.mt[j]=f(gas+"_mt");c.elastic[j]=f(gas+"_elastic");++j;
            }
            c.vibr=f("N2_vibration_loss");c.super=f("N2_superelastic_loss");
            c.rot=f("N2_rotation_loss");c.cold=f("cold_extension");c.cold_rot=c.cold*c.rot;
            c.meta=f("Ar_meta");c.diss=f("N2_diss");c.di=f("N2_di");c.exc_A=f("N2_A");
            c.exc_B=f("N2_B");c.exc_C=f("N2_C");
            double t=T[i%T.size()];
            c.step=get(p,"rx_Ar_step",6.80e-15)*std::pow(t,.67)*std::exp(-4.20/t);
            if(ar_two_state || n_resolved){
                c.res4=f("Ar_res4");c.res2=f("Ar_res2");
                c.n2d=f("N_2D");c.n2p=f("N_2P");c.n2ap=f("N2_ap");c.diss_2d=f("N2_diss_2D");
                excited_steps(c,t,ar_two_state,n_resolved,get(p,"rx_Ar_step",6.80e-15),get(p,"rx_N_step",-1.),
                              get(p,"rx_N_step_scale",1.));
            }
            c.ac=f("ac_collision_N");c.inertia=f("ac_inertia");
            c.muN=f("mobility_N");c.DN=f("diffusion_N");
            c.field=f("field_td");c.ei=f("ei_momentum_N");
            table.push_back(c);
        }
    }
    static Coeff blend(const Coeff&a,const Coeff&b,double s){
        auto mix=[s](double l,double r){return l+s*(r-l);};
        Coeff c;
        for(int k=0;k<3;++k){
            c.ion[k]=mix(a.ion[k],b.ion[k]);c.loss[k]=mix(a.loss[k],b.loss[k]);
            c.mt[k]=mix(a.mt[k],b.mt[k]);c.elastic[k]=mix(a.elastic[k],b.elastic[k]);
        }
        c.vibr=mix(a.vibr,b.vibr);c.super=mix(a.super,b.super);c.rot=mix(a.rot,b.rot);c.cold=mix(a.cold,b.cold);
        c.cold_rot=mix(a.cold_rot,b.cold_rot);
        c.meta=mix(a.meta,b.meta);c.diss=mix(a.diss,b.diss);c.di=mix(a.di,b.di);
        c.exc_B=mix(a.exc_B,b.exc_B);c.exc_C=mix(a.exc_C,b.exc_C);
        c.step=mix(a.step,b.step);c.exc_A=mix(a.exc_A,b.exc_A);
        c.ac=mix(a.ac,b.ac);c.inertia=mix(a.inertia,b.inertia);
        c.muN=mix(a.muN,b.muN);c.DN=mix(a.DN,b.DN);
        c.field=mix(a.field,b.field);c.ei=mix(a.ei,b.ei);
        c.res4=mix(a.res4,b.res4);c.res2=mix(a.res2,b.res2);
        c.n2d=mix(a.n2d,b.n2d);c.n2p=mix(a.n2p,b.n2p);c.n2ap=mix(a.n2ap,b.n2ap);c.diss_2d=mix(a.diss_2d,b.diss_2d);
        c.step4=mix(a.step4,b.step4);c.step2=mix(a.step2,b.step2);
        c.step_n2d=mix(a.step_n2d,b.step_n2d);c.step_n2p=mix(a.step_n2p,b.step_n2p);
        return c;
    }
    struct Stencil {
        int n=1;
        std::array<int,32> row{};
        std::array<double,32> weight={1.};
        bool outside=false;
        void expand(const Vec& axis,double value){
            if(axis.empty())return;
            outside|=value<axis.front()-1.e-10 || value>axis.back()+1.e-10;
            if(axis.size()==1)return;
            int last=(int)axis.size()-1;
            int j=std::clamp(int(std::upper_bound(axis.begin(),axis.end(),value)-axis.begin()),1,last);
            double t=std::clamp((value-axis[j-1])/(axis[j]-axis[j-1]),0.,1.);
            int size=n;
            for(int i=0;i<size;++i){
                row[i]=row[i]*(int)axis.size()+j-1;
                if(t>=1.)++row[i];
                else if(t>0.){
                    row[n]=row[i]+1;weight[n++]=weight[i]*t;
                    weight[i]*=1-t;
                }
            }
        }
    };
    Stencil stencil(double ar,double n2,double n,double Tg,double x,double ev)const{
        Stencil z;
        double nit=n2+.5*n;
        z.expand(gasT,Tg);
        z.expand(fractions,nit/std::max(1.,ar+nit));
        z.expand(dissociation,.5*n/std::max(1.,nit));
        z.expand(Ev,ev);
        if(X.size()>1)z.expand(X,x);
        return z;
    }
    Coeff operator()(double t,const Stencil& s) const{
        if(t<T.front())t=T.front();
        if(t>T.back())t=T.back();
        size_t j=std::min(T.size()-1,size_t(std::upper_bound(T.begin(),T.end(),t)-T.begin()));
        double a=(t-T[j-1])/(T[j]-T[j-1]);
        auto row=[&](int k){
            size_t b=s.row[k]*T.size()+j;
            return blend(table[b-1],table[b],a);
        };
        Coeff v=row(0);
        double cumulative=s.weight[0];
        for(int k=1;k<s.n;++k){
            cumulative+=s.weight[k];
            v=blend(v,row(k),s.weight[k]/cumulative);
        }
        return v;
    }
};
