#pragma once
struct State {
    int n;
    IonVecs ni;
    Vec Te,Tg,N,ArM,N2A,electron,phi,mix,ev,ev_hi;
    std::vector<Vec> aux;
    const Mechanism& rx;
    State(int n,const Values&p,const Fields&init,const Mechanism& network):n(n),Te(n,get(p,"te_initial")),Tg(n,get(p,"gas_temperature")),
        N(n),ArM(n),N2A(n),aux(network.tracers.size(),Vec(n)),rx(network){
        double frac=get(p,"fraction_n2"),seed=get(p,"ne_initial");
        // Phase 4: optional N4+ (slot 3) and N3+ (slot 4) start empty.
        ni.resize(ion_metadata(p).size());
        ni[0].assign(n,seed*(1-frac));ni[1].assign(n,seed*frac);ni[2].assign(n,0.);
        for(size_t k=3;k<ni.size();++k)ni[k].assign(n,0.);
        auto read=[&](const std::string &key,Vec&x){
            if(!init.contains(key))return;
            const auto& val=init.at(key);require((int)val.size()==n && minimum(val)>=0 && std::isfinite(maximum(val)),"Invalid checkpoint");
            x=val;
        };
        for(int k=0;k<(int)ni.size();++k)read(ions[k],ni[k]);
        if(get(p,"space_charge") && init.contains("electron")){
            read("electron",electron);
            require(minimum(electron)>0,"Nonpositive checkpoint electron density");
            phi=init.at("phi_bulk");
            require((int)phi.size()==n,"Invalid bulk potential");
        }
        for(size_t i=0;i<aux.size();++i)read(rx.tracers[i].name,aux[i]);
        if(get(p,"vibration")){
            ev.assign(n,.025);
            read("vibration_energy",ev);
        }
        if(get(p,"reactive_mixture")){
            mix.assign(n,frac);
            read("N2_equivalent",mix);
            require(maximum(mix)<=1.,"Invalid nitrogen feed fraction");
        }
        read("Te",Te);read("Tg",Tg);read("N",N);read("Ar_meta",ArM);read("N2_A",N2A);
        for(double& t:Te)t=admissible_Te(t);
        if(get(p,"two_moment_vdf")){
            ev_hi.resize(n);
            for(int i=0;i<n;++i){
                auto b=Vibrations::thermal_v4(Tg[i]);
                if(!init.contains("vibration_energy"))ev[i]=b.lo;
                ev_hi[i]=b.hi;
            }
            read("vibration_energy_hi",ev_hi);
            for(int i=0;i<n;++i)require(ev[i]/Vibrations::morse(7)+ev_hi[i]/Vibrations::morse(45)<=1.,
                                         "Unrealizable V4 checkpoint");
        }
        require(minimum(Te)>.01 && minimum(Tg)>1,"Checkpoint temperatures must be positive");
    }
    std::vector<Vec*> parts(){
        std::vector<Vec*> a{&ni[0],&ni[1],&ni[2]};
        for(size_t k=3;k<ni.size();++k)a.push_back(&ni[k]);
        for(Vec* x:{&Te,&Tg,&N,&ArM,&N2A})a.push_back(x);
        if(!electron.empty()){a.push_back(&electron);a.push_back(&phi);}
        if(!mix.empty())a.push_back(&mix);
        if(!ev.empty())a.push_back(&ev);
        if(!ev_hi.empty())a.push_back(&ev_hi);
        for(auto& x:aux)a.push_back(&x);
        return a;
    }
    Vec packed(){
        Vec out;out.reserve(8*n);
        for(auto f:parts())out.insert(out.end(),f->begin(),f->end());
        return out;
    }
    Fields fields()const{
        Fields out={{"Te",Te},{"Tg",Tg},{"N",N},{"Ar_meta",ArM},{"N2_A",N2A},
            {ions[0],ni[0]},{ions[1],ni[1]},{ions[2],ni[2]}};
        for(size_t k=3;k<ni.size();++k)out[ions[k]]=ni[k];
        for(size_t i=0;i<aux.size();++i)out[rx.tracers[i].name]=aux[i];
        if(!ev.empty())out["vibration_energy"]=ev;
        if(!ev_hi.empty())out["vibration_energy_hi"]=ev_hi;
        if(!mix.empty())out["N2_equivalent"]=mix;
        if(!electron.empty()){out["electron"]=electron;out["phi_bulk"]=phi;}
        return out;
    }
};
