#pragma once
// Private template definitions included after CoupledDriver.
template<int Cn> void CoupledDriver<Cn>::mix(const Vec& before){
    auto image=pack();
    Vec delta(image.size());
    for(size_t k=0;k<image.size();++k)delta[k]=image[k]-before[k];
    if(!last_delta.empty()){
        double a=0.,b=0.;
        for(size_t k=0;k<image.size();++k){
            double d=delta[k]-last_delta[k];
            a+=delta[k]*d;b+=d*d;
        }
        if(b>0 && std::abs(a)<1.6*b){
            Vec trial=image;
            for(size_t k=0;k<trial.size();++k)trial[k]-=a/b*(image[k]-last_image[k]);
            bool ok=true;
            for(int i=0;i<n && ok;++i){
                auto z=trial.data()+13*i;
                for(int k=0;k<13;++k)if(!(z[k]>=0.))ok=false;
                if(z[1]<=0. || z[11]>1. || z[12]<=0.)ok=false;
                for(auto& v:cells[i].pos)
                    if(z[6]<v.curve->T.front() || z[6]>v.curve->T.back())ok=false;
            }
            if(ok){
                for(int i=0;i<n;++i){
                    auto z=trial.data()+13*i;
                    for(int j=0;j<7;++j)state[i][j]=z[j];
                    for(int j=0;j<4;++j)trace[j][i]=z[7+j]*mixture.Nin;
                    y[i]=z[11];Tg[i]=z[12]*Tin;
                }
                report["anderson_accepted"]++;
            }
        }
    }
    last_image.swap(image);last_delta.swap(delta);
}
template<int Cn> Vec CoupledDriver<Cn>::pack()const{
    Vec z;
    z.reserve(n*13);
    for(int i=0;i<n;++i){
        for(int j=0;j<7;++j)z.push_back(state[i][j]);
        for(int j=0;j<4;++j)z.push_back(trace[j][i]/mixture.Nin);
        z.push_back(y[i]);z.push_back(Tg[i]/Tin);
    }
    return z;
}
// Multisecant mixing on the full accepted state. Preserve positivity,
// carrier closure and rate domain. Changing the active collision basis
// creates a new driver, including its Krylov and nonlinear histories.
template<int Cn> Vec CoupledDriver<Cn>::pack_all()const{
    int stride=net.gas+3;
    Vec z;z.reserve(stride*n);
    for(int i=0;i<n;++i){
        for(int j=0;j<width;++j)z.push_back(state[i][j]);
        for(int k:gas->layout.neutral)z.push_back(gas->Y[k][i]);
        z.push_back(Tg[i]);
    }
    return z;
}
template<int Cn> void CoupledDriver<Cn>::accelerate_all(const Vec& x){
    int stride=net.gas+3;
    auto y=pack_all();
    Vec r(x.size());
    for(size_t i=0;i<r.size();++i)r[i]=y[i]-x[i];
    int depth=std::min(8,int(p.at("anderson")));
    auto d=int(residuals.size());
    if(cooldown>0){--cooldown;++report["anderson_deferred"];}
    else if(d){
        Vec factors(stride);
        for(size_t k=0;k<y.size();++k)factors[k%stride]=std::max(factors[k%stride],std::abs(x[k]));
        for(auto& a:factors)a=1./std::max(a,1.e-4);
        Vec q(x.size()),step(x.size());
        std::vector<Vec> basis,changes;
        for(int j=d-1;j>=0;--j){
            Vec diff(x.size());
            for(size_t k=0;k<x.size();++k){
                q[k]=(r[k]-residuals[j][k])*factors[k%stride];
                diff[k]=y[k]-images[j][k];
            }
            double orig=dot(q,q);
            for(size_t a=0;a<basis.size();++a){
                double w=dot(basis[a],q);
                for(size_t k=0;k<q.size();++k){q[k]-=w*basis[a][k];diff[k]-=w*changes[a][k];}
            }
            double s=std::sqrt(dot(q,q));
            if(!(s>1.e-6*std::sqrt(orig)))continue;
            double h=0.;
            for(size_t k=0;k<x.size();++k){
                q[k]/=s;diff[k]/=s;h+=q[k]*r[k]*factors[k%stride];
            }
            for(size_t k=0;k<x.size();++k)step[k]+=h*diff[k];
            basis.push_back(q);changes.push_back(std::move(diff));
        }
        double lambda=motion_limit;
        for(size_t k=0;k<x.size();++k){
            if(step[k]>0. && (signed_phi.empty() || k%stride || !signed_phi[k/stride]))lambda=std::min(lambda,.75*y[k]/step[k]);
            if(std::abs(step[k])>0)lambda=std::min(lambda,.30/(factors[k%stride]*std::abs(step[k])));
        }
        if(lambda>.02){
            Vec trial=y;
            for(size_t k=0;k<x.size();++k)trial[k]-=lambda*step[k];
            bool ok=true;
            for(int i=0;i<n;++i){
                for(auto& a:cells[i].pos)if(trial[stride*i+temp]<=a.curve->T.front() || trial[stride*i+temp]>=a.curve->T.back())ok=false;
            }
            if(ok){
                for(int i=0;i<n;++i){
                    auto* z=trial.data()+stride*i;
                    double total=0.;
                    for(int k:gas->layout.neutral)total+=z[k+2];
                    for(int k:gas->layout.neutral)z[k+2]/=total;
                }
                if(solver.stage>=4)pending=std::move(trial);
                else{unpack_all(trial);++report["anderson_accepted"];}
            }
        }
    }
    if(d==depth){residuals.erase(residuals.begin());images.erase(images.begin());}
    images.push_back(std::move(y));residuals.push_back(std::move(r));
}

template<int Cn> void CoupledDriver<Cn>::anchor_time(){
    anchor=state;
    ptc_density.resize(n);
    for(int i=0;i<n;++i){
        ptc_density[i].resize(Cn);
        for(int j=0;j<Cn;++j)ptc_density[i][j]=state[i][j+1]*scale;
    }
}

template<int Cn> void CoupledDriver<Cn>::unpack_all(const Vec& data){
    for(int i=0;i<n;++i){
        auto z=data.data()+size_t(net.gas+3)*i;
        for(int j=0;j<width;++j)state[i][j]=z[j];
        for(int k:gas->layout.neutral)gas->Y[k][i]=z[k+2];
        gas->Tg[i]=Tg[i]=z[net.gas+2];
    }
}

// History belongs to one active species layout and frozen C2 branch.
// A change of mechanism, branch or active basis constructs a new driver.
template<int Cn> int CoupledDriver<Cn>::track_front(std::vector<bool>& front,Vec& fraction,double& previous){
    bool first=fraction.empty();
    if(first)fraction.resize(n);
    int flips=0;
    unsigned active=0;
    double moved=0.,total=0.,negative=0.,maximum=0.;
    for(int i=0;i<n;++i){
        double e=state[i][1],m=state[i][Cn],f=m/(m+e);
        bool inside=m>=e;
        if(solver.stage>=4)for(int j=0;j<net.gas;++j)if(cells[i].n[j]>0.)active|=1u<<j;
        if(!first && solver.stage>=4)inside=front[i]?m>=.95*e:m>1.05*e;
        if(inside!=front[i]){++flips;moved+=g.vol[i];}
        negative+=g.vol[i]*m;
        total+=g.vol[i];
        if(!first)maximum=std::max(maximum,std::abs(f-fraction[i]));
        front[i]=inside;fraction[i]=f;
    }
    report["front_flips"]+=flips;
    report["front_reset_steps"]+=double(flips!=0);
    if(solver.stage<4)return flips?2:0;
    double change=std::abs(negative-previous)/std::max({1.e-60,negative,previous});
    previous=negative;
    bool changed=last_active!=active || previous_branch!=view->branch;
    last_active=active;previous_branch=view->branch;
    if(first)return 0;
    if(changed){++report["anderson_layout_resets"];return 2;}
    report["front_movement"]=moved/total;
    report["front_inventory_change"]=change;
    report["front_peak_change"]=maximum;
    motion_limit=1.;
    if(moved>.03*total || change>.25 || maximum>.25)return 2;
    if(moved>.002*total || change>.05 || maximum>.06){
        while(images.size()>2){images.erase(images.begin());residuals.erase(residuals.begin());}
        motion_limit=.5;
        ++report["anderson_limited"];
        return 1;
    }
    return 0;
}

template<int Cn> double CoupledDriver<Cn>::evaluate(double inv,double ramp,std::vector<Vec>& next,bool fixed,bool solve_update){
    Stopwatch timer;
    freeze(fixed);
    report["seconds_prepare"]+=timer.lap();
    CVec sigma(n);
    volume(sigma);
    report["seconds_lookup"]+=timer.lap();
    field=microwave?discharge_tm(wave,p,media,sigma,state,temp,scale):wave.te(p,media,sigma,true);
    Q=m.localize(field.nodes.at("q_mw"));
    if(ramp<1.){
        double density=dot(g.vol,Q)/std::accumulate(g.vol.begin(),g.vol.end(),0.);
        for(double& q0:Q)q0=ramp*q0+(1-ramp)*density;
    }
    report["seconds_maxwell"]+=timer.lap();
    double charge=assemble(inv);
    report["seconds_assembly"]+=timer.lap();
    if constexpr(silane){
        double stokes=report["seconds_stokes"];
        next=gas->advance(cells,charged_flux,heating,report,solve_update,true);
        report["seconds_neutrals"]-=report["seconds_stokes"]-stokes;
    }else next=neutrals();
    report["seconds_neutrals"]+=timer.lap();
    double err=std::max({charge,report["element_error"],report["neutral_residual"],report["gas_energy_error"]});
    if constexpr(silane)err=std::max({err,report["flow_update"],report["momentum_residual"],
                                     report["continuity_residual"],report["mass_error"]});
    ++report["residual_evaluations"];
    return err;
}

// Compare the plain and accelerated nonlinear residuals using exactly the
// same rate view, lagged volume flux and Stokes initial state. Missing
// vertices reject a proposal, never extend the view within a line search.
// Residual-only evaluation skips redundant neutral/energy linear solves
// during trial screening and runs them once for the winning state.
template<int Cn> double CoupledDriver<Cn>::guarded(double inv,double ramp,std::vector<Vec>& next){
    if(pending.empty())return evaluate(inv,ramp,next,false,true);
    auto plain=pack_all();
    auto ur=gas->ur,uz=gas->uz,pressure0=gas->pressure,vol=gas->volume_flow;
    auto restore=[&](){
        gas->ur=ur;gas->uz=uz;gas->pressure=pressure0;gas->volume_flow=vol;
        for(auto& x:failures)x=nullptr;
        for(auto& x:gas->batch.failure)x=nullptr;
    };
    double reference=evaluate(inv,ramp,next,false,false);
    auto proposal=std::move(pending);pending.clear();
    if(reference<get(p,"driver_tol",5.e-7)){
        // The caller may still require a strict linear step or a local
        // element check. Never pass the residual-only zero vectors as
        // the next neutral iterate in that case.
        if constexpr(silane){
            Stopwatch timer;
            next=gas->advance(cells,charged_flux,heating,report,true,false);
            report["seconds_neutrals"]+=timer.lap();
        }
        return reference;
    }
    restore();
    unpack_all(proposal);
    try{
        double trial=evaluate(inv,ramp,next,true,false);
        if(std::isfinite(trial) && trial<=reference){
            if constexpr(silane){
                Stopwatch timer;
                next=gas->advance(cells,charged_flux,heating,report,true,false);
                report["seconds_neutrals"]+=timer.lap();
            }
            ++report["anderson_accepted"];
            report["anderson_worst_ratio"]=std::max(report["anderson_worst_ratio"],trial/reference);
            consecutive_rejects=0;
            return trial;
        }
    }catch(const std::invalid_argument&){++report["anderson_domain_rejects"];}
     catch(const std::domain_error&){++report["anderson_domain_rejects"];}
     catch(const std::runtime_error&){++report["anderson_solver_rejects"];}
    ++report["anderson_rejected"];
    // Avoid paying for repeatedly rejected extrapolations. Continue
    // collecting full fixed-point differences during the cooldown.
    if(++consecutive_rejects>=2)cooldown=std::min(4,consecutive_rejects);
    restore();
    unpack_all(plain);
    return evaluate(inv,ramp,next,true,true);
}
