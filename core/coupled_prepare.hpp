#pragma once
// Private template definitions included after CoupledDriver.
template<int Cn> void CoupledDriver<Cn>::freeze(bool fixed){
    Stopwatch stage;
    double gas_time=0.;
    const bool fast=solver.stage>=2;
    const int team=fast?workers:1;
    const double Tminus=get(p,"negative_ion_temperature");
    moment::Requests query;
    if constexpr(silane){
        for(int i=0;i<n;++i)for(int j=0;j<Cn;++j)cells[i].n[j]=scale*state[i][j+1];
        Stopwatch gas_timer;
        gas->freeze(cells,fast?team:0);
        gas_time=gas_timer.lap();
        if(gas->fixed_feed)Tg=gas->Tg;
    }
    #pragma omp parallel for schedule(static) num_threads(team) if(team>1)
    for(int i=0;i<n;++i)try{
        auto& c=cells[i];auto& x=state[i];
        c.Tg=Tg[i];c.N=pressure/(kb*Tg[i]);
        c.tm=kb/q*(Tminus?Tminus:Tg[i]);
        auto& a=c.n;
        for(int j=0;j<Cn;++j)a[j]=scale*x[j+1];
        if constexpr(silane){
            for(int j=0;j<Cn-1;++j){
                if(K0.size()==Cn-1)c.mobility[j]=nstp*K0.at(j)/c.N;
                else{
                    double resistance=0.;
                    for(int k=Cn;k<net.gas;++k)resistance+=a[k]/K0[gas->layout.neutral.size()*j+k-Cn];
                    require(resistance>0.,"Invalid Blanc mixture");
                    c.mobility[j]=nstp/resistance;
                }
            }
            auto& id=gas->layout;
            double ar=a[id.ar],si=a[id.silane],rest=0.,inverse=0.;
            for(int k:id.neutral)if(k!=id.ar && k!=id.silane){
                rest+=a[k];inverse+=a[k]*amu/net.mass[k];
            }
            // Inactive spectators are grouped with H2. For the promoted
            // elastic family the two sufficient statistics are count
            // and inverse-mass weighted count.
            c.point={ar/(ar+(si+rest)),si+rest>0?si/(si+rest):0.,Tg[i]};
            if(catalogue){
                // Stick coordinates give nonnegative, unit-sum vertices even
                // on absent-species faces. The residual group maps to H2.
                for(size_t l=0;l<active_targets.size();++l){
                    double tail=0.;
                    for(int k:id.neutral)if(k!=id.ar && k!=id.silane &&
                        std::find(active_targets.begin(),active_targets.begin()+l,k)==active_targets.begin()+l)tail+=a[k];
                    c.point.push_back(tail?a[active_targets[l]]/tail:0.);
                }
            }else if(get(p,"promoted"))c.point.push_back(rest?inverse/rest:amu/net.mass[id.hydrogen]);
        }else{
        for(int j=0;j<4;++j)a[j+7]=trace[j][i];
        double atoms=.5*(a[3]+a[4]+a[7]+a[10]);
        double W=mixture.W[i]=c.N-atoms;
        mixture.nitrogen_bound[i]=a[2]+a[8]+atoms;
        a[5]=(1.-y[i])*W-a[1]-a[9];
        a[6]=y[i]*W-mixture.nitrogen_bound[i];
        require(a[5]>=0 && a[6]>=0 && W>0,"Ground-state depletion: reduce continuation step");
        double sum=a[5]+a[6]+a[7];
        for(int j=0;j<4;++j)c.mobility[j]=nstp*sum/(c.N*(a[5]/K0[j*3]+a[7]/K0[j*3+1]+a[6]/K0[j*3+2]));
        c.point={(a[6]+a[7])/sum,a[6]+a[7]>0?a[7]/(a[6]+a[7]):0.,Tg[i]};
        }
        if(get(p,"cache_coulomb")){
            c.point.push_back(a[0]/c.N);
            c.point.push_back((a[1]+a[2]+a[3]+a[4])/c.N);
        }
        c.pos.clear();
    }catch(...){failures[i]=std::current_exception();}
    for(auto& error:failures)if(error)std::rethrow_exception(error);
    double nodes=stage.lap();
    // The map owns stable vertex addresses until the published view is
    // bound. Vertex IDs and weights are local to this freeze, never reused
    // across different views. Per-thread boxes merge in canonical order.
    struct Bound {double lo,hi;const moment::Curve* curve;};
    struct Weight {Bound* vertex;double weight;};
    std::vector<std::map<Vec,Bound>> boxes(fast?team:0);
    const size_t stride=provider.axes.size()+1;
    if(fast && stride*size_t(n)*sizeof(Weight)>32*moment::MiB)
        throw std::runtime_error("C2 stencil scratch budget exceeded");
    std::vector<Weight> weights(fast?n*stride:0);
    if(fixed){
        // Anderson guard: same immutable view, reject any new C2 vertex.
        for(auto& c:cells)c.pos=view->locate(c.point);
        report["seconds_prepare_locate"]+=stage.lap();
        report["seconds_prepare_properties"]+=gas_time;
        report["seconds_prepare_composition"]+=nodes-gas_time;
        return;
    }
    if(fast){
        #pragma omp parallel for schedule(static) num_threads(team) if(team>1)
        for(int i=0;i<n;++i)try{
            auto& box=boxes[omp_get_thread_num()];
            auto slot=i*stride;
            double t=state[i][temp];
            moment::simplex(provider.axes,cells[i].point,[&](const Vec& key,double w){
                auto& bound=box.try_emplace(key,Bound{t,t,nullptr}).first->second;
                bound.lo=std::min(bound.lo,t);bound.hi=std::max(bound.hi,t);
                weights[slot++]={&bound,w};
            });
        }catch(...){failures[i]=std::current_exception();}
        for(auto& error:failures)if(error)std::rethrow_exception(error);
        for(auto& box:boxes)for(auto& [key,b]:box){
            auto& range=query.bounds.try_emplace(key,b.lo,b.hi).first->second;
            range.first=std::min(range.first,b.lo);
            range.second=std::max(range.second,b.hi);
        }
        require(query.bounds.size()<=32*moment::MiB/1024,"ICP vertex scratch budget exceeded");
        report["stencil_bytes"]=double(weights.size()*sizeof(Weight));
    }else for(int i=0;i<n;++i)query.add(provider.axes,cells[i].point,state[i][temp]);
    auto rows=query.rows();
    double request_time=stage.lap();
    view.reset();
    view=provider.prepare(rows);
    double provider_time=stage.lap();
    columns.clear();
    if constexpr(silane){
        for(auto& key:{"mobility_N","diffusion_N","recoil_energy_N","mobility_ac_real_N","mobility_ac_imag_N",
                       "loss/Ar","loss/SiH4/5","field_td","ionization_N"})
            columns.push_back(catalogue && !view->columns.contains(key)?view->columns.at("field_td"):view->columns.at(key));
    }else for(auto& key:{"mobility_N","diffusion_N","recoil_energy_N","mobility_ac_real_N","mobility_ac_imag_N",
                   "loss/Ar","loss/O2","loss/O","loss/O2/52"})columns.push_back(view->columns.at(key));
    for(auto& key:channels)columns.push_back(view->columns.at(key));
    if(catalogue){
        loss_targets.clear();
        for(int k=Cn;k<net.gas;++k)for(bool attachment:{false,true}){
            auto key=(attachment?"attachment/":"unassigned/")+names[k];
            if(view->columns.contains(key)){
                loss_targets.push_back(attachment?-k:k);columns.push_back(view->columns.at(key));
            }
        }
        for(auto& c:cells){c.moments.resize(columns.size());c.sensitivity.resize(columns.size());}
    }
    double mapping=stage.lap();
    if(fast){
        for(auto& box:boxes)for(auto& [key,b]:box)b.curve=view->curves.at(key).get();
        for(auto& c:cells)c.pos.reserve(stride);
        #pragma omp parallel for schedule(static) num_threads(team) if(team>1)
        for(int i=0;i<n;++i)for(size_t k=i*stride;k<(i+1)*stride;++k){
            auto& a=weights[k];if(!a.vertex)break;
            cells[i].pos.push_back({a.vertex->curve,a.weight});
        }
    }else for(auto& c:cells)c.pos=view->locate(c.point);
    report["seconds_prepare_locate"]+=stage.lap();
    report["seconds_prepare_properties"]+=gas_time;
    report["seconds_prepare_composition"]+=nodes-gas_time;
    report["seconds_prepare_requests"]+=request_time;
    report["seconds_prepare_provider"]+=provider_time;
    report["seconds_prepare_columns"]+=mapping;
    report["prepare_vertices"]+=double(rows.size());
}
template<int Cn> void CoupledDriver<Cn>::local(int i,moment::Sample& sample){
    auto& c=cells[i];auto& x=state[i];auto& a=c.n;
    auto& w=c.moments;auto& d=c.sensitivity;
    sample.reset(c.pos,x[temp]);
    for(size_t j=0;j<columns.size();++j){
        int col=columns[j];
        w[j]=sample.get(col,false,!view->linear[col]);
        d[j]=sample.get(col,true,!view->linear[col]);
    }
    c.mu=w[0]/c.N;c.dmu=d[0]/c.N;c.D=w[1]/c.N;c.dD=d[1]/c.N;
    c.sigma=q*a[0]*C(w[3],w[4])/c.N;
    if constexpr(silane){
        c.elastic=w[2]*c.N;
        if(catalogue){
            // H2+ is eliminated locally. Both slots refer to the same
            // EEDF integral. Split its derivative and threshold cost once.
            if(qssa>=0){
                int j=9+qssa;
                double r=h2_rate*a[gas->layout.hydrogen],s=si_rate*a[gas->layout.silane],f=(r+s)>0.?r/(r+s):0.;
                w[j]*=f;d[j]*=f;w[j+1]*=1.-f;d[j+1]*=1.-f;
            }
            c.cost=c.elastic;c.dcost=d[2]*c.N;c.att=0.;
            for(size_t k=0;k<channels.size();++k){
                double weight=a[collision_targets[k]]*thresholds[k];
                c.cost+=weight*w[9+k];c.dcost+=weight*d[9+k];
            }
            for(size_t k=0;k<loss_targets.size();++k){
                int col=int(9+channels.size()+k),target=loss_targets[k];
                double v=a[std::abs(target)];
                c.cost+=v*w[col];c.dcost+=v*d[col];
                if(target<0)c.att+=v*w[col];
            }
        }else{
        c.att=w[6]*a[gas->layout.silane]*eta;
        c.cost=c.elastic+c.att+w[5]*a[gas->layout.ar];
        c.dcost=d[2]*c.N+d[6]*a[gas->layout.silane]*eta+d[5]*a[gas->layout.ar];
        for(size_t k=0;k<thresholds.size();++k){
            if(thresholds[k]>0){
                c.cost+=thresholds[k]*a[gas->layout.silane]*w[k+9];
                c.dcost+=thresholds[k]*a[gas->layout.silane]*d[k+9];
            }
        }
        }
    }else{
    c.elastic=w[2]*c.N;c.att=w[8]*a[6]*eta;
    c.cost=c.elastic+c.att;c.dcost=d[2]*c.N+d[8]*a[6]*eta;
    for(int j=5;j<8;++j){c.cost+=w[j]*a[j];c.dcost+=d[j]*a[j];}
    }
    if(!catalogue){w[attachment_slot]*=eta;d[attachment_slot]*=eta;}
}
template<int Cn> void CoupledDriver<Cn>::volume(CVec& sigma){
    size_t width=0;
    for(int i=0;i<n;++i){
        auto& c=cells[i];width=std::max(width,c.pos.size());
        for(auto& v:c.pos)if(!(state[i][temp]>=v.curve->T.front() && state[i][temp]<=v.curve->T.back()))
            throw std::invalid_argument("needs_refinement: temperature at "+std::to_string(i));
        for(double u:c.n)if(!(u>=0 && std::isfinite(u)))throw std::invalid_argument("Invalid concentration");
    }
    for(auto& s:samples)s.cells.reserve(width);
    Stopwatch timer;
    #pragma omp parallel for num_threads(workers) schedule(static)
    for(int i=0;i<n;++i){
        local(i,samples[omp_get_thread_num()]);
        sigma[i]=cells[i].sigma;
    }
    seconds_interp+=timer.lap();
    #pragma omp parallel for num_threads(workers) schedule(static)
    for(int i=0;i<n;++i)try{
        auto& c=cells[i];
        events.apply(net.events,c.n,Tg[i],state[i][temp],{rate_slots,c.moments,c.sensitivity},
                     c.rates,work[omp_get_thread_num()]);
    }catch(...){failures[i]=std::current_exception();}
    for(auto& failure:failures)if(failure)std::rethrow_exception(failure);
    seconds_chem+=timer.lap();
}
