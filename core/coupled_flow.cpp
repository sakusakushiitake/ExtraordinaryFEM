#include "coupled.hpp"

namespace ef::coupled {
namespace {
double sum(const Vec& a){return std::accumulate(a.begin(),a.end(),0.);}
Pattern stokes_pattern(const Gas& g,const Values& p){
    std::vector<std::pair<int,int>> edges;
    for(int k=0;k<2;++k){
        for(int i=0;i<g.n;++i)edges.emplace_back(i+k*g.n,i+2*g.n);
        for(auto& f:g.links){
            edges.emplace_back(f.i+k*g.n,f.j+k*g.n);
            edges.emplace_back(f.i+k*g.n,f.j+2*g.n);
            edges.emplace_back(f.j+k*g.n,f.i+2*g.n);
        }
    }
    for(auto& f:g.links)edges.emplace_back(f.i+2*g.n,f.j+2*g.n);
    const bool nd=use_nd(p,g.n,8000);
    const bool par=get(p,"parallel_front")>0;
    Int order;
    if(nd){
        std::vector<Point> pts(3*g.n);
        for(int i=0;i<g.n;++i)pts[i]=pts[i+g.n]=pts[i+2*g.n]=g.m.x[g.m.node[i]];
        order=nd_order(pts,edges);
    }
    return Pattern(3*g.n,edges,order,nd,par);
}
}

ReactingGas::ReactingGas(const Gas& gas,const Values& cfg,const chem::Network& network,const Fields& init)
 :g(gas),p(cfg),net(network),grid(g.m),layout(net,init.at("feed")),Y(net.gas,Vec(g.n)),
  Tg(g.n,get(p,"gas_temperature")),rho(g.n),total_rho(g.n),wind(g.links.size()),volume_flow(g.links.size()),
  exhaust(g.n),pressure(g.n),ur(g.n),uz(g.n),feed(init.at("feed")),wall_mass(g.n),inlet(g.n),
  flux(net.gas,Vec(g.n)),absorption(net.gas,Vec(g.n)),momentum(stokes_pattern(g,p)),S(momentum),n(g.n){
    require(grid.interior.size()==g.links.size() && sum(g.exit)>0 && sum(g.inlet)>0,"Invalid gas mesh or ports");
    silicon_film=layout.index("Si_bulk");hydrogen_film=layout.index("H_bulk");
    if(init.contains("impact_formation")){
        formation=init.at("impact_formation");
        require(formation.size()==net.events.size(),"Missing chemical energy allocation");
    }
    require(feed.size()==size_t(net.gas) && layout.electron==0 && layout.negative.size()==1 &&
            layout.ar>=0 && layout.silane>=0 && layout.hydrogen>=0 && layout.silicon>=0 &&
            layout.silyl>=0 && layout.silylene>=0 && layout.hydrogen_atom>=0 &&
            layout.index("vacant")==net.gas && layout.index("H_ads")==net.gas+1 &&
            silicon_film==net.gas+net.surf && (net.n==silicon_film+1 || hydrogen_film==silicon_film+1),"Invalid R1 feed");
    if(init.contains("transport_table")){
        properties=std::make_unique<ef::properties::Mixture>(init.at("transport_table"));
        require(properties->species.size()==layout.neutral.size(),"Missing neutral property records");
        for(auto* a:{&rhoD,&specific,&h_field})a->assign(net.gas,Vec(n));
        for(auto* v:{&mu_field,&conductivity,&mean_mass,&wall_reaction})v->resize(n);
        h_in.resize(net.gas);
        for(size_t k=0;k<layout.neutral.size();++k){
            auto& a=properties->species[k];
            h_in[layout.neutral[k]]=a.heat(p.at("gas_temperature")).second*1.e3/a.M;
        }
    }
    batch.begin.assign(n+1,0);
    for(int j=0;j<int(grid.boundary.size());++j){
        auto& pt=grid.boundary[j];
        if(pt.patch==Inlet || pt.patch==Exhaust)continue;
        batch.order.push_back(j);
        for(int i:pt.nodes)++batch.begin[i+1];
    }
    std::partial_sum(batch.begin.begin(),batch.begin.end(),batch.begin.begin());
    batch.points.resize(batch.begin.back());batch.ends.resize(batch.begin.back());
    auto head=batch.begin;
    for(int s=0;s<int(batch.order.size());++s)for(int k=0;k<2;++k){
        int a=head[grid.boundary[batch.order[s]].nodes[k]]++;
        batch.points[a]=s;batch.ends[a]=k;
    }
    batch.site_events.resize(batch.order.size()*net.events.size());
    batch.state.resize(batch.order.size());batch.failure.resize(batch.order.size());
    for(auto name:{"r","z","area","patch","material","edge","theta_vacant","theta_H_ads","site_residual","drop",
                   "ion_flux","ion_energy_eV","Tw","alpha_s","Si_atoms_m2_s","deposition_rate","electrode",
                   "mass_flux","stefan_velocity","SiH3_flux","SiH2_flux","H_flux","SiH3_minus_flux"})
        surface[name].reserve(batch.order.size());
    int workers=get(p,"serial_neutral")?1:std::min(16,omp_get_max_threads());
    for(int j=0;j<workers;++j)operators.push_back(std::make_unique<Operator>(g));
    fixed_feed=get(p,"fixed_feed")!=0.;
    wafer_only=get(p,"wafer_only")!=0.;
    port.assign(net.gas,Vec(n));
    flow=p.at("inlet_kg_s");
    for(int i=0;i<n;++i){
        inlet[i]=flow*g.inlet[i]/sum(g.inlet);
        for(int k:layout.neutral)Y[k][i]=init.contains("Y"+std::to_string(k))?
                init.at("Y"+std::to_string(k)).at(i):feed[k];
    }
    if(get(p,"gas_heat") && init.contains("Tg"))Tg=init.at("Tg");
}

void ReactingGas::freeze(std::vector<Cell>& cells,int threads){
    std::vector<std::exception_ptr> failures(n);
    const double p0=p.at("pressure"),Tin=p.at("gas_temperature");
    #pragma omp parallel num_threads(threads?threads:1) if(threads>1)
    {
        Vec X(layout.neutral.size()),D(X),cp(X),h(X);
        properties::Mixture::Scratch work(X.size());
        #pragma omp for schedule(static)
        for(int i=0;i<n;++i)try{
            auto& c=cells[i];
            if(fixed_feed && inlet[i]>0.){
                for(int k:layout.neutral)Y[k][i]=feed[k];
                Tg[i]=Tin;
            }
            double volume=0.;
            for(int k:layout.neutral)volume+=Y[k][i]/net.mass[k];
            rho[i]=p0/(kb*Tg[i]*volume);
            total_rho[i]=rho[i];
            for(int k:layout.neutral)c.n[k]=Y[k][i]*rho[i]/net.mass[k];
            for(int k:layout.charged)total_rho[i]+=net.mass[k]*c.n[k];
            if(properties){
                mean_mass[i]=1./volume;
                for(size_t l=0;l<X.size();++l){
                    int k=layout.neutral[l];
                    X[l]=Y[k][i]/net.mass[k]/volume;
                }
                if(threads)properties->evaluate_cached(Tg[i],p0,X,D,cp,h,mu_field[i],conductivity[i],work);
                else properties->evaluate(Tg[i],p0,X,D,cp,h,mu_field[i],conductivity[i]);
                for(size_t l=0;l<X.size();++l){
                    int k=layout.neutral[l];rhoD[k][i]=rho[i]*D[l];
                    specific[k][i]=cp[l];h_field[k][i]=h[l];
                }
            }
        }catch(...){failures[i]=std::current_exception();}
    }
    for(auto& failure:failures)if(failure)std::rethrow_exception(failure);
}

void ReactingGas::reset_wall(){
    for(auto* group:{&flux,&absorption})for(auto& row:*group)std::fill(row.begin(),row.end(),0.);
    for(auto& [key,row]:surface)row.clear();
    std::fill(wall_mass.begin(),wall_mass.end(),0.);
}

void ReactingGas::scatter_surface(){
    reset_wall();
    const int sih=layout.index("SiH");
    std::fill(wall_reaction.begin(),wall_reaction.end(),0.);
    for(size_t slot=0;slot<batch.order.size();++slot){
        auto& pt=grid.boundary[batch.order[slot]];
        const auto& v=batch.state[slot];const auto& w=v.result;
        auto save=[&](const char* key,double value){surface[key].push_back(value);};
        save("r",pt.center[0]);save("z",pt.center[1]);save("area",pt.area);
        save("patch",pt.patch);save("material",pt.material);save("edge",pt.edge);
        save("theta_vacant",1.-w.coverage);save("theta_H_ads",w.coverage);
        save("site_residual",w.error);save("drop",v.drop);
        save("ion_flux",v.pos);save("ion_energy_eV",v.energy/v.pos);
        save("Tw",get(p,"wall_temperature"));save("alpha_s",v.alpha);
        save("Si_atoms_m2_s",w.solid);save("deposition_rate",w.solid*net.mass[silicon_film]/p.at("film_density"));
        if(hydrogen_film>=0){
            double h=-w.flux[hydrogen_film];
            save("H_film_atoms_m2_s",h);
            save("a_Si_H_rate",(w.solid*net.mass[silicon_film]+h*net.mass[hydrogen_film])/p.at("hydrogenated_density"));
        }
        save("electrode",w.electrode);save("mass_flux",w.mass);
        save("stefan_velocity",w.mass/(pt.shape[0]*total_rho[pt.nodes[0]]+pt.shape[1]*total_rho[pt.nodes[1]]));
        save("SiH3_flux",w.arrival[layout.silyl]);save("SiH2_flux",w.arrival[layout.silylene]);
        // Expose the extra passive-wall diagnostic without changing the
        // saved field set for fully depositing chambers.
        if(wafer_only && sih>=0)save("SiH_flux",w.arrival[sih]);
        if(layout.h2ion>=0){
            save("H2_plus_flux",w.arrival[layout.h2ion]);
            save("H2_plus_energy_eV",v.h2_energy);
        }
        save("H_flux",w.arrival[layout.hydrogen_atom]);save("SiH3_minus_flux",w.arrival[layout.negative.front()]);
    }
    for(int i=0;i<n;++i)for(int a=batch.begin[i];a<batch.begin[i+1];++a){
        int slot=batch.points[a];auto& pt=grid.boundary[batch.order[slot]];
        double w=pt.area*pt.shape[batch.ends[a]];
        auto& site=batch.state[slot].result;
        wall_mass[i]+=w*site.mass;
        if(properties)wall_reaction[i]+=w*q*site.heat;
        for(int k:layout.neutral){
            flux[k][i]+=w*site.flux[k];absorption[k][i]+=w*site.taken[k];
        }
    }
}
// Mixed mass-current / pressure formulation. Precondition the viscous
// block by a frozen density. Reapply the actual velocity Laplacian and the
// pressure-stabilized conservative divergence before accepting the solution.
void ReactingGas::stokes(Values& report){
    Stopwatch clock;
    auto mu=[&](int i,int j){
        return properties?2.*mu_field[i]*mu_field[j]/(mu_field[i]+mu_field[j]):2.1e-5;
    };
    double kinematic=0.;
    Vec rhs(3*n),x(3*n),fixed_value(3*n);
    Int fixed(3*n);
    double drift=0.;
    for(int i=0;i<n;++i){
        x[i]=ur[i]*total_rho[i];x[i+n]=uz[i]*total_rho[i];x[i+2*n]=pressure[i];
        if(!previous_rho.empty())drift=std::max(drift,std::abs(total_rho[i]/previous_rho[i]-1.));
        if(!previous_kinematic.empty())
            kinematic=std::max(kinematic,std::abs(mu(i,i)/total_rho[i]/previous_kinematic[i]-1.));
        fixed[2*n+i]=g.exit[i]>0;
        rhs[2*n+i]=wall_mass[i]-inlet[i];
        if(g.m.x[g.m.node[i]][0]==0.)fixed[i]=1;
    }
    Vec boundary(n),normal(2*n),friction(2*n);
    double slip=get(p,"slip_length_mfp");
    for(auto& pt:grid.boundary){
        if(pt.patch==Exhaust)continue;
        for(int l=0;l<2;++l){
            int i=pt.nodes[l];double a=pt.area*pt.shape[l];
            boundary[i]+=a;
            double b=pt.patch==Inlet?-flow/sum(g.inlet):wall_mass[i]/(g.wafer[i]+g.ground[i]+g.window[i]);
            for(int k:{0,1}){
                int dof=i+n*k;
                fixed_value[dof]+=pt.normal[k]*b*a;
                if(slip>0.){
                    if(pt.patch==Inlet || std::abs(pt.normal[k])>.5)normal[dof]+=a;
                    else{
                        double lambda=kb*Tg[i]/(std::sqrt(2.)*3.e-19*p.at("pressure"));
                        friction[dof]+=a*mu(i,i)/(slip*lambda);
                    }
                }
            }
        }
    }
    for(int i=0;i<n;++i)if(boundary[i]){
        for(int k:{0,1}){
            int dof=i+n*k;
            if(slip>0. && !normal[dof])continue;
            fixed[dof]=1;fixed_value[dof]/=slip>0.?normal[dof]:boundary[i];
        }
    }
    auto tau=[&](const Link& l){
        auto a=g.m.x[g.m.node[l.i]],b=g.m.x[g.m.node[l.j]];
        return .025*(total_rho[l.i]+total_rho[l.j])*(sq(a[0]-b[0])+sq(a[1]-b[1]))/mu(l.i,l.j);
    };
    auto visc=[&](int i){
        double r=g.m.x[g.m.node[i]][0];
        return r?mu(i,i)*g.vol[i]/sq(r):0.;
    };
    auto factor=[&](){
        S.clear();previous_rho=total_rho;
        previous_kinematic.resize(n);
        for(int i=0;i<n;++i)previous_kinematic[i]=mu(i,i)/total_rho[i];
        for(auto& l:g.links){
            int i=l.i,j=l.j;
            for(int k:{0,1}){
                int a=i+k*n,b=j+k*n;
                double t=2.*mu(i,j)*l.weight/(total_rho[i]+total_rho[j]);
                S(a,a)+=t;S(b,b)+=t;S(a,b)-=t;
                double f=.5*l.weight*(g.m.x[g.m.node[j]][k]-g.m.x[g.m.node[i]][k]);
                for(int q:{a,b}){S(q,2*n+i)-=f;S(q,2*n+j)+=f;}
            }
            double t=tau(l)*l.weight;
            S(2*n+i,2*n+i)-=t;S(2*n+j,2*n+j)-=t;S(2*n+i,2*n+j)+=t;
        }
        for(int i=0;i<n;++i)S(i,i)+=visc(i)/total_rho[i];
        if(slip>0.)for(int k=0;k<2*n;++k)S(k,k)+=friction[k]/total_rho[k%n];
        Vec zero(3*n),dummy(3*n);
        S.dirichlet(fixed,zero,dummy);S.factor();
        report["stokes_factorizations"]++;
    };
    report["max_kinematic_drift"]=std::max(kinematic,report["max_kinematic_drift"]);
    // At constant viscosity the density test alone defines the legacy
    // refactorization schedule. Testing its reciprocal changes that schedule.
    if(previous_rho.empty() || drift>.2 || (properties && kinematic>.2))factor();
    else report["stokes_reuses"]++;
    for(int i=0;i<3*n;++i)if(fixed[i])x[i]=fixed_value[i];
    auto evaluate=[&](){
        Vec r=rhs;
        for(int i=0;i<n;++i)r[i]-=visc(i)*x[i]/total_rho[i];
        double total=0.;
        if(slip>0.)for(int k=0;k<2*n;++k){
            double drag=friction[k]*x[k]/total_rho[k%n];
            r[k]-=drag;total+=std::abs(drag);
        }
        for(size_t e=0;e<g.links.size();++e){
            auto& l=g.links[e];int i=l.i,j=l.j;
            double dp=x[i+2*n]-x[j+2*n];
            double mass=tau(l)*l.weight*dp;
            for(int k:{0,1}){
                int a=i+k*n,b=j+k*n;
                double t=mu(i,j)*l.weight*(x[a]/total_rho[i]-x[b]/total_rho[j]);
                double f=.5*l.weight*(g.m.x[g.m.node[j]][k]-g.m.x[g.m.node[i]][k]);
                r[a]+=f*dp-t;r[b]+=f*dp+t;
                mass+=f*(x[a]+x[b]);total+=2.*(std::abs(t)+std::abs(f*dp));
            }
            wind[e]=mass;
            r[i+2*n]+=mass;r[j+2*n]-=mass;
        }
        double mom=0.,cont=0.;
        for(int i=0;i<n;++i){
            exhaust[i]=fixed[i+2*n]?-r[i+2*n]:0.;
            for(int j:{i,i+n,i+2*n})if(fixed[j])r[j]=0.;
            mom+=std::abs(r[i])+std::abs(r[i+n]);cont+=std::abs(r[i+2*n]);
        }
        report["momentum_residual"]=mom/std::max(1.e-30,total);
        report["continuity_residual"]=cont/flow;
        return r;
    };
    for(int iter=0;iter<60;++iter){
        auto r=evaluate();
        double err=std::max(report["momentum_residual"],report["continuity_residual"]);
        if(err<1.e-10)break;
        if(iter==10)factor();
        auto u=S.solve(r);
        for(int i=0;i<3*n;++i)x[i]+=u[i];
        if(iter==59)throw std::runtime_error("Stokes defect correction stalled");
    }
    for(int i=0;i<n;++i){
        ur[i]=x[i]/total_rho[i];uz[i]=x[i+n]/total_rho[i];pressure[i]=x[i+2*n];
        x[i]=ur[i]*total_rho[i];x[i+n]=uz[i]*total_rho[i];
    }
    evaluate();
    report["seconds_stokes"]+=clock.lap();
}

std::vector<Vec> ReactingGas::advance(const std::vector<Cell>& cells,const Vec& charge,
                                     const Vec& joule,Values& s,bool solve_update,bool run_stokes){
    if(run_stokes)stokes(s);
    auto& op=*operators.front();
    Vec D(n),source(n),sink(n),enthalpy(n),drift(wind.size()),heatflow(wind.size());
    double input=0.,residual=0.,closure=0.,back=0.,delta=0.,transport=0.;
    std::vector<Vec> next(net.gas,Vec(n));
    for(size_t e=0;e<wind.size();++e){
        drift[e]=wind[e]-charge[e];
        if(run_stokes){
            auto& l=g.links[e];
            double next_flow=2.*wind[e]/(total_rho[l.i]+total_rho[l.j]);
            delta+=std::abs(next_flow-volume_flow[e]);transport+=std::abs(next_flow);
            volume_flow[e]=next_flow;
        }
    }
    for(int i=0;i<n;++i){
        D[i]=rho[i]*p.at("binary_diffusion")*101325./p.at("pressure")*std::pow(Tg[i]/300.,1.75);
        back+=std::max(0.,-exhaust[i]);
    }
    // A common diffusivity makes the raw sum of neutral diffusion zero.
    // SG fitting on the remaining barycentric flux gives the identical
    // sum correction, including relative and advected charged mass.
    auto& edge=faces;edge.resize(net.gas);
    Vec h_source(n),logM;
    auto hD=[](double x,double y){return 2.*x*y/(x+y);};
    int ns=int(layout.neutral.size());
    Vec left(ns),right(ns),coeff(ns);
    properties::Face face(ns);
    const bool use_ms=get(p,"ms_transport")!=0.;
    properties::MaxwellStefan ms(ns);
    require(!use_ms || properties,"MS requires binary transport data");
    if(properties){
        logM.resize(n);
        for(int i=0;i<n;++i)logM[i]=std::log(mean_mass[i]);
    }
    for(int k:layout.neutral)edge[k].resize(wind.size());
    for(size_t e=0;e<wind.size();++e){
        const auto& l=g.links[e];
        double log_mass=properties?std::log(mean_mass[l.i]/mean_mass[l.j]):0.;
        for(int j=0;j<ns;++j){
            int k=layout.neutral[j];
            left[j]=Y[k][l.i];right[j]=Y[k][l.j];
            coeff[j]=properties?l.weight*hD(rhoD[k][l.i],rhoD[k][l.j]):
                l.weight*2.*D[l.i]*D[l.j]/(D[l.i]+D[l.j]);
        }
        if(use_ms){
            const double T=.5*(Tg[l.i]+Tg[l.j]),P=p.at("pressure");
            for(int a=0;a<ns;++a){
                int k=layout.neutral[a];
                left[a]*=mean_mass[l.i]/net.mass[k];
                right[a]*=mean_mass[l.j]/net.mass[k];
            }
            ms.configure(*properties,T,P);
            ms.apply(left,right,l.weight*P/(properties::R*T),wind[e],charge[e]);
            std::copy_n(ms.total.begin(),ns,face.total.begin());
        }else face.apply(left,right,coeff,wind[e],charge[e],log_mass);
        if(properties && !use_ms){
            // A zero Dirichlet trace can make a post-SG central correction
            // non-monotone. Solve for one common correction velocity inside
            // the exponential fit, including it in the preconditioner.
            double target=drift[e],speed=target-face.imbalance;
            double scale=std::abs(target)+*std::max_element(coeff.begin(),coeff.end());
            for(int it=0;it<20;++it){
                double sumF=0.,slope=0.;
                for(int j=0;j<ns;++j){
                    double a=coeff[j],v=speed+a*log_mass,t=std::abs(v)/a,b=bernoulli(t);
                    double d=t<1.e-3?-.5+t*(1./6.-t*t/180.):b*((1.-b)/t-1.);
                    double up=v>=0.?left[j]:right[j],jump=left[j]-right[j];
                    sumF+=face.total[j]=v*up+a*b*jump;
                    slope+=up+(v>=0?d:-d)*jump;
                }
                if(std::abs(sumF-target)<1.e-15*scale)break;
                if(it==19 || !(slope>0.))throw std::domain_error("SG correction velocity failed");
                speed-=(sumF-target)/slope;
            }
            drift[e]=speed;
        }
        closure+=std::abs(sum(face.total)+charge[e]-wind[e]);
        // Defer constant enthalpy offsets and SG excess conductivity so
        // the true residual uses the same flux as the species equations.
        double constant=0.,tf=.5*(Tg[l.i]+Tg[l.j]);
        for(int j=0;j<ns;++j){
            int k=layout.neutral[j];
            double f=edge[k][e]=face.total[j];
            if(properties){
                auto [cp,h]=properties->species[j].heat(tf);
                heatflow[e]+=f*cp*1.e3/properties->species[j].M;
                constant+=f*(h-tf*cp)*1.e3/properties->species[j].M;
            }else heatflow[e]+=f*(1.+net.cv[k])*kb/net.mass[k];
        }
        if(properties){
            double d=l.weight*hD(conductivity[l.i],conductivity[l.j]);
            double a=d*bernoulli(std::abs(heatflow[e])/d)+.5*std::abs(heatflow[e]);
            constant+=(d-a)*(Tg[l.i]-Tg[l.j]);
            h_source[l.i]-=constant;h_source[l.j]+=constant;
        }
    }
    Vec inlet_heat(n),exhaust_heat(n),sumY(n),err(net.gas);
    // An open pump is not a second silane feed. Declare the comparison
    // reservoir as inert Ar, and report its reverse flux separately.
    // A provisional reverse state is necessary during Newton even for
    // reject. The product certificate rejects any final reverse outlet.
    auto backY=[this](int k){return double(k==layout.ar);};
    int workers=int(operators.size());
    std::vector<std::exception_ptr> failures(net.gas);
    #pragma omp parallel for schedule(static) num_threads(workers)
    for(int job=0;job<int(layout.neutral.size());++job){
      int k=layout.neutral[job];
      try{
        auto& worker=*operators[omp_get_thread_num()];
        Vec rhs(n),diagonal(n);
        double loss=0.,prod=0.,defect=0.,mass=net.mass[k];
        Vec balance(n);
        for(int i=0;i<n;++i){
            auto& c=cells[i];
            double out=std::max(0.,exhaust[i]);
            double L=(g.vol[i]*c.rates.loss[k]+absorption[k][i])*mass;
            double P=(g.vol[i]*c.rates.production[k]+absorption[k][i]-flux[k][i])*mass;
            rhs[i]=P+(inlet[i]*feed[k]+std::max(0.,-exhaust[i])*backY(k));
            diagonal[i]=out+(Y[k][i]>0.?L/Y[k][i]:0.);
            balance[i]=L+out*Y[k][i]-rhs[i];
            prod+=rhs[i];loss+=L+out*Y[k][i];
        }
        for(size_t e=0;e<wind.size();++e){
            auto& l=g.links[e];balance[l.i]+=edge[k][e];balance[l.j]-=edge[k][e];
        }
        // Outward, lumped boundary face integrals [kg/s]. At a
        // Dirichlet trace recover the missing normal flux by reaction
        // of the eliminated row, including its volume and corner sources.
        for(int i=0;i<n;++i)if(inlet[i]>0.){
            port[k][i]=-inlet[i]*feed[k];
            if(fixed_feed){
                port[k][i]-=balance[i];
                balance[i]=0.;
            }
        }
        for(double v:balance)defect+=std::abs(v);
        err[k]=defect/std::max(1.e-12*flow,prod+loss);
        if(solve_update && (prod>0. || fixed_feed)){
            if(properties || fixed_feed){
                // Matrix-free defect correction: the RHS is minus the
                // complete projected face residual. The scalar SG operator
                // preconditions it; no second transport law enters the RHS.
                for(int i=0;i<n;++i){
                    rhs[i]=-balance[i];
                    // Positive pseudo-capacitance in the preconditioner only.
                    // The certified stationary residual remains unmodified.
                    if(get(p,"qssa_h2")){
                        double rate=get(p,"neutral_ptc",4000.)*std::exp(-.18*get(s,"iterations"));
                        diagonal[i]+=rho[i]*g.vol[i]*rate;
                    }
                }
                worker.assemble(properties?rhoD[k]:D,diagonal,properties?&logM:nullptr,false,&drift);
                if(fixed_feed){
                    for(size_t e=0;e<g.links.size();++e){
                        auto l=g.links[e];
                        if(inlet[l.i]>0. || inlet[l.j]>0.){
                            if(!inlet[l.i])worker.a.a[l.diag_i]+=worker.adv[e];
                            if(!inlet[l.j])worker.a.a[l.diag_j]-=worker.adv[e];
                            worker.a.a[l.slot]=worker.adv[e]=0.;
                        }
                    }
                    for(int i=0;i<n;++i)if(inlet[i]>0.)worker.a(i,i)=1.;
                }
                auto step=worker.solve(rhs,1.e-22);
                double alpha=1.;
                for(int i=0;i<n;++i)if(step[i]<0.)
                    alpha=std::min(alpha,.95*Y[k][i]/-step[i]);
                for(int i=0;i<n;++i)next[k][i]=Y[k][i]+alpha*step[i];
            }else{
                worker.assemble(D,diagonal,nullptr,false,&drift);
                next[k]=worker.solve(rhs,1.e-22);
            }
        }
      }catch(const std::exception& exc){
          failures[k]=std::make_exception_ptr(std::runtime_error("Neutral "+std::to_string(k)+": "+exc.what()));
      }
    }
    for(int k:layout.neutral){
        if(failures[k])std::rethrow_exception(failures[k]);
        residual=std::max(residual,err[k]);
        s["neutral_residual_"+std::to_string(k)]=err[k];
        double cp=kb*(1.+net.cv[k]),mass=net.mass[k];
        for(int i=0;i<n;++i){
            double out=std::max(0.,exhaust[i]);
            double incoming=inlet[i]*feed[k]+std::max(0.,-exhaust[i])*backY(k);
            if(fixed_feed && inlet[i]>0.){
                double excess=-port[k][i]-inlet[i]*feed[k];
                inlet_heat[i]+=excess*(properties?h_in[k]:cp/mass);
            }
            if(properties){
                double c=out*Y[k][i]+mass*flux[k][i];
                double derivative=specific[k][i];
                inlet_heat[i]+=incoming*h_in[k];
                exhaust_heat[i]+=c*derivative;
                enthalpy[i]+=c*(h_field[k][i]-derivative*Tg[i]);
            }else{
                inlet_heat[i]+=incoming*cp/mass;
                exhaust_heat[i]+=out*Y[k][i]*cp/mass;
                enthalpy[i]+=flux[k][i]*cp;
            }
            if(solve_update){
                if(!(next[k][i]>=0.))throw std::domain_error("Negative neutral candidate");
                sumY[i]+=next[k][i];
            }
        }
    }
    if(solve_update){
        for(int i=0;i<n;++i){
            require(sumY[i]>0.,"Empty gas");
            for(int k:layout.neutral)next[k][i]/=sumY[i];
        }
    }
    if(run_stokes)s["flow_update"]=delta/std::max(1.e-60,transport);
    s["mass_flux_closure"]=closure/flow;
    s["inlet_kg_s"]=sum(inlet);s["exhaust_kg_s"]=sum(exhaust);s["wall_kg_s"]=sum(wall_mass);
    s["backflow_kg_s"]=back;
    s["neutral_residual"]=residual;
    // element_local_error is computed separately from all physical fluxes.
    // Project the original aperture and Gauss integrals, never the plotted values.
    double element=0.;
    for(int a=0;a<net.nel;++a){
        double in=0.,out=0.,wafer=0.,chamber=0.,gross_in=0.;
        for(int k:layout.neutral){
            double factor=net.invariants[a][k]/net.mass[k];
            if(fixed_feed){
                in-=sum(port[k])*factor;
                for(double f:port[k])gross_in+=std::abs(f)*factor;
            }
            else in+=flow*feed[k]*factor;
            for(int i=0;i<n;++i)out+=factor*(std::max(0.,exhaust[i])*Y[k][i]+std::min(0.,exhaust[i])*backY(k));
        }
        for(size_t i=0;i<surface["area"].size();++i){
            double atoms=net.invariants[a][silicon_film]*surface["Si_atoms_m2_s"][i]*surface["area"][i];
            if(hydrogen_film>=0)atoms+=net.invariants[a][hydrogen_film]*surface["H_film_atoms_m2_s"][i]*surface["area"][i];
            (surface["patch"][i]==double(Wafer)?wafer:chamber)+=atoms;
        }
        std::string key=net.elements.at(a);
        s[key+"_backflow_s"]=net.invariants[a][layout.ar]*back/net.mass[layout.ar];
        s[key+"_in_s"]=in;s[key+"_exhaust_s"]=out;
        s[key+"_wafer_s"]=wafer;s[key+"_chamber_s"]=chamber;
        // For a fixed trace the net H flux can vanish even with large
        // opposing H2 and SiH4 streams. Normalize by the gross exchange.
        s[key+"_gross_in_s"]=fixed_feed?gross_in:in;
        double error=std::abs(in-out-wafer-chamber)/std::max(1.,fixed_feed?gross_in:std::abs(in));
        s[key+"_balance"]=error;
        element=std::max(element,error);
    }
    double wr=dot(surface["area"],surface["mass_flux"]);
    s["mass_error"]=std::abs(flow-sum(exhaust)-wr)/flow;
    s["element_error"]=element;
    s["site_error"]=chem::norm_inf(surface["site_residual"]);
    s["gas_energy_error"]=0.;
    if(get(p,"gas_heat")){
        double walls=0.,ports=0.,reaction=0.,thermalized=0.;
        const double jump=get(p,"temperature_jump_mfp"),fraction=get(p,"electron_heat_fraction");
        for(int i=0;i<n;++i){
            double h=0.;
            for(int k:layout.neutral)h+=2.*kb*cells[i].n[k]*std::sqrt(kb*Tg[i]/(2*pi*net.mass[k]));
            if(jump>0.){
                const double lambda=kb*Tg[i]/(std::sqrt(2.)*3.e-19*p.at("pressure"));
                h/=1.+jump*lambda*h/conductivity[i];
            }
            double a=(g.wafer[i]+g.ground[i]+g.window[i])*h;
            double Tin=p.at("gas_temperature"),Tw=p.at("wall_temperature");
            if(properties){
                D[i]=conductivity[i];
                double released=wall_reaction[i]+q*g.vol[i]*cells[i].rates.energy[1];
                reaction+=released;
                if(fraction>0.){
                    const auto& c=cells[i];
                    double residual=c.n[0]*(c.cost-c.elastic);
                    for(size_t j=0;j<formation.size();++j)residual-=formation[j]*c.rates.rates[j];
                    if(residual<0.)throw std::domain_error("Negative local unassigned energy");
                    double power=fraction*q*g.vol[i]*residual;
                    thermalized+=power;
                    released+=power;
                }
                source[i]=joule[i]+released+a*Tw+inlet_heat[i]-enthalpy[i]+h_source[i];
                sink[i]=a+exhaust_heat[i];
                input+=joule[i]+released;
                walls+=a*(Tg[i]-Tw);
                ports+=exhaust_heat[i]*Tg[i]+enthalpy[i]-inlet_heat[i];
                continue;
            }
            D[i]=.023*std::pow(Tg[i]/300.,.7);
            source[i]=joule[i]+a*Tw+inlet_heat[i]*Tin;
            sink[i]=a+enthalpy[i]+exhaust_heat[i];
            input+=joule[i];walls+=a*(Tg[i]-Tw)+enthalpy[i]*Tg[i];
            ports+=exhaust_heat[i]*Tg[i]-inlet_heat[i]*Tin;
        }
        if(properties)s["reaction_heat_W"]=reaction;
        if(fraction>0.)s["electronic_to_gas_W"]=thermalized;
        op.assemble(D,sink,nullptr,false,&heatflow);
        auto defect=op.flux(Tg);
        double e=0.;
        double reaction_in=0.;
        for(int i=0;i<n;++i){
            if(fixed_feed && inlet[i]>0.)reaction_in+=defect[i]-source[i];
            else e+=std::abs(defect[i]-source[i]);
        }
        if(fixed_feed){
            // Reservoir fixes both composition and temperature. Recover
            // conductive inlet power separately from species enthalpy.
            s["inlet_reaction_W"]=reaction_in;
            ports-=reaction_in;
            for(size_t j=0;j<g.links.size();++j){
                auto l=g.links[j];
                if((inlet[l.i]>0.)==(inlet[l.j]>0.))continue;
                int k=inlet[l.i]?l.j:l.i;
                double adv=inlet[l.i]?-op.adv[j]:op.adv[j];
                source[k]-=(op.a.a[l.slot]+adv)*p.at("gas_temperature");
                op.a(k,k)+=adv;
                op.a.a[l.slot]=op.adv[j]=0.;
            }
            for(int i=0;i<n;++i)if(inlet[i]>0.){
                op.a(i,i)=1.;source[i]=p.at("gas_temperature");
            }
            for(size_t j=0;j<g.links.size();++j){
                auto l=g.links[j];
                if(inlet[l.i] && inlet[l.j])op.a.a[l.slot]=op.adv[j]=0.;
            }
        }
        s["gas_energy_error"]=e/std::max(1.,std::abs(input));
        s["gas_walls_W"]=walls;s["gas_exhaust_W"]=ports;
        next.push_back(solve_update?op.solve(source,1.e-24):Tg);
    }else next.push_back(Tg);
    return next;
}

// Re-evaluate on physical CVs, without the current-row substitution,
// linearization, pseudo time, or the scalar neutral solver's norm.
// R > 0 denotes excess outward flux. All entries are integrated atoms/s.
void ReactingGas::audit(const std::vector<Cell>& cells,std::span<const Vec> ions,
                        Values& s,Output* out)const{
    const auto& names=net.elements;
    std::vector<Vec> projected(net.nel,Vec(n)),transport(net.nel,Vec(n));
    for(int k=1;k<net.gas;++k){ // electron has no nuclei
        Vec div(n);
        for(size_t e=0;e<g.links.size();++e){
            auto& l=g.links[e];
            double f=layout.z[k]?ions[k-1][e]:faces[k][e]/net.mass[k];
            div[l.i]+=f;div[l.j]-=f;
        }
        double signed_species=0.;
        for(int i=0;i<n;++i){
            if(!layout.z[k])div[i]+=(port[k][i]+std::max(0.,exhaust[i])*Y[k][i]
                                      +std::min(0.,exhaust[i])*double(k==layout.ar))/net.mass[k];
            double r=div[i]-g.vol[i]*cells[i].rates.source[k];
            if(!layout.z[k])r+=flux[k][i];
            else for(int a=batch.begin[i];a<batch.begin[i+1];++a){
                int slot=batch.points[a];auto& pt=grid.boundary[batch.order[slot]];
                r+=pt.area*pt.shape[batch.ends[a]]*1.e16*batch.state[slot].f[k+1];
            }
            for(int a=0;a<net.nel;++a){
                int count=net.invariants[a][k];
                transport[a][i]+=count*div[i];
                projected[a][i]+=count*r;
            }
            signed_species+=net.invariants[layout.silicon][k]*r;
        }
        s["Si_species_signed_s_"+std::to_string(k)]=signed_species;
    }
    // Add the surface-site and solid equations, not a second copy of
    // the gas loss. Compare independently to ports + divergence + film.
    for(size_t slot=0;slot<batch.order.size();++slot){
        auto& pt=grid.boundary[batch.order[slot]];
        auto& w=batch.state[slot].result;
        for(int a=0;a<net.nel;++a){
            auto& row=net.invariants[a];
            double film=row[silicon_film]*surface.at("Si_atoms_m2_s")[slot];
            if(hydrogen_film>=0)film+=row[hydrogen_film]*surface.at("H_film_atoms_m2_s")[slot];
            double r=film;
            for(int k=net.gas;k<net.n;++k)r+=row[k]*w.flux[k];
            for(int j=0;j<2;++j){
                int i=pt.nodes[j];double area=pt.area*pt.shape[j];
                projected[a][i]+=area*r;
                transport[a][i]+=area*film;
            }
        }
    }
    double worst=0.;
    for(int a=0;a<net.nel;++a){
        const auto& name=names.at(a);
        double l1=0.,peak=0.,density=0.,gap=0.,independent=0.;
        for(int i=0;i<n;++i){
            double r=std::abs(projected[a][i]);
            l1+=r;peak=std::max(peak,r);
            density=std::max(density,r/g.vol[i]);
            independent+=std::abs(transport[a][i]);
            gap+=std::abs(projected[a][i]-transport[a][i]);
        }
        double incoming=std::max(1.,s.at(name+"_gross_in_s"));
        s[name+"_local_signed_s"]=sum(projected[a]);
        s[name+"_local_peak_s"]=peak;
        s[name+"_local_peak_m3_s"]=density;
        s[name+"_local_L1_s"]=l1;
        s[name+"_transport_L1_s"]=independent;
        s[name+"_projection_gap_s"]=gap;
        s[name+"_local_relative"]=std::max(l1,independent)/incoming;
        worst=std::max(worst,s[name+"_local_relative"]);
        if(out)out->nodes["element_residual_"+name]=g.m.extend(projected[a]);
    }
    s["element_local_error"]=worst;
    if(!out)return;
    Vec mass=wall_mass,conv(n),viscous(n),speed(n),inertia(n),re(n);
    double in=0.,outlet=0.,back=0.,reverse=0.,pressure_ratio=0.;
    for(int i=0;i<n;++i){
        mass[i]+=exhaust[i]-inlet[i];
        in+=std::max(inlet[i],0.);reverse+=std::max(-inlet[i],0.);
        outlet+=std::max(exhaust[i],0.);back+=std::max(-exhaust[i],0.);
        speed[i]=std::hypot(ur[i],uz[i]);
        double mu=properties?mu_field[i]:2.1e-5;
        re[i]=total_rho[i]*speed[i]*p.at("gap")/mu;
        pressure_ratio=std::max(pressure_ratio,std::abs(pressure[i])/p.at("pressure"));
    }
    for(size_t e=0;e<g.links.size();++e){
        auto& l=g.links[e];int i=l.i,j=l.j;
        mass[i]+=wind[e];mass[j]-=wind[e];
        double u=std::hypot(ur[i]-ur[j],uz[i]-uz[j]);
        double mu=properties?2*mu_field[i]*mu_field[j]/(mu_field[i]+mu_field[j]):2.1e-5;
        for(int k:{i,j}){
            conv[k]+=.5*std::abs(wind[e])*u;
            viscous[k]+=l.weight*mu*u;
        }
    }
    double defect=0.;
    for(int i=0;i<n;++i){
        defect+=std::abs(mass[i]);
        if(viscous[i]>0.)inertia[i]=conv[i]/viscous[i];
    }
    s["gas_re"]=chem::norm_inf(re);
    s["flow_inertia_max"]=chem::norm_inf(inertia);
    s["pressure_variation_ratio"]=pressure_ratio;
    s["flow_mass_error"]=defect/flow;
    s["inlet_forward"]=in;s["inlet_reverse"]=reverse;
    s["exhaust_forward"]=outlet;s["exhaust_reverse"]=back;
    s["inlet_backflow"]=reverse>0.;s["outlet_backflow"]=back>0.;
    out->nodes["Re_gap"]=g.m.extend(re);
    out->nodes["flow_inertia_ratio"]=g.m.extend(inertia);
    out->nodes["mass_residual"]=g.m.extend(mass);
    if(s["gas_re"]>5.)out->warnings.emplace_back("flow_inertia");
}

void ReactingGas::finish(Output& o,const Vec& charge)const{
    auto& m=g.m;
    {
        for(size_t e=0;e<g.links.size();++e){
            auto& l=g.links[e];
            if(l.weight<=0.)continue;
            o.series["link_i"].push_back(l.i);
            o.series["link_j"].push_back(l.j);
            o.series["link_weight"].push_back(l.weight);
            o.series["link_mass"].push_back(wind[e]);
            o.series["link_charged"].push_back(charge[e]);
            for(int k:layout.neutral)o.series["link_flux_"+std::to_string(k)].push_back(faces[k][e]);
        }
        for(int i=0;i<n;++i)if(g.exit[i]>0.){
            o.series["exhaust_node"].push_back(m.node[i]);
            o.series["exhaust_flow"].push_back(exhaust[i]);
        }
        for(int i=0;i<n;++i)if(inlet[i]>0.){
            o.series["inlet_node"].push_back(m.node[i]);
            o.series["inlet_flow"].push_back(inlet[i]);
            for(int k:layout.neutral)o.series["port_"+std::to_string(k)].push_back(port[k][i]);
        }
        for(int k:layout.neutral){
            double rate=0.;
            for(int i=0;i<n;++i)rate+=std::max(0.,exhaust[i])*Y[k][i]/net.mass[k];
            o.stats["exhaust_particles_"+std::to_string(k)]=rate;
        }
        for(size_t j=0;j<net.events.size();++j){
            auto& ev=net.events[j];
            if(ev.kind!=chem::WallEvent::incorporation)continue;
            auto& v=o.series["surface_growth_"+std::to_string(ev.incident)];
            if(v.empty())v.resize(batch.order.size());
            for(size_t i=0;i<batch.order.size();++i)v[i]+=batch.site_events[i*net.events.size()+j];
        }
    }
    o.nodes["velocity_r"]=m.extend(ur);o.nodes["velocity_z"]=m.extend(uz);
    o.nodes["pressure_delta"]=m.extend(pressure);
    o.nodes["rho"]=m.extend(rho);
    o.nodes["mixture_total_density"]=m.extend(total_rho);
    o.nodes["mixture_viscosity"]=m.extend(properties?mu_field:Vec(n,2.1e-5));
    if(layout.h2ion>=0){
        const auto& f=surface.at("H2_plus_flux");
        double particles=0.,energy=0.;
        for(size_t j=0;j<f.size();++j){
            double rate=f[j]*surface.at("area")[j];
            particles+=rate;energy+=q*rate*surface.at("H2_plus_energy_eV")[j];
        }
        o.stats["H2_plus_wall_s"]=particles;
        o.stats["H2_plus_wall_kinetic_W"]=energy;
    }
    if(properties){
        o.nodes["mixture_conductivity"]=m.extend(conductivity);

        for(int k:layout.neutral){
            Vec diff(n);
            for(int i=0;i<n;++i)diff[i]=rhoD[k][i]/rho[i];
            o.nodes["D"+std::to_string(k)]=m.extend(diff);
        }
    }
    Vec kn(n);
    for(int i=0;i<n;++i)kn[i]=kb*Tg[i]/(std::sqrt(2.)*3.e-19*p.at("pressure")*p.at("gap"));
    o.nodes["Kn_gap"]=m.extend(kn);
    double mismatch=0.;
    for(auto [tag,areas]:grid.patch_area)if(tag!=Axis)for(int i=0;i<n;++i){
        double ref=tag==Inlet?g.inlet[i]:tag==Exhaust?g.exit[i]:tag==Wafer?g.wafer[i]:
            tag==Interface?g.window[i]:g.ground[i];
        if(ref>0.)mismatch=std::max(mismatch,std::abs(areas[i]/ref-1.));
    }
    o.stats["surface_quadrature_error"]=mismatch;
    for(size_t j=0;j<net.events.size();++j)if(net.events[j].wall){
        double rate=0.;
        for(size_t i=0;i<batch.order.size();++i)
            rate+=batch.site_events[i*net.events.size()+j]*surface.at("area")[i];
        o.stats["events_s_"+std::to_string(j)]=rate;
    }
    for(auto& [key,v]:surface)o.series["surface_"+key]=v;
    for(int k:layout.neutral)o.nodes["Y"+std::to_string(k)]=m.extend(Y[k]);
}
} // namespace ef::coupled
