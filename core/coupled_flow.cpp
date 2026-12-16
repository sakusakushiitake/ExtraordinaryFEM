#include "coupled.hpp"

namespace ef::coupled {
namespace {
double sum(const Vec& a){return std::accumulate(a.begin(),a.end(),0.);}
Pattern stokes_pattern(const Gas& g){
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
    return Pattern(3*g.n,edges);
}
}

ReactingGas::ReactingGas(const Gas& gas,const Values& cfg,const chem::Network& network,const Fields& init)
 :g(gas),p(cfg),net(network),grid(g.m),layout(net,init.at("feed")),Y(net.gas,Vec(g.n)),
  Tg(g.n,get(p,"gas_temperature")),rho(g.n),total_rho(g.n),wind(g.links.size()),volume_flow(g.links.size()),
  exhaust(g.n),pressure(g.n),ur(g.n),uz(g.n),feed(init.at("feed")),wall_mass(g.n),inlet(g.n),
  flux(net.gas,Vec(g.n)),absorption(net.gas,Vec(g.n)),momentum(stokes_pattern(g)),S(momentum),n(g.n){
    require(grid.interior.size()==g.links.size() && sum(g.exit)>0 && sum(g.inlet)>0,"Invalid gas mesh or ports");
    require(feed.size()==size_t(net.gas) && layout.charged.size()==6,"Invalid R1 feed");
    flow=p.at("inlet_kg_s");
    for(int i=0;i<n;++i){
        inlet[i]=flow*g.inlet[i]/sum(g.inlet);
        for(int k:layout.neutral)Y[k][i]=init.contains("Y"+std::to_string(k))?
                init.at("Y"+std::to_string(k)).at(i):feed[k];
    }
    if(get(p,"gas_heat") && init.contains("Tg"))Tg=init.at("Tg");
}

void ReactingGas::freeze(std::vector<Cell>& cells){
    for(int i=0;i<n;++i){
        auto& c=cells[i];
        double volume=0.;
        for(int k:layout.neutral)volume+=Y[k][i]/net.mass[k];
        rho[i]=p.at("pressure")/(kb*Tg[i]*volume);
        total_rho[i]=rho[i];
        for(int k:layout.neutral)c.n[k]=Y[k][i]*rho[i]/net.mass[k];
        for(int k:layout.charged)total_rho[i]+=net.mass[k]*c.n[k];
    }
}

void ReactingGas::reset_wall(){
    for(auto* group:{&flux,&absorption})for(auto& row:*group)std::fill(row.begin(),row.end(),0.);
    for(auto& [key,row]:surface)row.clear();
    std::fill(wall_mass.begin(),wall_mass.end(),0.);
}

void ReactingGas::surface_point(const chem::SurfacePoint& pt,const Vec& c,const Vec& arrivals,
                               double te,double tg,double phi,double drop,Values& stats){
    chem::BoundaryRateContext ctx;
    ctx.Te=te;ctx.Tg=tg;ctx.Tw=get(p,"wall_temperature");ctx.phi=phi;ctx.drop=drop;
    ctx.incident=arrivals;ctx.incident.resize(net.gas);ctx.energy.resize(net.gas);
    double pos=0.,energy=0.;
    for(int k:layout.charged){
        double tm=get(p,"negative_ion_temperature")?get(p,"negative_ion_temperature"):tg;
        ctx.energy[k]=layout.z[k]>0?drop+(c[k]?net.mass[k]*sq(arrivals[k]/c[k])/(2*q):0.)
                                   :2*(k?tm*kb/q:te);
        if(layout.z[k]>0){pos+=arrivals[k];energy+=arrivals[k]*ctx.energy[k];}
    }
    auto w=net.wall(c,Vec(net.surf),0.,ctx);
    auto& netflux=w.at("net_gas_flux");
    auto& solid=w.at("solid");
    auto& mass=w.at("mass");
    for(int k:layout.charged)
        require(std::abs(netflux[k]-arrivals[k])<=1.e-12*std::max(1.,arrivals[k]),"Missing neutralization");
    if(w["diagnostics"][2])stats["surface_nonunique"]=1.;
    for(int j=0;j<2;++j){
        double area=pt.area*pt.shape[j];int i=pt.nodes[j];
        wall_mass[i]+=area*mass[0];
        for(int k:layout.neutral){
            flux[k][i]+=area*netflux[k];
            absorption[k][i]+=area*w.at("taken")[k];
        }
    }
    auto save=[&](const char* key,double v){surface[key].push_back(v);};
    save("r",pt.center[0]);save("z",pt.center[1]);save("area",pt.area);
    save("patch",pt.patch);save("material",pt.material);save("edge",pt.edge);
    save("theta_vacant",w.at("coverage")[0]);save("theta_H_ads",w.at("coverage")[1]);
    save("site_residual",w.at("diagnostics")[0]);save("drop",drop);
    save("ion_flux",pos);save("ion_energy_eV",energy/pos);
    save("Tw",ctx.Tw);save("alpha_s",c[5]/c[0]);
    save("Si_atoms_m2_s",solid[0]);
    save("deposition_rate",solid[0]*net.mass.back()/p.at("film_density"));
    save("electrode",w.at("diagnostics")[4]);
    save("mass_flux",mass[0]);
    save("stefan_velocity",mass[0]/(pt.shape[0]*total_rho[pt.nodes[0]]+pt.shape[1]*total_rho[pt.nodes[1]]));
    save("SiH3_flux",w.at("incident")[9]);save("SiH2_flux",w.at("incident")[10]);
    save("H_flux",w.at("incident")[13]);save("SiH3_minus_flux",arrivals[5]);
}

// Mixed mass-current / pressure formulation. Precondition the viscous
// block by a frozen density. Reapply the actual velocity Laplacian and the
// pressure-stabilized conservative divergence before accepting the solution.
void ReactingGas::stokes(Values& report){
    Stopwatch clock;
    const double mu=2.1e-5;
    Vec rhs(3*n),x(3*n),fixed_value(3*n);
    Int fixed(3*n);
    double drift=0.;
    for(int i=0;i<n;++i){
        x[i]=ur[i]*total_rho[i];x[i+n]=uz[i]*total_rho[i];x[i+2*n]=pressure[i];
        if(!previous_rho.empty())drift=std::max(drift,std::abs(total_rho[i]/previous_rho[i]-1.));
        fixed[2*n+i]=g.exit[i]>0;
        rhs[2*n+i]=wall_mass[i]-inlet[i];
        if(g.m.x[g.m.node[i]][0]==0.)fixed[i]=1;
    }
    Vec boundary(n);
    for(auto& pt:grid.boundary){
        if(pt.patch==Exhaust)continue;
        for(int l=0;l<2;++l){
            int i=pt.nodes[l];double a=pt.area*pt.shape[l];
            boundary[i]+=a;
            double b=pt.patch==Inlet?-flow/sum(g.inlet):wall_mass[i]/(g.wafer[i]+g.ground[i]+g.window[i]);
            for(int k:{0,1})fixed_value[i+n*k]+=pt.normal[k]*b*a;
        }
    }
    for(int i=0;i<n;++i)if(boundary[i]){
        for(int k:{0,1}){fixed[i+n*k]=1;fixed_value[i+n*k]/=boundary[i];}
    }
    auto tau=[&](const Link& l){
        auto a=g.m.x[g.m.node[l.i]],b=g.m.x[g.m.node[l.j]];
        return .025*(total_rho[l.i]+total_rho[l.j])*(sq(a[0]-b[0])+sq(a[1]-b[1]))/mu;
    };
    auto visc=[&](int i){
        double r=g.m.x[g.m.node[i]][0];
        return r?mu*g.vol[i]/sq(r):0.;
    };
    auto factor=[&](){
        S.clear();previous_rho=total_rho;
        for(auto& l:g.links){
            int i=l.i,j=l.j;
            for(int k:{0,1}){
                int a=i+k*n,b=j+k*n;
                double t=2.*mu*l.weight/(total_rho[i]+total_rho[j]);
                S(a,a)+=t;S(b,b)+=t;S(a,b)-=t;
                double f=.5*l.weight*(g.m.x[g.m.node[j]][k]-g.m.x[g.m.node[i]][k]);
                for(int q:{a,b}){S(q,2*n+i)-=f;S(q,2*n+j)+=f;}
            }
            double t=tau(l)*l.weight;
            S(2*n+i,2*n+i)-=t;S(2*n+j,2*n+j)-=t;S(2*n+i,2*n+j)+=t;
        }
        for(int i=0;i<n;++i)S(i,i)+=visc(i)/total_rho[i];
        Vec zero(3*n),dummy(3*n);
        S.dirichlet(fixed,zero,dummy);S.factor();
        report["stokes_factorizations"]++;
    };
    if(previous_rho.empty() || drift>.2)factor();
    else report["stokes_reuses"]++;
    for(int i=0;i<3*n;++i)if(fixed[i])x[i]=fixed_value[i];
    auto evaluate=[&](){
        Vec r=rhs;
        for(int i=0;i<n;++i)r[i]-=visc(i)*x[i]/total_rho[i];
        double total=0.;
        for(size_t e=0;e<g.links.size();++e){
            auto& l=g.links[e];int i=l.i,j=l.j;
            double dp=x[i+2*n]-x[j+2*n];
            double mass=tau(l)*l.weight*dp;
            for(int k:{0,1}){
                int a=i+k*n,b=j+k*n;
                double t=mu*l.weight*(x[a]/total_rho[i]-x[b]/total_rho[j]);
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
                                     const Vec& joule,Values& s){
    stokes(s);
    Operator op(g);
    Vec D(n),source(n),sink(n),enthalpy(n),drift(wind.size()),heatflow(wind.size());
    double input=0.,residual=0.,closure=0.,back=0.,delta=0.,transport=0.;
    std::vector<Vec> next(net.gas,Vec(n));
    for(size_t e=0;e<wind.size();++e){
        drift[e]=wind[e]-charge[e];
        auto& l=g.links[e];
        double next_flow=2.*wind[e]/(total_rho[l.i]+total_rho[l.j]);
        delta+=std::abs(next_flow-volume_flow[e]);transport+=std::abs(next_flow);
        volume_flow[e]=next_flow;
    }
    for(int i=0;i<n;++i){
        D[i]=rho[i]*p.at("binary_diffusion")*101325./p.at("pressure")*std::pow(Tg[i]/300.,1.75);
        back+=std::max(0.,-exhaust[i]);
    }
    // A common diffusivity makes the raw sum of neutral diffusion zero.
    // SG fitting on the remaining barycentric flux gives the identical
    // sum correction, including relative and advected charged mass.
    std::vector<Vec> edge(net.gas);
    Vec y(net.gas),raw(net.gas);

    for(size_t e=0;e<wind.size();++e){
        auto& l=g.links[e];
        double a=l.weight*2.*D[l.i]*D[l.j]/(D[l.i]+D[l.j]);
        double h=a*bernoulli(std::abs(drift[e])/a)+.5*std::abs(drift[e]);
        for(int k:layout.neutral){
            y[k]=.5*(Y[k][l.i]+Y[k][l.j]);
            raw[k]=h*(Y[k][l.i]-Y[k][l.j]);
        }
        auto f=chem::corrected_flux(y,raw,wind[e],charge[e]);
        closure+=std::abs(sum(f.total)+charge[e]-wind[e]);
        for(int k:layout.neutral){
            if(edge[k].empty())edge[k].resize(wind.size());
            edge[k][e]=f.total[k];
            heatflow[e]+=f.total[k]*(1.+net.cv[k])*kb/net.mass[k];
        }
    }
    Vec inlet_heat(n),exhaust_heat(n),sumY(n);
    for(int k:layout.neutral){
        double loss=0.,prod=0.,defect=0.,mass=net.mass[k];
        Vec balance(n);
        for(int i=0;i<n;++i){
            auto& c=cells[i];
            double out=std::max(0.,exhaust[i]),in=inlet[i]+std::max(0.,-exhaust[i]);
            double L=(g.vol[i]*c.rates.loss[k]+absorption[k][i])*mass;
            double P=(g.vol[i]*c.rates.production[k]+absorption[k][i]-flux[k][i])*mass;
            source[i]=P+in*feed[k];
            sink[i]=out+(Y[k][i]>0.?L/Y[k][i]:0.);
            balance[i]=L+out*Y[k][i]-source[i];
            prod+=source[i];loss+=L+out*Y[k][i];
            double cp=kb*(1.+net.cv[k]);
            inlet_heat[i]+=in*feed[k]*cp/mass;
            exhaust_heat[i]+=out*Y[k][i]*cp/mass;
            enthalpy[i]+=flux[k][i]*cp;
        }
        for(size_t e=0;e<wind.size();++e){
            auto& l=g.links[e];balance[l.i]+=edge[k][e];balance[l.j]-=edge[k][e];
        }
        for(double v:balance)defect+=std::abs(v);
        residual=std::max(residual,defect/std::max(1.e-12*flow,prod+loss));
        if(prod>0.){
            op.assemble(D,sink,nullptr,false,&drift);
            next[k]=op.solve(source,1.e-22);
            for(int i=0;i<n;++i){
                require(next[k][i]>=0,"Negative neutral candidate");
                sumY[i]+=next[k][i];
            }
        }
    }
    for(int i=0;i<n;++i){
        require(sumY[i]>0.,"Empty gas");
        for(int k:layout.neutral)next[k][i]/=sumY[i];
    }
    s["flow_update"]=delta/std::max(1.e-60,transport);
    s["mass_flux_closure"]=closure/flow;
    s["inlet_kg_s"]=sum(inlet);s["exhaust_kg_s"]=sum(exhaust);s["wall_kg_s"]=sum(wall_mass);
    s["backflow_kg_s"]=back;
    s["neutral_residual"]=residual;
    s["element_local_error"]=residual;
    // Project the original aperture and Gauss integrals, never the plotted values.
    double element=0.;
    for(int a=0;a<net.nel;++a){
        double in=0.,out=0.,wafer=0.,chamber=0.;
        for(int k:layout.neutral){
            double factor=net.invariants[a][k]/net.mass[k];
            in+=flow*feed[k]*factor;
            for(int i=0;i<n;++i)out+=factor*(std::max(0.,exhaust[i])*Y[k][i]+std::min(0.,exhaust[i])*feed[k]);
        }
        for(size_t i=0;i<surface["area"].size();++i){
            double atoms=net.invariants[a].back()*surface["Si_atoms_m2_s"][i]*surface["area"][i];
            (surface["patch"][i]==double(Wafer)?wafer:chamber)+=atoms;
        }
        std::string key=std::array<std::string,3>{"Ar","H","Si"}.at(a);
        s[key+"_in_s"]=in;s[key+"_exhaust_s"]=out;
        s[key+"_wafer_s"]=wafer;s[key+"_chamber_s"]=chamber;
        double error=std::abs(in-out-wafer-chamber)/std::max(1.,in);
        s[key+"_balance"]=error;
        element=std::max(element,error);
    }
    double wr=dot(surface["area"],surface["mass_flux"]);
    s["mass_error"]=std::abs(flow-sum(exhaust)-wr)/flow;
    s["element_error"]=element;
    s["site_error"]=chem::norm_inf(surface["site_residual"]);
    s["gas_energy_error"]=0.;
    if(get(p,"gas_heat")){
        double walls=0.,ports=0.;
        for(int i=0;i<n;++i){
            double h=0.;
            for(int k:layout.neutral)h+=2.*kb*cells[i].n[k]*std::sqrt(kb*Tg[i]/(2*pi*net.mass[k]));
            double a=(g.wafer[i]+g.ground[i]+g.window[i])*h;
            double Tin=p.at("gas_temperature"),Tw=p.at("wall_temperature");
            D[i]=.023*std::pow(Tg[i]/300.,.7);
            source[i]=joule[i]+a*Tw+inlet_heat[i]*Tin;
            sink[i]=a+enthalpy[i]+exhaust_heat[i];
            input+=joule[i];walls+=a*(Tg[i]-Tw)+enthalpy[i]*Tg[i];
            ports+=exhaust_heat[i]*Tg[i]-inlet_heat[i]*Tin;
        }
        op.assemble(D,sink,nullptr,false,&heatflow);
        auto defect=op.flux(Tg);
        double e=0.;
        for(int i=0;i<n;++i)e+=std::abs(defect[i]-source[i]);
        s["gas_energy_error"]=e/std::max(1.,std::abs(input));
        s["gas_walls_W"]=walls;s["gas_exhaust_W"]=ports;
        next.push_back(op.solve(source,1.e-24));
    }else next.push_back(Tg);
    return next;
}

void ReactingGas::finish(Output& o)const{
    auto& m=g.m;
    o.nodes["velocity_r"]=m.extend(ur);o.nodes["velocity_z"]=m.extend(uz);
    o.nodes["pressure_delta"]=m.extend(pressure);
    o.nodes["rho"]=m.extend(rho);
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
    for(auto& [key,v]:surface)o.series["surface_"+key]=v;
    for(int k:layout.neutral)o.nodes["Y"+std::to_string(k)]=m.extend(Y[k]);
}
} // namespace ef::coupled
