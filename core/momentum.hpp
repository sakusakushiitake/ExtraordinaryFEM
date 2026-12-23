#pragma once
#include "spacecharge.hpp"

namespace ef {
// Cycle-averaged isothermal ion momentum. The finite-volume mass equation
// provides upwind momentum advection and the face-normal velocity. The
// implicit part is folded into the SG edge force, leaving a 5x5 block per
// node. At the fixed point, in primitive form,
// (v.grad)v + S_birth/n (v-u_g) + nu_cx(v-u_g) = q E/m - grad(p_i)/(m n).
// The boundary loss remains the matched Bohm flux (no resolved sheath).
struct Momentum {
    const Gas& g;
    bool active=false;
    double cx,relax;
    int count=0;
    struct Edge {double length,r,z,area;};
    struct LS {double rr=0,rz=0,zz=0;};
    std::vector<LS> inverse;
    std::vector<Edge> metric;
    std::vector<IonMeta> meta;
    IonVecs drag,drive,vr,vz;
    Vec moment_energy; // net kinetic-energy transport out of each control volume in W
    explicit Momentum(const Gas& gas,const Values& p,std::vector<IonMeta> ions=ion_metadata(3)):g(gas),meta(std::move(ions)){
        active=get(p,"ion_momentum")>0;
        if(!active)return;
        relax=get(p,"momentum_relaxation",.45);
        cx=get(p,"ion_cx_cross_section",5.e-19);
        int species=(int)meta.size();
        for(auto* a:{&drag,&drive,&vr,&vz})a->resize(species);
        for(auto* a:{&drag,&drive})for(auto& v:*a)v.resize(g.links.size());
        for(auto* a:{&vr,&vz})for(auto& v:*a)v.resize(g.n);
        inverse.resize(g.n);metric.reserve(g.links.size());
        for(auto [i,j,di,dj,k,w]:g.links){
            auto a=g.m.x[g.m.node[i]],b=g.m.x[g.m.node[j]];
            double r=b[0]-a[0],z=b[1]-a[1],h=std::hypot(r,z);
            metric.push_back({h,r/h,z/h,w*h});
            for(int v:{i,j}){
                inverse[v].rr+=w*r*r;inverse[v].rz+=w*r*z;inverse[v].zz+=w*z*z;
            }
        }
        for(int i=0;i<g.n;++i){
            auto& a=inverse[i];
            double det=a.rr*a.zz-sq(a.rz);
            if(g.m.x[g.m.node[i]][0]==0 && a.zz>0.)a={0.,0.,1./a.zz};
            else if(det>1.e-13*sq(a.rr+a.zz))a={a.zz/det,-a.rz/det,a.rr/det};
            else if(a.rr+a.zz>0.){
                // Moore-Penrose inverse for a rank-one incident stencil.
                double s=1./sq(a.rr+a.zz);
                a={a.rr*s,a.rz*s,a.zz*s};
            }
        }
    }
    // The exact mean of the positive exponential SG reconstruction is
    // n_bar = a n_i + (1-a)n_j. This keeps the relation F=A n_bar v
    // consistent with pressure-driven diffusion even for large Peclet.
    static double upwind_weight(double P){
        if(std::abs(P)<.001)return .5+P*(1./12.-P*P/720.);
        return (P>0?1.:-1.)*(bernoulli(std::abs(P))-1.)/std::abs(P)+(P>0?1.:0.);
    }
    static double drag_rate(double mass,double mobility,double speed,double path){
        return std::hypot(q/(mass*mobility),speed/path);
    }
    void velocity(int s,const Vec& phi,const Vec& density,const Vec& T,const Vec& flux,
                  Vec& normal,Vec& average){
        Vec r(g.n),z(g.n);
        for(size_t e=0;e<metric.size();++e){
            auto [i,j,di,dj,k,w]=g.links[e];
            const auto& l=metric[e];
            double theta=.5*(T[i]+T[j])*kb/q;
            double P=(phi[i]-phi[j]+drive[s][e])/theta-std::log(T[j]/T[i]);
            double u=upwind_weight(P);
            average[e]=u*density[i]+(1.-u)*density[j];
            double amount=average[e]*l.area;
            normal[e]=amount>0.?flux[e]/amount:0.;
            double b=l.length*l.area*normal[e];
            r[i]+=b*l.r;z[i]+=b*l.z;
            r[j]+=b*l.r;z[j]+=b*l.z;
        }
        for(int i=0;i<g.n;++i){
            auto& a=inverse[i];
            vr[s][i]=a.rr*r[i]+a.rz*z[i];
            vz[s][i]=a.rz*r[i]+a.zz*z[i];
        }
    }
    void update(const Vec& phi,const IonVecs& ions,const Continuity& c,const IonVecs& face,
                Values& report,bool final){
        if(!active)return;
        double force=0.,error=0.,inertia=0.,bohm=0.;
        moment_energy.assign(g.n,0.);
        Vec velocity_normal(metric.size()),mean(metric.size());
        const int species=(int)meta.size();
        for(int s=0;s<species;++s){
            double mass=meta[s].mass;
            const auto& n=ions[s];
            const auto& f=face[s];
            velocity(s,phi,n,c.gas_temperature,f,velocity_normal,mean);
            auto& r=vr[s];auto& z=vz[s];
            Vec in(g.n),pr(g.n),pz(g.n),birth(g.n),ke(g.n);
            for(int i=0;i<g.n;++i){
                ke[i]=.5*mass*(sq(r[i])+sq(z[i]));
                birth[i]=c.source[s][i];
                if(species==3){
                    if(s==1)birth[i]+=c.loss[0][i]*ions[0][i]+c.loss[2][i]*ions[2][i];
                }else for(const auto& t:c.transfers)if(t.to==s)birth[i]+=t.freq[i]*ions[t.from][i];
                birth[i]*=g.vol[i];
                double leak=g.wall[i]*n[i]*std::sqrt(q*c.temperature[i]/mass);
                // The residual acceleration to the Bohm speed occurs in
                // the unresolved transition. Credit the resolved energy only.
                moment_energy[i]+=ke[i]*leak;
                bohm+=.5*q*c.temperature[i]*leak;
            }
            for(size_t e=0;e<metric.size();++e){
                const auto& link=g.links[e];int i=link.i,j=link.j;
                if(f[e]<0)std::swap(i,j);
                double amount=std::abs(f[e]);
                in[j]+=amount;pr[j]+=amount*r[i];pz[j]+=amount*z[i];
                double energy=ke[i]*amount;
                moment_energy[i]+=energy;moment_energy[j]-=energy;
            }
            for(size_t e=0;e<metric.size();++e){
                auto [i,j,di,dj,k,w]=g.links[e];const auto& l=metric[e];
                double total=n[i]*g.vol[i]+n[j]*g.vol[j];
                double inv=total>0.?1./total:0.;
                double adv=(in[i]+in[j])*inv,created=(birth[i]+birth[j])*inv;
                double upstream=((pr[i]+pr[j])*l.r+(pz[i]+pz[j])*l.z)*inv;
                double nr=.5*(c.neutral[i]+c.neutral[j]);
                double ur=.5*(g.ur[i]+g.ur[j]),uz=.5*(g.uz[i]+g.uz[j]);
                double gas=ur*l.r+uz*l.z;
                double transverse=-(.5*(r[i]+r[j])-ur)*l.z+(.5*(z[i]+z[j])-uz)*l.r;
                double speed=std::hypot(velocity_normal[e]-gas,transverse);
                double area=meta[s].transport_area>0.?meta[s].transport_area:cx;
                double mu=meta[s].reduced(.5*(c.gas_temperature[i]+c.gas_temperature[j]));
                double collisions=drag_rate(mass,mu*nstp/nr,speed,1./(area*nr));
                double resistance=collisions+created+adv;
                double bias=mass*l.length/q*(upstream+(collisions+created)*gas);
                double driving=std::abs(phi[i]-phi[j])*q/(mass*l.length);
                double dV=(bias-drive[s][e])*q/(mass*l.length);
                double weight=mean[e]*l.area*l.length*mass;
                double v=velocity_normal[e],convection=v*adv-upstream;
                force+=weight*(driving+std::abs(v-gas)*(collisions+created)+std::abs(convection));
                inertia+=weight*std::abs(convection);
                error+=weight*std::abs((resistance-drag[s][e])*v-dV);
                if(!final){
                    double alpha=count?relax:1.;
                    drag[s][e]+=alpha*(resistance-drag[s][e]);
                    drive[s][e]+=alpha*(bias-drive[s][e]);
                }
            }
        }
        report["ion_momentum_residual"]=count?error/std::max(force,1.e-60):1.;
        report["ion_advection_fraction"]=inertia/std::max(force,1.e-60);
        report["ion_kinetic_out_W"]=std::accumulate(moment_energy.begin(),moment_energy.end(),0.);
        report["ion_bohm_out_W"]=bohm;
        if(!final)++count;
    }
    void record(Output& o)const{
        if(!active)return;
        for(int s=0;s<(int)meta.size();++s){
            std::string name=ion_names[s];
            o.nodes[name+"_ur"]=g.m.extend(vr[s]);
            o.nodes[name+"_uz"]=g.m.extend(vz[s]);
        }
    }
};
// Standalone momentum postprocessor, also used for manufactured solutions.
// Supplied ion densities are held fixed; source means injection of cold ions.
inline Output prescribed_ions(const Mesh& mesh,Values p,const Fields& data){
    require(get(p,"pressure")>0 && get(p,"gas_temperature")>0,"Specify pressure and gas temperature");
    p["ion_momentum"]=1.;
    Gas g(mesh,p);
    Momentum u(g,p);
    Output out;
    auto field=[&](const std::string& key,double fallback){
        if(data.contains(key)){
            const auto& f=data.at(key);
            require((int)f.size()==g.n,"Expected one value per gas node");
            require(std::all_of(f.begin(),f.end(),[](double v){return std::isfinite(v);}),"Invalid gas field");
            return f;
        }
        return Vec(g.n,fallback);
    };
    require(data.contains("potential"),"Missing potential in volts");
    Vec phi=field("potential",0.);
    Continuity c(g.n);
    c.temperature=field("Te",1.);
    c.gas_temperature=field("Tg",get(p,"gas_temperature"));
    c.neutral.resize(g.n);
    for(int i=0;i<g.n;++i){
        require(c.gas_temperature[i]>0 && c.temperature[i]>0,"Nonpositive temperature");
        c.neutral[i]=get(p,"pressure")/(kb*c.gas_temperature[i]);
    }
    IonVecs ions(3),flux(3);
    std::array<std::string,3> name{"Ar_plus","N2_plus","N_plus"};
    for(int s=0;s<3;++s){
        flux[s].resize(g.links.size());
        ions[s]=field(name[s],0.);
        c.source[s]=field(name[s]+"_source",0.);
        for(int i=0;i<g.n;++i)require(ions[s][i]>=0 && c.source[s][i]>=0,"Negative ion density or production");
    }
    double tol=get(p,"tolerance",1.e-8);
    int limit=std::clamp((int)get(p,"max_iterations",2000),1,50000);
    for(int it=0;it<=limit;++it){
        for(size_t e=0;e<g.links.size();++e){
            auto [i,j,di,dj,k,w]=g.links[e];
            double N=.5*(c.neutral[i]+c.neutral[j]);
            double dv=phi[i]-phi[j];
            for(int s=0;s<3;++s){
                double m=u.count?q/(masses[s]*u.drag[s][e]):
                    ion_mobility(mu_ref[s]*nstp/N,masses[s],1./(u.cx*N),dv,u.metric[e].length).first;
                auto f=sg(ions[s][i],ions[s][j],w,1.,dv+u.drive[s][e],
                     kb*c.gas_temperature[i]/q,kb*c.gas_temperature[j]/q,m,0.);
                flux[s][e]=f.value(ions[s][i],ions[s][j]);
            }
        }
        u.update(phi,ions,c,flux,out.stats,it==limit);
        double err=out.stats["ion_momentum_residual"];
        out.stats["iterations"]=it+1;
        out.stats["converged"]=err<tol;
        if(err<tol)break;
    }
    u.record(out);
    for(int s=0;s<3;++s){
        Vec divergence(g.n);
        for(size_t e=0;e<g.links.size();++e){
            auto [i,j,di,dj,k,w]=g.links[e];
            divergence[i]+=flux[s][e]/g.vol[i];
            divergence[j]-=flux[s][e]/g.vol[j];
        }
        out.nodes[name[s]+"_divergence"]=mesh.extend(divergence);
    }
    return out;
}
} // namespace ef
