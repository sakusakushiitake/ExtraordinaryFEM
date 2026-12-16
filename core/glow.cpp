#include "block.hpp"
#include "spacecharge.hpp"
#include <chrono>

namespace ef {
namespace {
using Sys=Blocks<3>;
using Data=Sys::Vector;
constexpr int PHI=0,EL=1,ION=2;
struct FieldTable {
    const Vec &field,&mu,&D,&ion,&Te;
    struct Coeff {double mu,D,ion,te,dmu,dD,dion;};
    FieldTable(const Fields&t):field(t.at("field")),mu(t.at("electron_mu")),
        D(t.at("electron_D")),ion(t.at("townsend")),Te(t.at("temperature")){
        require(field.size()>=2 && std::is_sorted(field.begin(),field.end()),"Invalid DC coefficients");
        for(auto& [k,v]:t)require(v.size()==field.size(),"Inconsistent DC swarm table");
    }
    Coeff operator()(double x)const{
        if(x<=field.front())return {mu[0],D[0],ion[0],Te[0],0.,0.,0.};
        if(x>=field.back())return {mu.back(),D.back(),ion.back(),Te.back(),0.,0.,0.};
        int i=(int)(std::upper_bound(field.begin(),field.end(),x)-field.begin())-1;
        double h=field[i+1]-field[i],t=(x-field[i])/h;
        auto val=[&](const Vec&v){return v[i]+(v[i+1]-v[i])*t;};
        auto grad=[&](const Vec&v){return (v[i+1]-v[i])/h;};
        return {val(mu),val(D),val(ion),val(Te),grad(mu),grad(D),grad(ion)};
    }
};

struct DCState {
    Data y;
    double U=0.;
    explicit DCState(int n):y(n,Sys::V::Zero()){}
};
struct Growth {
    double count,df,dt,dv;
};
struct Errors {
    double poisson=0,particle=0,circuit=0,power=0;
    double residual()const{return std::max({poisson,particle,circuit});}
};
// Local-field approximation with resolved cathode fall. The two-charge
// reduction is separate from the microwave multicomponent solver. Each
// accepted pseudo-time step solves Poisson, both continuity equations and
// the external series circuit implicitly.
struct Glow {
    Gas g;
    const Values&p;
    FieldTable table;
    int n;
    Sys system;
    Data dI,unit;
    double scale,cs,Tg,Ti,ng,pressure,gamma,frac,external,ballast,muI,mass,lambda,vth_i,vth_e;
    bool fit;
    DCState accepted;
    double time=0.,step=0.;
    Vec length,powered,other,wall,transverse2,dielectric;
    Vec er,ez;
    Vec electron_loss,ion_loss,joule_e,joule_i,generation,e2,drop;
    double current,return_current,source,cathode_charge,current_balance,terminal_eq,extrapolated,heat_e,heat_i;
    Values stats;
    explicit Glow(const Mesh&m,const Values&cfg,const Fields&rates,const Fields&initial)
          :g(m,cfg),p(cfg),table(rates),n(g.n),system(g.pattern),dI(n),unit(n,Sys::V::Zero()),accepted(n),
           powered(g.wafer),other(g.ground),wall(n),electron_loss(n),ion_loss(n),joule_e(n),joule_i(n),
           generation(n),e2(n),drop(n){
        scale=get(p,"ne_initial");
        cs=q*scale;
        Tg=get(p,"gas_temperature");Ti=Tg*kb/q;pressure=get(p,"pressure");
        ng=pressure/(Tg*kb);gamma=get(p,"secondary_emission");frac=get(p,"fraction_n2");
        external=get(p,"voltage");ballast=get(p,"ballast_resistance");
        fit=get(p,"townsend_fit");
        mass=(1-frac)*masses[0]+frac*masses[1];
        muI=nstp/ng*((1-frac)*mu_ref[0]+frac*mu_ref[1]);
        lambda=1./(ng*get(p,"ion_cx_cross_section"));
        vth_i=std::sqrt(kb*Tg/(2*pi*mass));
        vth_e=std::sqrt(q*get(p,"te_initial")/(2*pi*me));
        require(n>0 && scale>0 && pressure>0 && ballast>=0,"Invalid DC settings");
        bool has_terminal=false,has_ground=false;
        dielectric.resize(n);
        for(int i=0;i<n;++i){
            // Conducting grids on feed/exhaust ducts. Other dielectric faces
            // have zero normal charged flux and zero normal electric field.
            other[i]+=g.inlet[i]+g.exit[i];
            require(!(powered[i] && other[i]),"Insert an insulating gap between DC terminals");
            if(get(p,"dielectric_charging") && !powered[i] && !other[i])dielectric[i]=g.window[i];
            wall[i]=powered[i]+other[i]+dielectric[i];
            if(powered[i]){unit[i][PHI]=1.;has_terminal=true;}
            if(other[i])has_ground=true;
        }
        require(has_terminal && has_ground,"Missing DC electrode or return");
        for(auto [a,b,di,dj,k,w]:g.links){
            auto u=m.x[m.node[a]],v=m.x[m.node[b]];
            length.push_back(std::hypot(u[0]-v[0],u[1]-v[1]));
            transverse2.push_back(0.);
        }
        bool restart=initial.contains("phi_dc");
        if(restart){
            for(auto key:{"phi_dc","electrons","positive_ions"})
                require(initial.at(key).size()==(size_t)n,"Invalid DC checkpoint");
            time=initial.at("time").at(0);step=initial.at("step").at(0);
            accepted.U=initial.at("terminal").at(0);
        }else{
            accepted.U=external;
            step=1.e-11;
        }
        for(int i=0;i<n;++i){
            auto& x=accepted.y[i];
            if(restart){
                x<<initial.at("phi_dc")[i],initial.at("electrons")[i]/scale,initial.at("positive_ions")[i]/scale;
            }else{
                x<<0.,1.,1.;
                if(powered[i])x[PHI]=accepted.U;
            }
            require(x.allFinite() && x[EL]>=0 && x[ION]>=0,"Invalid DC state");
        }
        if(!restart)electrostatic_start();
    }
    // An edge samples the longitudinal electric field exactly. Recover its
    // tangential part from the previous iterate by a weighted least-squares
    // projection. A nearly equipotential edge can still see a hot swarm.
    void reconstruct(){
        Vec rr(n),rz(n),zz(n),r(n),z(n);
        er.resize(n);ez.resize(n);
        for(auto [i,j,di,dj,k,w]:g.links){
            auto x=g.m.x[g.m.node[i]],y=g.m.x[g.m.node[j]];
            double dr=y[0]-x[0],dz=y[1]-x[1];
            double v=accepted.y[i][PHI]-accepted.y[j][PHI];
            for(int a:{i,j}){
                rr[a]+=w*dr*dr;rz[a]+=w*dr*dz;zz[a]+=w*dz*dz;
                r[a]+=w*dr*v;z[a]+=w*dz*v;
            }
        }
        for(int a=0;a<n;++a){
            double det=rr[a]*zz[a]-rz[a]*rz[a];
            er[a]=det>0?(zz[a]*r[a]-rz[a]*z[a])/det:0.;
            ez[a]=det>0?(rr[a]*z[a]-rz[a]*r[a])/det:0.;
        }
        for(size_t e=0;e<g.links.size();++e){
            auto [i,j,di,dj,k,w]=g.links[e];
            auto x=g.m.x[g.m.node[i]],y=g.m.x[g.m.node[j]];
            double dr=y[0]-x[0],dz=y[1]-x[1];
            transverse2[e]=sq(.5*((er[i]+er[j])*dz-(ez[i]+ez[j])*dr)/length[e]);
        }
    }
    void electrostatic_start(){
        Sym<double> a(g.pattern);
        Int fixed(n);
        Vec v(n),rhs(n);
        for(int i=0;i<n;++i){fixed[i]=wall[i]>0 && !dielectric[i];v[i]=accepted.y[i][PHI];}
        for(auto [i,j,di,dj,k,w]:g.links){a.a[di]+=w;a.a[dj]+=w;a.a[k]-=w;}
        a.dirichlet(fixed,v,rhs);
        a.factor();
        auto x=a.solve(rhs);
        for(int i=0;i<n;++i)accepted.y[i][PHI]=x[i];
    }
    Fields checkpoint()const{
        Fields f;
        for(auto &x:accepted.y){
            f["phi_dc"].push_back(x[PHI]);
            f["electrons"].push_back(x[EL]*scale);
            f["positive_ions"].push_back(x[ION]*scale);
        }
        f["time"]={time};f["step"]={step};f["terminal"]={accepted.U};
        return f;
    }
    // Continuity flux across the edge. The field derivative includes the
    // dependence of mu and D on the local field via the two-term solution.
    EdgeTransport electron_flux(const FieldTable::Coeff&c,double w,double vi,double vj,
                        double dv,double dE)const{
        double x=c.mu*dv/c.D;
        double B=bernoulli(x),a=w*c.D*B,b=w*c.D*bernoulli(-x);
        double dx=c.mu/c.D*(1+dv*dE*(c.dmu/c.mu-c.dD/c.D));
        double d=w*(c.dD*dE*(vi*B-vj*bernoulli(-x))+c.D*(bernoulli_derivative(x,B)*(vi-vj)-vj)*dx);
        return {a,b,d};
    }
    Errors assemble(const DCState &state,double inv_dt,bool jac){
        auto &A=system;
        if(jac)A.clear();
        const auto &x=state.y;
        double nint=0.,ion_rate=0.,electron_rate=0.;
        current=return_current=source=cathode_charge=extrapolated=heat_e=heat_i=0.;
        for(int i=0;i<n;++i){
            auto&f=A.b[i];f.setZero();
            if(jac)dI[i].setZero();
            e2[i]=generation[i]=joule_e[i]=joule_i[i]=drop[i]=0.;
            const auto v=g.vol[i];
            nint+=v*(x[i][EL]+x[i][ION]);
            if(dielectric[i]){
                // Surface charge equals the Poisson boundary reaction. Its
                // implicit time derivative is the net incident current.
                double d=inv_dt*v;
                f[PHI]=d*(x[i][EL]-x[i][ION]-accepted.y[i][EL]+accepted.y[i][ION]);
                if(jac){A.diagonal[i](PHI,EL)=d;A.diagonal[i](PHI,ION)=-d;}
            }else if(!wall[i]){
                f[PHI]=v*(x[i][EL]-x[i][ION]);
                if(jac){A.diagonal[i](PHI,EL)=v;A.diagonal[i](PHI,ION)=-v;}
            }else{
                f[PHI]=x[i][PHI]-(powered[i]?state.U:0.);
                if(jac)A.diagonal[i](PHI,PHI)=1.;
            }
            // Random thermal arrival plus an outward drift contribution
            // added on each wall-normal edge below.
            double he=vth_e*wall[i],hi=vth_i*wall[i];
            ion_loss[i]=hi*x[i][ION];electron_loss[i]=he*x[i][EL]-gamma*ion_loss[i];
            f[EL]=electron_loss[i];f[ION]=ion_loss[i];
            if(jac){
                A.diagonal[i](EL,EL)=he;A.diagonal[i](ION,ION)=hi;
                A.diagonal[i](EL,ION)=-gamma*hi;
                if(powered[i]){dI[i][EL]=he;dI[i][ION]=-(1+gamma)*hi;}
            }
            if(dielectric[i]){
                f[PHI]+=electron_loss[i]-ion_loss[i];
                if(jac){A.diagonal[i](PHI,EL)+=he;A.diagonal[i](PHI,ION)-=(1+gamma)*hi;}
            }
            for(int h:{EL,ION}){
                f[h]+=inv_dt*v*(x[i][h]-accepted.y[i][h]);
                if(jac)A.diagonal[i](h,h)+=inv_dt*v;
            }
        }
        double disp=0.;
        for(size_t l=0;l<g.links.size();++l){
            auto [i,j,di,dj,k,w]=g.links[l];
            if(!w)continue;
            double dv=x[i][PHI]-x[j][PHI],h=length[l];
            double E=std::sqrt(sq(dv/h)+transverse2[l]+1.e-40);
            double dE=dv/(E*h*h);
            double cap=eps0*w/cs;
            auto&f=A.b[i];auto&b=A.b[j];
            auto&ii=A.diagonal[i];auto&jj=A.diagonal[j];
            auto&ij=A.above[k];auto&ji=A.below[k];
            if(!wall[i]){
                f[PHI]+=cap*dv;
                if(jac){ii(PHI,PHI)+=cap;ij(PHI,PHI)-=cap;}
            }
            if(!wall[j]){
                b[PHI]-=cap*dv;
                if(jac){jj(PHI,PHI)+=cap;ji(PHI,PHI)-=cap;}
            }
            double polarity=(powered[i]>0)-(powered[j]>0);
            cathode_charge+=polarity*eps0*w*dv;
            double d0=accepted.y[i][PHI]-accepted.y[j][PHI];
            if(dielectric[i]){
                f[PHI]+=inv_dt*cap*(dv-d0);
                if(jac){ii(PHI,PHI)+=inv_dt*cap;ij(PHI,PHI)-=inv_dt*cap;}
            }
            if(dielectric[j]){
                b[PHI]-=inv_dt*cap*(dv-d0);
                if(jac){jj(PHI,PHI)+=inv_dt*cap;ji(PHI,PHI)-=inv_dt*cap;}
            }
            disp+=inv_dt*polarity*cap*(dv-d0);
            if(jac && powered[i]!=powered[j]){
                dI[i][PHI]+=polarity*inv_dt*cap;
                dI[j][PHI]-=polarity*inv_dt*cap;
            }
            auto c=table(E);
            auto [mi,dlog]=ion_mobility(muI,mass,lambda,E,1.);
            dlog*=dE;
            auto electron=electron_flux(c,w,x[i][EL],x[j][EL],dv,dE);
            auto positive=sg(x[i][ION],x[j][ION],w,1,dv,Ti,Ti,mi,dlog);
            for(int a:{EL,ION}){
                auto& z=a==EL?electron:positive;
                auto v=z.value(x[i][a],x[j][a]);
                f[a]+=v;b[a]-=v;
                if(jac){
                    ii(a,a)+=z.to;ij(a,a)-=z.from;ji(a,a)-=z.to;jj(a,a)+=z.from;
                    ii(a,PHI)+=z.derivative;ij(a,PHI)-=z.derivative;
                    ji(a,PHI)-=z.derivative;jj(a,PHI)+=z.derivative;
                }
            }
            // Ionization path integral with exponential fitting. For pure
            // drift in a constant field successive face currents differ by
            // exp(alpha*h), even when a mean ionization length is unresolved.
            double flux=electron.value(x[i][EL],x[j][EL]);
            double a=c.ion,da=c.dion;
            if(fit){
                // Townsend fit in SI. Gudmundsson & Hecimovic, table 2.
                double Ra=132.02*pressure,Rn=243.78*pressure;
                double ar=E>0 ? (1.-frac)*8.62*pressure*std::exp(-Ra/E) : 0.;
                double n2=E>0 ? frac*8.85*pressure*std::exp(-Rn/E) : 0.;
                a=ar+n2;da=E>1e-20?(ar*Ra+n2*Rn)/(E*E):0.;
            }
            // Only the part of particle transport extracting work from the
            // field drives impact ionization. Magnitude-only diffusion near a
            // floating dielectric otherwise acts as a spurious power source.
            if(flux*dv>=0.)a=da=0.;
            double path=std::abs(dv)/E;
            double rate=std::tanh(.5*path*a);
            double dpath=((dv>=0?1.:-1.)-path*dE)/E;
            double amount=rate*std::abs(flux);
            if((fit && (E/pressure<75.01 || E/pressure>450.06)) || E>table.field.back())extrapolated+=amount*2;
            generation[i]+=amount;generation[j]+=amount;source+=2*amount;
            double sign=flux>=0?1.:-1.;
            double dm=sign*rate*electron.derivative+.5*(path*da*dE+a*dpath)*(1-rate*rate)*std::abs(flux);
            for(int a:{EL,ION}){
                f[a]-=amount;b[a]-=amount;
                if(jac){
                    ii(a,EL)-=sign*rate*electron.to;ij(a,EL)+=sign*rate*electron.from;
                    ji(a,EL)-=sign*rate*electron.to;jj(a,EL)+=sign*rate*electron.from;
                    ii(a,PHI)-=dm;ij(a,PHI)+=dm;ji(a,PHI)-=dm;jj(a,PHI)+=dm;
                }
            }
            double ework=-.5*cs*flux*dv;
            double iwork=.5*cs*positive.value(x[i][ION],x[j][ION])*dv;
            for(int a:{i,j}){
                joule_e[a]+=ework;joule_i[a]+=iwork;e2[a]+=.5*w*dv*dv;
            }
            heat_e+=2*ework;heat_i+=2*iwork;
            if((wall[i]>0)!=(wall[j]>0)){
                int a=wall[i]?i:j,t=a==i?j:i;
                double outward=a==i?-dv:dv;
                auto &aa=A.diagonal[a];auto &at=a==i?ij:ji;
                double slope;
                if(outward>0){
                    double drift=w*mi*outward;
                    double hit=drift*x[a][ION];
                    ion_loss[a]+=hit;electron_loss[a]-=gamma*hit;
                    A.b[a][ION]+=hit;A.b[a][EL]-=gamma*hit;
                    double grad=w*mi*(1.+dlog*dv)*x[a][ION];
                    if(jac){
                        aa(ION,ION)+=drift;aa(EL,ION)-=gamma*drift;
                        aa(ION,PHI)-=grad;at(ION,PHI)+=grad;
                        aa(EL,PHI)+=gamma*grad;at(EL,PHI)-=gamma*grad;
                        if(powered[a])dI[a][ION]-=(1+gamma)*drift;
                    }
                    if(dielectric[a]){
                        A.b[a][PHI]-=(1+gamma)*hit;
                        if(jac)aa(PHI,ION)-=(1+gamma)*drift;
                    }
                    slope=(1+gamma)*grad;
                }else{
                    double drift=-w*c.mu*outward;
                    double hit=drift*x[a][EL];
                    electron_loss[a]+=hit;A.b[a][EL]+=hit;
                    slope=w*(c.mu+dv*dE*c.dmu)*x[a][EL];
                    if(jac){
                        aa(EL,EL)+=drift;
                        aa(EL,PHI)+=slope;at(EL,PHI)-=slope;
                        if(powered[a])dI[a][EL]+=drift;
                    }
                }
                if(dielectric[a]){
                    if(outward<=0){
                        A.b[a][PHI]+=-w*c.mu*outward*x[a][EL];
                        if(jac)aa(PHI,EL)+=-w*c.mu*outward;
                    }
                    if(jac){aa(PHI,PHI)+=slope;at(PHI,PHI)-=slope;}
                }
                if(jac && powered[a]){dI[a][PHI]+=slope;dI[t][PHI]-=slope;}
            }
        }
        Errors norm;
        for(int i=0;i<n;++i){
            auto &f=A.b[i];
            double ion=ion_loss[i],e=electron_loss[i];
            if(powered[i])current+=(e-ion)*cs;
            else if(other[i])return_current+=(e-ion)*cs;
            ion_rate+=ion;electron_rate+=e;
            if(dielectric[i])norm.particle+=std::abs(f[PHI]);
            else norm.poisson+=std::abs(f[PHI])*(wall[i]?1.e-12:1.);
            norm.particle+=std::abs(f[EL])+std::abs(f[ION]);
        }
        current_balance=std::abs(current+return_current)/std::max(1.e-20,std::abs(current)+std::abs(return_current));
        terminal_eq=state.U-external+ballast*(current+cs*disp);
        norm.circuit=std::abs(terminal_eq)/std::max(1.,std::abs(external));
        norm.poisson/=std::max(nint,1e-18);
        norm.particle/=std::max(1.e-16,2*source+ion_rate+std::abs(electron_rate)+inv_dt*nint);
        double supplied=state.U*current;
        norm.power=std::abs(supplied-heat_i-heat_e)/std::max(1.e-15,std::abs(supplied));
        return norm;
    }
    double sensitivity(const Data&direction)const{
        double x=0.;
        for(int i=0;i<n;++i)x+=dI[i].dot(direction[i]);
        return ballast*cs*x;
    }
    // One linear factorization, two right hand sides and a scalar Schur
    // complement couple every boundary degree of freedom to the load.
    int implicit_step(DCState&u,double dt){
        DCState trial(n);
        double inv_dt=1/dt;
        for(int iter=0;iter<14;++iter){
            auto nrm=assemble(u,inv_dt,true);
            double goal=std::min(1.e-7,get(p,"tolerance")*.001);
            if(nrm.residual()<goal)return iter;
            system.factor();
            auto dx=system.solve(system.b);
            double du=terminal_eq;
            if(ballast>0){
                auto response=system.solve(unit);
                du=(terminal_eq-sensitivity(dx))/(1.+sensitivity(response));
                for(int i=0;i<n;++i)dx[i]+=du*response[i];
            }
            double relaxation=1.;
            bool decrease=false;
            for(int back=0;back<12;++back){
                trial.U=u.U-relaxation*du;
                for(int i=0;i<n;++i){
                    trial.y[i]=u.y[i]-relaxation*dx[i];
                    for(int j:{EL,ION})trial.y[i][j]=std::max(0.,trial.y[i][j]);
                }
                auto err=assemble(trial,inv_dt,false);
                if(err.residual()<nrm.residual()*(1.-.0001*relaxation)){
                    std::swap(trial,u);
                    decrease=true;
                    break;
                }
                relaxation*=.5;
            }
            if(!decrease)return -1;
        }
        return -1;
    }
    double density(const DCState&state){
        double sum=0.;for(int i=0;i<n;++i)sum+=state.y[i][EL]*g.vol[i];
        return scale*sum/std::accumulate(g.vol.begin(),g.vol.end(),0.);
    }
    void evaluate(){
        reconstruct();
        auto err=assemble(accepted,0.,false);
        auto& r=stats;
        double loss=std::accumulate(ion_loss.begin(),ion_loss.end(),0.);
        r["ne_avg"]=density(accepted);
        r["particle_error"]=(source-loss)/std::max({source,loss,1.e-20});
        r["current_divergence"]=current_balance;
        r["ion_local_error"]=err.particle;
        r["poisson_error"]=err.poisson;r["energy_error"]=err.power;
        r["residual"]=std::max({err.residual(),err.power,current_balance,std::abs(r["particle_error"])});
        r["ampere_error"]=err.circuit;
        r["elapsed_physical"]=time;r["time_step"]=step;
        r["dc_bias"]=accepted.U;r["current"]=current;
        r["terminal_power"]=current*accepted.U;r["ballast_power"]=ballast*current*current;
        r["supply_power"]=external*current;r["ion_power"]=heat_i;r["electron_input"]=heat_e;
        r["dc_limited_fraction"]=extrapolated/std::max(source,1.e-30);
        r["production_s"]=source*scale;r["wall_ions_s"]=loss*scale;
    }
    Output run(Progress progress){
        using Clock=std::chrono::steady_clock;
        auto start=Clock::now();
        int limit=(int)get(p,"max_iterations");
        double tolerance=get(p,"tolerance");
        Output out;
        int it=0,failed=0;
        bool converged=false,extinct=external==0.;
        if(extinct){
            for(auto&x:accepted.y)x.setZero();
            evaluate();
        }
        reconstruct();
        while(!extinct && it<limit){
            DCState y=accepted;
            int steps=implicit_step(y,step);
            if(steps<0){
                step*=.25;
                ++failed;
                if(step<1e-16){out.warnings.emplace_back("dc_step");break;}
                continue;
            }
            ++it;
            double old_mean=density(accepted);
            time+=step;
            std::swap(accepted,y);
            evaluate();
            stats["newton_steps"]+=steps;
            stats["elapsed"]=std::chrono::duration<double>(Clock::now()-start).count();
            double ne=stats["ne_avg"];
            double ratio=ne/std::max(old_mean,1.);
            if(std::any_of(accepted.y.begin(),accepted.y.end(),[&](const auto& x){return std::max(x[EL],x[ION])*scale>.1*ng;})){
                out.warnings.emplace_back("weak_ionization");break;
            }
            converged=stats["residual"]<tolerance && ne>1.e10;
            extinct=ne<1.e9 && ratio<1.;
            for(std::string k:{"residual","ne_avg","dc_bias","current","energy_error","particle_error","time_step"})
                out.series["history_"+k].push_back(stats[k]);
            if(progress){
                if(it%10==0 || converged || extinct || it==limit){
                    auto data=checkpoint();progress(it,stats,&data);
                }else progress(it,stats,nullptr);
            }
            if(converged || extinct)break;
            double mult=steps<5?1.8:steps<9?1.16:.68;
            if(ratio<.6 || ratio>1.5)mult=std::min(mult,1.);
            step=std::min(1.,step*mult);
        }
        evaluate();
        stats["converged"]=converged;stats["extinct"]=extinct;stats["unpowered"]=external==0.;
        stats["iterations"]=it;stats["rejected_steps"]=failed;
        stats["core_seconds"]=std::chrono::duration<double>(Clock::now()-start).count();
        stats["Tg_max"]=Tg;
        Vec phi(n),rho(n),ni(n),ne(n),T(n),field(n),reduced(n);
        for(int i=0;i<n;++i){
            auto&x=accepted.y[i];phi[i]=x[PHI];ni[i]=scale*x[ION];ne[i]=scale*x[EL];
            rho[i]=q*(ni[i]-ne[i]);
            field[i]=std::sqrt(e2[i]/g.vol[i]);
            T[i]=table(field[i]).te;
            reduced[i]=field[i]/ng*1e21;
            joule_e[i]/=g.vol[i];joule_i[i]/=g.vol[i];generation[i]*=scale/g.vol[i];
            if(powered[i]){
                out.series["r"].push_back(g.m.x[g.m.node[i]][0]);
                out.series["area"].push_back(powered[i]);
                out.series["ion_flux"].push_back(ion_loss[i]*scale/powered[i]);
                if(frac==0 || frac==1)out.series[frac==0?"Ar_plus_flux":"N2_plus_flux"].push_back(out.series["ion_flux"].back());
            }
        }
        Vec sigma(n);
        for(auto [i,j,di,dj,k,w]:g.links){
            double charge=eps0*w*(phi[i]-phi[j]);
            sigma[i]+=charge;sigma[j]-=charge;
        }
        for(int i=0;i<n;++i)sigma[i]=dielectric[i]?(sigma[i]-g.vol[i]*rho[i])/dielectric[i]:0.;
        out.nodes["surface_charge"]=g.m.extend(sigma);
        stats["ne_max"]=*std::max_element(ne.begin(),ne.end());
        stats["Te_max"]=*std::max_element(T.begin(),T.end());
        stats["max_Td"]=*std::max_element(reduced.begin(),reduced.end());
        stats["mean_field"]=dot(field,g.vol)/std::accumulate(g.vol.begin(),g.vol.end(),0.);
        out.nodes["ne"]=g.m.extend(ne);
        out.nodes[frac==0?"Ar_plus":frac==1?"N2_plus":"ions"]=g.m.extend(ni);
        out.nodes["Te"]=g.m.extend(T);out.nodes["Tg"]=g.m.extend(Vec(n,Tg));
        out.nodes["potential"]=g.m.extend(phi);out.nodes["space_charge"]=g.m.extend(rho);
        out.nodes["Er"]=g.m.extend(er);out.nodes["Ez"]=g.m.extend(ez);
        out.nodes["E"]=g.m.extend(field);out.nodes["reduced_field"]=g.m.extend(reduced);
        out.nodes["q_electron"]=g.m.extend(joule_e);out.nodes["q_ion"]=g.m.extend(joule_i);
        out.nodes["ionization"]=g.m.extend(generation);
        g.diagnose(out);out.stats.merge(stats);
        if(extinct)out.warnings.emplace_back(external==0?"unpowered":"extinction");
        else if(!converged)out.warnings.emplace_back("not_converged");
        if(out.stats["dc_limited_fraction"]>.01)out.warnings.emplace_back("dc_range");
        out.warnings.emplace_back("dc_lfa");
        return out;
    }
};
}
Output glow(const Mesh&m,const Values&p,const Fields&data,const Fields&initial,Progress cb){
    return Glow(m,p,data,initial).run(cb);
}
} // namespace ef
