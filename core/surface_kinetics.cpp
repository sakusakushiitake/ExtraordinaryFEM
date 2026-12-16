#include "reaction_network.hpp"

namespace ef::chem {
namespace {
// First-order local jets. Only a single quadrature point is live.
struct Tangent {
    double v;
    Vec d;
    Tangent(double value,int n):v(value),d(n){}
    void add(const Tangent& b,double scale){
        v+=scale*b.v;
        for(size_t i=0;i<d.size();++i)d[i]+=scale*b.d[i];
    }
    void multiply(const Tangent& b,double exponent=1.){
        if(!b.v && exponent<1.)throw std::domain_error("Singular wall order");
        double factor=exponent==1.?b.v:std::pow(b.v,exponent);
        double slope=exponent==1.?1.:exponent*std::pow(b.v,exponent-1.);
        for(size_t i=0;i<d.size();++i)d[i]=d[i]*factor+v*slope*b.d[i];
        v*=factor;
    }
};
}

Fields Network::wall(const Vec& c,Vec initial,double dt,const BoundaryRateContext& b)const{
    nonnegative(c,gas);nonnegative(initial,surf);
    nonnegative(b.incident,gas);nonnegative(b.energy,gas);
    const int w=b.width(),nw=w+surf;
    require(std::min({b.Te,b.Tg,b.Tw})>0 && dt>=0 && std::isfinite(dt+b.Te+b.Tg+b.Tw+b.phi+b.drop),
            "Invalid surface state");
    for(auto a:{&b.dGamma,&b.dEnergy})
        require(a->empty() || int(a->size())==gas*w,"Invalid boundary sensitivity shape");
    Int constraints(surf,-1);
    for(int j=0;j<int(sites.size());++j){
        int k=vacancies[j]-gas;
        constraints[k]=j;
        double free=1.;
        for(int l=0;l<surf;++l)if(l!=k)
            free-=invariants[nel+1+j][gas+l]*capacity[l]*initial[l]/sites[j];
        require(free>=0.,"Site capacity exceeded");
        initial[k]=free;
    }
    Vec theta=initial,rhs(surf),mat(surf*surf),rates(events.size()),arrival(gas),taken(gas),exclusive(gas);
    Vec heat(4),turnover(surf);
    double electrode=0.;
    std::vector<Tangent> source(n,Tangent(0.,nw));
    auto assemble=[&](const Vec& x,double inv){
        std::fill(taken.begin(),taken.end(),0.);
        std::fill(exclusive.begin(),exclusive.end(),0.);
        std::fill(turnover.begin(),turnover.end(),0.);
        std::fill(heat.begin(),heat.end(),0.);
        for(auto& a:source){a.v=0.;std::fill(a.d.begin(),a.d.end(),0.);}
        electrode=0.;
        for(size_t r=0;r<events.size();++r){
            const auto& e=events[r];
            if(!e.wall)continue;
            const auto& p=e.params;
            double T=e.wall_temperature?b.Tw:e.electron?b.Te:b.Tg;
            double activation=p[3]*(e.electron?1.:q/kb);
            Tangent rate(p[0]*std::pow(T/p[2],p[1])*std::exp(-activation/T),nw);
            rate.d[gas+(e.wall_temperature?2:e.electron?0:1)]=rate.v*(p[1]+activation/T)/T;
            if(!e.moment.empty()){
                Tangent moment(b.moments.at(e.moment),nw);
                moment.d[gas]=get(b.dTe,e.moment);
                rate.multiply(moment);
            }
            for(auto [k,a]:e.orders){
                if(k==e.incident)continue;
                Tangent y(k<gas?c[k]:x[k-gas],nw);
                y.d[k<gas?k:w+k-gas]=1.;
                rate.multiply(y,a);
            }
            if(!e.third.empty()){
                Tangent m(0.,nw);
                for(auto [k,z]:e.third){m.v+=z*c[k];m.d[k]=z;}
                rate.multiply(m);
            }
            int k=e.incident;
            if(k>=0){
                Tangent incoming(0.,nw);
                if(e.external){
                    incoming.v=b.incident[k];
                    incoming.d[gas+5+k]=1.;
                    if(!b.dGamma.empty())for(int h=0;h<w;++h)incoming.d[h]+=b.dGamma[k*w+h];
                    if(e.energy_reference>0.){
                        Tangent energy(b.energy[k],nw);
                        energy.d[2*gas+5+k]=1.;
                        if(!b.dEnergy.empty())for(int h=0;h<w;++h)energy.d[h]+=b.dEnergy[k*w+h];
                        energy.v/=e.energy_reference;
                        for(double& z:energy.d)z/=e.energy_reference;
                        rate.multiply(energy);
                    }
                }else{
                    double velocity=std::sqrt(kb*b.Tg/(2*pi*mass[k]));
                    incoming.v=c[k]*velocity;incoming.d[k]=velocity;
                    incoming.d[gas+1]=.5*incoming.v/b.Tg;
                }
                arrival[k]=incoming.v;
                int count=0;
                for(auto [i,d]:e.delta)if(i==k)count=-d;
                if(e.kind==WallEvent::impact_assisted || e.kind==WallEvent::reflection)
                    require(count==0,"Projectile must be returned");
                else require(count>0,"Incident particle not consumed");
                if(e.kind!=WallEvent::impact_assisted)exclusive[k]+=rate.v*std::max(1,count);
                rate.multiply(incoming);
                taken[k]+=count*rate.v;
            }
            require(rate.v>=0. && std::isfinite(rate.v),"Invalid surface event");
            rates[r]=rate.v;
            for(auto [i,d]:e.delta){
                source[i].add(rate,d);
                if(i>=gas && i<gas+surf)turnover[i-gas]+=std::abs(d)*rate.v;
            }
            for(int h=0;h<4;++h)heat[h]+=rate.v*p[4+h];
            electrode+=rate.v*e.electrode;
        }
        double error=0.;
        for(int i=0;i<surf;++i){
            int j=constraints[i];
            if(j>=0){
                rhs[i]=-1.;
                for(int l=0;l<surf;++l){
                    double t=invariants[nel+1+j][gas+l]*capacity[l]/sites[j];
                    mat[i*surf+l]=t;rhs[i]+=t*x[l];
                }
                error=std::max(error,std::abs(rhs[i]));
            }else{
                double a=capacity[i]*inv;
                rhs[i]=a*(x[i]-initial[i])-source[gas+i].v;
                for(int l=0;l<surf;++l)mat[i*surf+l]=(l==i?a:0.)-source[gas+i].d[w+l];
                error=std::max(error,std::abs(rhs[i])/std::max(1.e-100,a+turnover[i]));
            }
        }
        return error;
    };
    int steps=0;
    bool singular=false,dead=false;
    auto solve=[&](double inv){
        double err=assemble(theta,inv);
        for(int it=0;it<48 && err>2.e-12;++it){
            Vec delta=LocalLU(mat,surf).solve(rhs);
            double step=1.;
            for(int i=0;i<surf;++i)if(delta[i]>theta[i])step=std::min(step,.995*theta[i]/delta[i]);
            bool accepted=false;
            for(int l=0;l<35 && step>0.;++l,step*=.5){
                auto next=theta;
                for(int i=0;i<surf;++i)next[i]-=step*delta[i];
                double trial=assemble(next,inv);
                if(trial<err || (l==0 && trial==err && err>.99)){
                    theta.swap(next);err=trial;accepted=true;break;
                }
            }
            if(!accepted)throw std::runtime_error("Surface Newton stalled");
            ++steps;
        }
        require(err<=2.e-12,"Surface Newton not converged");
        return err;
    };
    double inv=dt?1./dt:0.,err=0.;
    try{
        err=solve(inv);
    }catch(const std::exception&){
        if(dt)throw;
        // Backward Euler globalization only. Certify with no pseudo-storage.
        theta=initial;assemble(theta,0.);
        double freq=0.;
        for(int i=0;i<surf;++i)freq=std::max(freq,turnover[i]/capacity[i]);
        if(!freq)throw;
        for(double ratio:{10.,1.,.1,.01})solve(freq*ratio);
        err=solve(0.);
    }
    Vec theta_u(surf*w),jac(n*w),flux(gas),storage(surf),solid,returned(gas);
    if(surf){
        try{
            LocalLU lu(mat,surf);
            for(int h=0;h<w;++h){
                Vec z(surf);
                for(int i=0;i<surf;++i)if(constraints[i]<0)z[i]=source[gas+i].d[h];
                auto col=lu.solve(z);
                for(int i=0;i<surf;++i)theta_u[i*w+h]=col[i];
            }
        }catch(const std::invalid_argument&){
            if(dt)throw;
            singular=true;
            dead=norm_inf(turnover)==0.;
            if(dead){theta=initial;err=assemble(theta,0.);}
        }
    }
    // Gas rows are outward; solid and adsorbate rows are production.
    for(int i=0;i<n;++i)for(int h=0;h<w;++h){
        double d=source[i].d[h];
        for(int l=0;l<surf;++l)d+=source[i].d[w+l]*theta_u[l*w+h];
        jac[i*w+h]=i<gas?-d:d;
    }
    double gas_mass=0.,deposit=0.,ads=0.;
    for(int i=0;i<gas;++i){
        require(exclusive[i]<=1.+1.e-12,"Exclusive surface probabilities exceed unity");
        flux[i]=-source[i].v;gas_mass+=mass[i]*flux[i];returned[i]=arrival[i]-taken[i];
    }
    for(int i=0;i<surf;++i){
        storage[i]=capacity[i]*inv*(theta[i]-initial[i]);
        ads+=mass[gas+i]*storage[i];
    }
    for(int i=gas+surf;i<n;++i){
        solid.push_back(source[i].v);deposit+=mass[i]*source[i].v;
    }
    norm_inf(jac);
    return {{"coverage",theta},{"theta_u",theta_u},{"jacobian",jac},{"net_gas_flux",flux},
            {"incident",arrival},{"taken",taken},{"reflected",returned},{"solid",solid},{"rates",rates},
            {"surface_storage",storage},{"mass",{gas_mass,ads,deposit,-me*electrode}},{"energy_ev",heat},
            {"diagnostics",{err,double(steps),double(singular),double(dead),electrode}}};
}
} // namespace ef::chem
