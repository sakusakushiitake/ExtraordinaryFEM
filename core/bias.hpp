#pragma once
#include <limits>
#include "transport.hpp"
#include "timing.hpp"

namespace ef {
// Per-ampere RF bulk response. The harmonic conduction plus displacement
// current closes through the time-domain, nonlinear electrode sheaths.
// The bulk boundaries are equipotentials on each electrode. Dielectrics
// have zero normal current in this thin-sheath matching approximation.
struct BiasField {
    const Gas& g;
    Sym<C> matrix;
    CVec cond,voltage;
    Vec power;
    Int fixed;
    C impedance{};
    double mismatch=0.;
    explicit BiasField(const Gas& gas):g(gas),matrix(g.pattern),cond(g.m.tri.size()),
        voltage(g.n),power(g.n),fixed(g.n){
        for(int i=0;i<g.n;++i){
            require(!g.ground[i] || !g.wafer[i],"Insulating gap required between RF electrodes");
            if(g.ground[i] || g.wafer[i])fixed[i]=1;
        }
    }
    std::pair<C,C> E(const Triangle& t)const{
        C r=0.,z=0.;
        for(int j=0;j<3;++j){
            C v=voltage[g.m.gas[t.v[j]]];
            r-=t.dr[j]*v;z-=t.dz[j]*v;
        }
        return {r,z};
    }
    struct Reference {CVec admittivity,potential;};
    std::vector<Reference> cache;
    int exact=0,reused=0;
    double assemble_seconds=0.,factor_seconds=0.,solve_seconds=0.,lift_seconds=0.;
    double max_defect=0.;
    // Unit-voltage Dirichlet lift u0 of the most recent direct solve.
    // For any c, c*sigma0*grad(u0) is discretely divergence-free. Hence
    // ||grad(u-u0)||^2_Re(sigma) <= ∫ |sigma-c*sigma0|^2 |grad u0|^2/Re(sigma).
    // Minimize the right hand side over complex c. The stationary,
    // UNCONJUGATED Dirichlet functional estimates the complex admittance
    // with an error bounded by this same integral (in exact arithmetic).
    // Local heat uses the physical conjugate product and is normalized to
    // the real port work. Only allowed during nonlinear preconditioning.
    bool try_lift(const Reference& ref,double tolerance){
        if(ref.potential.empty())return false;
        const auto& mesh=g.m;
        voltage=ref.potential;
        std::fill(power.begin(),power.end(),0.);
        double loss=0.,reference=0.,delta=0.;
        C cross{},stationary{};
        for(size_t e=0;e<mesh.tri.size();++e){
            const auto& t=mesh.tri[e];
            if(t.mat)continue;
            C now=cond[e],old{};
            if(!(now.real()>0.))return false;
            for(int j:t.v)old+=ref.admittivity[mesh.gas[j]]/3.;
            auto [er,ez]=E(t);
            double field=(std::norm(er)+std::norm(ez))*t.vol;
            stationary+=now*(er*er+ez*ez)*t.vol;
            double weight=field/now.real();
            reference+=weight*std::norm(old);
            delta+=weight*std::norm(now-old);
            cross+=weight*(now-old)*std::conj(old);
            double local=field*now.real();
            loss+=local;
            for(int j:t.v)power[mesh.gas[j]]+=local*(3*t.r+mesh.x[j][0])/(12*t.r);
        }
        if(!(loss>0. && reference>0. && stationary.real()>0.))return false;
        double defect=delta-std::norm(cross)/reference;
        // Avoid accepting a badly cancelled near-null estimate.
        defect=(std::abs(defect)+std::numeric_limits<double>::epsilon()*
                (16.*mesh.tri.size())*(delta+reference))/loss;
        if(!(defect<=sq(tolerance)))return false;
        max_defect=std::max(max_defect,std::sqrt(defect));
        impedance=1./stationary;
        double watts=.5*impedance.real()/loss;
        for(int i=0;i<g.n;++i){
            voltage[i]*=impedance;
            power[i]*=watts/g.vol[i];
        }
        ++reused;
        return true;
    }
    CVec conductivity(const Vec& n,const Vec& nu,double omega){
        const auto& mesh=g.m;
        Stopwatch clock;
        CVec node(g.n);
        for(int i=0;i<g.n;++i)
            node[i]=sq(q)/me*n[i]/C(nu[i],omega)+I*omega*eps0;
        for(size_t e=0;e<mesh.tri.size();++e){
            const auto& t=mesh.tri[e];
            if(t.mat)continue;
            C sigma{};
            for(int j:t.v)sigma+=node[mesh.gas[j]]/3.;
            cond[e]=sigma;
        }
        assemble_seconds+=clock.lap();
        return node;
    }
    bool lift(const Vec& n,const Vec& nu,double omega,const Reference& ref,double tolerance){
        if(ref.potential.empty())return false;
        conductivity(n,nu,omega);
        Stopwatch clock;
        bool accepted=try_lift(ref,tolerance);
        lift_seconds+=clock.lap();
        return accepted;
    }
    void solve(const Vec& n,const Vec& nu,double omega,Reference* ref=nullptr){
        const auto& mesh=g.m;
        auto node=conductivity(n,nu,omega);
        Stopwatch clock;
        ++exact;
        for(int i=0;i<g.n;++i)voltage[i]=g.wafer[i]>0?1.:0.;
        matrix.clear();
        for(size_t e=0;e<mesh.tri.size();++e){
            const auto& t=mesh.tri[e];
            if(t.mat)continue;
            C sigma=cond[e];
            for(int i=0;i<3;++i)for(int j=i;j<3;++j){
                const double stiffness=t.dr[i]*t.dr[j]+t.dz[i]*t.dz[j];
                if(stiffness!=0.)matrix(mesh.gas[t.v[i]],mesh.gas[t.v[j]])+=sigma*t.vol*stiffness;
            }
        }
        CVec rhs(g.n);
        matrix.dirichlet(fixed,voltage,rhs);
        assemble_seconds+=clock.lap();
        matrix.factor();
        factor_seconds+=clock.lap();
        voltage=matrix.solve(rhs);
        solve_seconds+=clock.lap();
        std::fill(power.begin(),power.end(),0.);
        C admittance{};
        C terminal{};
        for(size_t e=0;e<mesh.tri.size();++e){
            const auto& t=mesh.tri[e];
            if(t.mat)continue;
            auto [r,z]=E(t);
            C a=(std::norm(r)+std::norm(z))*cond[e]*t.vol;
            admittance+=a;
            for(int j=0;j<3;++j){
                int id=t.v[j],i=mesh.gas[id];
                if(g.wafer[i]>0)terminal-=cond[e]*(r*t.dr[j]+z*t.dz[j])*t.vol;
                power[i]+=a.real()*(3*t.r+mesh.x[id][0])/(12*t.r);
            }
        }
        require(admittance.real()>0.,"Open RF bulk current path");
        mismatch=std::abs(admittance-terminal)/std::abs(admittance);
        if(ref && mismatch<1.e-8)*ref={std::move(node),voltage};
        impedance=1./admittance;
        for(int i=0;i<g.n;++i){
            voltage[i]*=impedance;
            power[i]*=.5*std::norm(impedance)/g.vol[i];
        }
    }
    void save(Output& o,double Ipeak)const{
        auto& m=g.m;
        CVec p(m.n),er(m.tri.size()),ez(m.tri.size());
        for(int i=0;i<g.n;++i)p[m.node[i]]=Ipeak*voltage[i];
        Vec heating(m.n);
        for(int i=0;i<g.n;++i)heating[m.node[i]]=sq(Ipeak)*power[i];
        for(size_t e=0;e<m.tri.size();++e)if(!m.tri[e].mat){
            auto[r,z]=E(m.tri[e]);
            er[e]=r*Ipeak;ez[e]=z*Ipeak;
        }
        o.split(o.nodes,"bias_potential",p);
        o.nodes["q_bias_bulk"]=std::move(heating);
        o.split(o.cells,"bias_Er",er);o.split(o.cells,"bias_Ez",ez);
        o.scalar("bias_bulk_impedance",impedance);
        o.stats["bias_kirchhoff_error"]=mismatch;
    }
};
} // namespace ef
