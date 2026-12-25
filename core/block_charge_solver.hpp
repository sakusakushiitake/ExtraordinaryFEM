#pragma once
#include "block.hpp"
#include "transport.hpp"
#include "timing.hpp"
#include <memory>
#include <utility>

namespace ef {
// K is the potential plus charged species. The last full row is energy.
// Each driver owns its own workspace and decides when to reuse or reset it.
template<int K> struct BlockChargeWorkspace {
    std::unique_ptr<Blocks<K>> factor;
    int age=0;
    std::vector<typename Blocks<K>::M> reference;
    int iterations=0;
    double contraction=0.;

    Blocks<K>& prepare(const Gas& g,const Blocks<K+1>& J,Values& report){
        if(!factor){
            factor=std::make_unique<Blocks<K>>(g.pattern);
            factor->plan_solve();
            report["charge_split"]=factor->split;
            report["coupled_split"]=J.split;
        }
        return *factor;
    }
};

template<int K>
inline void scale_poisson_rows(const Gas& g,Blocks<K+1>& J,double scale){
    int n=g.n;
    // Scale the Poisson row to the order of a particle row (s^-1).
    double k=eps0/(q*scale)*1.e5;
    for(int i=0;i<n;++i){J.diagonal[i].row(0)*=k;J.b[i][0]*=k;}
    for(auto& l:g.links){J.above[l.slot].row(0)*=k;J.below[l.slot].row(0)*=k;}
}

template<int K>
inline void assemble_charge_blocks(const Gas& g,const Blocks<K+1>& J,Blocks<K>& a,Sym<double>& H){
    int n=g.n;
    H.clear();
    for(int i=0;i<n;++i){
        a.diagonal[i]=J.diagonal[i].template topLeftCorner<K,K>();
        H(i,i)=J.diagonal[i](K,K);
    }
    for(auto& l:g.links){
        int s=l.slot;
        a.above[s]=J.above[s].template topLeftCorner<K,K>();
        a.below[s]=J.below[s].template topLeftCorner<K,K>();
        H.a[s]=.5*(J.above[s](K,K)+J.below[s](K,K));
    }
}

struct ChargeSolveTiming {
    Stopwatch& phase;
    double& charge_solve;
    double& jacobian_apply;
    double& heat_solve;
};

template<int K> using BlockChargeState=typename Blocks<K+1>::Vector;

// Retain w = J(x,0) for the optional Schur return in the reacting driver.
template<int K> struct TriangularStep {
    BlockChargeState<K> u,w,v;
};

template<int K>
inline TriangularStep<K> apply_triangular_preconditioner(
        Blocks<K>& a,const Sym<double>& H,const Blocks<K+1>& J,
        const BlockChargeState<K>& r,ChargeSolveTiming timing){
    using State=BlockChargeState<K>;
    int n=int(r.size());
    auto& [phase,ts,tj,th]=timing;
    for(int i=0;i<n;++i)a.b[i]=r[i].template head<K>();
    phase.lap();auto x=a.solve(a.b);ts+=phase.lap();
    State u(n);
    for(int i=0;i<n;++i){u[i].template head<K>()=x[i];u[i][K]=0.;}
    phase.lap();auto w=J.apply(u);tj+=phase.lap();
    Vec h(n);
    for(int i=0;i<n;++i)h[i]=r[i][K]-w[i][K];
    phase.lap();h=H.solve(h);th+=phase.lap();
    for(int i=0;i<n;++i)u[i][K]=h[i];
    phase.lap();auto v=J.apply(u);tj+=phase.lap();
    return {std::move(u),std::move(w),std::move(v)};
}

// Return the actual residual as well as its relative norm. Only the
// reacting driver uses it to replace a rejected recursive residual.
template<int K>
inline std::pair<double,BlockChargeState<K>> true_linear_defect(
        const Blocks<K+1>& J,const BlockChargeState<K>& dx,double norm,
        BlockKrylov<BlockChargeState<K>>& krylov,Stopwatch& phase,double& tj){
    int n=int(dx.size());
    phase.lap();auto check=J.apply(dx);tj+=phase.lap();
    for(int i=0;i<n;++i)check[i]-=J.b[i];
    double defect=std::sqrt(krylov.inner(check,check)/norm);
    return {defect,std::move(check)};
}
} // namespace ef
