#include "coupled.hpp"
namespace ef::coupled {
constexpr double scale=1.e16;
template<int K> auto Charge<K>::linear(Sym<double>& H,Values& report)->State{
        using Row=typename Matrix::V;
        int n=g.n;
        static_assert(K==6 || K==7 || K==8);
        // Scale the Poisson row to the order of a particle row (s^-1).
        double k=eps0/(q*scale)*1.e5;
        for(int i=0;i<n;++i){J.diagonal[i].row(0)*=k;J.b[i][0]*=k;}
        for(auto& l:g.links){J.above[l.slot].row(0)*=k;J.below[l.slot].row(0)*=k;}
        if(!A){
            A=std::make_unique<Blocks<K>>(g.pattern);
            A->plan_solve();
            report["charge_split"]=A->split;
            report["coupled_split"]=J.split;
        }
        auto& a=*A;
        report["charge_linear_calls"]++;
        report["charge_started_with_factor"]+=double(age!=0);

        // Estimate rebuild cost in triangular-solve equivalents. Never use
        // noisy wall-clock measurements to select a nonlinear trajectory.
        double amortize=std::clamp(K*g.pattern.updates/(4.*g.pattern.start.back()),4.,24.);
        double chi=0.;
        if(reference.empty())reference.resize(n);
        if(age)for(int i=0;i<n;++i){
            auto block=J.diagonal[i].template topLeftCorner<K,K>();
            chi=std::max(chi,(block-reference[i]).norm()/std::max(1.e-80,reference[i].norm()));
        }
        report["charge_chi_max"]=std::max(chi,report["charge_chi_max"]);
        report["factor_cost_steps"]=amortize;
        // Amortize the estimated excess over four upcoming corrections.
        // A fresh factor can also require >16 iterations. Only penalize
        // excess iterations in conjunction with measured operator drift.
        bool expensive=stage ? (chi>.35 && contraction>.45 && 4*(iterations-8)>amortize)
                             : (chi>.5 && contraction>.3 && 4*(iterations-5)>amortize);
        // With adaptive forcing, the raw step count alone can rise just
        // because the next solve is much tighter. Predict the work at the
        // new target and require both slow contraction and a changed A.
        if(stage>=3 && age>1 && contraction>.55 && contraction<1. && chi>1.e-3){
            double predicted=std::log(target)/std::log(contraction);
            expensive|=4.*(predicted-12.)>amortize;
        }
        if(adaptive && age && expensive){
            ++report["charge_chi_resets"];age=0;
        }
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
        Stopwatch phase;
        // Diagonal A inverse, but retain the edge part of B. Both B and D
        // contain the same electron drift derivative, whose face difference
        // must cancel for constant Te. A diagonal-only shift destroys this.
        using Small=typename Blocks<K>::M;
        using SmallV=typename Blocks<K>::V;
        std::vector<Small> inverse;
        typename Blocks<K>::Vector response;
        auto scalar=[&](){
            for(int i=0;i<n;++i)H(i,i)=J.diagonal[i](K,K);
            for(auto& l:g.links)H.a[l.slot]=.5*(J.above[l.slot](K,K)+J.below[l.slot](K,K));
        };
        // Skip the extra Schur setup when the observed contraction
        // already predicts an inexpensive triangular correction.
        bool schur=stage>=3 && (!age || (iterations>=16 && contraction>.55));
        if(schur){
            inverse.resize(n);
            response.resize(n);
            int rejected=0;
            #pragma omp parallel for schedule(static) reduction(+:rejected) if(n>=2048)
            for(int i=0;i<n;++i){
                const auto& block=a.diagonal[i];
                auto& local=inverse[i];
                local=block.partialPivLu().inverse();
                if(!local.allFinite() || (block*local-Small::Identity()).norm()>1.e-6){
                    ++rejected;local.setZero();
                }
                response[i].noalias()=local.transpose()*J.diagonal[i].template bottomLeftCorner<1,K>().transpose();
                H(i,i)-=response[i].dot(J.diagonal[i].template topRightCorner<K,1>());
            }
            for(auto& l:g.links){
                auto s=l.slot;
                H.a[s]-=.5*(response[l.i].dot(J.above[s].template topRightCorner<K,1>())+
                             response[l.j].dot(J.below[s].template topRightCorner<K,1>()));
            }
            report["schur_dropped_nodes"]+=rejected;
            report["schur_nodes"]+=n;
            report["seconds_schur"]+=phase.lap();
        }
        try{H.factor();}
        catch(const std::runtime_error&){
            if(inverse.empty())throw;
            inverse.clear();scalar();H.factor();++report["schur_factor_rejections"];
        }
        double tf=0.,ts=0.,tj=0.,to=0.,th=0.;
        report["seconds_h_factor"]+=phase.lap();
        auto account=[&](){
            report["seconds_charge_factor"]+=tf;
            report["seconds_charge_solve"]+=ts;
            report["seconds_j_apply"]+=tj;
            report["seconds_gcr_ortho"]+=to;
            report["seconds_h_solve"]+=th;
        };
        Vec dots(n);
        auto inner=[&](const State& x,const State& y){
            #pragma omp parallel for schedule(static) if(n>=1024)
            for(int i=0;i<n;++i)dots[i]=x[i].dot(y[i]);
            return std::accumulate(dots.begin(),dots.end(),0.);
        };
        bool freshly_factored=false;
        double attempt_start=tf+ts+tj+to+th;
        for(int attempt=0;attempt<2;++attempt){
            if(attempt){
                if(stage && freshly_factored)break;
                ++report["charge_retries"];
                if(freshly_factored)++report["charge_repeat_factors"];
                report["seconds_charge_failed_first"]+=tf+ts+tj+to+th-attempt_start;
            }
            if(!age || attempt){
                phase.lap();a.factor(mixed);tf+=phase.lap();age=1;
                freshly_factored=true;
                reference=a.diagonal;
                report["charge_factorizations"]++;
                report["charge_double_fallbacks"]+=a.precision_fallback;
                report["charge_factor_bytes"]=double(a.bytes());
            }
            State r=J.b,dx(n,Row::Zero());
            std::vector<State> U,V;
            double norm=inner(r,r);
            if(norm==0 && std::all_of(r.begin(),r.end(),[](const Row& v){return v.isZero(0.);})){
                report["linear_defect"]=0.;account();return dx;
            }
            const int limit=stage?32:(attempt?26:16);
            double previous=norm;
            for(int step=0;step<limit;++step){
                report["charge_krylov_steps"]++;
                ++report[attempt?"charge_retry_steps":"charge_first_steps"];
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
                if(!inverse.empty()){
                    // v-w has B h in its upper block. Use a minimum-residual
                    // damping along the local charge return, measured with J.
                    State z(n,Row::Zero());
                    for(int i=0;i<n;++i){
                        SmallV bh=(v[i]-w[i]).template head<K>();
                        z[i].template head<K>().noalias()=inverse[i]*bh;
                    }
                    phase.lap();auto az=J.apply(z);tj+=phase.lap();
                    double slope=0.,den=0.;
                    for(int i=0;i<n;++i){
                        den+=az[i].squaredNorm();slope+=az[i].dot(v[i]-r[i]);
                    }
                    double damping=den>0.?std::clamp(slope/den,0.,1.):0.;
                    if(damping>0.)for(int i=0;i<n;++i){u[i]-=damping*z[i];v[i]-=damping*az[i];}
                    report["schur_return_sum"]+=damping;++report["schur_directions"];
                    phase.lap();
                }
                for(size_t j=0;j<V.size();++j){
                    double t=inner(v,V[j]);
                    #pragma omp parallel for schedule(static) if(n>=1024)
                    for(int i=0;i<n;++i){u[i]-=t*U[j][i];v[i]-=t*V[j][i];}
                }
                double d=std::sqrt(inner(v,v));
                if(!(d>0 && std::isfinite(d))){to+=phase.lap();++report["charge_breakdowns"];break;}
                double t=inner(v,r)/d;
                #pragma omp parallel for schedule(static) if(n>=1024)
                for(int i=0;i<n;++i){
                    u[i]/=d;v[i]/=d;
                    r[i]-=t*v[i];dx[i]+=t*u[i];
                }
                to+=phase.lap();
                double rr=inner(r,r);
                if(!inverse.empty() && (step==6 || (step==2 && rr>norm*.5)) && rr>=norm*sq(target)){
                    // Keep the Krylov basis; switch the right preconditioner
                    // when the local Schur approximation is insufficient.
                    inverse.clear();phase.lap();scalar();H.factor();
                    report["seconds_h_factor"]+=phase.lap();
                    ++report["schur_switches"];
                }
                // At four-step checkpoints give a contracting Krylov space
                // its remaining iterations. Only restart a stale factor.
                if(stage && !freshly_factored && (step+1)%4==0){
                    if(step>=7 && rr>.65*previous && rr>=norm*sq(target)){
                        ++report["charge_stagnation"];break;
                    }
                    previous=rr;
                }
                if(rr<norm*sq(target)){
                    phase.lap();auto check=J.apply(dx);tj+=phase.lap();
                    for(int i=0;i<n;++i)check[i]-=J.b[i];
                    double defect=std::sqrt(inner(check,check)/norm);
                    if(defect<target){
                        report["linear_defect"]=defect;
                        if(age>1)report["factor_reuses"]++;
                        report["max_factor_age"]=std::max(report["max_factor_age"],double(age));
                        iterations=step+1;
                        contraction=std::pow(defect,1./iterations);
                        if(!stage && step>=14)++report["charge_step_resets"];
                        age=!stage && step>=14?0:age+1;
                        if(step>=16)++report["extended_gcr_accepts"];
                        account();return dx;
                    }
                    ++report["charge_true_rejections"];
                    if(!stage || !std::isfinite(defect))break;
                    // Residual replacement: preserve dx but discard the
                    // basis contaminated by loss of orthogonality.
                    for(int i=0;i<n;++i)r[i]=-check[i];
                    previous=norm*sq(defect);
                    U.clear();V.clear();continue;
                }
                U.push_back(std::move(u));V.push_back(std::move(v));
            }
        }
        // Near ignition the frozen-Te charge submatrix can be singular.
        // Keep Te fully coupled with pivoting inside each nodal block.
        age=0;A.reset();
        report["coupled_fallbacks"]++;
        double defect=0.;
        report["seconds_charge_discarded_gcr"]+=tf+ts+tj+to+th;
        account();phase.lap();
        auto dx=J.checked_solve(J.b,mixed,std::min(1.e-7,linear_tol),defect);
        report["fallback_factor_bytes"]=double(J.bytes());
        report["seconds_coupled_fallback"]+=phase.lap();
        report["charge_double_fallbacks"]+=J.precision_fallback;
        report["linear_defect"]=defect;
        J.full.release();J.reduced.release();
        return dx;
    }
template struct Charge<6>;
template struct Charge<7>;
template struct Charge<8>;
}
