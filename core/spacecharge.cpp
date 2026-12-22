#include "spacecharge.hpp"
#include "timing.hpp"
#include "momentum.hpp"
#include "block.hpp"
#include "schur.hpp"

namespace ef {
namespace {
constexpr int phi=0,electron=1,ion=2;
using System=Blocks<5>;
using Vector=System::Vector;
double mean(double x,double y){return 2*x*y/(x+y);}
struct Norms {
    double gauss=0,charge=0,ion_balance=0;
    double error()const{return std::max({gauss,charge,ion_balance});}
    void save(Values &r)const{
        r["poisson_error"]=gauss;r["current_divergence"]=charge;
        r["ion_local_error"]=ion_balance;
    }
};
}
struct ChargeFactors {
    System::Factors<float> reduced;
    std::vector<System::M> inverse;
    std::shared_ptr<const Pattern::Dependencies> tree;
    int gauge;
};
struct ChargeSolve::Impl {
    const Gas& g;
    System A;
    std::unique_ptr<ChargeSchur<System>> schur;
    Fields trace;
    Momentum momentum;
    double cross_section;
    Vec length,products;
    std::vector<std::array<EdgeTransport,4>> transport;
    Int begin,incident;
    Vector x;
    int gauge=-1;
    bool reuse,mixed,prepared=false;
    double scale,number,production;
    Impl(const Gas& gas,const Values&p):g(gas),A(gas.pattern),momentum(gas,p),
           cross_section(get(p,"ion_cx_cross_section",5e-19)),x(g.n){
        reuse=get(p,"charge_reuse",1.)>0;
        mixed=reuse && get(p,"charge_mixed")>0;
        if(get(p,"charge_stage_reuse"))A.plan_solve();
        if(get(p,"schur_amg"))schur=std::make_unique<ChargeSchur<System>>(A);
        A.clear();
        products.resize(g.n);
        transport.resize(g.links.size());
        begin.resize(g.n+1);
        for(auto [i,j,di,dj,k,w]:g.links){
            ++begin[i+1];++begin[j+1];
            auto a=g.m.x[g.m.node[i]],b=g.m.x[g.m.node[j]];
            length.push_back(std::hypot(a[0]-b[0],a[1]-b[1]));
        }
        std::partial_sum(begin.begin(),begin.end(),begin.begin());
        incident.resize(begin.back());
        Int next=begin;
        for(int e=0;e<(int)g.links.size();++e){
            incident[next[g.links[e].i]++]=e;
            incident[next[g.links[e].j]++]=e;
        }
    }
    void start(const BulkState&u,const Continuity&c){
        auto it=std::max_element(u.electrons.begin(),u.electrons.end());
        if(gauge<0 || (!prepared && !schur) || !reuse)gauge=(int)(it-u.electrons.begin());
        scale=*it;
        number=dot(g.vol,u.electrons)/scale;
        production=0.;
        for(int i=0;i<g.n;++i){
            x[i][phi]=u.potential[i]-u.potential[gauge];
            x[i][electron]=u.electrons[i]/scale;
            for(int j=0;j<3;++j){
                x[i][ion+j]=u.ions[j][i]/scale;
                production+=c.source[j][i]*g.vol[i]/scale;
            }
        }
        production=std::max(production,number);
    }
    // Right-preconditioned generalized conjugate residual iteration. With
    // full orthogonalization this minimizes the same scaled residual as
    // GMRES. The right preconditioner is the last block LDU, retained over
    // both Newton steps and outer coefficient updates. If it ceases to be
    // useful we do an exact factorization of the new Jacobian instead.
    Vector direction(double error,double goal,Values& stats){
        auto refactor=[&]{
            stats["charge_factorizations"]+=1.;
            Stopwatch clock;
            A.factor(mixed);
            stats["seconds_charge_factor"]+=clock.lap();
            stats["charge_factor_bytes"]=static_cast<double>(A.bytes());
            stats["charge_factor_precision"]=mixed?32.:64.;
            prepared=true;
        };
        auto substitute=[&](const Vector& b){
            Stopwatch clock;
            auto x=A.solve(b);
            stats["seconds_charge_substitution"]+=clock.lap();
            return x;
        };
        const bool cold=!prepared||!reuse;
        if(cold && !schur){
            try{refactor();}
            catch(const std::runtime_error&){
                if(!mixed)throw;
                mixed=false;
                stats["charge_double_fallbacks"]+=1.;
                refactor();
            }
            if(!mixed)return substitute(A.b);
        }
        const int maxits=std::clamp(3+g.pattern.start.back()/g.n/8,4,10);
        const double weight=production/number;
        auto product=[&](const Vector& a,const Vector& b) {
            // Evaluate independent terms in parallel, then sum in node
            // order to retain the FP64 reference rounding at every team size.
            #pragma omp parallel for schedule(static) if(g.n>=1024)
            for(int i=0;i<g.n;++i)
                products[i]=sq(weight)*a[i][phi]*b[i][phi]+a[i].template tail<4>().dot(b[i].template tail<4>());
            return std::accumulate(products.begin(),products.end(),0.);
        };
        auto residual=[&](const Vector& a){
            double p=0.,e=0.,h=0.;
            for(const auto &v:a){
                p+=std::abs(v[phi]);
                e+=std::abs(v[electron]);
                h+=v.template tail<3>().cwiseAbs().sum();
            }
            return std::max({p/number,e/production,h/production});
        };
        double cutoff=std::max(.15*goal,error*std::clamp(.05*std::sqrt(error),.001,.02));
        if(schur){
            stats.try_emplace("charge_factorizations",0.);
            stats.try_emplace("charge_factor_bytes",0.);
            stats.try_emplace("charge_factor_precision",0.);
            stats.try_emplace("charge_krylov_steps",0.);
            Stopwatch attempt;
            stats["schur_basis_bytes"]=double(25*g.n)*sizeof(System::V);
            stats["schur_local_bytes"]=double(g.n)*(sizeof(System::M)+sizeof(System::V));
            bool retry=bool(schur->hierarchy);
            for(int pass=0;pass<=(retry?1:0);++pass){
                try{
                    schur->update_local();
                    if(!schur->hierarchy){
                        Stopwatch setup;
                        schur->setup(stats);
                        stats["seconds_schur_setup"]+=setup.lap();
                        stats["schur_setups"]+=1.;
                    }else ++stats["schur_reuses"];
                    ++stats["schur_attempts"];
                    trace["schur_initial"].push_back(error);
                    trace["schur_target"].push_back(cutoff/error);
                    auto check=[&](const Vector& residual_vector){
                        Norms seen;
                        double wall=0.;int node=0;
                        for(auto& v:residual_vector){
                            if(g.wall[node++]>0.)wall+=std::abs(v[electron])/production;
                            if(!v.allFinite())return false;
                            seen.gauss+=std::abs(v[phi])/number;
                            seen.charge+=std::abs(v[electron])/production;
                            seen.ion_balance+=v.template tail<3>().cwiseAbs().sum()/production;
                        }
                        for(auto [key,value]:{std::pair{"schur_gauss",seen.gauss},
                              {"schur_current",seen.charge},{"schur_ions",seen.ion_balance}})
                            trace[key].push_back(value/error);
                        trace["schur_current_wall"].push_back(wall/error);
                        trace["schur_check_step"].push_back(stats["schur_iterations"]);
                        if(seen.error()>cutoff)return false;
                        ++stats["schur_accepted"];
                        ++stats["charge_refined"];
                        stats["schur_true_max"]=std::max(stats["schur_true_max"],seen.error()/cutoff);
                        return true;
                    };
                    Vector candidate;
                    if(flexible_gmres(A.b,candidate,[&](const Vector& a){return A.apply(a);},
                        [&](const Vector& a){return schur->apply(a);},product,check,12,2,stats)){
                        stats["seconds_schur"]+=attempt.lap();
                        return candidate;
                    }
                    schur->hierarchy.reset();
                }catch(const std::runtime_error&){
                    ++stats["schur_setup_errors"];
                    break;
                }
            }
            // A failed fresh hierarchy is not useful for this stage. Free
            // its storage before allocating mixed factors for the same RHS.
            stats["seconds_schur"]+=attempt.lap();
            ++stats["schur_fallbacks"];
            schur.reset();prepared=false;
            return direction(error,goal,stats);
        }
        Vector x(g.n,System::V::Zero()),r=A.b;
        std::vector<Vector> basis,images;
        basis.reserve(maxits);images.reserve(maxits);
        double previous=error;
        for(int it=0;it<maxits;++it){
            Vector z=substitute(r);
            Vector v=A.apply(z);
            stats["charge_krylov_steps"]+=1.;
            for(int j=0;j<it;++j){
                double a=product(v,images[j]);
                #pragma omp parallel for schedule(static) if(g.n>=1024)
                for(int i=0;i<g.n;++i){
                    z[i]-=a*basis[j][i];
                    v[i]-=a*images[j][i];
                }
            }
            double den=std::sqrt(product(v,v));
            if(!(den>0. && std::isfinite(den)))break;
            const double scale=1./den;
            const double alpha=product(r,v)*scale;
            #pragma omp parallel for schedule(static) if(g.n>=1024)
            for(int i=0;i<g.n;++i){
                z[i]*=scale;v[i]*=scale;
                x[i]+=alpha*z[i];
                r[i]-=alpha*v[i];
            }
            double now=residual(r);
            if(now<=cutoff){
                if(mixed){
                    auto exact=A.apply(x);
                    #pragma omp parallel for schedule(static) if(g.n>=1024)
                    for(int i=0;i<g.n;++i)exact[i]=A.b[i]-exact[i];
                    now=residual(exact);
                    if(!(now<=cutoff))break;
                    stats["charge_refined"]+=1.;
                }
                if(!cold)stats["charge_reused"]+=1.;
                stats["charge_linear_error_max"]=std::max(stats["charge_linear_error_max"],now/error);
                return x;
            }
            if(it>0 && now>=.9*previous)break;
            previous=now;
            basis.emplace_back(std::move(z));images.emplace_back(std::move(v));
        }
        stats["charge_refreshes"]+=1.;
        // Release Krylov buffers before retrying, especially if a poorly
        // conditioned system requires the full-precision factorization.
        basis.clear();images.clear();
        if(mixed){
            if(cold){mixed=false;stats["charge_double_fallbacks"]+=1.;}
            prepared=false;
            return direction(error,goal,stats);
        }
        refactor();
        return substitute(A.b);
    }
    Norms assemble(const Vector&y,const Continuity&c,bool jac,Vec &fe,Vec&fi,Triple* species=nullptr){
        // Row 0 = integrated Poisson, row 1 = the difference of continuity
        // equations (ion minus electron), rows 2..4 = individual ion balances.
        // No sheath nodes: a matched sheath takes the Bohm flux and returns
        // the same cycle-averaged net electron flux on each wall face.
        double displacement=eps0/(q*scale);
        #pragma omp parallel for schedule(static) if(g.n>=1024)
        for(size_t edge=0;edge<g.links.size();++edge){
            auto [i,j,di,dj,k,w]=g.links[edge];
            double dv=y[i][phi]-y[j][phi];
            fi[edge]=0.;
            double neutral=.5*(c.neutral[i]+c.neutral[j]);
            for(int h=electron;h<5;++h){
                bool e=h==electron;
                double z=e?-1:1;
                double ti,tj,mobility,deriv=0.;
                if(e){
                    ti=c.electron_diffusion[i]/c.electron_mu[i];
                    tj=c.electron_diffusion[j]/c.electron_mu[j];
                    mobility=mean(c.electron_mu[i],c.electron_mu[j]);
                } else{
                    ti=c.gas_temperature[i]*kb/q;
                    tj=c.gas_temperature[j]*kb/q;
                    int s=h-ion;
                    auto mobility_data=ion_mobility(mu_ref[s]*nstp/neutral,masses[s],
                             1/(cross_section*neutral),dv,length[edge]);
                    mobility=mobility_data.first;
                    deriv=mobility_data.second;
                }
                double effective=dv;
                if(!e && momentum.count){
                    int s=h-ion;
                    effective+=momentum.drive[s][edge];
                    mobility=q/(masses[s]*momentum.drag[s][edge]);
                    deriv=0.;
                }
                auto f=sg(y[i][h],y[j][h],w,z,effective,ti,tj,mobility,deriv);
                transport[edge][h-1]=f;
                double flux=f.value(y[i][h],y[j][h]);
                if(e)fe[edge]=flux*scale;
                else{
                    if(species)(*species)[h-ion][edge]=flux*scale;
                    fi[edge]+=flux*scale;
                }
            }
        }
        #pragma omp parallel for schedule(static) if(g.n>=1024)
        for(int i=0;i<g.n;++i){
            auto& r=A.b[i];auto& d=A.diagonal[i];
            r.setZero();
            if(jac)d.setZero();
            double volume=g.vol[i];
            r[phi]=volume*y[i][electron];
            if(jac)d(phi,electron)=volume;
            for(int s=0;s<3;++s){
                double wall=g.wall[i]*std::sqrt(q*c.temperature[i]/masses[s])+volume*c.chemical[s][i];
                double loss=c.loss[s][i]*volume;
                double v=y[i][ion+s];
                r[phi]-=volume*v;
                r[ion+s]+=(wall+loss)*v-volume*c.source[s][i]/scale;
                if(s!=1)r[ion+1]-=loss*v;
                if(jac){
                    d(phi,ion+s)=-volume;
                    d(ion+s,ion+s)+=wall+loss;
                    if(s!=1)d(ion+1,ion+s)-=loss;
                }
            }
            double a=c.transfer_10[i],b=c.transfer_12[i],v1=y[i][ion+1];
            if(a!=0. || b!=0.){
                r[ion]-=volume*a*v1;
                r[ion+1]+=volume*(a+b)*v1;
                r[ion+2]-=volume*b*v1;
                if(jac){
                    d(ion,ion+1)-=volume*a;
                    d(ion+1,ion+1)+=volume*(a+b);
                    d(ion+2,ion+1)-=volume*b;
                }
            }
            // Incident edges are in the original order. The endpoint
            // owning this row writes its own off-diagonal block only.
            for(int pos=begin[i];pos<begin[i+1];++pos){
                int edge=incident[pos];
                auto [left,right,di,dj,k,w]=g.links[edge];
                bool first=i==left;
                double cap=w*displacement;
                double dv=y[left][phi]-y[right][phi];
                auto& off=first?A.above[k]:A.below[k];
                r[phi]+=first?cap*dv:-cap*dv;
                if(jac){
                    off.setZero();
                    d(phi,phi)+=cap;off(phi,phi)=-cap;
                }
                for(int h=electron;h<5;++h){
                    auto f=transport[edge][h-1];
                    double flux=f.value(y[left][h],y[right][h]);
                    if(!first)flux=-flux;
                    auto add=[&](int row,double sign){
                        r[row]+=sign*flux;
                        if(!jac)return;
                        d(row,h)+=sign*(first?f.to:f.from);
                        off(row,h)-=sign*(first?f.from:f.to);
                        d(row,phi)+=sign*f.derivative;
                        off(row,phi)-=sign*f.derivative;
                    };
                    if(h!=electron)add(h,1.);
                    add(electron,h==electron?-1.:1.);
                }
            }
        }
        Norms norm;
        for(auto&r:A.b){
            norm.gauss+=std::abs(r[phi])/number;
            norm.charge+=std::abs(r[electron])/production;
            norm.ion_balance+=r.template tail<3>().cwiseAbs().sum()/production;
        }
        // Anchor only the additive potential constant. All physical equations
        // participate in the convergence test, including the anchor node.
        if(jac)A.diagonal[gauge](electron,phi)+=production;
        return norm;
    }
};
ChargeSolve::ChargeSolve(const Gas&gas,const Values&p):g(gas),params(p),
    solver(std::make_unique<Impl>(gas,p)),flux_e(g.links.size()),flux_plus(g.links.size()){
    if(get(p,"reactive_mixture") || solver->momentum.active)for(auto& v:individual)v.resize(g.links.size());
}
ChargeSolve::~ChargeSolve()=default;
void ChargeSolve::restore(StageCache& cache,Values& stats){
    auto prior=std::move(cache.factors);
    auto& s=*solver;
    if(s.schur || !prior || !g.reused_pattern || !s.mixed || prior->gauge<0 || prior->gauge>=g.n)return;
    s.A.reduced.exchange(prior->reduced);
    s.A.inverse.swap(prior->inverse);
    s.A.tree=std::move(prior->tree);
    s.gauge=prior->gauge;
    // This only seeds the right preconditioner. assemble() still rebuilds
    // every numeric entry and mixed GCR checks b-A*x in double.
    s.prepared=true;
    stats["charge_stage_reused"]=1.;
    stats["charge_factor_bytes"]=double(s.A.bytes());
    stats["charge_factor_precision"]=32.;
    stats["charge_factorizations"]=0.;
}
void ChargeSolve::save(StageCache& cache){
    auto& s=*solver;
    cache.factors.reset();
    if(!s.prepared || !s.mixed)return;
    auto prior=std::make_shared<ChargeFactors>();
    prior->reduced.exchange(s.A.reduced);
    prior->inverse.swap(s.A.inverse);
    prior->tree=std::move(s.A.tree);
    prior->gauge=s.gauge;
    cache.factors=std::move(prior);
}
const Vec& ChargeSolve::kinetic_divergence()const{return solver->momentum.moment_energy;}

// A scalar current-continuity projection at the current temperatures. A
// small inconsistent potential may otherwise produce very large electron
// fluxes during the temperature and mobility updates of the outer iteration.
void ChargeSolve::project(Vec& potential,const Vec& electrons,const Triple& ions,
                          const Continuity&c,Values&r,bool final){
    auto &s=*solver;
    s.start({potential,electrons,ions},c);
    Sym<double> lap(g.pattern);
    Vec residual(g.n);
    for(int it=0;it<8;++it){
        auto norm=s.assemble(s.x,c,true,flux_e,flux_plus,individual[0].empty()?nullptr:&individual);
        norm.save(r);
        if(norm.charge<1.e-8 || it==7)break;
        for(int i=0;i<g.n;++i){
            lap(i,i)=s.A.diagonal[i](electron,phi);
            residual[i]=s.A.b[i][electron];
        }
        for(auto [i,j,di,dj,k,w]:g.links)lap.a[k]=s.A.above[k](electron,phi);
        lap.factor();
        auto delta=lap.solve(residual);
        for(int i=0;i<g.n;++i)s.x[i][phi]-=delta[i];
    }
    double ref=s.x[0][phi]-potential[0];
    for(int i=0;i<g.n;++i)potential[i]=s.x[i][phi]-ref;
    s.momentum.update(potential,ions,c,individual,r,final);
}
BulkState ChargeSolve::solve(const BulkState& u,const Continuity& c,Values&r,int steps){
    auto &s=*solver;
    s.start(u,c);
    auto& x=s.x;
    Vector trial(g.n);
    auto assemble=[&](const Vector& state,bool jac){
        Stopwatch clock;
        auto value=s.assemble(state,c,jac,flux_e,flux_plus);
        r["seconds_charge_assemble"]+=clock.lap();
        return value;
    };
    Norms norm=assemble(x,true);
    if(!steps)return u;
    int it=0;
    double goal=std::max(1.e-10,get(params,"tolerance")*.01);
    for(;it<steps && norm.error()>goal;++it){
        if(it)norm=assemble(x,true);
        // Time the complete direction once, even on a recursive precision
        // fallback. Count triangular solves and SpMV, excluding refactors.
        double previous=r["seconds_charge_factor"];
        Stopwatch clock;
        Vector du=s.direction(norm.error(),goal,r);
        r["seconds_charge_krylov"]+=clock.lap()-(r["seconds_charge_factor"]-previous);
        double rate=1.;
        // Damped Newton. Clip only in the line-search trial so the complete
        // nonlinear residual tests every positivity correction.
        for(int k=0;k<13;++k){
            for(int i=0;i<g.n;++i){
                trial[i]=x[i]-rate*du[i];
                for(int j=1;j<5;++j)trial[i][j]=std::max(0.,trial[i][j]);
                trial[i][electron]=std::max(1.e-20,trial[i][electron]);
            }
            auto next=assemble(trial,false);
            if(next.error()<goal || next.error()<norm.error()*(1.-.001*rate)){
                norm=next;
                break;
            }
            rate*=.5;
        }
        if(rate<.0002)break;
        x.swap(trial);
    }
    r["newton_steps"]+=it;
    r["charge_newton_error"]=norm.error();
    BulkState out=u;
    for(int i=0;i<g.n;++i){
        out.potential[i]=x[i][phi];out.electrons[i]=x[i][electron]*s.scale;
        for(int j=0;j<3;++j)out.ions[j][i]=x[i][ion+j]*s.scale;
    }
    return out;
}
void ChargeSolve::fields(Output&o,const BulkState&u,const Continuity& c){
    auto&s=*solver;
    s.start(u,c);
    auto norm=s.assemble(s.x,c,false,flux_e,flux_plus);
    norm.save(o.stats);s.momentum.record(o);
    o.series.merge(s.trace);
    Vec rho(g.n),electron_div(g.n),ion_div(g.n);
    double power=0.,net=0.;
    for(int i=0;i<g.n;++i){
        double sum=u.ions[0][i]+u.ions[1][i]+u.ions[2][i];
        rho[i]=q*(sum-u.electrons[i]);
        net+=rho[i]*g.vol[i];
    }
    for(size_t h=0;h<g.links.size();++h){
        auto [i,j,di,dj,k,w]=g.links[h];
        power+=q*flux_e[h]*(u.potential[j]-u.potential[i]);
        electron_div[i]+=flux_e[h]/g.vol[i];electron_div[j]-=flux_e[h]/g.vol[j];
        ion_div[i]+=flux_plus[h]/g.vol[i];ion_div[j]-=flux_plus[h]/g.vol[j];
    }
    o.nodes["space_charge"]=g.m.extend(rho);
    o.nodes["electron_divergence"]=g.m.extend(electron_div);
    o.nodes["ion_divergence"]=g.m.extend(ion_div);
    o.stats["electron_pressure_work"]=power;
    o.stats["bulk_net_charge"]=net;
    if(norm.error()>.01)o.warnings.push_back("charge_residual");
}
}
