#pragma once
#include "boltzmann.hpp"
#include <mutex>

namespace ef {
// Isotropic Landau energy flux. Rockwood form as in Le & Cambier,
// arXiv:1711.05946 (9), converted to eV and divided by gamma*N.
// For two energy faces i,j use the symmetric kernel min(u_i,u_j)^(3/2).
// The antisymmetry of Fbar_j dF_i - Fbar_i dF_j guarantees zero net
// energy exchange, including at finite upper cutoff.
struct Coulomb {
    int n;
    double du;
    Vec kernel, D, W, weight, spacing;
    double span(int i)const{return spacing.empty()?du:spacing[i];}
    Coulomb(int n,double du,const Vec& edges):Coulomb(n,du){
        if(edges.empty())return;
        require(int(edges.size())==n+1 && edges[0]==0.,"Invalid Landau edges");
        spacing.resize(n);
        for(int i=1;i<n;++i){
            require(edges[i]>edges[i-1] && edges[i+1]>edges[i],"Invalid Landau spacing");
            spacing[i]=.5*(edges[i+1]-edges[i-1]);
            kernel[i]=edges[i]*std::sqrt(edges[i]);
        }
    }
    Coulomb(int n,double du):n(n),du(du),kernel(n),D(n),W(n),weight(n,.5){
        for(int i=1;i<n;++i)kernel[i]=i*du*std::sqrt(i*du);
    }
    static double logarithm(double T,double ne){
        // Classical cutoff at the Debye length; Hagelaar et al. PRL 123,025004 (5).
        double l=std::sqrt(eps0*T/(q*ne));
        return std::log(std::hypot(1.,12*pi*eps0*T*l/q));
    }
    struct Strength { double ee,ei,logL; };
    static Strength strength(double T,double density,double ne,double ion_z2_density){
        double logL=logarithm(T,ne);
        double c=pi*sq(q/(4*pi*eps0))*logL/density;
        return {(4./3.)*c*ne,c*ion_z2_density,logL};
    }
    static double delta(double p){
        return std::abs(p)<.005?.5-p*(1./12.-p*p/720.):1./p-(p>75?0.:1./std::expm1(p));
    }
    void fill(const Vec&F,double scale){
        double lower=0,upper=0;
        for(int j=n-1;j>=1;--j){
            D[j]=kernel[j]*upper;
            upper+=span(j)*(weight[j]*F[j-1]+(1-weight[j])*F[j]);
        }
        // At the far boundary do not assume F.back()==0.
        double drag=0;
        for(int i=1;i<n;++i){
            lower+=span(i)*kernel[i]*(weight[i]*F[i-1]+(1-weight[i])*F[i]);
            drag+=(kernel[i]-kernel[i-1])*(F[i-1]-F.back());
            W[i]=scale*drag;
            D[i]=scale*(lower+D[i]);
        }
    }
    // Log-mean exponential fitting for Maxwellian detailed balance.
    Vec flux(const Vec&F){
        require(n>=3 && (int)F.size()==n && du>0,"Invalid Landau grid");
        for(int i=1;i<n;++i){
            require(F[i]>=0 && F[i-1]>=0,"Negative EEPF");
            weight[i]=F[i-1]==F[i]?.5:F[i-1]==0?1.:F[i]==0?0.:
                      delta(std::log(F[i-1])-std::log(F[i]));
        }
        fill(F,1.);
        Vec out(n+1);
        for(int i=1;i<n;++i)
            out[i]=D[i]*(F[i-1]-F[i])/span(i)-W[i]*(weight[i]*F[i-1]+(1-weight[i])*F[i]);
        return out;
    }
};

// Solve the inverse two-term problem directly on a prescribed mean-energy
// grid. This avoids a near-unit-temperature eigenvalue in the strong e-e
// limit and permits interpolation at a common Te for different ionizations.
struct InverseSwarm {
    const Swarm&s;
    int n;
    double h,theta,ratio,ne,logL,scale,ei,neutral;
    Coulomb ee;
    Vec F,y,b,c,u,z,root;
    // Pack the incoming flux and its two sensitivities into one SIMD update.
    using Incoming=std::array<double,4>;
    std::vector<Incoming> incoming;
    double lambda=0,field2=0;
    const double gamma=std::sqrt(2*q/me);
    InverseSwarm(const Swarm& sw,double T,double frac,double density,bool electron_ion):
     s(sw),n(sw.n),h(sw.du),theta(T),ratio(frac),ne(density*std::max(frac,1.e-30)),
     logL(Coulomb::logarithm(T,ne)),scale(4*pi/3*sq(q/(4*pi*eps0))*logL*ratio),
     ei(electron_ion?.75*scale:0),neutral(density),ee(n,h,sw.edges),F(n),y(n),b(n),c(n),u(n),z(n),root(n),incoming(n){
        require(T>0 && T*1.5>s.energy(0) && T*1.5<s.energy(n-1) && ne>0 && frac>=0 && frac<1.,"Invalid swarm ionization or temperature");
        double norm=0.;
        for(int i=0;i<n;++i){
            u[i]=s.energy(i);root[i]=s.root_weight(i);z[i]=(u[i]-1.5*T)*root[i];
            F[i]=std::exp(-u[i]/T);norm+=h*root[i]*F[i];
        }
        for(double& x:F)x/=norm;
        // Center even a coarsely sampled Maxwellian at the prescribed energy.
        // Otherwise the e-e relaxation of its initial quadrature error may
        // exceed all of the neutral heating on the cold branch.
        double inverse_slope=1./T;
        for(int k=0;k<6;++k){
            double err=dot(z,F)*h;
            if(std::abs(err)<theta*1.e-13)break;
            double v=0;
            for(int i=0;i<n;++i)v+=z[i]*(u[i]-1.5*theta)*F[i]*h;
            inverse_slope+=err/v;
            norm=0;
            for(int i=0;i<n;++i){
                F[i]*=std::exp(-err/v*(u[i]-1.5*theta));
                norm+=h*F[i]*root[i];
            }
            for(auto& x:F)x/=norm;
        }
        lambda=h*dot(s.ion,F);
        // Initial heating estimate from the first moment.
        double heat=0,cost=0;
        const double initial_weight=Coulomb::delta(h/T);
        for(int i=0;i<n;++i){
            double a=s.loss[i]*u[i]+lambda*root[i]*u[i];
            for(auto [k,v]:s.gain[i])a-=u[k]*v;
            cost+=a*F[i]*h;
            if(i==0)continue;
            double e=s.face(i),m=.5*(s.momentum[i]+s.momentum[i-1])+lambda/std::sqrt(e)+ei/(e*e);
            double d=sq(e)*(s.elastic[i]+s.elastic[i-1]);
            double w=s.omega_n/(gamma*std::sqrt(e));
            heat+=e*m/(3*(m*m+w*w))*(F[i-1]-F[i]);
            cost+=s.span(i)*d*.5*(F[i-1]+F[i])*(1.-s.temperature/T);
            cost+=s.span(i)*(s.rot_drift[i]*F[i]+s.rot_left[i]*(F[i]-F[i-1]));
            // Centring changes the exponential slope, sometimes substantially
            // near the first cell. Use the corresponding Landau face weight
            // so the initial Maxwellian produces zero electron-electron work.
            ee.weight[i]=theta<.25 || (s.last_up && ratio) || !s.edges.empty()?Coulomb::delta(s.span(i)*inverse_slope):initial_weight;
        }
        field2=std::max(1e-54,cost/heat);
    }
    // Downward recurrence plus analytic sensitivities to growth b
    // and to (E/N)^2 c. All three are rescaled together.
    void shoot(){
        std::fill(incoming.begin(),incoming.end(),Incoming{});
        y.back()=1.e-50;b.back()=c.back()=0.;
        double g=0,gb=0,gc=0;
        for(int i=n-1;i>0;--i){
            if(y[i]>1e70){
                for(int j=i;j<n;++j){y[j]*=1e-125;b[j]*=1e-125;c[j]*=1e-125;}
                for(int j=0;j<=i;++j)for(auto& x:incoming[j])x*=1e-125;
                g*=1e-125;gb*=1e-125;gc*=1e-125;
            }
            double e=s.face(i),r=std::sqrt(e),m=.5*(s.momentum[i]+s.momentum[i-1])+lambda/r+ei/(e*e);
            double w=s.omega_n/(gamma*r),den=m*m+w*w;
            double d=sq(e)*(s.elastic[i]+s.elastic[i-1]);
            double hot=e*m/(3*den),dh=e*(w*w-m*m)/(3*den*den*r);
            double diff=d*s.temperature+field2*hot,W=d;
            double ds=s.span(i),pe=W*ds/diff,B=bernoulli(pe);
            double left=diff/ds*B+s.rot_left[i];
            W+=s.rot_drift[i];
            // B - pe*B' = B*(B+pe); preserve the small-pe limit.
            double dleft=B*(B+pe)/ds;
            if(scale>0){
                double x=ds*ee.W[i]/ee.D[i];
                ee.weight[i]=Coulomb::delta(x);
                left+=ee.D[i]*bernoulli(x)/ds;
                W+=ee.W[i];
            }
            if(!(left>0 && std::isfinite(left)))throw std::invalid_argument("Invalid energy diffusion coefficient");
            Incoming values{y[i],b[i],c[i],0.};
            for(auto [idx,v]:s.gain[i])
                for(int k=0;k<4;++k)incoming[idx][k]+=v*values[k];
            double a=s.loss[i]+lambda*root[i];
            g+=h*(a*y[i]-incoming[i][0]);
            gb+=h*(a*b[i]-incoming[i][1]+root[i]*y[i]);
            gc+=h*(a*c[i]-incoming[i][2]);
            double jump=(W*y[i]+g)/left;
            y[i-1]=y[i]+jump;
            b[i-1]=b[i]+(W*b[i]+gb-jump*dleft*field2*dh)/left;
            c[i-1]=c[i]+(W*c[i]+gc-jump*dleft*hot)/left;
            if(y[i-1]<0)y[i-1]=b[i-1]=c[i-1]=0;
        }
        double norm=dot(root,y)*h,nb=dot(root,b)*h/norm,nc=dot(root,c)*h/norm;
        require(norm>0 && std::isfinite(norm),"Coulomb shooting failed");
        for(int i=0;i<n;++i){
            b[i]=(b[i]-y[i]*nb)/norm;c[i]=(c[i]-y[i]*nc)/norm;y[i]/=norm;
        }
    }
    void reverse_shoot(Reversible& solver,Vec& L,Vec& R,Vec& dB,Vec& dC){
        for(int i=1;i<n;++i){
            double e=s.face(i),r=std::sqrt(e),m=.5*(s.momentum[i]+s.momentum[i-1])+lambda/r+ei/(e*e);
            double w=s.omega_n/(gamma*r),den=m*m+w*w;
            double d=sq(e)*(s.elastic[i]+s.elastic[i-1]);
            double hot=e*m/(3*den),dh=e*(w*w-m*m)/(3*den*den*r);
            double diff=d*s.temperature+field2*hot;
            double ds=s.span(i),pe=d*ds/diff,B=bernoulli(pe);
            double slope=B*(B+pe)/(h*ds);
            L[i]=diff/(h*ds)*B+s.rot_left[i]/h;
            d+=s.rot_drift[i];
            dB[i]=slope*field2*dh;dC[i]=slope*hot;
            if(scale>0){
                double x=ds*ee.W[i]/ee.D[i];
                ee.weight[i]=Coulomb::delta(x);
                L[i]+=ee.D[i]*bernoulli(x)/(h*ds);
                d+=ee.W[i];
            }
            R[i]=L[i]+d/h;
            require(L[i]>0 && std::isfinite(R[i]),"Invalid reversible energy operator");
        }
        solver.apply<true>(lambda,root,L,R,dB,dC,y,b,c);
    }
    struct ZeroField {
        std::once_flag once;
        Vec F;
    };
    Vec solve(bool mark_cold=false,ZeroField* shared=nullptr){
        if(s.signed_growth)throw std::invalid_argument("Signed inversion requires explicit forward branch selection");
        std::unique_ptr<Reversible> rev;
        Vec L,R,dB,dC;
        if(s.last_up){
            rev=std::make_unique<Reversible>(s);
            for(auto* val:{&L,&R,&dB,&dC})val->resize(n+1);
        }
        double merit=INFINITY;
        for(int k=0;k<160;++k){
            if(k==36 && rev && !ratio)break;
            if(scale>0)ee.fill(F,scale);
            if(rev)reverse_shoot(*rev,L,R,dB,dC);else shoot();
            double new_l=h*dot(y,s.ion),dt=dot(y,z)*h,dl=new_l-lambda;
            double err=0;
            for(int i=0;i<n;++i)err+=std::abs(y[i]-F[i])*root[i]*h;
            double l1=h*dot(b,s.ion)-1,l2=h*dot(c,s.ion);
            double t1=h*dot(z,b),t2=h*dot(z,c),den=t2*l1-t1*l2;
            double db=(dt*l2-dl*t2)/den,dc=(dl*t1-dt*l1)/den;
            if(err<1e-9 && std::abs(dt)<1e-10*theta && std::abs(dl)<1e-8*std::max(new_l,1e-30) && std::abs(dc)<5e-7*field2){
                require(y[0]>0 && *std::min_element(y.begin(),y.end())>=-1.e-16 && y.back()*root.back()*h<1e-5,"Boltzmann energy interval insufficient");
                y.insert(y.end(),{std::sqrt(field2)*1e21,logL,double(k+1)});
                return y;
            }
            if(!std::isfinite(dc) || !std::isfinite(db) ||
               std::abs(den)<1.e-14*(std::abs(t2*l1)+std::abs(t1*l2)))break;
            // A Newton step pointing out of the admissible half-line is
            // not evidence of a cold branch. Check the zero-field state.
            if(k>=12 && dc<0 && field2<1.e-53)break;
            double relax=1.;
            double next=std::abs(dt)/theta+std::abs(dl)/std::max(new_l,1.e-30)+err;
            if(k>8 && next>merit && theta<.25)relax=.5;
            merit=next;
            if(dc>3*field2)relax=std::min(relax,3*field2/dc);
            // Near the cold boundary a damped field step can leave a
            // mean-energy error which e-e collisions cannot relax. Use
            // the full constrained tangent for the *seed distribution*
            // alone. Every actual field evaluation stays nonnegative.
            bool constrained=ratio && (theta<.25 || rev || k>=10) && dc<-.9*field2;
            double tangent=dc;
            if(dc<-.9*field2)dc=-.9*field2;
            if((theta<.25 || rev) && ratio && field2<1.e-53 && dc>0)relax=1.;
            db*=relax;dc*=relax;
            // Legacy ionization-only inverse. Attaching mixtures use
            // log-field continuation of the signed forward problem.
            if(lambda+db<0.)db=-lambda;
            double norm=0.;
            for(int i=0;i<n;++i){
                F[i]=std::max(0.,y[i]+b[i]*db+c[i]*(constrained?tangent:dc));
                norm+=root[i]*F[i]*h;
            }
            if(!(norm>0. && std::isfinite(norm)))break;
            for(auto& x:F)x/=norm;
            if(constrained){
                // Make the fitted e-e face average consistent with the
                // updated trial before testing accessibility.
                for(int pass=0;pass<12;++pass){
                    ee.fill(F,scale);
                    for(int i=1;i<n;++i)if(ee.D[i]>0.)
                        ee.weight[i]=Coulomb::delta(s.span(i)*ee.W[i]/ee.D[i]);
                }
            }
            lambda+=db;field2+=dc;
        }
        // Forward fallback at the same electron and ion densities. A
        // failed forward solve carries no information about accessibility.
        auto forward=[&](double td){
            auto state=s.direct(td,neutral,ratio*neutral,ei?ratio*neutral:0.,true);
            if(state.status!="ok")throw std::runtime_error("Inverse check at Te="+
                std::to_string(theta)+", x="+std::to_string(ratio)+", Td="+std::to_string(td)+": "+state.status);
            return std::move(state.F);
        };
        Vec zero;
        if(shared){
            std::call_once(shared->once,[&]{shared->F=forward(0.);});
            zero=shared->F;
        }else zero=forward(0.);
        double floor_error=dot(zero,z)*h;
        if(floor_error>theta*1.e-9){
            if(!mark_cold)throw std::runtime_error("Electron temperature below accessible zero-field branch");
            zero.insert(zero.end(),{0.,logL,-1.});
            return zero;
        }
        if(std::abs(floor_error)<=theta*1.e-9){
            zero.insert(zero.end(),{0.,logL,161.});
            return zero;
        }
        double lo=0,hi=0;
        Vec seed=zero;
        double td=std::clamp(std::sqrt(field2)*1.e21,1.e-3,100.*std::hypot(1.,s.omega_n/1.2e-13));
        for(int j=0;j<90;++j){
            Vec f;
            try{
                if(ratio){
                    auto state=s.continued(td,neutral,ratio*neutral,ei?ratio*neutral:0.,seed);
                    require(state.status=="ok","Invalid forward continuation");
                    seed=state.F;f=std::move(state.F);
                }else f=s.solve(td);
            }
            catch(const std::exception& err){
                std::string msg=err.what();
                if(msg.find("energy cutoff")==std::string::npos &&
                   msg.find("energy interval insufficient")==std::string::npos)throw;
                hi=td;td=.5*(lo+hi);continue;
            }
            double err=dot(f,z)*h;
            if(std::abs(err)<theta*1.e-9){
                f.insert(f.end(),{td,logL,double(j+162)});
                return f;
            }
            if(err<0)lo=td;
            else hi=td;
            td=hi?.5*(lo+hi):2.*td;
        }
        throw std::runtime_error("Coulomb iteration failed at Te="+std::to_string(theta)+" eV, ionization="+std::to_string(ratio)+", E/N="+std::to_string(std::sqrt(field2)*1e21)+" Td");
    }
};
template<bool mark_cold>
inline std::vector<Vec> inverse_table(const Swarm& s,const Vec& te,const Vec& x,double density,bool ei){
    require(x.size()==te.size() && density>0,"Invalid inverse swarm axes");
    std::vector<Vec> out(te.size());
    std::vector<std::exception_ptr> errors(te.size());
    // At a fixed composition and ionization every inaccessible knot has
    // the same zero-field distribution. Keep the cache local to this call.
    std::map<double,InverseSwarm::ZeroField> zero;
    std::vector<InverseSwarm::ZeroField*> shared(te.size());
    if constexpr(mark_cold)for(size_t i=0;i<x.size();++i){
        require(std::isfinite(x[i]),"Invalid swarm ionization");
        shared[i]=&zero[x[i]];
    }
    #pragma omp parallel for schedule(dynamic) if(te.size()>2)
    for(int i=0;i<(int)te.size();++i){
        try{out[i]=InverseSwarm(s,te[i],x[i],density,ei).solve(mark_cold,shared[i]);}
        catch(...){errors[i]=std::current_exception();}
    }
    for(auto& error:errors)if(error)std::rethrow_exception(error);
    return out;
}
} // namespace ef
