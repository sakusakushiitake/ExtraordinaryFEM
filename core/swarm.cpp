#include "electron.hpp"
#include "boltzmann.hpp"
#include "coulomb.hpp"
#include "rate_moments.hpp"
#include <Eigen/LU>
#include <omp.h>
#include <exception>

// Temporal growth in units nu_g/(gamma*N). This path is intentionally
// independent of the old non-attaching inverse table and its cold extension.
namespace ef {
namespace {
const double gamma_v=std::sqrt(2*q/me);
struct SignedOperator {
    const Swarm& s;
    int n;
    double h,field2,density,ne,nz2,ei=0.,scale=0.,logL=0.;
    Vec root,L,R,m,w,hot;
    Coulomb ee;
    Values quality;
    bool coupled;
    SignedOperator(const Swarm& sw,double td,double N,double electrons,double ions,bool full)
        :s(sw),n(s.n),h(s.du),field2(sq(td*1.e-21)),density(N),ne(electrons),nz2(ions),
         root(n),L(n+1),R(n+1),m(n),w(n),hot(n),ee(n,h,s.edges),coupled(full){
        require(td>=0 && density>0 && ne>=0 && nz2>=0 && std::isfinite(td+N+ne+nz2),"Invalid direct state");
        require(!coupled || n<=256,"Coupled reference is limited to 256 energy bins");
        require(!nz2 || ne>0,"Debye screening requires positive electron density");
        for(int j=0;j<n;++j)root[j]=s.root_weight(j);
    }
    double temperature(const Vec& f)const{
        double mean=0.;
        for(int i=0;i<n;++i)mean+=f[i]*root[i]*s.energy(i);
        return mean*h/1.5;
    }
    void landau(const Vec& f,bool consistent=false){
        if(!ne)return;
        auto c=Coulomb::strength(temperature(f),density,ne,nz2);
        scale=c.ee;ei=c.ei;logL=c.logL;
        // Multisecant differences need a single-valued map F -> G(F).
        // Do not leave a lagged face weight as an unobserved state.
        for(int k=0;k<(consistent?32:1);++k){
            ee.fill(f,scale);
            double change=0.;
            for(int i=1;i<n;++i)if(ee.D[i]>0.){
                double next=Coulomb::delta(s.span(i)*ee.W[i]/ee.D[i]);
                change=std::max(change,std::abs(next-ee.weight[i]));
                ee.weight[i]=next;
            }
            if(change<1.e-12)break;
        }
    }
    // Reduced angular damping at faces and centres. Store diagnostics in
    // physical s^-1. No floor, absolute-value substitution or lost bins.
    bool assemble(double lambda,const Vec& f){
        double amin=INFINITY,dmin=INFINITY,diffmin=INFINITY,negative=0.,last=0.;
        int crossings=0;
        bool valid=true;
        for(int j=1;j<2*n;++j){
            int i=j/2;
            double e=j%2?s.energy(i):s.face(i),r=std::sqrt(e);
            double mt=j%2?s.momentum[i]:s.face_mt(i);
            double a=mt+lambda/r+ei/(e*e),b=s.omega_n/(gamma_v*r);
            amin=std::min(amin,a*gamma_v*r*density);
            dmin=std::min(dmin,std::hypot(a,b)*gamma_v*r*density);
            bool unresolved=std::abs(a)<=64.*std::numeric_limits<double>::epsilon()*
                            (std::abs(mt)+std::abs(lambda/r)+ei/(e*e));
            if(unresolved || (last!=0. && std::signbit(last)!=std::signbit(a)))++crossings;
            last=a;
            if(a<=0. || unresolved)valid=false;
            if(j%2){
                if(a<0.)negative+=h*root[i]*f[i];
                continue;
            }
            m[i]=a;w[i]=b;
            double drift=e*e*(s.elastic[i]+s.elastic[i-1]);
            hot[i]=field2*e/3.;
            double heat=(a || b)?hot[i]*angular_response(a,b).real():0.;
            double diff=drift*s.temperature+heat;
            diffmin=std::min(diffmin,diff);
            if(diff<0. || !std::isfinite(diff))valid=false; // L below includes independent thermal operators
            if(coupled)diff=drift*s.temperature;
            if(diff<0. || (!diff && drift))continue;
            L[i]=diff?diff/(h*s.span(i))*bernoulli(s.span(i)*drift/diff):0.;
            L[i]+=s.rot_left[i]/h;
            R[i]=L[i]+(drift+s.rot_drift[i])/h;
            if(scale && ee.D[i]>0.){
                double t=ee.D[i]/(h*s.span(i))*bernoulli(s.span(i)*ee.W[i]/ee.D[i]);
                L[i]+=t;R[i]+=t+ee.W[i]/h;
            }
            // At exactly zero field a face may carry no thermal diffusion.
            // Allow it only for a non-attaching, physically closed face.
            bool closed=!field2 && !s.signed_growth && L[i]==0. && R[i]==0.;
            if(!coupled && !closed && !(L[i]>0 && std::isfinite(R[i])))valid=false;
        }
        quality={{"angular_relaxation_min",amin},{"angular_denominator_min",dmin},
                 {"angular_zero_crossings",double(crossings)},{"angular_negative_probability",negative},
                 {"energy_diffusion_min",diffmin},{"closure_valid",double(valid)}};
        return valid || coupled;
    }
    // Independent small P1 system. Use an SG elastic flux and centred
    // field flux. Retain both angular quadratures, eliminating neither.
    Vec reference(double lambda)const{
        int k=n-1,sz=n+k+(s.omega_n?k:0);
        Eigen::MatrixXd A=Eigen::MatrixXd::Zero(sz,sz);
        Eigen::VectorXd b=Eigen::VectorXd::Zero(sz);
        for(int i=0;i<n;++i){
            A(i,i)+=s.loss[i]+lambda*root[i];
            for(auto [dest,v]:s.gain[i])A(dest,i)-=v;
            if(!i)continue;
            int j=n+i-1;
            A(i-1,i-1)+=L[i];A(i-1,i)-=R[i];
            A(i,i-1)-=L[i];A(i,i)+=R[i];
            A(i-1,j)+=hot[i]*1.e20/(h*s.span(i));A(i,j)-=hot[i]*1.e20/(h*s.span(i));
            A(j,i-1)=-1.;A(j,i)=1.;A(j,j)=m[i]*1.e20;
            if(s.omega_n){
                A(j,j+k)=-w[i]*1.e20;
                A(j+k,j)=w[i]*1.e20;A(j+k,j+k)=m[i]*1.e20;
            }
        }
        A.row(0).setZero();b[0]=1.;
        for(int i=0;i<n;++i)A(0,i)=h*root[i];
        for(int i=0;i<sz;++i){
            double norm=A.row(i).cwiseAbs().maxCoeff();
            require(norm>0,"closure_invalid: zero angular equation");
            A.row(i)/=norm;b[i]/=norm;
        }
        Eigen::VectorXd x=A.partialPivLu().solve(b);
        require(x.allFinite() && (A*x-b).lpNorm<Eigen::Infinity>()<1.e-8,"closure_invalid: coupled residual");
        return Vec(x.data(),x.data()+n);
    }
    Vec eigen(double& lambda,Reversible& block,const Vec& start){
        double lower=INFINITY,upper=-INFINITY;
        for(int i=0;i<n;++i){
            double a=(s.ion[i]-s.attachment[i])/root[i];
            lower=std::min(lower,a);upper=std::max(upper,a);
        }
        double lo=lower,hi=upper,flo=0.,fhi=0.,previous=0.;
        bool seen=false;
        Vec y(n),empty;
        lambda=std::clamp(lambda,lower,upper);
        for(int i=0;i<140;++i){
            bool valid=assemble(lambda,start);
            if(valid){
                if(coupled)y=reference(lambda);
                else block.apply<false>(lambda,root,L,R,empty,empty,y,empty,empty);
                valid=y.front()>0 && std::all_of(y.begin(),y.end(),[](double a){return std::isfinite(a)&&a>=0.;});
            }
            if(!valid){
                if(!seen && lambda==upper && lower==upper)break;
                // Reject this trial, never infer a bracket sign from a
                // negative EEPF. Retreat towards a known admissible trial.
                double next=std::midpoint(lambda,seen?previous:upper);
                if(next==lambda)break;
                lambda=next;continue;
            }
            auto g=s.growth(y);
            double err=g.lambda-lambda;
            if(std::abs(err)*gamma_v<1.e-32+1.e-11*(g.ionization_N+g.attachment_N))return y;
            if(err>0){lo=lambda;flo=err;}else{hi=lambda;fhi=err;}
            double trial=g.lambda;
            if(!(trial>=lo && trial<=hi))trial=std::midpoint(lo,hi);
            if(flo>0 && fhi<0){
                trial=lo+(hi-lo)*flo/(flo-fhi);
                if(!(trial>lo && trial<hi) || i%8==7)trial=std::midpoint(lo,hi);
            }
            seen=true;previous=lambda;
            lambda=trial;
        }
        throw std::domain_error("closure_invalid: no admissible signed growth root");
    }
    // At high ionization the temperature is a nearly neutral mode of
    // Landau iteration. Estimate its correction from the *neutral* energy
    // balance (the conservative e-e term contributes exactly zero). A
    // bounded exponential tilt preserves positivity. The unmodified full
    // equation is still reassembled and audited before accepting a state.
    double energy_step(const Vec& f,double lambda)const{
        double mean=1.5*temperature(f),loss=0.,slope=0.;
        for(int i=0;i<n;++i){
            double u=s.energy(i),a=(s.attachment[i]-s.ion[i]+lambda*root[i])*u;
            for(auto [j,v]:s.gain[i])a+=v*(u-s.energy(j));
            loss+=h*f[i]*a;
            slope+=h*f[i]*a*(u-mean);
            if(!i)continue;
            double e=s.face(i),ds=s.span(i),d=e*e*(s.elastic[i]+s.elastic[i-1]);
            double diff=d*s.temperature;
            if(hot[i])diff+=hot[i]*angular_response(m[i],w[i]).real();
            double left=(diff?diff/ds*bernoulli(ds*d/diff):0.)+s.rot_left[i];
            double l=left*f[i-1],r=(left+d+s.rot_drift[i])*f[i];
            loss+=ds*(r-l);
            slope+=ds*(r*(u-mean)-l*(s.energy(i-1)-mean));
        }
        if(!std::isfinite(loss))return 0.;
        if(!(slope>0.))return -std::copysign(.1/mean,loss);
        return std::clamp(-loss/slope,-.25/mean,.25/mean);
    }
    bool adjust_energy(Vec& f,double lambda){
        double mean=1.5*temperature(f),a=energy_step(f,lambda);
        if(std::abs(a)*mean<1.e-10)return false;
        for(int i=0;i<n;++i)f[i]*=std::exp(std::clamp(a*(s.energy(i)-mean),-10.,10.));
        double norm=h*dot(root,f);
        for(auto& x:f)x/=norm;
        // Shift only the fitted Coulomb slope. The bin-to-bin ratio of
        // the whole distribution also includes irreversible collisions.
        for(int i=1;i<n;++i)if(ee.D[i]>0.)
            ee.weight[i]=Coulomb::delta(s.span(i)*(ee.W[i]/ee.D[i]-a));
        return true;
    }
    // Multisecant recovery for a nearly neutral temperature mode. Orthogonalize
    // actual increments in the energy quadrature, transforming the matching
    // images in lockstep. Ignore nearly dependent columns and reject steps
    // that would put appreciable probability below zero.
    struct History {
        std::vector<Vec> residuals,images;
        double last=INFINITY;
        bool mix(const Vec& mass,double h,const Vec& y,const Vec& r,double err,Vec& f){
            int n=int(f.size());
            if(err>last*3.){residuals.clear();images.clear();}
            last=err;
            auto inner=[&](const Vec& a,const Vec& b){
                double sum=0.;
                for(int i=0;i<n;++i)sum+=mass[i]*a[i]*b[i];
                return sum*h;
            };
            std::vector<Vec> Q,P;
            Vec trial=y;
            for(int j=int(residuals.size())-1;j>=0;--j){
                Vec v(n),p(n);
                for(int i=0;i<n;++i){v[i]=r[i]-residuals[j][i];p[i]=y[i]-images[j][i];}
                double start=inner(v,v);
                for(size_t k=0;k<Q.size();++k){
                    double proj=inner(v,Q[k]);
                    for(int i=0;i<n;++i){v[i]-=proj*Q[k][i];p[i]-=proj*P[k][i];}
                }
                double norm=std::sqrt(inner(v,v));
                if(!(norm>1.e-7*std::sqrt(start)))continue;
                double a=inner(v,r)/norm;
                for(int i=0;i<n;++i){v[i]/=norm;p[i]/=norm;trial[i]-=a*p[i];}
                Q.push_back(std::move(v));P.push_back(std::move(p));
            }
            if(residuals.size()==5){residuals.erase(residuals.begin());images.erase(images.begin());}
            residuals.push_back(r);images.push_back(y);
            double neg=0.,step=0.,sum=0.;
            for(int i=0;i<n;++i){
                double w=mass[i]*h;
                neg+=w*std::max(-trial[i],0.);
                step+=w*std::abs(trial[i]-y[i]);
                trial[i]=std::max(0.,trial[i]);
                sum+=w*trial[i];
            }
            if(Q.empty() || !(neg<1.e-9 && sum>0. && step<.25))return false;
            for(int i=0;i<n;++i)f[i]=trial[i]/sum;
            return true;
        }
    };
    MomentRecord solve(bool retain,const Vec* initial=nullptr){
        Reversible block(s);
        Vec f(n);
        double lambda=0.;
        double seed=field2<1.e-48 && ne?s.temperature:2.;
        for(int i=0;i<n;++i)f[i]=std::exp(-s.energy(i)/seed);
        if(initial){
            f=*initial;lambda=s.growth(f).lambda;seed=temperature(f);
        }else if(ne && !field2 && !s.signed_growth && !coupled){
            // A vibrational bath can be much warmer than the gas. Find
            // a starting estimate by balancing neutral work within the
            // Maxwellian family. The kinetic equation remains unchanged.
            for(int k=0;k<36;++k){
                double sum=h*dot(f,root);
                for(double& x:f)x/=sum;
                double a=energy_step(f,s.growth(f).lambda);
                if(std::abs(a)*seed<1.e-6)break;
                seed=std::clamp(1./std::max(.1,1./seed-a),.003,5.);
                for(int i=0;i<n;++i)f[i]=std::exp(-s.energy(i)/seed);
            }
        }
        if(ne)for(int i=1;i<n;++i)ee.weight[i]=Coulomb::delta(s.span(i)/seed);
        double norm=h*dot(f,root);
        for(double& a:f)a/=norm;
        int iteration=0,corrections=0;
        double before_correction=INFINITY;
        int next_correction=0;
        double omega=.75,prev_err=INFINITY;
        Vec prev_y,prev_r,trial(n);
        History recovery;
        for(;;){
            if(iteration==160 && ne && s.last_up && !s.signed_growth && !coupled){
                // A hot vibrational ladder may have a fold in its thermal
                // response. Restart from the neutral kinetic solution
                // instead of extrapolating the stalled hot branch.
                SignedOperator base(s,std::sqrt(field2)*1.e21,density,0.,0.,false);
                f=base.solve(true).F;
                lambda=s.growth(f).lambda;
                prev_r.clear();recovery=History{};
            }
            landau(f,(initial || iteration>=36) && !s.signed_growth && !coupled);
            auto y=eigen(lambda,block,f);
            double err=0.;
            Vec r(n);
            for(int i=0;i<n;++i){
                r[i]=y[i]-f[i];
                err+=root[i]*h*std::abs(r[i]);
            }
            if(!ne || err<2.e-11){
                bool cold=ne && !field2 && !s.signed_growth && !coupled && temperature(y)<.1;
                if(!cold || std::abs(energy_step(y,lambda))*temperature(y)<1.e-7){
                    f.swap(y);break;
                }
            }
            // A tilt only preconditions the slow energy mode. Leave room
            // for the full nonlinear Landau weights to relax, especially
            // in a nearly empty first excited energy bin.
            if(corrections && (corrections>=8 || err>=before_correction))next_correction=iteration+12;
            bool recover=!coupled && !s.signed_growth && iteration>=36;
            if(!recover && !coupled && !s.signed_growth && (iteration>24 || field2<1.e-48) &&
               iteration>=next_correction && err<before_correction && (!field2 || temperature(y)<.75) &&
               adjust_energy(y,lambda)){
                if(++iteration>=640)throw std::runtime_error("closure_invalid: forward energy correction stalled");
                ++corrections;before_correction=.98*err;
                prev_r.clear();f.swap(y);
                continue;
            }
            corrections=0;
            if(++iteration>=640)throw std::runtime_error("closure_invalid: forward Landau iteration stalled");
            if(recover && recovery.mix(root,h,y,r,err,f)){
                prev_r.clear();continue;
            }
            bool mixed=false;
            if(!prev_r.empty()){
                double num=0.,den=0.;
                for(int i=0;i<n;++i){
                    double w=root[i]*h,dr=r[i]-prev_r[i];
                    num+=w*r[i]*dr;
                    den+=w*dr*dr;
                }
                if(den>0.){
                    double beta=std::clamp(num/den,-500.,1.5);
                    if(std::isfinite(beta) && std::abs(beta)>1.e-6){
                        // Positivity-preserving clamp on beta (handles both oscillatory beta>0
                        // and slow near-unit-eigenvalue temperature contraction beta<<0).
                        for(int i=0;i<n;++i){
                            double dy=y[i]-prev_y[i];
                            if(beta*dy>.9*y[i] && std::abs(dy)>0.){
                                double lim=.9*y[i]/dy;
                                if(beta>0.)beta=std::min(beta,lim);
                                else beta=std::max(beta,lim);
                            }
                        }
                        double sum_t=0.;
                        bool pos=true;
                        for(int i=0;i<n;++i){
                            double v=y[i]-beta*(y[i]-prev_y[i]);
                            if(!(std::isfinite(v) && v>=0.)){pos=false;break;}
                            trial[i]=v;
                            sum_t+=root[i]*h*v;
                        }
                        if(pos && sum_t>0.){
                            for(double& a:trial)a/=sum_t;
                            prev_y=std::move(y);prev_r=std::move(r);
                            f=trial;
                            mixed=true;
                        }
                    }
                }
            }
            if(!mixed){
                if(err>=.98*prev_err)omega=std::max(.20,.70*omega);
                else if(err<.80*prev_err)omega=std::min(.75,1.05*omega);
                prev_y=y;prev_r=std::move(r);
                for(int i=0;i<n;++i)f[i]+=omega*(y[i]-f[i]);
            }
            prev_err=err;
        }
        // Rebuild every row including the discarded anchor equation.
        landau(f,(initial || iteration>=36) && !s.signed_growth && !coupled);
        require(assemble(lambda,f),"closure_invalid: final angular check");
        auto stats=quality;
        auto g=s.growth(f);
        stats["ionization_N"]=g.ionization_N;stats["attachment_N"]=g.attachment_N;
        stats["net_N"]=g.net_N;stats["lambda"]=lambda;stats["attachment_energy_N"]=g.attachment_energy_N;
        stats["temperature"]=temperature(f);stats["log_lambda"]=logL;stats["ei"]=ei;
        stats["normalization_error"]=std::abs(h*dot(root,f)-1.);
        stats["growth_defect_N"]=std::abs(lambda-g.lambda)*gamma_v;
        stats["landau_steps"]=iteration;stats["pivoted"]=block.pivoted;
        stats["subgrid_transitions"]=s.subgrid_transitions;
        stats["tail_probability"]=h*root.back()*f.back();
        Vec r(n);
        double total=0.,cost=0.,mag=0.,magE=0.,diff=0.,exchange=0.,recoil=0.,momentum=0.;
        C ac{};
        double mu=0.;
        bool regular=stats["closure_valid"]!=0.;
        for(int i=0;i<n;++i){
            double u=s.energy(i);
            momentum+=f[i]*u*s.momentum[i]*s.volume(i);
            double a=(s.loss[i]+lambda*root[i])*f[i];
            r[i]+=a;
            cost+=s.loss[i]*f[i]*u;
            total+=s.loss[i]*f[i]+std::abs(lambda)*root[i]*f[i];
            for(auto [k,v]:s.gain[i]){
                r[k]-=v*f[i];
                cost-=s.energy(k)*v*f[i];
                exchange+=std::abs(u-s.energy(k))*v*f[i];
            }
            if(regular)diff+=u*f[i]*s.volume(i)/(s.momentum[i]+lambda/std::sqrt(u)+ei/(u*u));
            if(!i)continue;
            // Elastic heating and cooling can balance exactly even when
            // no inelastic transitions exist. Use the gross drift scale.
            recoil+=(R[i]-L[i])*f[i];
            double flux=L[i]*f[i-1]-R[i]*f[i];
            double jump=f[i-1]-f[i];
            if(coupled && (m[i] || w[i]))flux+=jump*hot[i]*angular_response(m[i],w[i]).real()/(h*s.span(i));
            if(regular){
                mu+=s.face(i)*jump/m[i];
                ac+=s.face(i)*jump*angular_response(m[i],w[i]);
            }
            r[i-1]+=flux;r[i]-=flux;
            mag+=std::abs(flux);magE+=std::abs(flux)*s.span(i);
        }
        double l1=0.,number=0.,energy=0.;
        for(int i=0;i<n;++i){
            l1+=std::abs(r[i]);number+=r[i];energy+=r[i]*s.energy(i);
        }
        stats["row_error"]=l1/std::max(1.e-100,total+mag+recoil);
        stats["number_error"]=std::abs(number)/std::max(1.e-100,total+mag+recoil);
        // Forward and reverse transitions cancel at detailed balance.
        // Normalize by gross exchange, not the tiny difference.
        stats["energy_defect_N"]=gamma_v*h*h*std::abs(energy);
        stats["energy_error"]=std::abs(energy)/std::max(1.e-100,magE+h*recoil+std::max(exchange,std::abs(cost))+
                                              std::abs(lambda)*stats["temperature"]*1.5/h);
        stats["rotation_N"]=s.rotational_work(f);
        stats["physical_loss_N"]=gamma_v*h*dot(f,s.physical_cost)+stats["rotation_N"];
        stats["momentum_N"]=gamma_v*h*momentum;
        stats["remap_defect_N"]=gamma_v*h*cost+stats["rotation_N"]-stats["physical_loss_N"];
        stats["mobility_N"]=mu*gamma_v/3.;
        stats["diffusion_N"]=diff*h*gamma_v/3.;
        stats["mobility_ac_real_N"]=ac.real()*gamma_v/3.;
        stats["mobility_ac_imag_N"]=ac.imag()*gamma_v/3.;
        if(regular){
            stats["conductivity_per_electron_real"]=q*stats["mobility_ac_real_N"]/density;
            stats["conductivity_per_electron_imag"]=q*stats["mobility_ac_imag_N"]/density;
        }
        quality=stats;
        require(stats["normalization_error"]<1.e-11 && stats["row_error"]<1.e-8 &&
                stats["number_error"]<1.e-10 && stats["energy_error"]<1.e-8,
                "closure_invalid: independent Boltzmann residual");
        require(stats["tail_probability"]<1.e-6,"Insufficient energy cutoff");
        if(!regular)for(auto key:{"mobility_N","diffusion_N","mobility_ac_real_N","mobility_ac_imag_N"})stats.erase(key);
        MomentRecord out;
        out.stats=std::move(stats);
        if(!regular)out.status="closure_invalid";
        if(retain)out.F=std::move(f);
        return out;
    }
};
} // namespace
MomentRecord Swarm::continued(double td,double N,double ne,double nz2,const Vec& seed)const{
    require(int(seed.size())==n,"Invalid continuation grid");
    return SignedOperator(*this,td,N,ne,nz2,false).solve(true,&seed);
}
MomentRecord Swarm::direct(double td,double N,double ne,double nz2,bool retain,
                           const std::vector<Vec>& cross,const Vec& thresholds,const Int& mult,bool coupled)const{
    SignedOperator op(*this,td,N,ne,nz2,coupled);
    MomentRecord o;
    try{
        o=op.solve(retain || !cross.empty());
    }catch(const std::exception& e){
        o.status=e.what();
        if(!o.status.starts_with("closure_invalid"))o.status="closure_invalid: "+o.status;
        o.stats=op.quality;
        o.stats["closure_valid"]=0.;
        for(auto k:{"mobility_N","diffusion_N","mobility_ac_real_N","mobility_ac_imag_N",
                    "conductivity_per_electron_real","conductivity_per_electron_imag"})o.stats.erase(k);
        return o;
    }
    require(cross.size()==thresholds.size() && cross.size()==mult.size(),"Moment channel mismatch");
    Vec tmp(n);
    for(size_t j=0;j<cross.size();++j){
        require(int(cross[j].size())==n && mult[j]>=0 && mult[j]<=2,"Invalid moment channel");
        for(int i=0;i<n;++i){
            double u=energy(i);
            tmp[i]=u<thresholds[j]?0.:o.F[i]*(u*cross[j][i])*volume(i);
        }
        double k=gamma_v*du*pair_sum<double,8>(tmp.data(),n);
        o.rates.push_back(k);
        if(!mult[j])for(int i=0;i<n;++i)tmp[i]*=energy(i);
        o.costs.push_back(mult[j]?thresholds[j]*k:gamma_v*du*pair_sum<double,8>(tmp.data(),n));
    }
    if(!retain)Vec().swap(o.F);
    return o;
}

std::vector<MomentRecord> Swarm::direct_batch(const Vec& tds,double density,double ne,double nz2,bool retain,
        const std::vector<Vec>& cross,const Vec& thresholds,const Int& mult,bool coupled)const{
    std::vector<MomentRecord> rows(tds.size());
    std::vector<std::exception_ptr> errors(tds.size());
    int workers=std::max(1,std::min(int(tds.size()),omp_get_max_threads()));
    #pragma omp parallel for schedule(dynamic) num_threads(workers) if(tds.size()>1 && !omp_in_parallel())
    for(size_t i=0;i<tds.size();++i){
        try{rows[i]=direct(tds[i],density,ne,nz2,retain,cross,thresholds,mult,coupled);}
        catch(...){errors[i]=std::current_exception();}
    }
    for(auto& error:errors)if(error)std::rethrow_exception(error);
    return rows;
}

Vec Swarm::signed_solution(double td)const{
    auto row=direct(td,1.,0.,0.,true);
    if(row.status!="ok")throw std::runtime_error(row.status);
    return row.F;
}
} // namespace ef


#include <chrono>
#include <exception>

namespace ef::kinetic {
namespace {
// Pulsed-Townsend ensemble. E points along -z. The acceleration is
// positive at the crest of the applied cosine (omega=0 for DC).
constexpr double kev=me/(2*q);
struct Electron{
    V3 x{},v{};
    double t=0.,r0=0.,r1=0.;
    int founder=0;
};
template<class Table> struct SwarmCase{
    static constexpr bool general=std::is_same_v<Table,GasTable>;
    const Table& xs;
    std::conditional_t<general,double,Densities> N;
    int size,batches,burn,frames;
    bool branching,opb;
    double density,tg,omega,amplitude,dt,rate;
    const Vec& energies;
    const Vec& cumulative;
    SwarmCase(const Values& p,const Table& table,const Vec& targets,const Vec& energy,const Vec& CDF)
        :xs(table),size(int(get(p,"per_batch"))),batches(int(get(p,"batches"))),
          burn(int(get(p,"burn"))),frames(int(get(p,"frames"))),
          branching(get(p,"branching")!=0),opb(get(p,"opb")!=0),
          tg(get(p,"temperature")),omega(2*pi*get(p,"frequency")),
          amplitude(get(p,"field_rms")*(omega?std::sqrt(2.):1.)*q/me),
          dt(get(p,"interval")),energies(energy),cumulative(CDF){
        if constexpr(general){
            require(targets.size()==1 && !opb,"General swarm requires density and equal sharing");
            N=density=targets[0];rate=xs.max_rate*density;
        }else{
            require(targets.size()==3 && targets[0]>=0 && targets[1]>=0 && targets[2]>=0,
                    "Invalid swarm gas density");
            N={targets[0],targets[1],targets[2]};density=N[0]+N[1]+N[2];rate=xs.bound(N);
        }
        require(!branching || omega==0.,"Branching reference requires DC");
        require(rate>0 && density>0 && tg>0 && omega>=0 && amplitude>0 && dt>0 && dt<1.
                && size>=16 && size<=1000000 && batches>=1 && batches<=256 &&
                burn>=0 && frames>=2 && frames<=100000 && burn<=100000 && double(size)*batches<=2000000,
                "Invalid electron swarm controls");
        require((burn+frames)*double(size)*batches<=2.e9 &&
                rate*dt*double(size)*batches*(burn+frames)<=5.e9,
                "Swarm calculation too large. Reduce sample count or observation time");
        require(!CDF.empty() && energies.size()==CDF.size() && std::is_sorted(CDF.begin(),CDF.end()) &&
                CDF.back()>=.999999 && *std::min_element(energy.begin(),energy.end())>=0,
                "Expected a normalized injection energy CDF");
    }
    struct Block{
        Vec hist,history;
        Values values;
        double work=0.,elastic=0.,loss=0.,removal=0.,reactive=0.,ncoll=0.,attempts=0.,births=0.;
        double max_energy=0.;
        bool measuring=false;
        // Event-time centre and mean velocity for the source decomposition.
        double t=0.,centre=0.,velocity=0.,drift=0.,source=0.,birth_jump=0.,jump=0.;
        double exposure=0.,inv0=0.,inv1=0.,weighted_work=0.,frame_start=0.;
        double draws=0.,deaths=0.,attached=0.,cloned=0.,death_source=0.,death_jump=0.;
        double extinct_at=-1.,single_frames=0.;
        void advance(double now,double acceleration,double count){
            double h=now-t;
            double distance=h*(velocity+.5*acceleration*h);
            drift+=distance;centre+=distance;
            velocity+=acceleration*h;
            exposure+=count*h;
            inv0+=h/count;
            inv1+=(t-frame_start+.5*h)*h/count;
            t=now;
        }
        explicit Block(int bins):hist(bins){}
    };
    void check(double en,Block& b)const{
        require(en>=0. && en<xs.n*xs.de,"Swarm exceeded the collision energy grid. Increase max_ev");
        b.max_energy=std::max(b.max_energy,en);
    }
    // Exact free flight to an arbitrary event time. The quadrature
    // projection integral is int v_z sin(omega*t) dt. A short-interval
    // series avoids cancellation in the displacement.
    void push(Electron& p,double t,Block& b,double count)const{
        double h=t-p.t;
        if(h<=0.)return;
        double v=p.v.z,dz=h*v;
        if(omega==0.){
            // Independent work quadrature on each asynchronous flight:
            // integrate E*v(t)/N(t), including births between this particle's
            // two pushes. R0 and R1 are primitives of 1/N and (t-t0)/N.
            if(branching && b.measuring){
                double lag=t-b.t;
                double r0=b.inv0+lag/count,r1=b.inv1+(b.t-b.frame_start+.5*lag)*lag/count;
                double dz_weighted=(v-amplitude*(p.t-b.frame_start))*(r0-p.r0)+amplitude*(r1-p.r1);
                b.weighted_work+=2*kev*amplitude*dz_weighted;
                p.r0=r0;p.r1=r1;
            }
            dz+=.5*amplitude*h*h;
            p.v.z+=amplitude*h;
        }else{
            double s=omega*p.t,x=omega*h;
            double sin0=std::sin(s),cos0=std::cos(s);
            double sin1=std::sin(omega*t),cos1=std::cos(omega*t);
            double dv=amplitude/omega;
            if(x<1.e-4){
                dz+=amplitude*h*h*(cos0*(.5-x*x/24.)-sin0*x*(1./6.-x*x/120.));
                p.v.z+=amplitude*h*(cos0*(1.-x*x/6.)-sin0*x*(.5-x*x/24.));
                b.reactive+=h*(v*(sin0*(1.-x*x/6.)+cos0*x*(.5-x*x/24.))+
                            h*amplitude*(.5*sin0*cos0+x*(cos0*cos0-.5*sin0*sin0)/3.));
            }else{
                dz+=dv*((cos0-cos1)/omega-sin0*h);
                p.v.z+=dv*(sin1-sin0);
                b.reactive+=((v-dv*sin0)*(cos0-cos1)+
                             .5*dv*(x-sin1*cos1+sin0*cos0))/omega;
            }
        }
        p.x.x+=p.v.x*h;p.x.y+=p.v.y*h;p.x.z+=dz;p.t=t;
        b.work+=kev*(p.v.z-v)*(p.v.z+v);
        check(kev*p.v.norm2(),b);
    }
    void candidates(std::vector<Electron>& atoms,Random& rng,double t0,double t1,Block& b)const{
        double wait=1./(atoms.size()*rate);
        for(double t=t0+wait*rng.exponential();t<t1;t+=wait*rng.exponential()){
            int count=(int)atoms.size();
            auto& a=atoms[int(rng.uniform()*count)];
            push(a,t,b,count);
            double vz=a.v.z;
            double old=kev*a.v.norm2();
            V3 v;
            ElectronEvent event;
            ++b.attempts;
            if(branching && ++b.draws>5.e9/batches)
                throw std::runtime_error("Branching reference exceeded the collision budget");
            if(xs.collide(N,tg,rate,a.v,v,rng,event,opb)){
                if(!omega && b.measuring){
                    b.advance(t,amplitude,count);
                    b.velocity+=(a.v.z-vz)/count;
                }
                ++b.ncoll;
                if(event.type==Attachment){
                    ++b.deaths;b.attached+=old;
                    double dz=a.x.z-b.centre;
                    b.death_source-=dz/count;
                    if(count==1){
                        atoms.clear();b.extinct_at=t;return;
                    }
                    double mean_jump=-dz/(count-1.);
                    b.death_jump+=mean_jump;
                    if(branching){
                        b.centre+=mean_jump;b.jump+=mean_jump;
                        b.velocity+=(b.velocity-vz)/(count-1.);
                        a=atoms.back();atoms.pop_back();
                        wait=1./(atoms.size()*rate);
                    }else{
                        // Sample uniformly among the other M-1 particles.
                        // State of the donor must be current at the death time.
                        int id=int(rng.uniform()*(count-1));
                        if(id>=int(&a-atoms.data()))++id;
                        auto& donor=atoms[id];
                        push(donor,t,b,count);
                        b.cloned+=kev*donor.v.norm2();
                        double jump=(donor.x.z-a.x.z)/count;
                        b.centre+=jump;b.jump+=jump;
                        b.velocity+=(donor.v.z-vz)/count;
                        a=donor;
                    }
                    continue;
                }
                if(event.type==Momentum)b.elastic+=old-kev*a.v.norm2();
                else b.loss+=event.loss;
                if(!event.creates_ion())continue;
                ++b.births;
                double deviation=a.x.z-b.centre;
                b.source+=deviation/count;
                b.birth_jump+=deviation/(count+1.);
                if(branching){
                    if(count>=2000000)throw std::runtime_error("Branching reference exceeded 2M live particles");
                    double jump=deviation/(count+1.);
                    b.centre+=jump;b.jump+=jump;
                    b.velocity+=(v.z-b.velocity)/(count+1.);
                    atoms.push_back(Electron{a.x,v,t,b.inv0,b.inv1,a.founder});
                    wait=1./(atoms.size()*rate);
                    continue;
                }
                // Uniform removal from the N+1 post-reaction states.
                // An existing particle must be advanced before discarding it.
                int id=int(rng.uniform()*(size+1));
                if(id==size)b.removal+=kev*v.norm2();
                else{
                    auto& victim=atoms[id];
                    push(victim,t,b,count);
                    double jump=(a.x.z-victim.x.z)/count;
                    b.centre+=jump;b.jump+=jump;
                    b.velocity+=(v.z-victim.v.z)/count;
                    b.removal+=kev*victim.v.norm2();
                    victim=Electron{a.x,v,t,0.,0.,a.founder};
                }
            }
        }
    }
    struct Moments{
        double energy=0.,mean=0.,drift=0.,long_var=0.,trans_var=0.;
        double D_l=0.,D_t=0.,kion=0.,katt=0.,katt_energy=0.,kdiss=0.,kmeta=0.;
    };
    Moments sample(std::vector<Electron>& atoms,double t,Block& b,bool use)const{
        Moments d;
        int size=(int)atoms.size();
        if(use && !omega)b.advance(t,amplitude,size);
        V3 X,V;
        for(auto& p:atoms){
            push(p,t,b,size);
            p.r0=p.r1=0.;
            X=X+p.x;V=V+p.v;
            double energy=kev*p.v.norm2();d.energy+=energy;
            if(!use)continue;
            int i=xs.bin(energy);b.hist[i]+=branching?1./size:1.;
            double v=std::sqrt(energy/kev);
            if constexpr(general){
                d.kion+=v*density*xs.ion[i];
                double a=v*xs.attachment[i];
                d.katt+=a;d.katt_energy+=energy*a;
            }else{
                const auto& a=xs.partial[i];
                d.kion+=v*(N[0]*a[0].ion+N[1]*(a[1].ion+a[1].di)+N[2]*a[2].ion);
                d.kdiss+=v*a[1].diss;
                d.kmeta+=v*a[0].meta;
            }
        }
        X=X*(1./size);V=V*(1./size);
        for(auto& p:atoms){
            V3 x=p.x-X,v=p.v-V;
            d.long_var+=x.z*x.z;d.trans_var+=.5*(x.x*x.x+x.y*x.y);
            d.D_l+=x.z*v.z;d.D_t+=.5*(x.x*v.x+x.y*v.y);
        }
        d.energy/=size;d.mean=X.z;d.drift=V.z;
        b.t=b.frame_start=t;b.inv0=b.inv1=0.;
        b.centre=d.mean;b.velocity=d.drift;
        if(size>1){
            d.long_var/=size-1;d.trans_var/=size-1;d.D_l/=size-1;d.D_t/=size-1;
        }else ++b.single_frames;
        d.katt/=size;d.katt_energy/=size;
        d.kion/=size*density;d.kdiss/=size;d.kmeta/=size;
        return d;
    }
    Block simulate(uint64_t seed)const{
        Random rng(seed);
        std::vector<Electron> swarm(size);
        int family=0;
        for(auto& p:swarm){
            p.founder=family++;
            auto it=std::lower_bound(cumulative.begin(),cumulative.end(),rng.uniform());
            auto j=std::min<size_t>(it-cumulative.begin(),energies.size()-1);
            p.v=random_unit(rng)*std::sqrt(energies[j]/kev);
        }
        Block b(xs.n);
        if(burn)candidates(swarm,rng,0.,burn*dt,b);
        if(swarm.empty()){
            Block dead(xs.n);dead.extinct_at=b.extinct_at;
            dead.values["initial_population"]=dead.values["final_population"]=0.;
            return dead;
        }
        auto init=sample(swarm,burn*dt,b,false);
        // Start transport moments at zero displacement after thermalization.
        for(auto& p:swarm)p.x={};
        int initial=(int)swarm.size();
        double burn_draws=b.draws;
        b=Block(xs.n);b.draws=burn_draws;
        b.measuring=true;b.t=b.frame_start=burn*dt;b.velocity=init.drift;
        auto& a=b.values;
        a["initial_population"]=initial;
        Moments f;
        double sum_E=0.,E1=0.,slope=0.,variance_slope=0.,mean_v=0.,late_slope=0.;
        b.history.reserve(frames);
        for(int j=0;j<frames;j++){
            double time=(burn+j+1)*dt;
            candidates(swarm,rng,(burn+j)*dt,time,b);
            if(swarm.empty()){
                a["final_population"]=0.;
                double input=init.energy*initial+b.work;
                a["energy_error"]=std::abs(input-b.elastic-b.loss-b.attached)/
                    std::max(1.e-30,init.energy*initial+std::abs(b.work)+b.loss+b.attached+std::abs(b.elastic));
                return b;
            }
            f=sample(swarm,time,b,true);
            slope+=(j+1-.5*frames)*f.mean;
            variance_slope+=(j+1-.5*frames)*f.long_var;
            // Also exclude the first half of the measurement window to
            // detect transients in the position/energy correlation.
            if(j+1>=frames/2)late_slope+=(j+1-.5*(frames/2+frames))*f.mean;
            mean_v+=f.drift/frames;
            sum_E+=f.energy;if(j<frames/2)E1+=f.energy;
            a["flux_D_l_N"]+=f.D_l*density/frames;
            a["flux_D_t_N"]+=f.D_t*density/frames;
            a["ion_m3s"]+=f.kion/frames;
            a["attachment_m3s"]+=f.katt/frames;
            a["attachment_energy_m3s_ev"]+=f.katt_energy/frames;
            a["N2_diss_m3s"]+=f.kdiss/frames;
            a["Ar_meta_m3s"]+=f.kmeta/frames;
            b.history.push_back(f.energy);
        }
        double T=frames*dt,field=amplitude*me/q/(omega?std::sqrt(2.):1.);
        double population=branching?b.exposure/T:size;
        double W=b.work/population,U=(b.elastic+b.loss+b.removal+b.attached-b.cloned)/population;
        double start_energy=init.energy*initial/population,end_energy=f.energy*swarm.size()/population;
        Vec family_count(size);
        for(auto& e:swarm)++family_count[e.founder];
        a["effective_founders"]=sq(double(swarm.size()))/dot(family_count,family_count);
        a["initial_population"]=initial;
        a["final_population"]=swarm.size();
        if(!branching)a["growth_m3s"]=(b.births*std::log1p(1./size)+b.deaths*std::log1p(-1./size))/(density*T);
        a["moment_growth_m3s"]=a["ion_m3s"]-a["attachment_m3s"];
        a["count_growth_m3s"]=(b.births-b.deaths)/(density*population*T);
        a["event_attachment_m3s"]=b.deaths/(density*population*T);
        a["attachment_ev_s"]=b.attached/(population*T);
        a["cloning_ev_s"]=b.cloned/(population*T);
        a["single_particle_frames"]=b.single_frames;
        // OLS includes the zero-displacement point after burn-in.
        double denominator=dt*frames*(frames+1.)*(frames+2.)/12.;
        a["bulk_velocity_fit"]=slope/denominator;
        double late=frames-frames/2;
        a["bulk_velocity_late_fit"]=late_slope/(dt*late*(late+1.)*(late+2.)/12.);
        a["bulk_D_l_fit_N"]=.5*density*variance_slope/denominator;
        a["mean_ev"]=sum_E/frames;
        a["first_ev"]=E1/(frames/2);
        a["last_ev"]=(sum_E-E1)/(frames-frames/2);
        a["absorbed_ev_s"]=W/T;
        a["elastic_ev_s"]=b.elastic/(population*T);
        a["inelastic_ev_s"]=b.loss/(population*T);
        a["dilution_ev_s"]=b.removal/(population*T);
        a["storage_ev_s"]=(end_energy-start_energy)/T;
        a["energy_error"]=std::abs(start_energy+W-U-end_energy)/
                           std::max(1.e-30,start_energy+std::abs(W)+std::abs(U));
        a["mobility_N"]=density*W/(field*field*T);
        a["mobility_imag_N"]=omega?-std::sqrt(2.)*density*b.reactive/(size*field*T):0.;
        a["event_ion_m3s"]=b.births/(population*density*T);
        a["bulk_velocity"]=f.mean/T;
        a["bulk_D_l_N"]=.5*density*f.long_var/T;
        a["bulk_D_t_N"]=.5*density*f.trans_var/T;
        if(omega==0.){
            double work=branching?b.weighted_work:W;
            a["flux_velocity"]=work/(field*T);
            a["mobility_N"]=density*work/(field*field*T);
            a["flux_velocity_v"]=b.drift/T;
            a["flux_velocity_frames"]=mean_v;
            a["ion_position_moment"]=b.source/T;
            a["attachment_position_moment"]=b.death_source/T;
            a["finite_population_term"]=(b.birth_jump-b.source+b.death_jump-b.death_source)/T;
            a["deletion_noise"]=(b.jump-b.birth_jump-b.death_jump)/T;
            a["resampling_noise"]=a["deletion_noise"];
            a["bulk_flux_gap"]=(f.mean-b.drift)/T;
            a["centroid_defect"]=std::abs(f.mean-b.drift-b.jump)/T;
            a["work_velocity_defect"]=std::abs(b.drift/T-a["flux_velocity"]);
        }
        for(auto& y:b.hist)y/=(branching?1.:size)*double(frames)*xs.de;
        return b;
    }
};
} // namespace

template<class Table> Output simulate_batches(const Values& cfg,const Table& xs,const Vec& density,const Vec& energy,const Vec& cdf){
    auto start=std::chrono::steady_clock::now();
    SwarmCase<Table> spec(cfg,xs,density,energy,cdf);
    int count=spec.batches;
    std::vector<typename SwarmCase<Table>::Block> trials(count,typename SwarmCase<Table>::Block(0));
    std::vector<std::exception_ptr> errors(count);
    uint64_t seed=static_cast<uint64_t>(get(cfg,"seed"));
    #pragma omp parallel for schedule(dynamic,1) if(count>1)
    for(int i=0;i<count;++i){
        try{trials[i]=spec.simulate(seed+UINT64_C(0x589965cc75374cc3)*(i+1));}
        catch(...){errors[i]=std::current_exception();}
    }
    for(auto& e:errors)if(e)std::rethrow_exception(e);
    Output out;
    auto& a=out.stats;
    auto& f=out.series["pdf"];
    f.assign(xs.n,0.);
    auto& mean=out.series["mean_ev"];
    mean.assign(spec.frames,0.);
    int live=0;
    double start_count=0,end_count=0,sum_z=0,exposure=0;
    for(const auto& b:trials){
        double M=b.values.at("final_population");
        start_count+=b.values.at("initial_population");end_count+=M;
        if(M){
            ++live;
            sum_z+=M*b.values.at("bulk_velocity");
        }else{
            out.series["extinction_time_s"].push_back(b.extinct_at);
            if(!b.values.at("initial_population"))++a["burn_extinctions"];
        }
        exposure+=b.exposure;
        a["ions"]+=b.births;a["attachments"]+=b.deaths;
        if constexpr(SwarmCase<Table>::general){
            out.series["initial_counts"].push_back(b.values.at("initial_population"));
            out.series["final_counts"].push_back(M);
            out.series["ion_counts"].push_back(b.births);
            out.series["attachment_counts"].push_back(b.deaths);
            out.series["exposure_s"].push_back(b.exposure);
            if(M)out.series["survivor_growth_m3s"].push_back(b.values.at("moment_growth_m3s"));
        }
        a["candidates"]+=b.attempts;
        a["collisions"]+=b.ncoll;
        a["maximum_ev"]=std::max(a["maximum_ev"],b.max_energy);
        a["energy_error_max"]=std::max(a["energy_error_max"],get(b.values,"energy_error"));
        a["total_attachment_eV"]+=b.attached;a["total_cloning_eV"]+=b.cloned;
    }
    a["extinctions"]=count-live;
    a["surviving_batches"]=live;
    a["initial_total"]=start_count;a["final_total"]=end_count;
    a["growth_estimable"]=live!=0;
    a["transport_conditional"]=live<count;
    // Time-averaged shapes and drift are explicitly conditional. No
    // vanished batch is dropped from population or exposure estimates.
    if(live){
        for(const auto& b:trials)if(b.extinct_at<0.){
            for(const auto& [key,v]:b.values)a[key]+=v/live;
            for(int j=0;j<xs.n;++j)f[j]+=b.hist[j]/live;
            for(int j=0;j<spec.frames;++j)mean[j]+=b.history[j]/live;
        }
        auto first=std::find_if(trials.begin(),trials.end(),[](const auto& b){return b.extinct_at<0.;});
        for(const auto& [key,unused]:first->values){
            double s=0.;
            for(const auto& b:trials)if(b.extinct_at<0.)s+=sq(b.values.at(key)-a.at(key));
            if(live>1)a["se_"+key]=std::sqrt(s/(live*(live-1.)));
        }
        if(a["single_particle_frames"]>0.){
            for(std::string key:{"bulk_D_l_N","bulk_D_t_N","bulk_D_l_fit_N","flux_D_l_N","flux_D_t_N"}){
                a.erase(key);a.erase("se_"+key);
            }
        }
        if(spec.branching){
            double NT=spec.density*spec.frames*spec.dt;
            a["growth_m3s"]=std::log(end_count/start_count)/NT;
            a["pooled_bulk_velocity"]=sum_z/end_count;
            if(live>1){
                Vec growth,drift;
                for(auto& b:trials){
                    double M=b.values.at("final_population");
                    growth.push_back(std::log((end_count-M)/(start_count-b.values.at("initial_population")))/NT);
                    drift.push_back((sum_z-M*get(b.values,"bulk_velocity"))/(end_count-M));
                }
                auto se=[&](const Vec& v){
                    double mean=std::accumulate(v.begin(),v.end(),0.)/count;
                    double s=0.;
                    for(double x:v)s+=sq(x-mean);
                    return std::sqrt(s*(count-1)/count);
                };
                a["se_growth_m3s"]=se(growth);
                a["se_pooled_bulk_velocity"]=se(drift);
            }
        }
    }else{
        out.series.erase("pdf");out.series.erase("mean_ev");
    }
    if(spec.branching && exposure>0.)
        a["pooled_count_growth_m3s"]=(a["ions"]-a["attachments"])/(spec.density*exposure);
    a["seconds"]=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    return out;
}
Output swarm_mc(const Values& p,const GasTable& t,const Vec& n,const Vec& u,const Vec& f){
    return simulate_batches(p,t,n,u,f);
}
Output swarm_mc(const Values& p,const ETable& t,const Vec& n,const Vec& u,const Vec& f){
    return simulate_batches(p,t,n,u,f);
}
} // namespace ef::kinetic
