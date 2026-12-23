#include "block.hpp"
#include "residual.hpp"
#include "moment_cache.hpp"
#include "harmonics.hpp"
#include "mechanism.hpp"
#include "triplet.hpp"
#include "mixture.hpp"
#include "vibration.hpp"
#include "vibration_v4_cell.hpp"
#include "bias.hpp"
#include "spacecharge.hpp"
#include "arn_ions.hpp"
#include "submesh.hpp"
#include <chrono>
#include <map>
#include <deque>
#include <omp.h>
#include <utility>

namespace ef {
constexpr double electron_floor=.06;
inline double admissible_Te(double t){return std::clamp(t,electron_floor,24.);}
namespace {
double sum(const Vec&x){return std::accumulate(x.begin(),x.end(),0.);}
double maximum(const Vec&x){return *std::max_element(x.begin(),x.end());}
double minimum(const Vec&x){return *std::min_element(x.begin(),x.end());}
constexpr auto& ions=ion_names;
double thermal(double T,double mass){return std::sqrt(kb*T/(2*pi*mass));}
// Sum incident neutral fluxes, including excited states of each species.
double wall_heat(double T,double ar,double n2,double n){
    return 2*kb*(ar*thermal(T,masses[0])+n2*thermal(T,masses[1])+n*thermal(T,masses[2]));
}
struct Coeff {
    double ion[3]{},loss[3]{},mt[3]{},elastic[3]{};
    double vibr=0.,super=0.,rot=0.,cold=0.,cold_rot=0.;
    double meta=0,diss=0,di=0,exc_A=0,exc_B=0,exc_C=0,step=0,ac=0,inertia=0,muN=0,DN=0,field=0,ei=0;
    // Phase 2A/2B rate-only product moments (no energy: the parent cost is
    // in loss[]) and native stepwise ionization of the resolved states.
    double res4=0,res2=0,n2d=0,n2p=0,n2ap=0,diss_2d=0,step4=0,step2=0,step_n2d=0,step_n2p=0;
};
// Stepwise ionization of resolved excited states [m^3/s], Te in eV.
// Ar(1s4,1s2): the rx_Ar_step prefactor and Te^0.67 law of Ar_meta with the
// state ionization energies 15.76-11.62=4.14 and 15.76-11.83=3.93 eV.
// N(2D,2P): Kimura & Kasugai (2010) Table III fits (default),
//   k43 N(2D)+e->N+ +2e = 1.7e-14 Te^0.5  exp(-13.07/Te),
//   k44 N(2P)+e->N+ +2e = 9.4e-15 Te^0.67 exp(-11.25/Te),
// times the hidden scale rx_N_step_scale (default 1, 0 disables). The fitted
// activation energies are not the energy given up by the electron: each
// event costs the physical threshold E=14.53-2.38=12.15 and 14.53-3.58=10.96
// eV (step_ev_n2d/n2p), which must match electron_loss/account. A
// non-negative legacy rx_N_step=A selects the former shared estimate
// A Te^0.5 exp(-E/Te) (Thorsteinsson & Gudmundsson 2009) with the same E.
constexpr double step_ev_res4=4.14,step_ev_res2=3.93,step_ev_n2d=12.15,step_ev_n2p=10.96;
constexpr double kimura_k43=1.7e-14,kimura_e43=13.07,kimura_k44=9.4e-15,kimura_e44=11.25;
void excited_steps(Coeff& c,double t,bool ar,bool nitrogen,double prefactor,double n_prefactor,double n_scale){
    if(ar){
        double a=prefactor*std::pow(t,.67);
        c.step4=a*std::exp(-step_ev_res4/t);c.step2=a*std::exp(-step_ev_res2/t);
    }
    if(nitrogen){
        if(n_prefactor>=0.){
            double b=n_prefactor*std::sqrt(t);
            c.step_n2d=b*std::exp(-step_ev_n2d/t);c.step_n2p=b*std::exp(-step_ev_n2p/t);
        }else{
            c.step_n2d=n_scale*kimura_k43*std::sqrt(t)*std::exp(-kimura_e43/t);
            c.step_n2p=n_scale*kimura_k44*std::pow(t,.67)*std::exp(-kimura_e44/t);
        }
    }
}
// Escape factor of a Doppler resonance line at line-centre optical depth tau.
// mode 0 continuous interpolation, 1 optically thin, 2 Holstein asymptote.
double escape_factor(double tau,int mode){
    if(mode==1)return 1.;
    if(mode==2)return std::min(1.,1.60/(std::max(tau,1.e-12)*std::sqrt(pi*std::log(std::max(tau,1.0001)))));
    return 1./(1.+tau*std::sqrt(pi*std::log(1.+tau))/1.60);
}
struct Rates{
    const Vec &T;
    Vec X={0.},gasT,fractions,dissociation,Ev;
    bool local=false;
    std::vector<Coeff> table;
    std::map<std::string,std::pair<int,const Vec*>> ledger;
    Rates(const Fields&data,const Values& p):T(data.at("temperature")){
        if(data.contains("ionization_grid"))X=data.at("ionization_grid");
        size_t rows=T.size()*X.size();
        if(data.contains("vibration_energy_grid")){
            Ev=data.at("vibration_energy_grid");
            require(Ev.size()>=2 && Ev.size()<=24 && std::is_sorted(Ev.begin(),Ev.end()),"Invalid vibration axis");
            rows*=Ev.size();
        }
        local=data.contains("tg_grid");
        if(local){
            gasT=data.at("tg_grid");fractions=data.at("fraction_grid");dissociation=data.at("dissociation_grid");
            for(const auto *a:{&gasT,&fractions,&dissociation}){
                require(!a->empty() && a->size()<=10 && std::is_sorted(a->begin(),a->end()),"Invalid gas table axis");
                rows*=a->size();
            }
        }
        require(T.size()>1 && T[0]>0 && std::is_sorted(T.begin(),T.end()),"Invalid temperature grid");
        require(!X.empty() && X.front()==0 && std::is_sorted(X.begin(),X.end()),"Invalid ionization grid");
        for(const auto &[name,v]:data)
            if(!name.starts_with("rx_") && name!="temperature" && name!="ionization_grid" &&
               name!="vibration_energy_grid" && name!="tg_grid" && name!="fraction_grid" && name!="dissociation_grid")
                require(v.size()==rows,"Inconsistent rate lengths");
        for(const auto& [key,rate]:data)if(key.ends_with("_loss")){
            int s=0;
            for(std::string gas:{"Ar_","N2_","N_"}){
                if(key.starts_with(gas) && key!=gas+"loss")ledger[key.substr(0,key.size()-5)]={s,&rate};
                ++s;
            }
        }
        bool ar_two_state=get(p,"ar_res_two_state")!=0.,n_resolved=get(p,"n_exc_resolved")!=0.;
        for(size_t i=0;i<rows;++i){
            Coeff c;
            auto f=[&](const std::string&name){auto it=data.find(name);return it==data.end()?0.:it->second[i];};
            int j=0;
            for(std::string gas:{"Ar","N2","N"}){
                c.ion[j]=f(gas+"_ion");c.loss[j]=f(gas+"_loss");
                c.mt[j]=f(gas+"_mt");c.elastic[j]=f(gas+"_elastic");++j;
            }
            c.vibr=f("N2_vibration_loss");c.super=f("N2_superelastic_loss");
            c.rot=f("N2_rotation_loss");c.cold=f("cold_extension");c.cold_rot=c.cold*c.rot;
            c.meta=f("Ar_meta");c.diss=f("N2_diss");c.di=f("N2_di");c.exc_A=f("N2_A");
            c.exc_B=f("N2_B");c.exc_C=f("N2_C");
            double t=T[i%T.size()];
            c.step=get(p,"rx_Ar_step",6.80e-15)*std::pow(t,.67)*std::exp(-4.20/t);
            if(ar_two_state || n_resolved){
                c.res4=f("Ar_res4");c.res2=f("Ar_res2");
                c.n2d=f("N_2D");c.n2p=f("N_2P");c.n2ap=f("N2_ap");c.diss_2d=f("N2_diss_2D");
                excited_steps(c,t,ar_two_state,n_resolved,get(p,"rx_Ar_step",6.80e-15),get(p,"rx_N_step",-1.),
                              get(p,"rx_N_step_scale",1.));
            }
            c.ac=f("ac_collision_N");c.inertia=f("ac_inertia");
            c.muN=f("mobility_N");c.DN=f("diffusion_N");
            c.field=f("field_td");c.ei=f("ei_momentum_N");
            table.push_back(c);
        }
    }
    static Coeff blend(const Coeff&a,const Coeff&b,double s){
        auto mix=[s](double l,double r){return l+s*(r-l);};
        Coeff c;
        for(int k=0;k<3;++k){
            c.ion[k]=mix(a.ion[k],b.ion[k]);c.loss[k]=mix(a.loss[k],b.loss[k]);
            c.mt[k]=mix(a.mt[k],b.mt[k]);c.elastic[k]=mix(a.elastic[k],b.elastic[k]);
        }
        c.vibr=mix(a.vibr,b.vibr);c.super=mix(a.super,b.super);c.rot=mix(a.rot,b.rot);c.cold=mix(a.cold,b.cold);
        c.cold_rot=mix(a.cold_rot,b.cold_rot);
        c.meta=mix(a.meta,b.meta);c.diss=mix(a.diss,b.diss);c.di=mix(a.di,b.di);
        c.exc_B=mix(a.exc_B,b.exc_B);c.exc_C=mix(a.exc_C,b.exc_C);
        c.step=mix(a.step,b.step);c.exc_A=mix(a.exc_A,b.exc_A);
        c.ac=mix(a.ac,b.ac);c.inertia=mix(a.inertia,b.inertia);
        c.muN=mix(a.muN,b.muN);c.DN=mix(a.DN,b.DN);
        c.field=mix(a.field,b.field);c.ei=mix(a.ei,b.ei);
        c.res4=mix(a.res4,b.res4);c.res2=mix(a.res2,b.res2);
        c.n2d=mix(a.n2d,b.n2d);c.n2p=mix(a.n2p,b.n2p);c.n2ap=mix(a.n2ap,b.n2ap);c.diss_2d=mix(a.diss_2d,b.diss_2d);
        c.step4=mix(a.step4,b.step4);c.step2=mix(a.step2,b.step2);
        c.step_n2d=mix(a.step_n2d,b.step_n2d);c.step_n2p=mix(a.step_n2p,b.step_n2p);
        return c;
    }
    struct Stencil {
        int n=1;
        std::array<int,32> row{};
        std::array<double,32> weight={1.};
        bool outside=false;
        void expand(const Vec& axis,double value){
            if(axis.empty())return;
            outside|=value<axis.front()-1.e-10 || value>axis.back()+1.e-10;
            if(axis.size()==1)return;
            int last=(int)axis.size()-1;
            int j=std::clamp(int(std::upper_bound(axis.begin(),axis.end(),value)-axis.begin()),1,last);
            double t=std::clamp((value-axis[j-1])/(axis[j]-axis[j-1]),0.,1.);
            int size=n;
            for(int i=0;i<size;++i){
                row[i]=row[i]*(int)axis.size()+j-1;
                if(t>=1.)++row[i];
                else if(t>0.){
                    row[n]=row[i]+1;weight[n++]=weight[i]*t;
                    weight[i]*=1-t;
                }
            }
        }
    };
    Stencil stencil(double ar,double n2,double n,double Tg,double x,double ev)const{
        Stencil z;
        double nit=n2+.5*n;
        z.expand(gasT,Tg);
        z.expand(fractions,nit/std::max(1.,ar+nit));
        z.expand(dissociation,.5*n/std::max(1.,nit));
        z.expand(Ev,ev);
        if(X.size()>1)z.expand(X,x);
        return z;
    }
    Coeff operator()(double t,const Stencil& s) const{
        if(t<T.front())t=T.front();
        if(t>T.back())t=T.back();
        size_t j=std::min(T.size()-1,size_t(std::upper_bound(T.begin(),T.end(),t)-T.begin()));
        double a=(t-T[j-1])/(T[j]-T[j-1]);
        auto row=[&](int k){
            size_t b=s.row[k]*T.size()+j;
            return blend(table[b-1],table[b],a);
        };
        Coeff v=row(0);
        double cumulative=s.weight[0];
        for(int k=1;k<s.n;++k){
            cumulative+=s.weight[k];
            v=blend(v,row(k),s.weight[k]/cumulative);
        }
        return v;
    }
};
struct State {
    int n;
    IonVecs ni;
    Vec Te,Tg,N,ArM,N2A,electron,phi,mix,ev,ev_hi;
    std::vector<Vec> aux;
    const Mechanism& rx;
    State(int n,const Values&p,const Fields&init,const Mechanism& network):n(n),Te(n,get(p,"te_initial")),Tg(n,get(p,"gas_temperature")),
        N(n),ArM(n),N2A(n),aux(network.tracers.size(),Vec(n)),rx(network){
        double frac=get(p,"fraction_n2"),seed=get(p,"ne_initial");
        // Phase 4: optional N4+ (slot 3) and N3+ (slot 4) start empty.
        ni.resize(ion_metadata(p).size());
        ni[0].assign(n,seed*(1-frac));ni[1].assign(n,seed*frac);ni[2].assign(n,0.);
        for(size_t k=3;k<ni.size();++k)ni[k].assign(n,0.);
        auto read=[&](const std::string &key,Vec&x){
            if(!init.contains(key))return;
            const auto& val=init.at(key);require((int)val.size()==n && minimum(val)>=0 && std::isfinite(maximum(val)),"Invalid checkpoint");
            x=val;
        };
        for(int k=0;k<(int)ni.size();++k)read(ions[k],ni[k]);
        if(get(p,"space_charge") && init.contains("electron")){
            read("electron",electron);
            require(minimum(electron)>0,"Nonpositive checkpoint electron density");
            phi=init.at("phi_bulk");
            require((int)phi.size()==n,"Invalid bulk potential");
        }
        for(size_t i=0;i<aux.size();++i)read(rx.tracers[i].name,aux[i]);
        if(get(p,"vibration")){
            ev.assign(n,.025);
            read("vibration_energy",ev);
        }
        if(get(p,"reactive_mixture")){
            mix.assign(n,frac);
            read("N2_equivalent",mix);
            require(maximum(mix)<=1.,"Invalid nitrogen feed fraction");
        }
        read("Te",Te);read("Tg",Tg);read("N",N);read("Ar_meta",ArM);read("N2_A",N2A);
        for(double& t:Te)t=admissible_Te(t);
        if(get(p,"two_moment_vdf")){
            ev_hi.resize(n);
            for(int i=0;i<n;++i){
                auto b=Vibrations::thermal_v4(Tg[i]);
                if(!init.contains("vibration_energy"))ev[i]=b.lo;
                ev_hi[i]=b.hi;
            }
            read("vibration_energy_hi",ev_hi);
            for(int i=0;i<n;++i)require(ev[i]/Vibrations::morse(7)+ev_hi[i]/Vibrations::morse(45)<=1.,
                                         "Unrealizable V4 checkpoint");
        }
        require(minimum(Te)>.01 && minimum(Tg)>1,"Checkpoint temperatures must be positive");
    }
    std::vector<Vec*> parts(){
        std::vector<Vec*> a{&ni[0],&ni[1],&ni[2]};
        for(size_t k=3;k<ni.size();++k)a.push_back(&ni[k]);
        for(Vec* x:{&Te,&Tg,&N,&ArM,&N2A})a.push_back(x);
        if(!electron.empty()){a.push_back(&electron);a.push_back(&phi);}
        if(!mix.empty())a.push_back(&mix);
        if(!ev.empty())a.push_back(&ev);
        if(!ev_hi.empty())a.push_back(&ev_hi);
        for(auto& x:aux)a.push_back(&x);
        return a;
    }
    Vec packed(){
        Vec out;out.reserve(8*n);
        for(auto f:parts())out.insert(out.end(),f->begin(),f->end());
        return out;
    }
    Fields fields()const{
        Fields out={{"Te",Te},{"Tg",Tg},{"N",N},{"Ar_meta",ArM},{"N2_A",N2A},
            {ions[0],ni[0]},{ions[1],ni[1]},{ions[2],ni[2]}};
        for(size_t k=3;k<ni.size();++k)out[ions[k]]=ni[k];
        for(size_t i=0;i<aux.size();++i)out[rx.tracers[i].name]=aux[i];
        if(!ev.empty())out["vibration_energy"]=ev;
        if(!ev_hi.empty())out["vibration_energy_hi"]=ev_hi;
        if(!mix.empty())out["N2_equivalent"]=mix;
        if(!electron.empty()){out["electron"]=electron;out["phi_bulk"]=phi;}
        return out;
    }
};
// Type-II Anderson mixing on physically scaled updates. Limit extrapolation
// of trace populations and suppress it entirely when residuals grow rapidly.
struct Anderson {
    struct Step {Vec y,f;};
    std::deque<Step> history;
    double last=1e90;
    int calls=0,resets=0,rejected=0;
    void reset(){
        if(!history.empty())++resets;
        history.clear();
        last=1e90;
    }
    int dropped=0,rejected_norm=0,rejected_rank=0,norm_retries=0;
    // Newest-first normalized MGS with reorthogonalization. Retain a prefix
    // of the independent columns when the unscaled coefficients grow too large.
    bool filtered_qr(std::vector<Vec>& delta,const Vec& f,Vec& b,Int& skip){
        int m=(int)delta.size(),N=(int)f.size();
        Vec R(m*m),rhs(m),norm(m);
        Int active;
        for(int j=m-1;j>=0;--j){
            auto& col=delta[j];
            double length=std::sqrt(dot(col,col));
            if(!(length>1.e-14 && std::isfinite(length))){skip[j]=1;continue;}
            for(double& x:col)x/=length;
            int k=(int)active.size();
            for(int pass=0;pass<2;++pass)for(int i=0;i<k;++i){
                const auto& q=delta[active[i]];
                double r=dot(q,col);
                R[i*m+k]+=r;
                for(int l=0;l<N;++l)col[l]-=r*q[l];
            }
            double d=std::sqrt(dot(col,col));
            if(!(d>.01)){
                for(int i=0;i<k;++i)R[i*m+k]=0.;
                skip[j]=1;continue;
            }
            for(double& x:col)x/=d;
            R[k*m+k]=d;
            norm[k]=length;
            rhs[k]=dot(col,f);
            active.push_back(j);
        }
        if(active.empty()){++rejected_rank;return false;}
        while(!active.empty()){
            Vec c=rhs;
            for(int i=(int)active.size()-1;i>=0;--i){
                for(int j=i+1;j<(int)active.size();++j)c[i]-=R[i*m+j]*c[j];
                c[i]/=R[i*m+i];
                b[active[i]]=c[i]/norm[i];
            }
            if(dot(b,b)<80.)return true;
            int j=active.back();
            b[j]=0.;skip[j]=1;active.pop_back();
            ++norm_retries;
        }
        ++rejected_norm;
        return false;
    }
    void mix(State &u,const Vec&x,double err,int depth,bool qr=false,
             const std::vector<Vec*>& profiles={},double beta=1.){
        ++calls;
        if(err>last)beta=1.;
        if(err>last*2.5 || err>2.)reset();
        last=err;
        if(!depth || err>2.)return;
        auto y=u.packed();
        // The periodic sheath profiles are part of the fixed point, too.
        // Leaving them one Picard step behind invalidates extrapolated fields.
        int fields=(int)y.size();
        for(auto profile:profiles)y.insert(y.end(),profile->begin(),profile->end());
        if(x.size()!=y.size() || (!history.empty() && history.back().y.size()!=y.size())){reset();return;}
        int m=(int)history.size();
        int n=u.n, N=(int)x.size();
        Vec f(N);
        for(int i=0;i<N;++i)f[i]=y[i]-x[i];
        history.push_back({y,f});
        if(!m)return;
        auto parts=u.parts();
        Vec scale(N);
        for(int i=0;i<fields;i+=n){
            double peak=*std::max_element(y.begin()+i,y.begin()+i+n);
            for(int k=0;k<n;++k)scale[i+k]=parts[i/n]==&u.phi?.1:1./std::max(1e-10,y[i+k]+.05*peak);
        }
        int offset=fields;
        for(auto profile:profiles){
            double w=std::sqrt(double(n)/profile->size())/profile->back();
            for(size_t j=0;j<profile->size();++j)scale[offset++]=w;
        }
        std::vector<Vec> delta(m,Vec(N));
        for(int j=0;j<m;++j)
            for(int k=0;k<N;++k)delta[j][k]=(history[j+1].f[k]-history[j].f[k])*scale[k];
        for(int k=0;k<N;++k)f[k]*=scale[k];
        Vec b(m);
        Int skip(m);
        bool accept;
        if(qr)accept=filtered_qr(delta,f,b,skip);
        else {
            Vec H(m*m);
            double trace=0;
            for(int j=0;j<m;++j){
                b[j]=dot(f,delta[j]);
                for(int k=0;k<=j;++k)H[j*m+k]=H[k*m+j]=dot(delta[j],delta[k]);
                trace+=H[j*m+j];
            }
            // Regularized small dense normal equations.
            for(int j=0;j<m;++j)H[j*m+j]+=1.e-7*trace+1.e-26;
            for(int j=0;j<m;++j){
                int pivot=j;
                for(int k=j+1;k<m;++k)
                    if(std::abs(H[k*m+j])>std::abs(H[pivot*m+j]))pivot=k;
                if(!std::isfinite(H[pivot*m+j]) || H[pivot*m+j]==0.){
                    ++rejected;++rejected_rank;
                    reset();
                    return;
                }
                if(pivot!=j){
                    for(int l=j;l<m;++l)std::swap(H[j*m+l],H[pivot*m+l]);
                    std::swap(b[j],b[pivot]);
                }
                for(int k=j+1;k<m;++k){
                    double r=H[k*m+j]/H[j*m+j];
                    for(int l=j+1;l<m;++l)H[k*m+l]-=r*H[j*m+l];
                    b[k]-=r*b[j];
                }
            }
            for(int j=m-1;j>=0;--j){
                for(int k=j+1;k<m;++k)b[j]-=H[j*m+k]*b[k];
                b[j]/=H[j*m+j];
            }
            accept=dot(b,b)<80.;
            if(!accept)++rejected_norm;
        }
        if(accept){
            for(int i=0;i<N;++i){
                double step=0;
                for(int j=0;j<m;++j)step-=b[j]*(history[j+1].y[i]-history[j].y[i]);
                // Damped Anderson: only extend the component orthogonal to the
                // retained secants. Preserve Picard damping on residual growth.
                if(beta!=1. && i<fields){
                    double correction=history.back().f[i];
                    for(int j=0;j<m;++j)correction-=b[j]*(history[j+1].f[i]-history[j].f[i]);
                    step+=(beta-1.)*correction;
                }
                if(i>=fields){
                    y[i]=std::clamp(y[i]+step,.35*y[i],2.5*y[i]);
                    continue;
                }
                double z=parts[i/n]==&u.phi?y[i]+std::clamp(step,-5.,5.):std::clamp(y[i]+step,.35*y[i],2.5*y[i]);
                if(parts[i/n]==&u.Te)z=admissible_Te(z);
                if(parts[i/n]==&u.Tg)z=std::clamp(z,100.,5000.);
                if(parts[i/n]==&u.ev && u.ev_hi.empty())z=std::clamp(z,0.,1.85);
                if(parts[i/n]==&u.mix)z=std::clamp(z,0.,1.);
                (*parts[i/n])[i%n]=z;
            }
            for(size_t j=0;j<u.ev_hi.size();++j){
                double f=u.ev[j]/Vibrations::morse(7)+u.ev_hi[j]/Vibrations::morse(45);
                if(f>1.){u.ev[j]*=.999999999999/f;u.ev_hi[j]*=.999999999999/f;}
            }
            offset=fields;
            for(auto profile:profiles){
                std::copy_n(y.begin()+offset,profile->size(),profile->begin());
                std::sort(profile->begin(),profile->end());
                offset+=(int)profile->size();
            }
        }else ++rejected;
        // Remove the older endpoint after using the original secant pairs.
        for(int j=m-1;j>=0;--j)if(skip[j]){
            history.erase(history.begin()+j);
            ++dropped;
        }
        if((int)history.size()>depth)history.pop_front();
    }
};
// Exceptions may not escape an OpenMP region. Each job has its own result
// and exception slot, read in deterministic order after the implicit barrier.
template<class F> void parallel_jobs(int count,int workers,F run){
    if(workers<=1){
        for(int i=0;i<count;++i)run(i,0);
        return;
    }
    std::vector<std::exception_ptr> errors(count);
    #pragma omp parallel for schedule(static,1) num_threads(workers)
    for(int i=0;i<count;++i){
        try{run(i,omp_get_thread_num());}
        catch(...){errors[i]=std::current_exception();}
    }
    for(auto& e:errors)if(e)std::rethrow_exception(e);
}

struct TransportWork {
    Operator op;
    Vec D,sink,source;
    explicit TransportWork(const Gas& g):op(g),D(g.n),sink(g.n),source(g.n){}
};

struct Plasma {
    const Mesh&m;
    const Values&p;
    const Media &mat;
    Gas g;int n;
    std::unique_ptr<Pattern> pattern;
    std::unique_ptr<Wave> wave;
    std::unique_ptr<NestedTM> nested;
    std::unique_ptr<ChargeSolve> charge;
    std::unique_ptr<BiasField> bias;
    std::vector<std::unique_ptr<BiasField>> bias_extra;
    std::vector<std::unique_ptr<TransportWork>> neutral_extra;
    TransportWork primary;
    Operator& op=primary.op;
    Vec &D=primary.D,&sink=primary.sink,&source=primary.source;
    int rf_workers=1,neutral_workers=1;
    Rates rates;
    // A folded swarm curve can put two temperatures closer than the
    // finite-difference stencil. Keep the original table and its slopes.
    static constexpr double energy_difference=.002;
    static constexpr int energy_steps=14, startup_steps=32;
    std::vector<std::pair<double,double>> narrow_intervals;
    Mechanism rx;
    State u;
    Mixture gas_mix;
    Vibrations vib;
    struct Factor {
        double Ar=1,N2=1,N=1,di=1,diss=1,meta=1,n2A=1,loss=1;
    };
    std::vector<Factor> kine;
    Rates::Stencil standard;
    std::vector<Rates::Stencil> stencils;
    moment::Provider* provider=nullptr;
    moment::View view;
    std::vector<Vec> requests;
    std::vector<moment::Position> positions;
    Vec frozen_T;
    std::vector<Coeff> frozen_coeff;
    struct alignas(64) Counts {size_t calls=0; double seconds=0.;};
    mutable std::vector<Counts> lookups;
    struct Layout {
        Int fields;
        std::map<std::string,int> columns;
        std::array<std::vector<std::pair<std::string,int>>,3> costs;
        // Optional Phase 2A/2B rate-only columns, -1 when absent.
        std::array<int,6> excited{-1,-1,-1,-1,-1,-1};
        void init(const moment::FrozenRateView& v){
            columns=v.columns;
            int e=0;
            for(auto k:{"Ar_res4","Ar_res2","N_2D","N_2P","N2_ap","N2_diss_2D"}){
                auto it=v.columns.find(k);
                excited[e++]=it==v.columns.end()?-1:it->second;
            }
            for(auto k:{"Ar_ion","N2_ion","N_ion","Ar_mt","N2_mt","N_mt","Ar_elastic","N2_elastic","N_elastic",
                      "N2_vibration_loss","N2_superelastic_loss","N2_rotation_loss","Ar_meta","N2_diss","N2_di",
                      "N2_A","N2_B","N2_C","ac_collision_N","ac_inertia","mobility_N","diffusion_N","field_td","ei_momentum_N"}){
                auto it=v.columns.find(k);
                if(it==v.columns.end())require(std::string(k)=="N2_superelastic_loss","Missing cache column "+std::string(k));
                fields.push_back(it==v.columns.end()?-1:it->second);
            }
            for(auto& [k,i]:v.columns)if(k.ends_with("_loss")){
                int j=0;
                for(std::string gas:{"Ar_","N2_","N_"}){
                    if(k.starts_with(gas) && k!=gas+"loss")costs[j].emplace_back(k.substr(0,k.size()-5),i);
                    ++j;
                }
            }
        }
    } layout;
    void publish(){
        positions.clear();
        view.reset();
        view=provider->prepare(requests);
        require(view && view->branch==0,"Invalid or ambiguous rate view");
        if(layout.fields.empty())layout.init(*view);
        else require(view->columns==layout.columns,"Changed rate layout");
        for(auto& row:requests)positions.push_back(view->locate(std::span(row).first(5)));
        // Materialize repeated base-state queries outside Newton. The
        // evaluation path itself has no last-query cache.
        frozen_T=u.Te;
        frozen_coeff.resize(n);
        for(int i=0;i<n;++i)frozen_coeff[i]=cached(i,frozen_T[i]);
    }
    Coeff cached(int i,double t)const{
        Stopwatch timer;
        moment::Sample y(positions[i],t);
        auto col=[&](int j){
            int k=layout.fields[j];
            return k<0?0.:y.get(k,false,!view->linear[k]);
        };
        Coeff c;
        for(int s=0;s<3;++s){
            c.ion[s]=col(s);c.mt[s]=col(3+s);c.elastic[s]=col(6+s);
            for(auto& item:layout.costs[s])c.loss[s]+=y.get(item.second);
        }
        c.vibr=col(9);c.super=col(10);c.rot=col(11);c.meta=col(12);c.diss=col(13);c.di=col(14);
        c.exc_A=col(15);c.exc_B=col(16);c.exc_C=col(17);
        // The fluid closure interpolates the real and reactive parts
        // of the inverse complex mobility (collision rate and inertia).
        c.ac=col(18);c.inertia=col(19);
        c.muN=col(20);c.DN=col(21);c.field=col(22);c.ei=col(23);
        c.step=get(p,"rx_Ar_step",6.8e-15)*std::pow(t,.67)*std::exp(-4.20/t);
        if(ar_two_state || n_resolved){
            auto opt=[&](int e){int k=layout.excited[e];return k<0?0.:y.get(k,false,!view->linear[k]);};
            c.res4=opt(0);c.res2=opt(1);c.n2d=opt(2);c.n2p=opt(3);c.n2ap=opt(4);c.diss_2d=opt(5);
            excited_steps(c,t,ar_two_state,n_resolved,get(p,"rx_Ar_step",6.8e-15),get(p,"rx_N_step",-1.),
                          get(p,"rx_N_step_scale",1.));
        }
        auto& count=lookups[omp_get_thread_num()];
        ++count.calls;count.seconds+=timer.lap();
        return c;
    }
    Coeff local_rates(int i,double t) const{
        if(provider){
            if(t==frozen_T[i]){
                ++lookups[omp_get_thread_num()].calls;
                return frozen_coeff[i];
            }
            return cached(i,t);
        }
        auto k=rates(t,stencils.empty()?standard:stencils[i]);
        if(!kine.empty()){
            const auto& a=kine[i];
            k.ion[0]*=a.Ar;k.ion[1]*=a.N2;k.ion[2]*=a.N;
            k.di*=a.di;k.diss*=a.diss;k.meta*=a.meta;k.exc_A*=a.n2A;
            for(auto& energy:k.loss)energy*=a.loss;
            // Inelastic thresholds impose a lower bound even if the
            // statistical correction differs between channels.
            k.loss[0]=std::max(k.loss[0],15.76*k.ion[0]+11.55*k.meta);
            k.loss[1]=std::max(k.loss[1],15.57*k.ion[1]+24.23*k.di+9.75*k.diss+6.17*k.exc_A);
            k.loss[2]=std::max(k.loss[2],14.53*k.ion[2]);
        }
        return k;
    }
    Vec ne,nu,Ar,N2,neutral,Q,Qrf,Qi,loss,bohm,drift,ac_loss,ac_mass;
    IonVecs surface;
    Vec enthalpy,electric_work,ion_work;
    int mode;
    double fraction,pressure,Tin,emit,flow,per_area,ac_freq,cex,exchange,recomb_rate;
    double r25_rate,r26_rate,r27_rate,k_rc,k_rh,k_hc,k_ch_eff,k_hc_ar,beta_f,beta_e_offset;
    bool two_group,coupled=false;
    // Phase 2A/2B resolved excited states. Indices into rx.tracers (heavy
    // index j=3+idx); N2_B and N2_C keep j=3 and j=4.
    int idx_res4=-1,idx_res2=-1,idx_n2d=-1,idx_n2p=-1,idx_n2ap=-1,trapping=0;
    bool ar_two_state=false,n_resolved=false,n_wall_return=true;
    double L_eff=0.;
    // Phase 2A coupled neutral solve of (Ar_meta, Ar_res4, Ar_res2), block
    // slots 0..2. Every mass-action event with exactly one block reactant
    // that produces another block species (the Ar_res*_mix_up/down electron
    // mixing) is moved from the frozen explicit production into the 3x3
    // nodal block, so the stiff mixing (~30x faster than trapped decay at
    // 200 mTorr) is implicit. Same discrete equations and fixed point.
    // Hidden knob ar_res_coupled=0 restores the uncoupled parallel update.
    struct ArLink {int from,to,event;double nu;};
    bool ar_coupled=false;
    std::vector<ArLink> ar_links;
    std::array<std::array<Vec,3>,3> ar_cross; // [to][from] events/s per 'from' particle
    std::array<std::unique_ptr<TransportWork>,3> ar_work;
    std::unique_ptr<Blocks<3>> ar_system;
    double ar_dt=0.;
    TripletRates triplet;
    std::array<std::unique_ptr<TransportWork>,3> triplet_work;
    std::unique_ptr<Blocks<3>> triplet_system;
    double triplet_inv_dt=0.,triplet_previous=INFINITY;
    int triplet_swings=0,triplet_damped=0;
    // Fresh N(2D), N(2P) densities for the serial Gauss-Seidel N solve in
    // iterate(); null (frozen u.aux) everywhere else, including OpenMP jobs.
    std::array<const Vec*,2> excited_fresh{nullptr,nullptr};
    const Vec* N_fresh=nullptr;
    struct FreshGuard {
        Plasma& a;
        ~FreshGuard(){a.excited_fresh={nullptr,nullptr};a.N_fresh=nullptr;}
    };
    Vec freq_10,freq_12,freq_21,hot,reverse,Da_h;
    // Phase 4 general positive ions: cluster 0 off (Ar+, N2+, N+), 1 adds
    // N4+ (slot 3), 2 adds N4+ and N3+ (slot 4). Slots >= 3 have no
    // Mechanism ids: never index Mechanism::ArIon+j for j >= 3 (ArMeta).
    int cluster=0,n_ions=3;
    double xi_ar=.3,b4=.5;
    bool thorsteinsson=false;
    std::vector<IonMeta> ion_meta;
    // Per node: M=N2+xi_Ar Ar, k3*M (1/s per N2 molecule and N2+), breakup
    // kb*M, R28 k28*N, R23 k23*N2(A), R24 k24*N, R52 k52*N*M (1/s per
    // parent ion) and the associative ionization rate R_ai (m^-3 s^-1).
    Vec third,k3m,breakup,r28f,r23f,r24f,r52f,ai_rate;
    std::vector<std::unique_ptr<TransportWork>> ion_ops;
    std::unique_ptr<Blocks<4>> ion_system4;
    std::unique_ptr<Blocks<5>> ion_system5;
    std::unique_ptr<Blocks<8>> ion_system8;
    std::unique_ptr<ArNIonKinetics> arn;
    static constexpr double k28=1.0e-17,k23=5.5e-17,k24=6.6e-17,k_c41=1.0e-17,k_c42=5.0e-17;
    static double alpha4(double T){return 2.0e-12*std::sqrt(.025852/T);}
    static double alpha3(double T){return 2.0e-13*std::sqrt(.025852/T);}
    double n3(int i)const{return n_ions>4?u.ni[4][i]:0.;}
    // Cluster dissociative recombination frequency per electron (1/s).
    double cluster_recombination(int i,double T)const{
        double rate=cluster?alpha4(T)*u.ni[3][i]+alpha3(T)*n3(i):0.;
        return arn?rate+arn->removal(i,T,u.ni):rate;
    }
    RFState rf;
    bool full_rf=true,rf_reused=false,energy_inexact=false,vibration_inexact=false,strict_inner=false;
    double transport_tol=transport_goal;
    Vec wafer_history,ground_history,heat_shape;
    // Physical envelope time is independent of nonlinear relaxation,
    // Anderson history and pseudo-time damping in local block solves.
    std::unique_ptr<State> prior_step;
    Vec prior_ne,prior_n2;
    double inv_step=0.;
    double stored_energy(int i,double T)const{
        return 1.5*g.vol[i]*inv_step*(ne[i]*T-prior_ne[i]*prior_step->Te[i]);
    }
    Output result;
    Values v;
    Plasma(const Mesh&mesh,const Values&cfg,const Media&data,const Fields&coeff,const Fields&init,StageCache* cache=nullptr)
        :m(mesh),p(cfg),mat(data),g(m,cfg,get(cfg,"charge_stage_reuse")?cache:nullptr),n(g.n),primary(g),rates(coeff,p),rx(n,coeff,p),u(n,p,init,rx),gas_mix(g,p),vib(n,coeff,p),
         ne(n),nu(n),Ar(n),N2(n),neutral(n),Q(n),Qrf(n),Qi(n),loss(n),bohm(n),drift(n),ac_loss(n),ac_mass(n){
        mode=(int)get(p,"discharge");
        if(get(p,"pulse_dt")){
            require(mode==1 && get(p,"pulse_dt")>0 && std::isfinite(get(p,"pulse_dt")) &&
                    !get(p,"reactive_mixture") && !get(p,"ion_momentum"),
                    "Pulse steps require fixed reservoirs and drift-diffusion transport");
            inv_step=1./get(p,"pulse_dt");
            Fields old;
            for(const auto& [key,value]:init)if(key.starts_with("prior_"))old[key.substr(6)]=value;
            for(auto key:{"Te","Tg","N","Ar_meta","N2_A","Ar_plus","N2_plus","N_plus","ne","N2"})
                require(old.contains(key) && old.at(key).size()==size_t(n),"Missing previous pulse field");
            prior_step=std::make_unique<State>(n,p,old,rx);
            prior_ne=old.at("ne");
            prior_n2=old.at("N2");
            require(minimum(prior_ne)>0. && minimum(prior_n2)>=0.,"Invalid pulse inventories");
            require(!get(p,"space_charge") || (!u.electron.empty() && !prior_step->electron.empty()),
                    "Pulse step requires a Poisson initial condition");
            v["pulse_dt_s"]=get(p,"pulse_dt");
        }
        if(get(p,"nonlinear_heat_shape")){
            require(mode==1 && get(p,"wave_pressure")>0. && !get(p,"pressure_poles") &&
                    !get(p,"wave_refinements") && get(p,"power_reference")==2.,
                    "Invalid nonlinear heating carrier");
            heat_shape=init.at("nonlinear_heat_shape");
            require(heat_shape.size()==m.tri.size() || heat_shape.size()==m.tri.size()*quadrature.size(),
                    "Nonlinear heating mesh mismatch");
            for(double x:heat_shape)require(std::isfinite(x) && x>=0.,"Invalid nonlinear heating ratio");
        }
        if(mode==1 && get(p,"swp_recovery",1.) && !get(p,"fraction_n2")){
            for(size_t j=1;j<rates.T.size();++j){
                double lo=rates.T[j-1],hi=rates.T[j];
                if(hi>lo && hi-lo<2*energy_difference*hi)narrow_intervals.emplace_back(lo,hi);
            }
        }
        if(rates.local || rates.X.size()>1 || vib.active)stencils.resize(n);
        full_rf=get(p,"rf_harmonics",1)<=1 || !get(p,"bias_type") || mode==4 || init.contains("Te");
        if(init.contains("kin_loss")){
            kine.resize(n);
            auto read=[&](const char* key,double Factor::*field){
                if(!init.contains(key))return;
                auto& a=init.at(key);
                require(a.size()==kine.size(),"MCC rate correction on wrong mesh");
                for(int i=0;i<n;++i){
                    if(!(a[i]>0 && a[i]<=20))throw std::invalid_argument("Invalid kinetic correction");
                    kine[i].*field=a[i];
                }
            };
            read("kin_Ar_ion",&Factor::Ar);read("kin_N2_ion",&Factor::N2);read("kin_N_ion",&Factor::N);
            read("kin_N2_di",&Factor::di);read("kin_N2_diss",&Factor::diss);read("kin_Ar_meta",&Factor::meta);
            read("kin_N2_A",&Factor::n2A);read("kin_loss",&Factor::loss);
        }
        if(get(p,"rf_field") && mode!=4 && get(p,"bias_type")!=0)bias=std::make_unique<BiasField>(g);
        // Limit additional private matrices, transient solves and frontal
        // arenas together. The primary operators are required even at 1T.
        auto info=g.pattern.info();
        size_t entries=g.pattern.start.back()+g.pattern.addr.size()+get(info,"arena");
        size_t rf_bytes=sizeof(C)*(entries+8*n+m.tri.size());
        size_t neutral_bytes=sizeof(double)*(entries+22*n+2*g.links.size());
        size_t budget=256u<<20;
        int threads=omp_in_parallel()?1:std::min(omp_get_max_threads(),32);
        int orders=bias?int(get(p,"rf_harmonics",1)):1;
        // Reserve a second transport slot if both pools fit. Scale rf and neutral
        // worker pools with available CPU cores up to the job count.
        size_t reserve=threads>1 && budget>=neutral_bytes+rf_bytes?neutral_bytes:0;
        while(rf_workers<std::min({8,threads,orders}) && budget>=rf_bytes+reserve){
            ++rf_workers;budget-=rf_bytes;
        }
        while(neutral_workers<std::min(threads,8) && budget>=neutral_bytes){
            ++neutral_workers;budget-=neutral_bytes;
            neutral_extra.emplace_back(std::make_unique<TransportWork>(g));
        }
        g.pattern.extra_budget=budget;
        v["parallel_workspace_estimate"]=(256u<<20)-budget;
        v["neutral_workers"]=neutral_workers;
        if(!u.electron.empty())charge=std::make_unique<ChargeSolve>(g,p);
        if(cache){
            v["charge_pattern_reused"]=g.reused_pattern;
            if(charge && get(p,"charge_stage_reuse"))charge->restore(*cache,v);
            if(get(p,"fmg_transfer") && !cache->wafer.empty() && init.contains("Te")){
                wafer_history=cache->wafer;ground_history=cache->ground;
                rf.spectrum=cache->spectrum;
                if(!rf.spectrum.empty())rf.amp=rf.spectrum[0];
                v["rf_profile_transferred"]=1.;
            }
        }
        require(mode>=1 && mode<=4,"Unknown discharge");
        fraction=get(p,"fraction_n2");pressure=get(p,"pressure");Tin=get(p,"gas_temperature");
        emit=get(p,"secondary_emission");
        cex=get(p,"rx_Ar_charge",7.e-17);
        exchange=get(p,"rx_N_charge",1.e-16);
        r25_rate=get(p,"rx_R25",0.);
        r26_rate=get(p,"rx_R26",0.);
        r27_rate=get(p,"rx_R27",0.);
        two_group=get(p,"n2_plus_two_group",0.)!=0.;
        k_rc=get(p,"n2_plus_k_rc",9.2e-18);
        k_rh=get(p,"n2_plus_k_rh",3.83e-16);
        k_hc=get(p,"n2_plus_k_hc",5.2e-16);
        k_ch_eff=get(p,"n2_plus_k_ch_eff",4.15e-16);
        k_hc_ar=get(p,"n2_plus_k_hc_ar",0.);
        beta_f=get(p,"n2_plus_beta_f",.95);
        beta_e_offset=get(p,"n2_plus_beta_e_offset",0.);
        for(Vec* x:{&freq_10,&freq_12,&freq_21})x->resize(n);
        if(two_group)for(Vec* x:{&hot,&reverse,&Da_h})x->resize(n);
        recomb_rate=get(p,"rx_N2_recomb",1.e-13);
        for(size_t t=0;t<rx.tracers.size();++t){
            const auto& name=rx.tracers[t].name;
            int* slot=name=="Ar_res4"?&idx_res4:name=="Ar_res2"?&idx_res2:name=="N_2D"?&idx_n2d:
                      name=="N_2P"?&idx_n2p:name=="N2_ap"?&idx_n2ap:nullptr;
            if(slot)*slot=(int)t;
        }
        if(get(p,"triplet_coupled")){
            bool enabled=fraction>0 && triplet.configure(rx,n);
            v["triplet_coupled"]=enabled;
            if(enabled){
                for(auto& w:triplet_work)w=std::make_unique<TransportWork>(g);
                triplet_system=std::make_unique<Blocks<3>>(g.pattern);
            }
        }
        ar_two_state=get(p,"ar_res_two_state")!=0.;
        n_resolved=get(p,"n_exc_resolved")!=0.;
        if(ar_two_state){
            require(idx_res4>=0 && idx_res2>=0,"ar_resonance_model='two_state' requires the Ar_res4 and Ar_res2 "
                    "tracers (network.ar_n2_mechanism(ar_resonance=True))");
            trapping=(int)get(p,"ar_trapping");
            require(trapping>=0 && trapping<=2,"Unknown Ar resonance trapping mode");
            // Effective escape length of a finite cylinder (radius R, height H).
            double R=std::max(get(p,"chamber_radius",get(p,"wafer_radius")),1.e-4),H=std::max(get(p,"gap"),1.e-4);
            L_eff=1./(1./R+2./H);
            if(get(p,"ar_res_coupled",1.)!=0.){
                const std::array<int,3> ids{Mechanism::ArMeta,Mechanism::Count+idx_res4,Mechanism::Count+idx_res2};
                auto slot=[&](int s){for(int b=0;b<3;++b)if(ids[b]==s)return b;return -1;};
                for(size_t e=0;e<rx.events.size();++e){
                    const auto& r=rx.events[e];
                    int from=-1,count=0;
                    for(int a:r.input)if(slot(a)>=0){from=slot(a);++count;}
                    if(count!=1)continue;
                    for(auto [s,nu]:r.changes){
                        int to=slot(s);
                        if(to>=0 && to!=from && nu>0)ar_links.push_back({from,to,(int)e,double(nu)});
                    }
                }
                ar_coupled=!ar_links.empty();
            }
            if(ar_coupled){
                for(auto& row:ar_cross)for(auto& x:row)x.assign(n,0.);
                for(auto& w:ar_work)w=std::make_unique<TransportWork>(g);
                ar_system=std::make_unique<Blocks<3>>(g.pattern);
            }
            v["ar_res_coupled"]=ar_coupled;
        }
        if(n_resolved){
            require(idx_n2d>=0 && idx_n2p>=0 && idx_n2ap>=0,"n_excited_model='state_resolved' requires the N_2D, "
                    "N_2P and N2_ap tracers (network.ar_n2_mechanism(n_excited=True))");
            n_wall_return=get(p,"n_exc_wall_return",1.)!=0.;
        }
        require(pressure>0 && Tin>0 && fraction>=0 && fraction<=1,"Invalid neutral conditions");
        ion_meta=ion_metadata(p);
        n_ions=(int)ion_meta.size();
        cluster=int(get(p,"cluster_ions"));
        if(n_ions==8)arn=std::make_unique<ArNIonKinetics>(n,p);
        require((int)u.ni.size()==n_ions,"Inconsistent ion layout");
        surface.resize(n_ions);
        if(cluster){
            xi_ar=get(p,"n4_ar_efficiency",.3);
            b4=get(p,"n4_b4",.5);
            thorsteinsson=get(p,"n4_breakup_law")!=0.;
            require(xi_ar>=0 && xi_ar<=1 && b4>=0 && b4<=1,"Invalid cluster ion controls");
            for(Vec* x:{&third,&k3m,&breakup,&r28f,&r23f,&r24f,&r52f,&ai_rate})x->assign(n,0.);
            v["cluster_ions"]=cluster;
        }
        for(auto &a:surface)a.resize(n);
        double aout=sum(g.exit);
        flow=aout && sum(g.inlet)?get(p,"flow_sccm")*1e-6/60.*101325./pressure*Tin/273.15:0.;
        per_area=aout?flow/aout:0.;
        ac_freq=mode<=2?get(p,"frequency"):get(p,"bias_frequency");
        if(mode==1 && get(p,"wave_refinements")>0.)nested=std::make_unique<NestedTM>(m,p,mat,true,init);
        else if(mode<=2){
            pattern=std::make_unique<Pattern>(m,mode==1 && get(p,"modal_port")!=0,mode==1?pressure_fields(p):0,p);
            // The independent RF/neutral pools remain resident during wave
            // factorization. Account for them in the common front budget.
            pattern->reserved_bytes=size_t(v["parallel_workspace_estimate"]);
            wave=std::make_unique<Wave>(m,*pattern,mode==1,get(p,"radial_basis"));
        }
        require(sum(g.wafer)>0 && sum(g.ground)>0,"Need a powered wafer and conducting return area");
    }
    void update() {
        gas_mix.reset();
        for(int i=0;i<n;++i){
            double T=u.Te[i];
            ne[i]=charge?u.electron[i]:u.ni[0][i]+u.ni[1][i]+u.ni[2][i];
            if(!charge)for(int k=3;k<n_ions;++k)ne[i]+=u.ni[k][i];
            require(ne[i]>0 && std::isfinite(ne[i]),"Non-positive charged density");
            neutral[i]=pressure/(kb*u.Tg[i]);
            double count=neutral[i]-.5*(u.N[i]+u.ni[2][i]);
            double occupiedAr=u.ArM[i]+u.ni[0][i];
            double occupiedN2=.5*(u.N[i]+u.ni[2][i])+u.N2A[i]+u.ni[1][i];
            if(cluster){
                // One particle each, carrying 2 (N4+) and 1.5 (N3+) N2 equivalents.
                count+=u.ni[3][i]+.5*n3(i);
                occupiedN2+=2.*u.ni[3][i]+1.5*n3(i);
                if(arn)for(int j=5;j<n_ions;++j){
                    count+=(ion_ar[j]+ion_n2[j]-1.)*u.ni[j][i];
                    occupiedAr+=ion_ar[j]*u.ni[j][i];
                    occupiedN2+=ion_n2[j]*u.ni[j][i];
                }
            }
            for(size_t j=0;j<u.aux.size();++j){
                const auto& s=rx.tracers[j];
                count+=(s.ar+.5*s.nitrogen-1.)*u.aux[j][i];
                occupiedAr+=s.ar*u.aux[j][i];
                occupiedN2+=.5*s.nitrogen*u.aux[j][i];
            }
            double x=gas_mix.active?u.mix[i]:fraction;
            if(gas_mix.active){
                gas_mix.W[i]=count;
                gas_mix.nitrogen_bound[i]=occupiedN2;
            }
            if(occupiedAr>(1-x)*count+1. || occupiedN2>x*count+1.)v["reservoir_limited"]=1;
            Ar[i]=std::max(0.,(1-x)*count-occupiedAr);
            N2[i]=std::max(0.,x*count-occupiedN2);
            if(vib.active && !vib.v4_active)vib.update(i,u.ev[i],Ar[i],N2[i],u.N[i],u.Tg[i],cex);
            if(provider){
                double nit=N2[i]+.5*u.N[i];
                bool local=rates.local;
                double temp=local?u.Tg[i]:Tin;
                double y=local?nit/(Ar[i]+nit):fraction;
                double d=local && nit>0?.5*u.N[i]/nit:0.;
                double x=get(p,"cache_coulomb")?ne[i]/neutral[i]:0.;
                double ev=vib.active?u.ev[i]:0.;
                requests[i]={temp,y,d,x,ev,.6*T*.998,1.45*T*1.002};
            }else if(!stencils.empty())stencils[i]=rates.stencil(Ar[i],N2[i],u.N[i],u.Tg[i],ne[i]/neutral[i],vib.active?u.ev[i]:0.);
        }
        if(vib.v4_active){
            int nt_v4=std::min(omp_get_max_threads(),std::max(1,n/32));
            std::vector<std::exception_ptr> errors(n);
            #pragma omp parallel for schedule(static) num_threads(nt_v4) if(!omp_in_parallel() && nt_v4>1)
            for(int i=0;i<n;++i){
                try{
                    vib.update_v4(i,u.ev[i],u.ev_hi[i],
                        vib.bath(u.Tg[i],Ar[i],N2[i],u.N[i],1.,u.Te[i]),cex);
                }catch(...){errors[i]=std::current_exception();}
            }
            for(auto& error:errors)if(error)std::rethrow_exception(error);
        }
        if(provider)publish();
        for(int i=0;i<n;++i){
            double T=u.Te[i];
            auto k=local_rates(i,T);
            nu[i]=Ar[i]*k.mt[0]+N2[i]*k.mt[1]+u.N[i]*k.mt[2]+neutral[i]*k.ei;
            if(get(p,"collision_frequency")>0)nu[i]=get(p,"collision_frequency");
            ac_loss[i]=nu[i];ac_mass[i]=1.;
            if(get(p,"eedf_conductivity") && k.ac>0. && k.inertia>0.){
                ac_loss[i]=(Ar[i]+N2[i])*k.ac+u.N[i]*(rates.local?k.ac:k.mt[2]);
                ac_mass[i]=k.inertia;
            }
            require(nu[i]>0 && ne[i]<.5*neutral[i],"Weak ionization assumption failed");
            bohm[i]=0;
            for(int j=0;j<n_ions;++j){
                surface[j][i]=u.ni[j][i]*std::sqrt(q*T/ion_meta[j].mass);
                bohm[i]+=surface[j][i];
            }
        }
        rx.evaluate(u,Ar,N2,ne,g.vol);
        if(triplet_system)triplet.update(rx,u,ne,Ar,N2);
        if(ar_coupled)ar_mixing();
        if(cluster)cluster_rates();
        if(two_group || r25_rate || r26_rate || r27_rate)update_transfer();
    }
    // Linear conversion frequencies between the coupled Ar(4s) species, from
    // the very densities and rate law of Mechanism::evaluate(): the explicit
    // production of 'to' by a link is nu*k*prod(other inputs)*n_from.
    void ar_mixing(){
        const std::array<int,3> ids{Mechanism::ArMeta,Mechanism::Count+idx_res4,Mechanism::Count+idx_res2};
        std::vector<const Vec*> density={&ne,&Ar,&N2,&u.N,&u.ni[0],&u.ni[1],&u.ni[2],&u.ArM,&u.N2A};
        for(const auto& x:u.aux)density.push_back(&x);
        for(auto& row:ar_cross)for(auto& x:row)std::fill(x.begin(),x.end(),0.);
        for(const auto& l:ar_links){
            const auto& r=rx.events[l.event];
            if(r.prefactor==0)continue;
            auto& c=ar_cross[l.to][l.from];
            for(int i=0;i<n;++i){
                double k=r.rate(u.Te[i],u.Tg[i]);
                bool skipped=false;
                for(int a:r.input){
                    if(a==ids[l.from] && !skipped){skipped=true;continue;}
                    k*=(*density[a])[i];
                }
                c[i]+=l.nu*k;
            }
        }
    }
    int ar_slot(int j)const{
        if(!ar_coupled)return -1;
        return j==0?0:j==3+idx_res4?1:j==3+idx_res2?2:-1;
    }
    const Vec& ar_density(int b)const{return b==0?u.ArM:u.aux[b==1?idx_res4:idx_res2];}
    // Phase 4 native cluster-ion kinetics at the frozen state. The
    // effective third body is M = N2 + xi_Ar Ar.
    //   N2+ + N2 + M -> N4+ + M   k3 = 6.8e-41 (300/Tg)^1.64 m^6/s
    //   N4+ + M -> N2+ + N2 + M   kb: Guerra C51 2.1e-22 exp(Tg/121) or
    //                             Thorsteinsson R29 8.67e-23 (Tg/300)^6.45 exp(900/Tg)
    //   N + N4+ -> 2 N2 + N+      k28 = 1e-17
    //   N2(A)+N2(a'), 2 N2(a') -> b4 N4+ + (1-b4) (N2+ + N2) + e   (C41, C42)
    //   N2(A) + N2+ -> N + N3+    k23 = 5.5e-17       (n3_n4 only)
    //   N + N3+ -> N2(A) + N2+    k24 = 6.6e-17
    //   N2 + N + N2+ -> N2 + N3+  k52 = 9e-42 exp(400/Tg) m^6/s
    void cluster_rates(){
        for(int i=0;i<n;++i){
            double Tg=u.Tg[i],M=N2[i]+xi_ar*Ar[i];
            third[i]=M;
            k3m[i]=6.8e-41*std::pow(300./Tg,1.64)*M;
            double kb=thorsteinsson?8.67e-23*std::pow(Tg/300.,6.45)*std::exp(900./Tg)
                                   :2.1e-22*std::exp(std::min(Tg/121.,80.));
            breakup[i]=kb*M;
            r28f[i]=k28*u.N[i];
            if(n_ions>4){
                r23f[i]=k23*u.N2A[i];
                r24f[i]=k24*u.N[i];
                r52f[i]=9.0e-42*std::exp(400./Tg)*u.N[i]*M;
            }
            double ap=idx_n2ap>=0?u.aux[idx_n2ap][i]:0.;
            ai_rate[i]=k_c41*u.N2A[i]*ap+k_c42*ap*ap;
            if(arn)arn->update(i,Tg,Ar[i],N2[i],u.N[i]);
        }
    }
    double k25(int i)const{return r25_rate*(u.Tg[i]/300.);}
    double freq_26(int i)const{return vib.active?r26_rate*vib.gas[i].p46*N2[i]:0.;}

    // Scaled source balance avoids dividing by the molecular ion density.
    static double hot_fraction(double A,double B,double delta){
        if(A+B<=0.)return 0.;
        if(delta<0.)return 1.-hot_fraction(B,A,-delta);
        return 2*A/(A+B+delta+std::sqrt(sq(A+B-delta)+4*B*delta));
    }
    void update_transfer(){
        coupled=false;
        for(int i=0;i<n;++i){
            freq_12[i]=k25(i)*u.N[i];
            freq_21[i]=freq_26(i)+r27_rate*u.N2A[i];
            if(two_group){
                double p0=vib.active?vib.gas[i].p0:1.,p1=vib.active?vib.gas[i].p1:0.;
                double beta_e=std::clamp(1.-.917*p0-.083*p1+beta_e_offset,0.,1.);
                double t=u.Te[i],ni=u.ni[1][i];
                double forward=vib.transfer(i,cex)*N2[i]*u.ni[0][i];
                double electron=ne[i]*local_rates(i,t).ion[1]*N2[i];
                double other=freq_21[i]*u.ni[2][i]+rx.production[Mechanism::N2Ion][i];
                // Cluster returns enter the cold group of the actual N2+.
                if(cluster)other+=breakup[i]*u.ni[3][i]+r24f[i]*n3(i)+(1.-b4)*ai_rate[i];
                if(arn)other+=arn->reverse[i]*u.ni[6][i];
                double sh=beta_f*forward+beta_e*electron;
                double sc=std::max(0.,forward+electron+other-sh);
                double down=N2[i]*p0*k_hc+Ar[i]*k_hc_ar,up=N2[i]*(1.-p0)*k_ch_eff;
                hot[i]=hot_fraction(sh+ni*up,sc+ni*down,ni*((k_rh-k_rc)*Ar[i]));
                reverse[i]=k_rc+(k_rh-k_rc)*hot[i];
                freq_10[i]=reverse[i]*Ar[i];

                // Compare hot-group relaxation and loss to Bohm escape plus
                // ambipolar diffusion across a half gap (also for Poisson).
                double mu=mu_ref[1]*nstp/neutral[i];
                double diff=mu*(t+kb*u.Tg[i]/q)/(1.+mu*me*nu[i]/q);
                double transport=std::sqrt(q*t/masses[1])*g.wall[i]/g.vol[i]+diff/sq(.5*get(p,"gap"));
                double removal=down+up+k_rh*Ar[i]+alpha(t)*ne[i]+freq_12[i];
                if(cluster)removal+=k3m[i]*N2[i]+r23f[i]+r52f[i];
                if(arn)removal+=arn->transfer[i]+arn->form[i];
                Da_h[i]=removal/std::max(transport,1.e-12);
            }
            coupled|=freq_10[i]!=0. || freq_12[i]!=0.;
        }
    }
    using Steady=std::chrono::steady_clock;
    Steady::time_point last_tick=Steady::now();
    void timer(const std::string&name){
        auto now=Steady::now();
        v[name]+=std::chrono::duration<double>(now-last_tick).count();
        last_tick=now;
    }
    Output nested_field(bool full,bool adapt){
        Vec density(n),damping(n),Te;
        if(get(p,"wave_pressure"))Te.resize(n);
        double extra=2*pi*ac_freq*get(p,"nonlocal_broadening");
        for(int i=0;i<n;++i){
            density[i]=ne[i]/ac_mass[i];
            damping[i]=(ac_loss[i]+extra)/ac_mass[i];
            if(!Te.empty())Te[i]=u.Te[i]/ac_mass[i];
        }
        return nested->solve(density,damping,Te,full,adapt,&u.Te);
    }
    void refine_wave(){
        last_tick=Steady::now();
        update();nested_field(false,true);
        timer("seconds_maxwell");
    }
    void excitation(bool full) {
        last_tick=Steady::now();
        if(nested){
            auto field=nested_field(full,false);
            Q=m.localize(field.nodes.at("q_mw"));
            v["wave_levels"]=nested->grid.level;
            v["wave_nodes"]=nested->grid.mesh().n;
            if(full)result=std::move(field);
        }else if(mode<=2){
            CVec sigma(n);
            for(int i=0;i<n;++i)sigma[i]=ne[i]*q*q/me/C(ac_loss[i]+2*pi*ac_freq*get(p,"nonlocal_broadening"),2*pi*ac_freq*ac_mass[i]);
            if(wave->thermal()){
                if(get(p,"pressure_poles")){
                    Vec density(n),thermal(n);
                    for(int i=0;i<n;++i){
                        density[i]=ne[i]/ac_mass[i];
                        thermal[i]=u.Te[i]/ac_mass[i];
                    }
                    wave->pressure(density,thermal,get(p,"wave_pressure"));
                }else wave->pressure(ne,u.Te,get(p,"wave_pressure"));
            }
            auto field=mode==1?wave->tm(p,mat,sigma,full,heat_shape.empty()?nullptr:&heat_shape)
                               :wave->te(p,mat,sigma,full);
            Q=m.localize(field.nodes.at("q_mw"));
            if(full && wave->thermal()){
                Vec mod(m.n);
                const auto& chi=field.nodes.at(wave->poles?"density_potential_rms":"chi_rms");
                double gamma=wave->poles?1.:get(p,"wave_pressure");
                for(int j=0;j<n;++j)mod[m.node[j]]=chi[m.node[j]]/(gamma*u.Te[j]);
                double peak=*std::max_element(mod.begin(),mod.end());
                field.stats["wave_modulation_max"]=peak;
                field.nodes["wave_modulation"]=std::move(mod);
                if(peak>.2)field.warnings.push_back("wave_nonlinear");
            }
            if(full)result=std::move(field);
        }
        timer("seconds_maxwell");
        bool profile=get(p,"periodic_ions") && (full_rf || full);
        auto electrode=[&](const Vec& a,const Vec& saved){
            double area=sum(a),n=dot(a,ne);
            double te=0.;for(int i=0;i<g.n;++i)te+=a[i]*ne[i]*u.Te[i];
            Sheath sh(area,te/n,n/area,q*dot(a,bohm),emit);
            double path=area/(dot(a,neutral)*get(p,"ion_cx_cross_section"));
            if(get(p,"collisional_sheath"))sh.collisions(path,emit);
            if(profile)sh.profile(saved,path,(int)get(p,"sheath_cells",128));
            return sh;
        };
        double nbar=dot(ne,g.vol)/sum(g.vol);
        double induct=me*get(p,"gap")/(sq(q)*nbar*sum(g.wafer));
        double resistance=induct*dot(nu,g.vol)/sum(g.vol);
        int H=(int)get(p,"rf_harmonics",1);
        if(!get(p,"bias_type") || mode==4 || (!full_rf && !full))H=1;
        v["rf_orders_solved"]=H;
        CVec Z(H);
        std::vector<Vec> harmonics(H-1);
        double w=2*pi*get(p,"bias_frequency");
        double tol=get(p,"rf_field_tolerance");
        double residual=get(v,"residual",1.);
        if(get(p,"rf_field_adaptive"))tol=std::min({tol,.06*std::sqrt(residual),2.*residual});
        if(full || strict_inner || residual<1.6*get(p,"tolerance",.001))tol=0.;
        int old_reuses=bias?bias->reused:0;
        if(!bias){
            for(int h=0;h<H;++h)Z[h]=C(resistance,(h+1)*w*induct);
        }else{
            Stopwatch batch;
            CVec fundamental;
            Vec heating;
            double mismatch=0.;
            auto save=[&](int h,const BiasField& field){
                Z[h]=field.impedance;
                if(h)harmonics[h-1]=field.power;
                else{
                    fundamental=field.voltage;
                    heating=field.power;
                    mismatch=field.mismatch;
                }
            };
            // Resolve all lifts before assigning exact work. Never resize the
            // cache while workers hold references to its disjoint entries.
            if(tol>0.)bias->cache.resize(H);
            Int pending;
            for(int h=0;h<H;++h){
                if(tol>0. && bias->lift(ne,nu,(h+1)*w,bias->cache[h],tol))save(h,*bias);
                else pending.push_back(h);
            }
            int workers=std::min(rf_workers,(int)pending.size());
            v["bias_workers_max"]=std::max(v["bias_workers_max"],double(workers));
            while((int)bias_extra.size()+1<workers)
                bias_extra.emplace_back(std::make_unique<BiasField>(g));
            parallel_jobs((int)pending.size(),workers,[&](int j,int worker){
                int h=pending[j];
                auto& field=worker?*bias_extra[worker-1]:*bias;
                field.solve(ne,nu,(h+1)*w,tol>0.?&bias->cache[h]:nullptr);
                save(h,field);
            });
            for(auto& field:bias_extra){
                bias->exact+=std::exchange(field->exact,0);
                bias->assemble_seconds+=std::exchange(field->assemble_seconds,0.);
                bias->factor_seconds+=std::exchange(field->factor_seconds,0.);
                bias->solve_seconds+=std::exchange(field->solve_seconds,0.);
            }
            bias->voltage.swap(fundamental);
            bias->power.swap(heating);
            bias->mismatch=mismatch;
            bias->impedance=Z[0];
            v["seconds_bias_batch"]+=batch.lap();
            rf_reused=bias->reused!=old_reuses;
            v["bias_field_solves"]=bias->exact;
            v["bias_field_reuse"]=bias->reused;
            v["bias_field_bound_max"]=bias->max_defect;
            v["bias_field_exact"]=!rf_reused;
        }
        double bulk_drop=charge?dot(u.phi,g.wafer)/sum(g.wafer)-dot(u.phi,g.ground)/sum(g.ground):0.;
        auto wa=electrode(g.wafer,wafer_history),gr=electrode(g.ground,ground_history);
        Stopwatch circuit;
        rf=rf_circuit(p,wa,gr,Z,rf,bulk_drop);
        v["seconds_rf_circuit"]+=circuit.lap();
        if(profile){
            Vec wt,gt;
            if(full){wt=wafer_history;gt=ground_history;}
            double a=wa.advance_profile(full?wt:wafer_history,rf.Vw,.55);
            double b=gr.advance_profile(full?gt:ground_history,rf.Vg,.55);
            v["rf_profile_residual"]=std::max(a,b);
            if(full){
                auto record=[&](const Sheath& sh,const char* name){
                    double speed=sh.Ii/((1+emit)*q*sh.ne*sh.area);
                    sh.ions.record(result,name,speed,sh.ne,sh.area);
                };
                record(wa,"wafer");record(gr,"ground");
            }
        }
        if(bias && rf.amp>0)for(size_t h=1;h<rf.spectrum.size()/2;++h){
            double weight=(sq(rf.spectrum[2*h])+sq(rf.spectrum[2*h+1]))/sq(rf.amp);
            for(int i=0;i<n;++i)bias->power[i]+=weight*harmonics[h-1][i];
        }
        v["circuit_evaluations"]+=rf.evaluations;
        // Resistive RF heating for the effective uniform current channel.
        double norm=0;
        for(int i=0;i<n;++i){Qrf[i]=nu[i]/std::max(.1*nbar,ne[i]);norm+=Qrf[i]*g.vol[i];}
        double A=sum(g.wafer);
        for(int i=0;i<n;++i){
            if(bias){
                double emitted=std::max(0.,rf.heat-rf.stochastic-rf.bulk);
                Qrf[i]=bias->power[i]*sq(rf.amp)+Qrf[i]*emitted/norm;
            }else Qrf[i]*=std::max(0.,rf.heat-rf.stochastic)/norm;
            Qrf[i]+=rf.stochastic*g.wafer[i]/(A*g.vol[i]);
        }
        if(full){
            rf.append(result);
            result.stats["sheath_wafer_work_W"]=wa.Ii*(rf.wafer-rf.wall_e);
            result.stats["sheath_ground_work_W"]=gr.Ii*(rf.ground-rf.ground_e);
            if(rf.amp>0){
                auto& h=result.series;
                for(size_t k=0;k<Z.size();++k){
                    h["rf_cos"].push_back(rf.spectrum[2*k]);
                    h["rf_sin"].push_back(rf.spectrum[2*k+1]);
                    h["rf_bulk_real"].push_back(Z[k].real());h["rf_bulk_imag"].push_back(Z[k].imag());
                    h["rf_bulk_W"].push_back(.5*Z[k].real()*(sq(rf.spectrum[2*k])+sq(rf.spectrum[2*k+1])));
                }
            }
            if(bias)bias->save(result,rf.amp);
        }
        timer("seconds_circuit");
    }
    double elastic(int i,double T,const Coeff &k)const{
        return 3*me*(T-u.Tg[i]*kb/q)*(Ar[i]*k.elastic[0]/masses[0]+N2[i]*k.elastic[1]/masses[1]+u.N[i]*k.elastic[2]/masses[2]);
    }
    double electron_loss(int i,double T) const {
        // eV/s per electron. Inelastic event energies and elastic recoil.
        auto k=local_rates(i,T);
        double e=Ar[i]*k.loss[0]+N2[i]*k.loss[1]+u.N[i]*k.loss[2]+4.2*u.ArM[i]*k.step+
              elastic(i,T,k)+1.5*T*alpha(T)*u.ni[1][i]+rx.energy[i]/ne[i];
        if(ar_two_state || n_resolved)e+=stepwise_energy(i,k);
        if(cluster)e+=1.5*T*cluster_recombination(i,T);
        return e;
    }
    double edge_loss(int i,double T)const{
        double flux=bohm[i]*std::sqrt(T/u.Te[i]);
        double rest=g.wall[i]-g.wafer[i]-g.ground[i];
        double float_ratio=floating_ratio(T,ne[i],flux,emit);
        return flux*((2*T)*g.wall[i]+rest*T*float_ratio+g.wafer[i]*rf.wall_e+g.ground[i]*rf.ground_e);
    }
    void project_current(bool final=false){
        if(!charge)return;
        charge->project(u.phi,u.electron,u.ni,coefficients(u.Te),v,final);
        if(gas_mix.active){
            for(int j=0;j<n_ions;++j)gas_mix.add(charge->individual[j],ion_ar[j],ion_n2[j]);
        }
        enthalpy.resize(g.links.size());
        electric_work.assign(n,0.);ion_work.assign(n,0.);
        for(size_t h=0;h<g.links.size();++h){
            auto [i,j,di,dj,k,w]=g.links[h];
            double dv=.5*(u.phi[j]-u.phi[i]);
            enthalpy[h]=2.5*charge->flux_e[h];
            double ew=charge->flux_e[h]*dv,iw=-charge->flux_plus[h]*dv;
            electric_work[i]+=ew;electric_work[j]+=ew;
            ion_work[i]+=iw;ion_work[j]+=iw;
        }
        v["electron_pressure_work"]=q*sum(electric_work);
        v["ion_pressure_work"]=q*sum(ion_work);
        if(prior_step)v["electric_storage_W"]=-q*(sum(electric_work)+sum(ion_work));
    }
    // Frozen-density energy balance with a positive-Jacobian Picard-Newton step.
    struct OutsideView {};
    Vec energy(bool final=false,bool ledger_only=false){
        if(!provider)return energy_attempt(final,ledger_only);
        for(int retries=0;;++retries){
            try{return energy_attempt(final,ledger_only);}
            catch(const OutsideView&){
                require(retries<12,"needs_refinement: electron temperature trust region exhausted");
                ++v["rejected_steps"];
                publish(); // restart from unchanged u.Te, before entering OpenMP
            }
        }
    }
    Vec energy_attempt(bool final,bool ledger_only){
        energy_inexact=false;
        double residual=get(v,"residual",1.);
        double eta=2.e-6;
        if(!final && !strict_inner && get(p,"energy_adaptive") && residual>=1.6*get(p,"tolerance",.001))
            eta=std::clamp(.05*residual,2.e-6,.01);
        double update=1.;
        v.try_emplace("energy_inner_limit_hits",0.);
        Vec T=u.Te;
        // Isolated inner-limit hits are common at ignition. Intervene only
        // when they persist beyond the normal charge startup period.
        const bool resolve_knots=!provider && !narrow_intervals.empty() && v.at("energy_inner_limit_hits")>=startup_steps;
        Vec prior;
        if(resolve_knots)prior=T;
        double power=dot(Q,g.vol)+rf.heat+get(v,"electron_pressure_work");
        double inelastic=0,wall=0;
        for(int i=0;i<n;++i){
            loss[i]=ne[i]*q*electron_loss(i,T[i]);
            inelastic+=loss[i]*g.vol[i];wall+=q*edge_loss(i,T[i]);
        }
        v["electron_input"]=power;v["electron_volume_loss"]=inelastic;v["electron_wall_loss"]=wall;
        v["energy_error"]=(power-inelastic-wall)/std::max(1e-15,power);
        double power_scale=std::abs(power);
        if(prior_step){
            double storage=0.;
            for(int i=0;i<n;++i)storage+=q*stored_energy(i,T[i]);
            v["electron_storage_W"]=storage;
            power_scale=std::max({power_scale,std::abs(storage),std::abs(inelastic),std::abs(wall),1.e-12});
            v["energy_error"]=(power-inelastic-wall-storage)/power_scale;
        }
        if(ledger_only)return {};
        // The extra pass only reassembles the last candidate for the
        // nonlinear residual. Never take a fifteenth linear solve.
        for(int it=0;it<=energy_steps;++it){
            Stopwatch clock;
            if(provider){
                bool missing=false;
                for(int i=0;i<n;++i)for(auto vertex:positions[i]){
                    if(T[i]<vertex.curve->T.front() || T[i]>vertex.curve->T.back()){
                        if(!it)throw std::domain_error("needs_refinement: initial state outside accessible energy branch");
                        requests[i][5]=std::min(requests[i][5],vib.active?std::max(.05987,.35*T[i]):.998*T[i]);
                        requests[i][6]=std::max(requests[i][6],1.002*T[i]);
                        missing=true;
                    }
                }
                if(missing)throw OutsideView{};
            }
            const bool check_interval=resolve_knots && it>=energy_steps/2;
            int resolved=0;
            #pragma omp parallel for schedule(static) if(n>=1024) reduction(+:resolved)
            for(int i=0;i<n;++i){
                double t=T[i],dh=t*energy_difference;
                double kappa=q*t/(me*nu[i]);
                if(get(p,"swarm_transport") && local_rates(i,t).DN>0.)kappa=local_rates(i,t).DN/neutral[i];
                D[i]=2.5*ne[i]*kappa;
                auto f=[&](double x){return ne[i]*g.vol[i]*electron_loss(i,x)+edge_loss(i,x);};
                double val=f(t),lower=t-dh,upper=t+dh;
                if(provider)for(auto vertex:positions[i]){
                    lower=std::max(lower,vertex.curve->T.front());
                    upper=std::min(upper,vertex.curve->T.back());
                }
                bool inside=false;
                if(check_interval)for(auto [lo,hi]:narrow_intervals){
                    if(lo<=t && t<=hi){
                        lower=std::max(lower,lo);upper=std::min(upper,hi);
                        inside=true;++resolved;break;
                    }
                }
                double grad=(f(upper)-f(lower))/(provider || inside?upper-lower:2*dh);
                sink[i]=std::max({0.,.7*val/t,grad});
                source[i]=(Q[i]+Qrf[i])*g.vol[i]/q+sink[i]*t-val;
                if(charge)source[i]+=electric_work[i];
                if(prior_step){
                    sink[i]+=1.5*inv_step*ne[i]*g.vol[i];
                    source[i]+=1.5*inv_step*prior_ne[i]*prior_step->Te[i]*g.vol[i];
                }
            }
            if(resolved)v["energy_knot_slopes"]+=resolved;
            op.assemble(D,sink,nullptr,false,charge?&enthalpy:nullptr);
            // Re-evaluate the nonlinear balance at the candidate T. The
            // artificial Jacobian sink cancels against the matching RHS term.
            if(update<eta || it==energy_steps){
                Vec lhs=op.flux(T);
                double imbalance=0.;
                for(int i=0;i<n;++i)imbalance+=std::abs(lhs[i]-source[i]);
                double relative=q*imbalance/std::max(1.e-15,power_scale);
                bool limit=it==energy_steps;
                if(limit)++v["energy_inner_limit_hits"];
                bool exact=energy_converged(update,relative,limit);
                if(exact || limit || relative<eta){
                    v["energy_inner_residual"]=relative;
                    v["energy_update_max"]=update;
                    v["seconds_energy_assemble"]+=clock.lap();
                    energy_inexact=!exact;
                    if(!limit && !exact){
                        v["energy_early_exits"]+=1.;
                        v["energy_early_residual_max"]=std::max(v["energy_early_residual_max"],relative);
                    }
                    break;
                }
            }
            ++v["energy_inner_iters"];
            v["seconds_energy_assemble"]+=clock.lap();
            // Keep the zero-source shortcut of Operator::solve.
            Vec next;
            if(std::all_of(source.begin(),source.end(),[](double a){return a==0.;}))next.resize(n);
            else {
                op.factor();
                v["seconds_energy_factor"]+=clock.lap();
                next=op.solve_factored(source,transport_tol);
                v["seconds_energy_solve"]+=clock.lap();
            }
            unconstrained_te=next;
            double err=0;
            for(int i=0;i<n;++i){
                double t=admissible_Te(std::clamp(next[i],.6*T[i],T[i]*1.45));
                if(resolve_knots){
                    // Two steps crossed the same narrow interval in opposite
                    // directions. Sample its interior once so the next Newton
                    // step sees the in-segment derivative. Only the *original*
                    // control-volume residual can certify this temperature.
                    if(check_interval)for(auto [lo,hi]:narrow_intervals){
                        if((prior[i]>hi && T[i]<lo && t>hi) || (prior[i]<lo && T[i]>hi && t<lo)){
                            t=std::midpoint(lo,hi);
                            ++v["energy_knot_corrections"];break;
                        }
                    }
                    prior[i]=T[i];
                }
                if(provider){
                    // If the requested lower halo is below the zero-field
                    // equilibrium, reject inadmissible Newton steps. Never
                    // replace a queried temperature by an endpoint rate.
                    for(auto vertex:positions[i]){
                        double first=vertex.curve->T.front();
                        if(first>requests[i][5] && t<first){
                            ++v["cold_step_backtracks"];
                            while(t<T[i] && t<first){
                                double mid=std::midpoint(t,T[i]);
                                t=mid==t?T[i]:mid;
                            }
                        }
                    }
                }
                err=std::max(err,std::abs(t/T[i]-1));T[i]=t;
            }
            update=err;
        }
        return T;
    }
    double alpha(double T)const{return recomb_rate*std::sqrt(.5/T);}
    Continuity coefficients(const Vec &T) const{
        Continuity c(n,n_ions);
        c.neutral=neutral;c.temperature=T;c.gas_temperature=u.Tg;
        for(int i=0;i<n;++i){
            double t=T[i];
            auto k=local_rates(i,t);
            c.source[0][i]=ne[i]*(k.ion[0]*Ar[i]+k.step*u.ArM[i]);
            c.source[1][i]=ne[i]*k.ion[1]*N2[i];
            c.source[2][i]=ne[i]*(k.ion[2]*u.N[i]+k.di*N2[i]);
            if(ar_two_state)c.source[0][i]+=ne[i]*stepwise(i,k,0);
            if(n_resolved)c.source[2][i]+=ne[i]*stepwise(i,k,2);
            for(int j=0;j<3;++j){
                c.source[j][i]+=rx.production[Mechanism::ArIon+j][i];
                c.chemical[j][i]=rx.destruction[Mechanism::ArIon+j][i];
            }
            c.loss[0][i]=vib.transfer(i,cex)*N2[i];c.loss[1][i]=alpha(t)*ne[i];c.loss[2][i]=exchange*N2[i]+freq_21[i];
            c.transfer_10[i]=freq_10[i];c.transfer_12[i]=freq_12[i];
            bool swarm=get(p,"swarm_transport") && k.muN>0 && k.DN>0;
            c.electron_mu[i]=swarm?k.muN/neutral[i]:q/(me*nu[i]);
            c.electron_diffusion[i]=swarm?k.DN/neutral[i]:t*c.electron_mu[i];
            if(cluster){
                c.source[1][i]+=(1.-b4)*ai_rate[i];
                c.source[3][i]=b4*ai_rate[i];
                c.loss[3][i]=alpha4(t)*ne[i];
                if(n_ions>4)c.loss[4][i]=alpha3(t)*ne[i];
            }
        }
        if(cluster){
            // General layout: loss[] are pure sinks, so the legacy charge
            // transfer to N2+ (loss[0], loss[2]) becomes explicit edges.
            auto edge=[&](int from,int to,Vec f){
                if(std::any_of(f.begin(),f.end(),[](double x){return x!=0.;}))
                    c.transfers.push_back({from,to,std::move(f)});
            };
            edge(0,1,std::exchange(c.loss[0],Vec(n)));
            edge(2,1,std::exchange(c.loss[2],Vec(n)));
            edge(1,0,freq_10);edge(1,2,freq_12);
            Vec assoc(n);
            for(int i=0;i<n;++i)assoc[i]=k3m[i]*N2[i];
            edge(1,3,std::move(assoc));edge(3,1,breakup);edge(3,2,r28f);
            if(n_ions>4){
                Vec form(n);
                for(int i=0;i<n;++i)form[i]=r23f[i]+r52f[i];
                edge(1,4,std::move(form));edge(4,1,r24f);
            }
            if(arn)arn->add(c,ne);
        }
        if(prior_step){
            c.inv_step=inv_step;
            c.previous_charge.resize(n);
            for(int i=0;i<n;++i){
                double old=-prior_ne[i];
                for(int j=0;j<n_ions;++j){
                    // chemical is diagonal. loss[0] and loss[2] would also
                    // transfer ions to N2+ in the legacy three-ion system.
                    c.source[j][i]+=inv_step*prior_step->ni[j][i];
                    c.chemical[j][i]+=inv_step;
                    old+=prior_step->ni[j][i];
                }
                c.previous_charge[i]=old;
            }
        }
        return c;
    }
    void start_charge(){
        update();
        u.electron=ne;
        u.phi=potential();
        charge=std::make_unique<ChargeSolve>(g,p);
        v["charge_active"]=1.;
    }
    void balances(){
        double birth=0,recomb=0;
        for(int i=0;i<n;++i){
            auto k=local_rates(i,u.Te[i]);
            birth+=(ne[i]*(k.ion[0]*Ar[i]+k.ion[1]*N2[i]+k.ion[2]*u.N[i]+k.step*u.ArM[i]+k.di*N2[i])
                    +rx.production[Mechanism::Electron][i])*g.vol[i];
            if(ar_two_state || n_resolved)birth+=ne[i]*(stepwise(i,k,0)+stepwise(i,k,2))*g.vol[i];
            recomb+=rx.destruction[Mechanism::Electron][i]*ne[i]*g.vol[i];
            recomb+=alpha(u.Te[i])*ne[i]*u.ni[1][i]*g.vol[i];
            if(cluster){
                birth+=ai_rate[i]*g.vol[i];
                recomb+=cluster_recombination(i,u.Te[i])*ne[i]*g.vol[i];
            }
        }
        double boundary=dot(bohm,g.wall);
        v["production_s"]=birth;v["recombination_s"]=recomb;v["wall_ions_s"]=boundary;
        if(cluster){
            double ai=0.,r4=0.,r3=0.;
            for(int i=0;i<n;++i){
                ai+=ai_rate[i]*g.vol[i];
                r4+=alpha4(u.Te[i])*ne[i]*u.ni[3][i]*g.vol[i];
                r3+=alpha3(u.Te[i])*ne[i]*n3(i)*g.vol[i];
            }
            v["associative_ionization_s"]=ai;
            v["N4_plus_recomb_s"]=r4;
            if(n_ions>4)v["N3_plus_recomb_s"]=r3;
            if(arn)arn->audit(u.ni,u.Te,ne,g,surface,prior_step?&prior_step->ni:nullptr,inv_step,v);
        }
        v["particle_error"]=(birth-boundary-recomb)/std::max({birth,boundary+recomb,1.});
        if(prior_step){
            double change=0.;
            for(int j=0;j<n_ions;++j)for(int i=0;i<n;++i)
                change+=(u.ni[j][i]-prior_step->ni[j][i])*g.vol[i]*inv_step;
            v["ion_storage_s"]=change;
            v["particle_error"]=(birth-boundary-recomb-change)/
                std::max({birth,boundary+recomb,std::abs(change),1.});
        }
    }
    IonVecs particles(const Vec&T,bool diagnostics=false){
        if(n_ions==4)return coupled_particles<4>(T,diagnostics);
        if(n_ions==5)return coupled_particles<5>(T,diagnostics);
        if(n_ions==8)return coupled_particles<8>(T,diagnostics);
        IonVecs next(3);
        if(coupled)next=u.ni;
        for(int sweep=0;sweep<20;++sweep){
            IonVecs previous;
            if(coupled && !diagnostics)previous=next;
            for(int j:{0,2,1}){
                for(int i=0;i<n;++i){
                    double t=T[i],cs=std::sqrt(q*t/masses[j]),Ti=kb*u.Tg[i]/q;
                    auto k=local_rates(i,t);
                    double production=0,s=0;
                    if(j==0){
                        production=ne[i]*(k.ion[0]*Ar[i]+k.step*u.ArM[i]);
                        s=vib.transfer(i,cex)*N2[i];
                    }else if(j==1){
                        production=ne[i]*k.ion[1]*N2[i];s=alpha(t)*ne[i];

                    }else{
                        production=ne[i]*(k.ion[2]*u.N[i]+k.di*N2[i]);
                        s=exchange*N2[i]+freq_21[i];
                    }

                    if((j==0 && ar_two_state) || (j==2 && n_resolved))production+=ne[i]*stepwise(i,k,j);
                    production+=rx.production[Mechanism::ArIon+j][i];
                    s+=rx.destruction[Mechanism::ArIon+j][i];
                    if(j==1)production+=N2[i]*(vib.transfer(i,cex)*next[0][i]+exchange*next[2][i]);
                    if(j==1)production+=freq_21[i]*next[2][i];
                    if(coupled){
                        if(j==1)s+=freq_10[i]+freq_12[i];
                        else production+=(j==0?freq_10[i]:freq_12[i])*next[1][i];
                    }
                    sink[i]=s*g.vol[i]+cs*g.wall[i];
                    source[i]=production*g.vol[i];
                    if(prior_step){
                        sink[i]+=inv_step*g.vol[i];
                        source[i]+=inv_step*g.vol[i]*prior_step->ni[j][i];
                    }
                    double mu=mu_ref[j]*nstp/neutral[i];
                    D[i]=mu*(t+Ti)/(1+mu*me*nu[i]/q);
                    drift[i]=std::log(t+Ti);
                }
                if(diagnostics){
                    next[j]=u.ni[j];
                    op.assemble(D,sink,&drift,true);
                }else next[j]=op.transport(D,source,sink,&drift);
                // Element transport uses frozen densities once per outer step.
                if(!sweep && gas_mix.active)gas_mix.add(op.edge_flux(u.ni[j]),j==0,j==0?0.:(j==1?1.:.5));
                for(double &x:next[j])x=std::max(0.,x);
            }
            if(!coupled || diagnostics)break;
            double change=0.;
            for(int j=0;j<3;++j)for(int i=0;i<n;++i)
                change=std::max(change,std::abs(next[j][i]-previous[j][i])/std::max(1.,next[j][i]));
            if(change<1.e-10)break;
        }
        return next;
    }
    // Phase 4 ambipolar transport of NI positive ions as one coupled solve.
    // Each ion keeps the scalar SG operator of particles() (diffusion, drift,
    // Bohm wall loss and local sinks); every directed conversion of
    // coefficients() enters the NI x NI nodal block implicitly, so the stiff
    // reversible N2+ <-> N4+ clustering at Torr pressures needs no sweeps.
    template<int NI> IonVecs coupled_particles(const Vec& T,bool diagnostics){
        auto c=coefficients(T);
        while((int)ion_ops.size()<NI)ion_ops.emplace_back(std::make_unique<TransportWork>(g));
        for(int j=0;j<NI;++j){
            auto& [op,D,sink,source]=*ion_ops[j];
            Vec log_t(n);
            for(int i=0;i<n;++i){
                double t=T[i],cs=std::sqrt(q*t/ion_meta[j].mass),Ti=kb*u.Tg[i]/q;
                sink[i]=(c.loss[j][i]+c.chemical[j][i])*g.vol[i]+cs*g.wall[i];
                source[i]=c.source[j][i]*g.vol[i];
                double mu=ion_meta[j].reduced(u.Tg[i])*nstp/neutral[i];
                D[i]=mu*(t+Ti)/(1+mu*me*nu[i]/q);
                log_t[i]=std::log(t+Ti);
            }
            op.assemble(D,sink,&log_t,false);
            // Element transport uses frozen densities once per outer step.
            if(gas_mix.active)gas_mix.add(op.edge_flux(u.ni[j]),ion_ar[j],ion_n2[j]);
        }
        if(diagnostics)return u.ni;
        auto& slot=[&]()->std::unique_ptr<Blocks<NI>>&{
            if constexpr(NI==4)return ion_system4;
            else if constexpr(NI==8)return ion_system8;
            else return ion_system5;
        }();
        if(!slot)slot=std::make_unique<Blocks<NI>>(g.pattern);
        auto& A=*slot;
        A.clear();
        for(int i=0;i<n;++i)
            for(int a=0;a<NI;++a){
                A.diagonal[i](a,a)=ion_ops[a]->op.a(i,i);
                A.b[i][a]=ion_ops[a]->source[i];
            }
        for(const auto& t:c.transfers)
            for(int i=0;i<n;++i){
                double rate=t.freq[i]*g.vol[i];
                A.diagonal[i](t.from,t.from)+=rate;
                A.diagonal[i](t.to,t.from)-=rate;
            }
        // Operator::flux: row i gets a_ij u_j + adv (u_i+u_j), row j the
        // negative advective part. Links satisfy i<j, so above[k] is (i,j).
        for(size_t e=0;e<g.links.size();++e){
            auto [i,j,di,dj,k,w]=g.links[e];
            for(int a=0;a<NI;++a){
                const auto& op=ion_ops[a]->op;
                double off=op.a.a[k],f=op.adv[e];
                A.diagonal[i](a,a)+=f;A.above[k](a,a)+=off+f;
                A.diagonal[j](a,a)-=f;A.below[k](a,a)+=off-f;
            }
        }
        for(int i=0;i<n;++i)require(A.diagonal[i].allFinite() && A.b[i].allFinite(),
                                    "Non-finite coupled ion transport system");
        A.factor();
        auto y=A.solve(A.b);
        // One FP64 iterative refinement step on the original operator.
        auto r=A.apply(y);
        for(int i=0;i<n;++i)r[i]=A.b[i]-r[i];
        auto dy=A.solve(r);
        IonVecs next=ion_vecs(NI,n);
        for(int i=0;i<n;++i)for(int a=0;a<NI;++a)next[a][i]=std::max(0.,y[i][a]+dy[i][a]);
        return next;
    }
    // Neutral diffusion, convection, recombination and surface conversion.
    // The three surfaces use separately integrated boundary weights so that
    // incident and consumed flux are different even at a material corner.
    std::array<double,3> surfaces(int i)const{return {g.wafer[i],g.ground[i],g.window[i]};}
    double diffusivity(int j,double T)const{
        double d=j>=3?rx.tracers[j-3].diffusion:j==2?2.5e-5:1.8e-5;
        return d*std::pow(T/300.,j>=3?rx.tracers[j-3].exponent:1.7)*101325./pressure;
    }
    double wall_return(int side,int j,int i)const{
        if(j!=2)return 0.;
        const auto& w=rx.walls[side];
        double r=w.atomic*surface[2][i]+2*w.diatomic*surface[1][i];
        if(n_resolved)r+=excited_return(side,i);
        // N3+ neutralizes to N2 + N; N4+ returns two N2 (no atoms).
        if(n_ions>4)r+=surface[4][i];
        if(arn)r+=surface[5][i]; // ArN+ -> Ar + N. ArN2+ returns Ar and N2.
        return r;
    }
    // Phase 2B: N(2D) and N(2P) quenched at a surface return as ground N,
    // except the fraction probability(2,side) that recombines to N2. The
    // excited incident flux per area uses the frozen tracer densities (or the
    // fresh ones during the serial Gauss-Seidel N solve in iterate()), the
    // same arrival law and (wafer) sheath-layer transmission as heavy().
    // The returned atoms then cross the wafer layer like any N wall source
    // and are reported in N_wall_source_s (and N_excited_return_s).
    double excited_return(int side,int i)const{
        if(!n_wall_return)return 0.;
        double r=0.;
        for(int e=0;e<2;++e){
            int t=e?idx_n2p:idx_n2d,j=3+t;
            const Vec& density=excited_fresh[e]?*excited_fresh[e]:u.aux[t];
            double take=thermal(u.Tg[i],rx.tracers[t].mass())*rx.probability(j,side)*rx.arrival(j,side);
            double pass=side==0?1./(1.+get(p,"sheath_height")*take/diffusivity(j,u.Tg[i])):1.;
            r+=take*pass*density[i];
        }
        return (1.-rx.probability(2,side))*r;
    }
    // Phase 2A: local Doppler line-centre optical depth over L_eff of the
    // 1s4 (level 0, 106.666 nm, A=1.19e8/s) and 1s2 (level 1, 104.822 nm,
    // A=5.10e8/s) lines: k0=lambda^3/(8 pi) (g_j/g_0) A_j n_Ar sqrt(m/(2 pi kB Tg)),
    // g_j=3, g_0=1, so k0_2/k0_4=4.067. Voigt damping a=(A_j+G_res)/(4 pi dnu_D)
    // with the 1/e Doppler width dnu_D=sqrt(2 kB Tg/m)/lambda and the
    // Ali-Griem/Lewis type resonance self-broadening estimate
    // G_res=(g_j/g_0)^(1/2) lambda^3 A_j n_Ar/(4 pi^2) (angular FWHM; constant
    // uncertain to ~50%). Diagnostic only: eta assumes a Doppler core.
    struct Trapping {double tau,eta,a,A;};
    Trapping resonance(int i,int level)const{
        constexpr double lambda[2]={106.666e-9,104.822e-9},A[2]={1.19e8,5.10e8},g_ratio=3.;
        double l3=lambda[level]*lambda[level]*lambda[level],Tg=u.Tg[i];
        double k0=l3/(8*pi)*g_ratio*A[level]*Ar[i]*std::sqrt(masses[0]/(2*pi*kb*Tg));
        double tau=k0*L_eff;
        double doppler=std::sqrt(2*kb*Tg/masses[0])/lambda[level];
        double broad=std::sqrt(g_ratio)*l3*A[level]*Ar[i]/(4*pi*pi);
        return {tau,escape_factor(tau,trapping),(A[level]+broad)/(4*pi*doppler),A[level]};
    }
    // Ions per second per electron from resolved states (species 0 Ar+, 2 N+).
    double stepwise(int i,const Coeff& k,int species)const{
        if(species==0 && ar_two_state)return k.step4*u.aux[idx_res4][i]+k.step2*u.aux[idx_res2][i];
        if(species==2 && n_resolved)return k.step_n2d*u.aux[idx_n2d][i]+k.step_n2p*u.aux[idx_n2p][i];
        return 0.;
    }
    double stepwise_energy(int i,const Coeff& k,int species=-1)const{
        double e=0.;
        if(ar_two_state && species!=2)e+=step_ev_res4*k.step4*u.aux[idx_res4][i]+step_ev_res2*k.step2*u.aux[idx_res2][i];
        if(n_resolved && species!=0)e+=step_ev_n2d*k.step_n2d*u.aux[idx_n2d][i]+step_ev_n2p*k.step_n2p*u.aux[idx_n2p][i];
        return e;
    }
    // Eliminate the non-reacting neutral layer between the plasma edge
    // and the wafer as a series diffusion resistance. Injection and
    // removal at the physical surface share the same transmission.
    double wafer_flux(int i,int j,double density)const{
        double speed=thermal(u.Tg[i],j>=3?rx.tracers[j-3].mass():masses[j])*rx.arrival(j,0);
        double path=get(p,"sheath_height")/diffusivity(j,u.Tg[i]);
        return speed*(density+path*wall_return(0,j,i))/(1.+speed*rx.probability(j,0)*path);
    }
    struct NeutralResult {
        Vec density,flux;
        Values stats;
        double ar=0.,nitrogen=0.,seconds=0.;
    };
    void collect(const NeutralResult& r){
        if(!r.flux.empty())gas_mix.add(r.flux,r.ar,r.nitrogen);
        for(auto& [key,value]:r.stats)v[key]=value;
    }
    // assemble_only (coupled Ar(4s) block members): drop the linked explicit
    // production, leave the scalar operator and source assembled in work,
    // record the elemental edge flux and return without solving.
    Vec heavy(int j,TransportWork& work,NeutralResult& result,bool diagnostics=false,bool assemble_only=false) const{
        auto& [op,D,sink,source]=work;
        int block=assemble_only?ar_slot(j):-1;
        int abc=assemble_only && triplet_system?(j==1?0:j==3?1:j==4?2:-1):-1;
        require(!assemble_only || block>=0 || abc>=0,"Invalid coupled neutral block member");
        auto& v=result.stats;
        int id=j==2?Mechanism::Atom:j<2?Mechanism::ArMeta+j:Mechanism::Count+j-3;
        bool extra=j>=3;
        double mass=extra?rx.tracers[j-3].mass():masses[j];
        const auto &density=extra?u.aux[j-3]:(j==0?u.ArM:(j==1?u.N2A:u.N));
        double gen=0,cons=0,out=0,volume_loss=0,wall_feed=0,excited_feed=0;
        double storage=0.;
        std::array<double,3> surface_loss{};
        for(int i=0;i<n;++i){
            double T=u.Te[i],Tg=u.Tg[i],s=rx.destruction[id][i],f=rx.production[id][i];
            if(abc>=0){s=triplet.cells[i].sink[abc];f=triplet.cells[i].source[abc];}
            auto k=local_rates(i,T);
            if(j==0){
                f+=ne[i]*k.meta*Ar[i];
                s+=ne[i]*k.step;
            }else if(j==1){
                f+=ne[i]*k.exc_A*N2[i];
                s+=r27_rate*u.ni[2][i];
            }else if(j==2){
                // Open V4 boundary: N2(X) -> 2 N(4S). Ground-state N2
                // is recovered from the elemental inventory (occupiedN2
                // includes N/2). A second molecular sink would count it twice.
                if(vib.products)f+=2.*N2[i]*vib.gas[i].escape_rate;
                if(n_resolved){
                    // Threshold-gated N(4S)+N(2D) dissociation excludes block 20
                    // (a 1Pi_g -> 2 N(4S)) and u < 12.1377 eV. Total N atoms
                    // produced remain 2*k.diss identically.
                    double d2d=std::clamp(k.diss_2d,0.,k.diss);
                    f+=ne[i]*((2*k.diss-d2d+k.di)*N2[i]+alpha(T)*u.ni[1][i])+exchange*N2[i]*u.ni[2][i];
                    f+=(freq_21[i]-r27_rate*u.N2A[i])*u.ni[2][i];
                    s+=ne[i]*(k.ion[2]+k.n2d+k.n2p)+k25(i)*u.ni[1][i];
                }else{
                    f+=ne[i]*((2*k.diss+k.di)*N2[i]+2*alpha(T)*u.ni[1][i])+exchange*N2[i]*u.ni[2][i];
                    f+=freq_21[i]*u.ni[2][i];
                    s+=ne[i]*k.ion[2]+k25(i)*u.ni[1][i];
                }
            }else if(j==3)f+=ne[i]*k.exc_B*N2[i];
            else if(j==4)f+=ne[i]*k.exc_C*N2[i];
            else if(ar_two_state && (j==3+idx_res4 || j==3+idx_res2)){
                // Direct excitation from Ar(3p6), stepwise ionization and
                // optically trapped radiative decay A_j*eta(tau_j).
                bool four=j==3+idx_res4;
                auto trap=resonance(i,four?0:1);
                f+=ne[i]*(four?k.res4:k.res2)*Ar[i];
                s+=ne[i]*(four?k.step4:k.step2)+trap.A*trap.eta;
            }else if(n_resolved && j==3+idx_n2d){
                double d2d=std::clamp(k.diss_2d,0.,k.diss);
                f+=ne[i]*(k.n2d*(N_fresh?*N_fresh:u.N)[i]+d2d*N2[i]+alpha(T)*u.ni[1][i]);
                s+=ne[i]*k.step_n2d;
            }else if(n_resolved && j==3+idx_n2p){
                f+=ne[i]*k.n2p*(N_fresh?*N_fresh:u.N)[i]+r27_rate*u.N2A[i]*u.ni[2][i];
                s+=ne[i]*k.step_n2p;
            }else if(n_resolved && j==3+idx_n2ap)f+=ne[i]*k.n2ap*N2[i];
            if(cluster)cluster_neutral(i,j,T,f,s);
            if(arn)arn->neutral(i,j,T,ne[i],u.ni,f,s);
            if(block>=0){
                double linked=0.;
                for(int b=0;b<3;++b)if(b!=block)linked+=ar_cross[block][b][i]*ar_density(b)[i];
                f=std::max(0.,f-linked);
            }
            source[i]=f*g.vol[i];
            double carrier=gas_mix.active ? gas_mix.Nin/gas_mix.W[i] : 1.;
            sink[i]=s*g.vol[i]+carrier*per_area*g.exit[i];
            auto area=surfaces(i);
            double speed=thermal(Tg,mass);
            D[i]=diffusivity(j,Tg);
            for(int side=0;side<3;++side)if(area[side]>0){
                double take=speed*rx.probability(j,side)*rx.arrival(j,side);
                double give=area[side]*wall_return(side,j,i);
                double pass=side==0?1./(1.+get(p,"sheath_height")*take/D[i]):1.;
                double loss=area[side]*take*pass;
                sink[i]+=loss;source[i]+=give*pass;
                surface_loss[side]+=loss*density[i]+give*(1.-pass);
                wall_feed+=give;
                if(j==2 && n_resolved)excited_feed+=area[side]*excited_return(side,i);
                gen+=give*(1.-pass);cons+=give*(1.-pass);
            }
            volume_loss+=s*g.vol[i]*density[i];
            out+=carrier*per_area*g.exit[i]*density[i];
            gen+=source[i];cons+=sink[i]*density[i];
            if(prior_step){
                const auto& old=extra?prior_step->aux[j-3]:
                    (j==0?prior_step->ArM:(j==1?prior_step->N2A:prior_step->N));
                double weight=inv_step*g.vol[i];
                storage+=weight*(density[i]-old[i]);
                source[i]+=weight*old[i];sink[i]+=weight;
            }

        }
        if(gas_mix.active){
            Vec concentration(n);
            for(int i=0;i<n;++i){
                D[i]*=gas_mix.W[i];
                sink[i]*=gas_mix.W[i];
                concentration[i]=density[i]/gas_mix.W[i];
            }
            op.assemble(D,sink,nullptr,false,&gas_mix.convection);
            double ar=extra?rx.tracers[j-3].ar:(j==0?1.:0.);
            double nitrogen=extra?.5*rx.tracers[j-3].nitrogen:(j==0?0.:(j==1?1.:.5));
            result.flux=op.edge_flux(concentration);
            result.ar=ar;result.nitrogen=nitrogen;
        }
        if(assemble_only){
            if(!gas_mix.active)op.assemble(D,sink,nullptr,true,nullptr);
            return {};
        }
        double balance=(gen-cons-storage)/std::max({gen,cons,std::abs(storage),1.});
        if(j==2)v["N_balance_error"]=balance;
        // Part of N_wall_source_s: ground atoms returned by quenched N(2D,2P).
        if(j==2 && n_resolved && diagnostics)v["N_excited_return_s"]=excited_feed;
        if(diagnostics){
            std::string name=extra?rx.tracers[j-3].name:(j==0?"Ar_meta":j==1?"N2_A":"N");
            v[name+"_balance_error"]=balance;
            if(prior_step)v[name+"_storage_s"]=storage;
            v[name+"_production_s"]=gen-wall_feed;
            v[name+"_wall_source_s"]=wall_feed;
            v[name+"_volume_loss_s"]=volume_loss;
            v[name+"_exhaust_s"]=out;
            v[name+"_wafer_loss_s"]=surface_loss[0];
            v[name+"_wall_loss_s"]=surface_loss[1];
            v[name+"_window_loss_s"]=surface_loss[2];
            return {};
        }
        auto y=gas_mix.active?op.solve(source,transport_tol):op.transport(D,source,sink,nullptr,true,nullptr,transport_tol);
        if(gas_mix.active)for(int i=0;i<n;++i)y[i]*=gas_mix.W[i];
        bound(j,y,v);
        return y;
    }
    // Phase 4 cluster-ion sources f (m^-3 s^-1) and sink frequencies s (1/s)
    // of the neutral heavy species j at node i (frozen ion densities).
    void cluster_neutral(int i,int j,double T,double& f,double& s)const{
        const auto& ni=u.ni;
        double ap=idx_n2ap>=0?u.aux[idx_n2ap][i]:0.;
        if(j==1){
            s+=k_c41*ap;                                   // C41 consumes N2(A)
            if(n_ions>4){
                s+=k23*ni[1][i];                           // R23 consumes N2(A)
                f+=r24f[i]*ni[4][i];                       // R24 produces N2(A)
            }
        }else if(j==2){
            s+=k28*ni[3][i];                               // R28
            if(n_ions>4){
                f+=k23*u.N2A[i]*ni[1][i]+alpha3(T)*ne[i]*ni[4][i];  // R23, e+N3+ -> N2+N
                s+=k24*ni[4][i]+9.0e-42*std::exp(400./u.Tg[i])*third[i]*ni[1][i];  // R24, R52
            }
        }else if(idx_n2ap>=0 && j==3+idx_n2ap)s+=k_c41*u.N2A[i]+2.*k_c42*ap;  // C41, C42 (two a')
    }
    // Reservoir limit of a solved neutral density (per-particle composition).
    void bound(int j,Vec& y,Values& v)const{
        bool extra=j>=3;
        for(int i=0;i<n;++i){
            double local_fraction=gas_mix.active?u.mix[i]:fraction;
            double limit=neutral[i]*(j==0?1-local_fraction:(j==2?2*local_fraction/(1+local_fraction):local_fraction));
            if(extra){
                const auto& state=rx.tracers[j-3];
                limit=neutral[i];
                if(state.ar)limit=std::min(limit,neutral[i]*(1-local_fraction)/state.ar);
                if(state.nitrogen)limit=std::min(limit,neutral[i]*2*local_fraction/state.nitrogen);
            }
            if(y[i]>.99*limit && y[i]>1.)v["reservoir_limited"]=1;
            y[i]=std::clamp(y[i],0.,.99*limit);
        }
    }
    // Coupled (Ar_meta, Ar_res4, Ar_res2) solve. Each species keeps exactly
    // the scalar SG operator, sinks and sources of heavy(); only the linked
    // conversions -ar_cross*vol (times W for element transport) enter the
    // off-diagonal entries of the 3x3 nodal block. Direct block LDU plus one
    // FP64 iterative refinement step; the edge flux record is unchanged.
    void ar_block(const std::array<NeutralResult*,3>& res){
        const std::array<int,3> js{0,3+idx_res4,3+idx_res2};
        for(int b=0;b<3;++b)heavy(js[b],*ar_work[b],*res[b],false,true);
        auto& A=*ar_system;
        auto assemble=[&](double inv_dt){
            A.clear();
            for(int i=0;i<n;++i){
                double w=gas_mix.active?gas_mix.W[i]:1.;
                for(int a=0;a<3;++a){
                    A.diagonal[i](a,a)=ar_work[a]->op.a(i,i)+inv_dt*g.vol[i]*w;
                    A.b[i][a]=ar_work[a]->source[i]+inv_dt*g.vol[i]*ar_density(a)[i];
                    for(int b=0;b<3;++b)if(b!=a)A.diagonal[i](a,b)=-ar_cross[a][b][i]*g.vol[i]*w;
                }
            }
            // Operator::flux: row i gets a_ij u_j + adv (u_i+u_j), row j the
            // negative advective part. Links satisfy i<j, so above[k] is (i,j).
            for(size_t e=0;e<g.links.size();++e){
                auto [i,j,di,dj,k,c]=g.links[e];
                for(int a=0;a<3;++a){
                    const auto& op=ar_work[a]->op;
                    double off=op.a.a[k],f=op.adv[e];
                    A.diagonal[i](a,a)+=f;A.above[k](a,a)+=off+f;
                    A.diagonal[j](a,a)-=f;A.below[k](a,a)+=off-f;
                }
            }
        };
        auto solve=[&](){
            for(int i=0;i<n;++i)require(A.diagonal[i].allFinite() && A.b[i].allFinite(),
                                        "Non-finite coupled Ar(4s) transport system");
            A.factor();
            auto y=A.solve(A.b);
            auto r=A.apply(y);
            for(int i=0;i<n;++i)r[i]=A.b[i]-r[i];
            auto dy=A.solve(r);
            for(int i=0;i<n;++i)y[i]+=dy[i];
            return y;
        };
        assemble(0.);
        // Global balance of the current (frozen) state in the same sense as
        // the *_balance_error diagnostics: (gain - consumption)/max(...).
        // It enters the outer residual so a damped update below cannot hide
        // an unconverged slow Ar(4s) mode (the uncoupled Jacobi lag did).
        {
            Blocks<3>::Vector state(n);
            for(int i=0;i<n;++i){
                double w=gas_mix.active?gas_mix.W[i]:1.;
                for(int a=0;a<3;++a)state[i][a]=ar_density(a)[i]/w;
            }
            auto used=A.apply(state);
            double worst=0.;
            for(int a=0;a<3;++a){
                double gain=0.,cons=0.;
                for(int i=0;i<n;++i){gain+=A.b[i][a];cons+=used[i][a];}
                worst=std::max(worst,std::abs(gain-cons)/std::max({gain,cons,1.}));
            }
            res[0]->stats["ar_res_balance_residual"]=worst;
        }
        auto y=solve();
        // Pseudo-transient continuation of the slow Ar(4s) inventory. With
        // the mixing implicit, the frozen-plasma equilibrium y* responds to
        // ne and Te at once; where electron mixing is much faster than the
        // Ar* residence time (high ne, e.g. 200 mTorr) the stepwise-
        // ionization feedback makes the outer Picard/Anderson map unstable.
        // One backward-Euler step dt = s*max(tau, R0/nu_mix), with
        // tau = sum(y* vol)/sum(source) (residence time of the frozen
        // problem) and nu_mix the Ar_meta -> Ar_res conversion frequency,
        // keeps the mixing equilibrated, moves the slow total mode partially
        // only when nu_mix*tau > R0 (ar_res_stiffness_floor, default 5; 200
        // mTorr pure Ar ~16-21, 20-50 mTorr and Yasaka <2), and vanishes at
        // the fixed point. s = ar_res_dt_scale (default 0.5, 0 = exact).
        double scale=get(p,"ar_res_dt_scale",.5);
        if(scale>0.){
            double inventory=0.,gain=0.,meta=0.,mixing=0.;
            for(int i=0;i<n;++i){
                double w=gas_mix.active?gas_mix.W[i]:1.;
                for(int a=0;a<3;++a){
                    inventory+=g.vol[i]*w*std::max(0.,y[i][a]);
                    gain+=ar_work[a]->source[i];
                }
                double m0=g.vol[i]*w*std::max(0.,y[i][0]);
                meta+=m0;mixing+=m0*(ar_cross[1][0][i]+ar_cross[2][0][i]);
            }
            double stiff=get(p,"ar_res_stiffness_floor",5.);
            double tau=inventory/gain,floor=meta>0. && mixing>0.?stiff*meta/mixing:0.;
            if(inventory>0. && gain>0. && std::isfinite(tau)){
                // Piecewise-constant step (hysteresis factor 2) keeps the
                // outer fixed-point map smooth for Anderson mixing.
                double dt=scale*std::max(tau,floor);
                if(!(ar_dt>0.) || dt>2.*ar_dt || dt<.5*ar_dt)ar_dt=dt;
                res[0]->stats["ar_res_pseudo_dt"]=ar_dt;
                res[0]->stats["ar_res_stiffness"]=floor>0.?stiff*tau/floor:0.;
                assemble(1./ar_dt);
                y=solve();
            }
        }
        for(int b=0;b<3;++b){
            Vec x(n);
            for(int i=0;i<n;++i)x[i]=y[i][b]*(gas_mix.active?gas_mix.W[i]:1.);
            bound(js[b],x,res[b]->stats);
            res[b]->density=std::move(x);
        }
    }
    // The Jacobian and residual use concentrations for mixture transport.
    // work[a] already contains every external source and diagonal loss.
    void triplet_block(const std::array<NeutralResult*,3>& res,bool audit=false){
        constexpr int js[]={1,3,4};
        auto& work=triplet_work;
        auto& stats=res[0]->stats;
        auto weight=[&](int i){return gas_mix.active?gas_mix.W[i]:1.;};
        using State3=std::array<Vec,3>;
        State3 old{u.N2A,u.aux[0],u.aux[1]};
        for(int a=0;a<3;++a){
            heavy(js[a],*work[a],*res[a],false,true);
            for(int i=0;i<n;++i)old[a][i]/=weight(i);
        }
        std::array<double,3> initial_norm{};
        auto residual=[&](const State3& y,double inv_dt,bool report){
            double global=0.,local=0.;
            for(int a=0;a<3;++a){
                auto used=work[a]->op.flux(y[a]);
                double net=0.,abs_sum=0.,scale=0.;
                for(int i=0;i<n;++i){
                    const auto& c=triplet.cells[i];
                    double w=weight(i),vw=g.vol[i]*w;
                    double prod=work[a]->source[i];
                    for(int b=0;b<3;++b)prod+=vw*c.gain[a][b]*y[b][i];
                    double pool=vw*c.pool[a]*w*sq(y[0][i]);
                    double rhs=prod+std::max(0.,pool)+inv_dt*vw*old[a][i];
                    double lhs=used[i]-std::min(0.,pool)+inv_dt*vw*y[a][i];
                    double d=lhs-rhs;
                    require(std::isfinite(d),"Nonfinite triplet residual");
                    net+=d;abs_sum+=std::abs(d);scale+=rhs;
                }
                double norm=std::max({1.,scale,scale+net});
                // Keep the line-search norm fixed. Normalizing a trial
                // by its own source produces a plateau when a species is
                // initially absent and all of its source is internal.
                if(!report){
                    if(!initial_norm[a])initial_norm[a]=norm;
                    norm=initial_norm[a];
                }
                global=std::max(global,std::abs(net)/norm);
                local=std::max(local,abs_sum/norm);
            }
            if(report){
                stats["triplet_local_residual"]=local;
                stats["triplet_global_residual"]=global;
            }
            return local;
        };
        residual(old,0.,true);
        if(audit)return;
        State3 y=old;
        double inv_dt=triplet_inv_dt;
        for(int i=0;i<n;++i){
            double w=weight(i),k=-triplet.cells[i].pool[0]*g.vol[i];
            double nu=work[0]->sink[i]/w+inv_dt*g.vol[i];
            double src=work[0]->source[i]+inv_dt*g.vol[i]*w*old[0][i];
            if(src>0. && k>0.){
                double seed=2.*src/(nu+std::sqrt(sq(nu)+4.*k*src))/w;
                if(y[0][i]<.1*seed)y[0][i]=seed;
            }
        }
        auto& J=*triplet_system;
        double err=residual(y,inv_dt,false);
        for(int step=0;step<24 && err>1.e-10;++step){
            J.clear();
            for(int i=0;i<n;++i){
                double w=weight(i),vw=g.vol[i]*w;
                const auto& c=triplet.cells[i];
                for(int a=0;a<3;++a){
                    J.diagonal[i](a,a)=work[a]->op.a(i,i)+inv_dt*vw;
                    for(int b=0;b<3;++b)J.diagonal[i](a,b)-=c.gain[a][b]*vw;
                    // Newton equation for the new state, J(y) y_new =
                    // source - V p n_A^2. p_A is negative (two A consumed).
                    J.diagonal[i](a,0)-=2.*c.pool[a]*vw*w*y[0][i];
                    J.b[i][a]=work[a]->source[i]+inv_dt*vw*old[a][i]-c.pool[a]*vw*w*sq(y[0][i]);
                }
            }
            for(size_t e=0;e<g.links.size();++e){
                auto [i,j,di,dj,k,c]=g.links[e];
                for(int a=0;a<3;++a){
                    const auto& op=work[a]->op;
                    double off=op.a.a[k],f=op.adv[e];
                    J.diagonal[i](a,a)+=f;J.above[k](a,a)+=off+f;
                    J.diagonal[j](a,a)-=f;J.below[k](a,a)+=off-f;
                }
            }
            try{J.factor();}
            catch(const std::runtime_error& failure){
                if(std::string_view(failure.what())!="Singular block in the transport Jacobian")throw;
                break;
            }
            auto candidate=J.solve(J.b);
            State3 trial=y;
            bool accepted=false;
            for(double alpha=1.;alpha>1.e-7;alpha*=.5){
                bool positive=true;
                for(int a=0;a<3;++a)for(int i=0;i<n;++i){
                    double z=std::lerp(y[a][i],candidate[i][a],alpha);
                    if(!std::isfinite(z))positive=false;
                    // Project trial values only. A Newton linearization
                    // of A² may predict a negative B or C in a depleted
                    // cell. Accept only a decrease of the true equations.
                    trial[a][i]=std::max(0.,z);
                }
                if(!positive)continue;
                double next=residual(trial,inv_dt,false);
                if(next<err){
                    y.swap(trial);err=next;accepted=true;break;
                }
            }
            stats["triplet_newton_steps"]=step+1;
            if(!accepted)break;
        }
        initial_norm={};
        err=residual(y,inv_dt,false);
        stats["triplet_newton_error"]=err;
        if(!(err<1.e-8)){
            // Keep a failed block step out of the outer acceleration history.
            stats["triplet_fallback"]=1.;
            for(int a=0;a<3;++a)res[a]->density=heavy(js[a],*work[a],*res[a]);
            return;
        }
        stats["triplet_fallback"]=0.;
        for(int a=0;a<3;++a){
            for(int i=0;i<n;++i)y[a][i]*=weight(i);
            bound(js[a],y[a],res[a]->stats);
            res[a]->density=std::move(y[a]);
        }
    }
    static constexpr double steady_triplet_threshold=.01;
    bool triplet_damping(double outer){
        if(!triplet_system)return false;
        bool restart=false;
        if(get(v,"triplet_fallback")){
            ++v["triplet_fallbacks"];restart=true;
        }
        // If another equation is still settling, the pseudo-step is
        // protecting the outer feedback. Ramp it sooner when A,B,C are
        // themselves limiting convergence.
        bool limiting=get(v,"triplet_local_residual")>=.5*outer;
        if(triplet_inv_dt>0.){
            ++v["triplet_ptc_steps"];
            ++triplet_damped;
        }
        if(outer>1.4*triplet_previous || restart)++triplet_swings;
        else if(outer<.7*triplet_previous && triplet_swings>0)--triplet_swings;
        triplet_previous=outer;
        if(triplet_swings>=3 && !triplet_inv_dt){
            // Inverse residence time, determined from the A population.
            double total=dot(u.N2A,g.vol);
            if(total>0.)triplet_inv_dt=sum(triplet_work[0]->source)/total;
            triplet_swings=0;triplet_damped=0;restart=true;
        }else if(triplet_inv_dt && (outer<steady_triplet_threshold || triplet_damped>=96 || (limiting && triplet_damped>=24))){
            // A small initial inventory can make the first residence
            // time arbitrarily short. Always retry the steady map.
            triplet_inv_dt=0.;triplet_swings=0;restart=true;
        }else if(triplet_inv_dt && limiting && triplet_damped%8==0){
            triplet_inv_dt*=.25;
            restart=true;
        }
        return restart;
    }
    Vec unconstrained_te;
    Vec next_hi;
    Vec vibration_v4(bool report,const Vec& wind){
        using System=Blocks<2>;
        using Pair=System::V;
        using Field=System::Vector;
        std::vector<V4Cell> cells(n);
        Field x(n);
        int nt_v4=std::min(omp_get_max_threads(),std::max(1,n/32));
        std::vector<std::exception_ptr> errors(n);
        auto each_node=[&](auto&& compute){
            #pragma omp parallel for schedule(static) num_threads(nt_v4) if(!omp_in_parallel() && nt_v4>1)
            for(int i=0;i<n;++i){
                try{compute(i);}
                catch(...){errors[i]=std::current_exception();}
            }
            for(auto& error:errors)if(error)std::rethrow_exception(error);
        };
        double inlet=sum(g.inlet);
        auto eq=Vibrations::thermal_v4(Tin);
        Pair feed=flow*gas_mix.Nin*fraction*Pair(eq.lo,eq.hi);
        each_node([&](int i){
            x[i]<<u.ev[i],u.ev_hi[i];
            auto& c=cells[i];
            double gasN=std::max(N2[i],1.);
            c.count=gasN*g.vol[i];
            c.bath=vib.bath(u.Tg[i],Ar[i],N2[i],u.N[i],1.,u.Te[i]);
            c.feed=feed*(inlet>0?g.inlet[i]/inlet:0.);
            auto k=local_rates(i,u.Te[i]);
            c.up=ne[i]*k.vibr;c.down=-ne[i]*k.super;
            c.other=rx.destruction[Mechanism::Nitrogen2][i]+u.ni[2][i]*exchange+
                ne[i]*(k.ion[1]+k.di+k.diss+k.exc_A+k.exc_B+k.exc_C+(n_resolved?k.n2ap:0.));
            if(cluster)c.other+=k3m[i]*u.ni[1][i];  // N2+ + N2 + M -> N4+ consumes one N2(X)
            if(arn && N2[i]>0.)c.other+=arn->hot[i]*u.ni[0][i]/N2[i];
            c.injection=rx.vib[i]/gasN;
            double diffusion=get(p,"binary_diffusion",2.e-5)*std::pow(u.Tg[i]/300.,1.75)*101325./pressure;
            D[i]=gasN*diffusion;
            c.outlet=per_area*g.exit[i]*gas_mix.Nin*(gas_mix.active?gasN/gas_mix.W[i]:fraction);
            auto areas=surfaces(i);
            c.surface=0.;
            for(int side=0;side<3;++side){
                double gamma=vib.quench[side],speed=gamma*thermal(u.Tg[i],masses[1]);
                if(rx.two_stream)speed*=2./(2.-gamma);
                if(!side)speed/=1.+speed*get(p,"sheath_height")/diffusion;
                c.surface+=areas[side]*gasN*speed;
            }
            sink[i]=c.surface+c.outlet;
            if(prior_step){
                c.feed+=g.vol[i]*inv_step*prior_n2[i]*Pair(prior_step->ev[i],prior_step->ev_hi[i]);
                sink[i]+=c.count*inv_step;
            }
            c.ar_plus=u.ni[0][i];c.n2_plus=u.ni[1][i];c.n_plus=u.ni[2][i];
            c.hot=two_group?hot[i]:0.;
            c.cex_rate=cex;
        });
        auto rates_at=[&](int i,const Pair& z,Vibrations::Row* population=nullptr){
            return evaluate_v4_cell_rates(vib,cells[i],z,u.ev[i],cex!=0.,two_group,
                                          r26_rate,k_ch_eff,k_hc,population);
        };

        // Lift the same SG edge stencil to both energy components.
        op.assemble(D,sink,nullptr,false,&wind);
        System A(g.pattern);
        A.clear();
        for(int i=0;i<n;++i)A.diagonal[i].diagonal().setConstant(op.a(i,i));
        for(size_t e=0;e<g.links.size();++e){
            auto [i,j,di,dj,k,w]=g.links[e];
            double f=op.adv[e];
            A.diagonal[i].diagonal().array()+=f;A.diagonal[j].diagonal().array()-=f;
            A.above[k].diagonal().setConstant(op.a.a[k]+f);
            A.below[k].diagonal().setConstant(op.a.a[k]-f);
        }
        const auto transport=A.diagonal;
        Field source0(n);
        V4Budget budget;
        double cold=0.;
        std::vector<V4Rates> initial(n);
        std::vector<Vibrations::Row> pop0(n);
        each_node([&](int i){
            initial[i]=rates_at(i,x[i],&pop0[i]);
            source0[i]=initial[i].net;
        });
        for(int i=0;i<n;++i)budget.add(cells[i],initial[i],x[i],sink[i],N2[i],g.vol[i]);
        const auto& scale=budget.scale;
        v["vibration_lo_error"]=budget.balance[0]/scale[0];
        v["vibration_hi_error"]=budget.balance[1]/scale[1];
        v["vibration_error"]=budget.balance.sum()/std::max(1.,budget.input+feed.sum());
        if(prior_step){
            double store=0.;
            for(int i=0;i<n;++i)store+=g.vol[i]*inv_step*(N2[i]*x[i].sum()-
                prior_n2[i]*(prior_step->ev[i]+prior_step->ev_hi[i]));
            v["vibration_storage_W"]=q*store;
            v["vibration_error"]=budget.balance.sum()/std::max({1.,budget.input+feed.sum(),std::abs(store)});
        }
        if(report){
            Vec tv(n),th(n),tail(n),pop(n),ct(n),vt(n),vvfield(n),ev(n),extra(n),excited(n);
            Vec events(n),diss_power(n),pump_hi(n);
            for(int i=0;i<n;++i){
                const auto& a=vib.gas[i];
                events[i]=N2[i]*a.escape_rate;
                diss_power[i]=q*N2[i]*initial[i].s.diss_energy;
                pump_hi[i]=q*N2[i]*initial[i].pump_hi;
                tv[i]=a.T;th[i]=a.T_high;tail[i]=a.last;pop[i]=a.p14_24;ct[i]=a.cx;
                vt[i]=q*N2[i]*a.vt;vvfield[i]=q*N2[i]*a.q_vv;
                ev[i]=q*N2[i]*(cells[i].up-cells[i].down);
                excited[i]=N2[i]*(1-a.p0);
                extra[i]=local_rates(i,u.Te[i]).cold;cold+=ne[i]*g.vol[i]*extra[i];
            }
            auto& y=result.nodes;
            y["Tv"]=m.extend(tv);y["Tv_high"]=m.extend(th);
            y["ev_lo"]=m.extend(u.ev);y["ev_hi"]=m.extend(u.ev_hi);
            y["p14_24"]=m.extend(pop);y["N2_vibrational"]=m.extend(excited);
            y["q_vt"]=m.extend(vt);y["q_vv"]=m.extend(vvfield);y["q_ev"]=m.extend(ev);
            y["vibration_diss_rate"]=m.extend(events);
            y["q_vibration_diss"]=m.extend(diss_power);
            v["vibration_escape_s"]=dot(g.vol,events);
            if(vib.products){
                v["vibration_N2_loss_s"]=v["vibration_escape_s"];
                v["vibration_N_source_s"]=2.*v["vibration_N2_loss_s"];
            }
            if(vib.resolved_pump){
                y["q_ev_hi"]=m.extend(pump_hi);
                v["vibration_pump_hi_W"]=dot(g.vol,pump_hi);
                v["vibration_pump_lo_W"]=dot(g.vol,ev)-v["vibration_pump_hi_W"];
            }
            y["eedf_extrapolation"]=m.extend(extra);y["k_Ar_charge"]=m.extend(ct);
            v["vibration_input_W"]=budget.input*q;v["superelastic_W"]=budget.recover*q;
            v["vibration_vt_W"]=budget.cool*q+budget.vv;v["vibration_vv_W"]=budget.vv;
            v["vibration_diss_W"]=budget.diss*q;v["vibration_chemical_W"]=budget.react*q;
            v["vibration_exhaust_W"]=budget.out*q;v["vibration_inlet_W"]=feed.sum()*q;
            v["vibration_wall_W"]=budget.wall*q;v["vibration_J"]=budget.total*q;
            v["vibration_tail_max"]=maximum(tail);v["vibration_cold_fraction"]=cold/dot(ne,g.vol);
            v["vibration_T_max"]=maximum(tv);v["vibration_T_avg"]=dot(g.vol,tv)/sum(g.vol);
            v["vibration_T_high_max"]=maximum(th);v["p14_24_avg"]=dot(g.vol,pop)/sum(g.vol);
            if(v["vibration_cold_fraction"]>1.e-10)result.warnings.push_back("cold_eedf");
            if(maximum(tail)>.01)result.warnings.push_back("vibration_tail");
            return {};
        }

        std::vector<Vibrations::Row> trial_pop(n);
        std::vector<V4Rates> trial_rates(n);
        auto residual=[&](const Field& z,Field& rhs,Field& src,bool reuse=false){
            rhs=A.apply(z);
            Pair norm=Pair::Zero();
            each_node([&](int i){
                if(!reuse){
                    trial_rates[i]=rates_at(i,z[i],&trial_pop[i]);
                    src[i]=trial_rates[i].net;
                }
                rhs[i]=cells[i].count*src[i]+cells[i].feed-rhs[i];
            });
            for(int i=0;i<n;++i)norm+=rhs[i].cwiseAbs();
            // Use a common energy scale during ignition. A nearly empty
            // high band can grow by orders of magnitude in one Newton step.
            return norm.sum()/scale.sum();
        };
        Pair inv(1./vib.E46[7],1./vib.E46[45]);
        Field trial(n),rhs,trial_rhs,trial_src(n);
        double norm=residual(x,rhs,source0,true),inv_dt=norm>1.e-4?2000.:1.;
        constexpr double goal=1.e-9;
        double outer=get(v,"residual",1.);
        double tol=strict_inner || outer<1.6*get(p,"tolerance",.001) ? goal :
                   std::clamp(1.e-4*outer,goal,1.e-6);
        for(int iter=0;iter<16 && norm>tol;++iter){
            each_node([&](int i){
                double slack=std::max(0.,1-inv.dot(x[i]));
                A.diagonal[i].diagonal().array()+=cells[i].count*inv_dt;
                for(int j=0;j<2;++j){
                    double step=1.e-6*std::max(1.e-6,x[i][j]);
                    Pair z=x[i];
                    double dl=std::min(step,x[i][j]),dr=std::min(step,slack/inv[j]);
                    double delta=dr>0 && dr>=dl?dr:-dl;
                    if(delta==0.)continue;
                    z[j]+=delta;
                    A.diagonal[i].col(j)-=cells[i].count*(rates_at(i,z).net-source0[i])/delta;
                }
            });
            A.factor();
            auto dx=A.solve(rhs);
            A.diagonal=transport;
            double alpha=1.;
            auto limit=[&](double mass,double delta){
                if(delta<0)alpha=std::min(alpha,.99*mass/(-delta));
            };
            for(int i=0;i<n;++i){
                for(int j=0;j<2;++j)limit(x[i][j],dx[i][j]);
                limit(1-inv.dot(x[i]),-inv.dot(dx[i]));
            }
            bool accepted=false;
            for(;alpha>=.03125;alpha*=.5){
                for(int i=0;i<n;++i)trial[i]=x[i]+alpha*dx[i];
                double next=residual(trial,trial_rhs,trial_src);
                // Test the fully nonlinear backward Euler residual. In a
                // stiff exchange transient the steady residual can initially
                // grow while moving between conditional branches.
                double transient=0.;
                for(int i=0;i<n;++i)
                    transient+=(trial_rhs[i]-cells[i].count*inv_dt*(trial[i]-x[i])).lpNorm<1>();
                if(next<norm || transient<norm*scale.sum()*(1.-.1*alpha)){
                    x.swap(trial);rhs.swap(trial_rhs);source0.swap(trial_src);
                    pop0.swap(trial_pop);initial.swap(trial_rates);
                    norm=next;accepted=true;break;
                }
            }
            if(!accepted)inv_dt=std::max(100.,inv_dt*5.);
            else if(alpha<.25)inv_dt=std::max(100.,inv_dt*2.);
            else inv_dt*=norm<.001?.1:.25;
        }
        v["vibration_newton_residual"]=norm;
        vibration_inexact=!(std::isfinite(norm) && norm<=goal);
        v["vibration_newton_exhausted"]+=double(!(std::isfinite(norm) && norm<=tol));
        Vec next(n);next_hi.resize(n);
        each_node([&](int i){
            next[i]=x[i][0];next_hi[i]=x[i][1];
            vib.update_v4_cached(i,pop0[i],initial[i].s,cex);
        });
        return next;
    }

    // Conserve vibrational energy of the ground electronic manifold.
    // Unknown is eV per N2(X). Use the *actual* ground-state molecular
    // number flux from the elemental solve plus diffusive mixing of Ev.
    // Newly produced molecules enter v=0, apart from gas at the inlet.
    Vec vibration(bool report=false){
        if(!vib.active)return {};
        Vec wind;
        if(!gas_mix.active){
            wind=g.wind;
            for(double& x:wind)x*=gas_mix.Nin*fraction;
        }
        if(vib.v4_active)return vibration_v4(report,gas_mix.active?gas_mix.nitrogen_flux:wind);
        double feed=flow*gas_mix.Nin*fraction*vib.inlet;
        double inlet=sum(g.inlet);
        double excite=0.,recover=0.,react=0.,cool=0.,out=0.,cold=0.,total=0.,wall=0.;
        Vec Tv(n),excited(n),tail(n),Qvt(n),Qev(n),extrapolated(n),ct(n);
        Vec Qvv(report && vib.vv_active?n:0);
        double vv_total=0.;
        for(int i=0;i<n;++i){
            double local=u.ev[i];
            double gasN=std::max(N2[i],1.);
            double count=gasN*g.vol[i];
            auto& a=vib.gas[i];
            auto k=local_rates(i,u.Te[i]);
            double up=ne[i]*k.vibr,down=-ne[i]*k.super;
            double energy=up-down;
            double other=rx.destruction[Mechanism::Nitrogen2][i]+u.ni[2][i]*exchange+
                         ne[i]*(k.ion[1]+k.di+k.diss+k.exc_A+k.exc_B+k.exc_C+(n_resolved?k.n2ap:0.));
            if(cluster)other+=k3m[i]*u.ni[1][i];  // N2+ + N2 + M -> N4+ consumes one N2(X)
            if(arn && N2[i]>0.)other+=arn->hot[i]*u.ni[0][i]/N2[i];
            double ct_loss=a.cx_energy*u.ni[0][i];
            // Reaction-network vibrational injection (e.g. N2(A) pooling) is
            // already in eV/m^3/s; convert to per-N2(X) molecule.
            double rx_vib=rx.vib[i]/gasN;
            double vib_gain=std::max(0.,rx_vib),vib_loss=std::max(0.,-rx_vib);
            // eV per ground-state molecule per second. Only R26 samples v=4..6.
            ct_loss+=r26_rate*a.e46*u.ni[2][i];
            double returned=0.;
            if(two_group){
                double quantum=u.ni[1][i]*N2[i]*vib.e1/gasN;
                returned=quantum*hot[i]*a.p0*k_hc;
                ct_loss+=quantum*(1.-hot[i])*(1.-a.p0)*k_ch_eff;
            }
            double chemical=local*other+ct_loss+vib_loss-returned-vib_gain;
            double diffusion=get(p,"binary_diffusion",2.e-5)*std::pow(u.Tg[i]/300.,1.75)*101325./pressure;
            D[i]=gasN*diffusion;
            double outlet=per_area*g.exit[i]*gas_mix.Nin*(gas_mix.active?gasN/gas_mix.W[i]:fraction);
            double surface=0.;
            auto areas=surfaces(i);
            for(int side=0;side<3;++side){
                double gamma=vib.quench[side];
                double speed=gamma*thermal(u.Tg[i],masses[1]);
                if(rx.two_stream)speed*=2./(2.-gamma);
                if(!side)speed/=1.+speed*get(p,"sheath_height")/diffusion;
                surface+=areas[side]*gasN*speed;
            }
            // Recoverable power and reaction removal are linearized as
            // implicit sinks to keep energy positive during ignition.
            double inv=1./std::max(1.e-25,local);
            double resistance=count*(other+(std::max(0.,a.vt)+down+ct_loss+vib_loss)*inv);
            sink[i]=resistance+outlet+surface;
            source[i]=count*(up+returned+vib_gain-std::min(0.,a.vt))+(inlet>0.?feed*g.inlet[i]/inlet:0.);
            if(vib.vv_active){
                double loss=N2[i]*a.vv; // eV per N2(X) per second
                sink[i]+=count*std::max(0.,loss)*inv;
                source[i]-=count*std::min(0.,loss);
                vv_total+=count*loss;
                if(report)Qvv[i]=q*N2[i]*loss;
            }
            excite+=count*up;recover+=count*down;
            react+=count*chemical;cool+=count*a.vt;
            wall+=surface*local;out+=outlet*local;
            if(report){
                total+=count*local;
                Tv[i]=a.T;ct[i]=a.cx;
                excited[i]=(1.-a.p0)*gasN;tail[i]=a.last;
                Qvt[i]=gasN*a.vt*q;Qev[i]=gasN*energy*q;
                cold+=ne[i]*g.vol[i]*k.cold;extrapolated[i]=k.cold;
            }
        }
        // The existing power ledger uses vibration_vt_W for all transfer
        // to translation. vibration_vv_W is the V-V share of that total.
        if(vib.vv_active)cool+=vv_total;
        double input=excite+feed,released=recover+react+cool+wall+out;
        v["vibration_error"]=(input-released)/std::max({1.,input,released});
        if(prior_step){
            double store=0.;
            for(int i=0;i<n;++i){
                double old=prior_n2[i]*prior_step->ev[i];
                store+=g.vol[i]*inv_step*(N2[i]*u.ev[i]-old);
                sink[i]+=g.vol[i]*inv_step*N2[i];
                source[i]+=g.vol[i]*inv_step*old;
            }
            v["vibration_storage_W"]=q*store;
            v["vibration_error"]=(input-released-store)/std::max({1.,input,released,std::abs(store)});
        }
        if(report){
            v["vibration_input_W"]=excite*q;
            v["superelastic_W"]=recover*q;
            v["vibration_vt_W"]=cool*q;
            v["vibration_chemical_W"]=react*q;
            v["vibration_exhaust_W"]=out*q;
            v["vibration_inlet_W"]=feed*q;
            v["vibration_wall_W"]=wall*q;
            v["vibration_J"]=total*q;
            v["vibration_tail_max"]=maximum(tail);
            v["vibration_cold_fraction"]=cold/dot(ne,g.vol);
            v["vibration_T_max"]=maximum(Tv);
            v["vibration_T_avg"]=dot(g.vol,Tv)/sum(g.vol);
            auto& y=result.nodes;
            y["Tv"]=m.extend(Tv);y["N2_vibrational"]=m.extend(excited);
            y["q_vt"]=m.extend(Qvt);y["q_ev"]=m.extend(Qev);
            if(vib.vv_active){
                v["vibration_vv_W"]=vv_total*q;
                y["q_vv"]=m.extend(Qvv);
            }
            y["eedf_extrapolation"]=m.extend(extrapolated);
            y["k_Ar_charge"]=m.extend(ct);
            if(v["vibration_cold_fraction"]>1.e-10)result.warnings.push_back("cold_eedf");
            if(v["vibration_tail_max"]>.01)result.warnings.push_back("vibration_tail");
            result.warnings.push_back("vibration_thermal");
            return {};
        }
        op.assemble(D,sink,nullptr,false,gas_mix.active?&gas_mix.nitrogen_flux:&wind);
        Vec next=op.solve(source);
        for(double& x:next)x=std::clamp(x,1.e-20,vib.E.back());
        return next;
    }
    Vec heat(TransportWork& work,Values& v,bool diagnostics=false){
        auto& [op,D,sink,source]=work;
        if(!get(p,"gas_heat")){
            if(vib.v4_active)v["gas_energy_error"]=0.; // prescribed isothermal bath
            return Vec(n,Tin);
        }
        double cp=kb*(2.5+fraction)*pressure/(kb*Tin);
        double inlet_heat=flow>0?flow/sum(g.inlet)*Tin:0.;
        double deposited=0.,removed=0.,exhausted=0.;
        double vv_gas_W=0.,rot_gas_W=0.;
        bool reversible=get(p,"rotation_reversible")!=0.;
        for(int i=0;i<n;++i){
            double T=u.Tg[i];
            double h=wall_heat(T,Ar[i]+u.ArM[i],N2[i]+u.N2A[i],u.N[i]);
            for(size_t j=0;j<u.aux.size();++j)
                h+=2*kb*u.aux[j][i]*thermal(T,rx.tracers[j].mass());
            D[i]=(.0177+.008*fraction)*std::pow(T/300.,.75)/cp;
            double wat=per_area*g.exit[i];
            sink[i]=wat;
            double temperature_source=inlet_heat*g.inlet[i];
            auto area=surfaces(i);
            for(int j=0;j<3;++j){
                const auto &wall=rx.walls[j];
                double a=h*area[j]*wall.accommodation;
                if(j==0)a/=1.+get(p,"sheath_height")*h*wall.accommodation/(D[i]*cp);
                sink[i]+=a/cp;
                temperature_source+=a*wall.T/cp;
                removed+=a*(T-wall.T);
            }
            exhausted+=wat*(T-Tin)*cp;
            double watts=ne[i]*q*elastic(i,u.Te[i],local_rates(i,u.Te[i]))+q*rx.heat[i];
            if(reversible){
                double rot=q*N2[i]*ne[i]*local_rates(i,u.Te[i]).rot;
                watts+=rot;rot_gas_W+=rot*g.vol[i];
                if(vib.active)watts+=q*N2[i]*vib.gas[i].vt;
            }else if(vib.active)watts+=q*N2[i]*(vib.gas[i].vt+ne[i]*local_rates(i,u.Te[i]).rot);
            if(vib.vv_active){
                double vv_w=q*N2[i]*(vib.v4_active?vib.gas[i].q_vv:N2[i]*vib.gas[i].vv);
                watts+=vv_w;
                vv_gas_W+=vv_w*g.vol[i];
            }
            if(charge)watts+=q*ion_work[i]/g.vol[i];
            if(charge && !charge->kinetic_divergence().empty())watts-=charge->kinetic_divergence()[i]/g.vol[i];
            Qi[i]=watts;
            deposited+=watts*g.vol[i];
            source[i]=temperature_source+watts*g.vol[i]/cp;
        }
        v["gas_deposited_W"]=deposited;v["gas_walls_W"]=removed;v["gas_exhaust_W"]=exhausted;
        if(reversible && diagnostics)v["gas_rotation_W"]=rot_gas_W;
        if(vib.vv_active)v["gas_vv_W"]=vv_gas_W;
        v["gas_energy_error"]=(deposited-removed-exhausted)/std::max({1.e-6,std::abs(deposited),std::abs(removed),std::abs(exhausted)});
        if(prior_step){
            double store=0.;
            for(int i=0;i<n;++i){
                double coeff=g.vol[i]*inv_step;
                store+=cp*coeff*(u.Tg[i]-prior_step->Tg[i]);
                sink[i]+=coeff;source[i]+=coeff*prior_step->Tg[i];
            }
            v["gas_storage_W"]=store;
            v["gas_energy_error"]=(deposited-removed-exhausted-store)/
                std::max({1.e-6,std::abs(deposited),std::abs(removed),std::abs(exhausted),std::abs(store)});
        }
        if(diagnostics){
            op.assemble(D,sink,nullptr,true);
            v["gas_heat_local_residual"]=imbalance(op.flux(u.Tg),source,
                std::max({std::abs(deposited),std::abs(removed),std::abs(exhausted),1.e-6})/cp);
            return {};
        }
        auto y=op.transport(D,source,sink,nullptr,true,nullptr,transport_tol);
        v["thermal_limited"]=(minimum(y)<100 || maximum(y)>5000);
        for(double& T:y)T=std::clamp(T,100.,5000.);
        return y;
    }
    double iterate(double relax){
        double previous=get(v,"residual",1.);
        transport_tol=transport_goal;
        if(get(p,"transport_adaptive") && !strict_inner &&
           previous>std::max(.01,5.*get(p,"tolerance",.001))){
            transport_tol=std::clamp(sq(2.e-5*previous),transport_goal,1.e-12);
            ++v["transport_relaxed_iters"];
        }
        v["transport_rel_tol_max"]=std::max(v["transport_rel_tol_max"],transport_tol);
        update();excitation(false);project_current();
        timer("seconds_projection");
        Vec T=energy();
        timer("seconds_electron_energy");
        IonVecs ni;
        BulkState next;
        balances();
        if(charge){
            next=charge->solve({u.phi,u.electron,u.ni},coefficients(T),v,(int)get(p,"charge_iterations",4));
            ni=std::move(next.ions);
        }else ni=particles(T);
        timer("seconds_continuity");
        Stopwatch neutral_timer;
        // Fixed order matches the serial elemental balance: N, Ar*, N2(A),
        // gas temperature, then tracers in reaction-network order.
        int jobs=4+(int)u.aux.size();
        std::vector<NeutralResult> results(jobs);
        // Phase 2B: ground N is solved after the batch with the fresh N(2D),
        // N(2P) wall return, followed by a few serial Gauss-Seidel sweeps of
        // the N -> N(2D,2P) -> wall -> N loop (round-trip gain near one when
        // gamma_N is small). The sweeps do not change the fixed point.
        bool deferred=n_resolved && n_wall_return;
        // The coupled Ar(4s) block runs as the Ar_meta job (private
        // workspaces); the two resonant tracer jobs are folded into it.
        Vec vib_energy,mixture;
        if(vib.v4_active && !gas_mix.active){
            vib_energy=vibration();
            v["seconds_neutral_vibration"]+=neutral_timer.lap();
        }
        parallel_jobs(jobs,neutral_workers,[&](int job,int worker){
            if(job==3 && vib.v4_active && gas_mix.active)return;
            if(deferred && job==0)return;
            if(triplet_system && (job==4 || job==5))return;
            if(ar_coupled && (job==4+idx_res4 || job==4+idx_res2))return;
            auto& work=worker?*neutral_extra[worker-1]:primary;
            auto& r=results[job];
            Stopwatch clock;
            if(triplet_system && job==2)triplet_block({&results[2],&results[4],&results[5]});
            else if(ar_coupled && job==1)ar_block({&results[1],&results[4+idx_res4],&results[4+idx_res2]});
            else r.density=job==3?heat(work,r.stats):heavy(job==0?2:job-1,work,r);
            r.seconds=clock.lap();
        });
        if(deferred){
            FreshGuard guard{*this};
            Stopwatch clock;
            int sweeps=std::clamp((int)get(p,"n_exc_sweeps",4.),1,50);
            for(int sweep=0;sweep<sweeps;++sweep){
                if(sweep){
                    N_fresh=&results[0].density;
                    for(int t:{idx_n2d,idx_n2p})results[4+t].density=heavy(3+t,primary,results[4+t]);
                    N_fresh=nullptr;
                }
                excited_fresh={&results[4+idx_n2d].density,&results[4+idx_n2p].density};
                results[0].density=heavy(2,primary,results[0]);
                excited_fresh={nullptr,nullptr};
            }
            results[0].seconds=clock.lap();
            v["n_exc_gauss_seidel_sweeps"]=sweeps;
        }
        for(int j=0;j<jobs;++j){
            collect(results[j]);
            v[j==3?"seconds_neutral_heat_eq":"seconds_neutral_heavy"]+=results[j].seconds;
        }
        v["seconds_neutral_batch"]+=neutral_timer.lap();
        if(vib.v4_active && gas_mix.active){
            mixture=gas_mix.solve(op,Ar,N2,u.Tg,flow,v);
            vib_energy=vibration();
            results[3].density=heat(primary,v);
        }else if(!vib.v4_active){
            mixture=gas_mix.solve(op,Ar,N2,u.Tg,flow,v);
            v["seconds_neutral_mixture"]+=neutral_timer.lap();
            vib_energy=vibration();
            v["seconds_neutral_vibration"]+=neutral_timer.lap();
        }
        timer("seconds_neutral_heat");
        double err=0,amount=dot(ne,g.vol),net=0.;
        for(auto &x:ni)net+=dot(x,g.vol);
        require(std::isfinite(net),"Ion transport produced a non-finite result");
        if(!(net>1.e-80)){
            v["ne_avg"]=amount/sum(g.vol);v["absorbed"]=dot(Q,g.vol);v["Te_max"]=maximum(u.Te);
            v["dc_bias"]=rf.dc;v["extinct"]=1.;v["residual"]=1.;return 1.;
        }
        double ratio=net/amount;
        // Trust region on the overall population update prevents jumps between
        // resonant modes when the electron-energy equation is stiff.
        double global=std::clamp(ratio,.15,5.)/ratio;
        double change=0;
        for(int j=0;j<n_ions;++j)for(int i=0;i<n;++i){
            double d=ni[j][i]*global-u.ni[j][i];
            change+=std::abs(d)*g.vol[i];
            u.ni[j][i]+=relax*d;
        }
        err=std::max(change/amount,std::abs(std::log(ratio)));
        auto blend=[&](Vec&x,const Vec&y,double weight,double floor){
            double delta=0,scale=0;
            for(int i=0;i<n;++i){
                delta+=g.vol[i]*std::abs(y[i]-x[i]);scale+=g.vol[i]*std::max({x[i],y[i],floor});
                x[i]+=weight*(y[i]-x[i]);
            }
            err=std::max(err,delta/scale);
        };
        if(charge){
            for(double& y:next.electrons)y*=global;
            blend(u.electron,next.electrons,relax,1.);
            double ref=next.potential[0]-u.phi[0];
            for(int i=0;i<n;++i)u.phi[i]+=relax*(next.potential[i]-ref-u.phi[i]);
            err=std::max({err,v["poisson_error"],v["current_divergence"],v["ion_local_error"],v["charge_newton_error"],get(v,"ion_momentum_residual")});
        }
        if(gas_mix.active){
            blend(u.mix,mixture,relax,1.e-6);
            err=std::max({err,v["element_error"],v["element_local_error"]});
        }
        if(vib.active){
            blend(u.ev,vib_energy,relax,.001);
            if(vib.v4_active){
                blend(u.ev_hi,next_hi,relax,1.e-6);
                err=std::max({err,std::abs(v["vibration_lo_error"]),std::abs(v["vibration_hi_error"]),
                              std::abs(v["gas_energy_error"])});
            }
            err=std::max(err,std::abs(v["vibration_error"]));
        }
        blend(u.Te,T,relax,1.);blend(u.Tg,results[3].density,relax,100.);
        blend(u.N,results[0].density,relax,1e8);
        blend(u.ArM,results[1].density,relax,1e8);
        blend(u.N2A,results[2].density,relax,1e8);
        for(size_t j=0;j<u.aux.size();++j)blend(u.aux[j],results[j+4].density,relax,1e8);
        v["density_ratio"]=ratio;
        v["ne_avg"]=amount/sum(g.vol);v["Te_max"]=maximum(u.Te);
        v["absorbed"]=dot(Q,g.vol);v["dc_bias"]=rf.dc;
        err=std::max({err,std::abs(v["particle_error"]),std::abs(v["energy_error"]),std::abs(v["N_balance_error"])});
        if(arn)err=std::max(err,v["arn_balance_error"]);
        if(triplet_system)err=std::max(err,get(v,"triplet_local_residual"));
        if(ar_coupled)err=std::max(err,get(v,"ar_res_balance_residual"));
        err=std::max(err,get(v,"rf_profile_residual"));
        v["residual"]=err;
        require(std::isfinite(err),"Non-finite residual");
        return err;
    }
    Vec potential(){
        // Least-squares projection of electron pressure balance grad p_e/(e n_e).
        if(charge){
            Vec v=u.phi;
            double offset=rf.ground-dot(v,g.ground)/sum(g.ground);
            for(auto &x:v)x+=offset;
            return v;
        }
        Sym<double> a(g.pattern);Vec b(n);
        for(auto [i,j,di,dj,k,w]:g.links){
            double h=w*(ne[i]+ne[j])*.5;
            a.a[di]+=h;a.a[dj]+=h;a.a[k]-=h;
            double drop=.5*(u.Te[i]+u.Te[j])*std::log(ne[i]/ne[j])+u.Te[i]-u.Te[j];
            b[i]+=h*drop;b[j]-=h*drop;
        }
        a(0,0)+=a(0,0);a.factor();auto phi=a.solve(b);
        double offset=rf.ground-dot(phi,g.ground)/sum(g.ground);
        for(double&x:phi)x+=offset;
        return phi;
    }
    bool unpowered() const{
        if(prior_step)return false;
        if(mode==4)return get(p,"voltage")==0.;
        if(mode<=2 && get(p,"power")>0.)return false;
        int b=(int)get(p,"bias_type");
        return b==0 || get(p,b==1?"bias_power":"bias_voltage")==0.;
    }
    Output vacuum(int it,bool no_drive){
        // Return the gas and externally driven fields without a fictitious
        // seed plasma. Plasma temperature and sheath quantities are absent.
        Output o;
        if(mode==1){
            if(nested){
                nested.reset();
                Pattern s(m,get(p,"modal_port")!=0,false,p);
                Wave vacuum(m,s,true,get(p,"radial_basis"));
                o=vacuum.tm(p,mat,CVec(n));
            }else{
                wave->zero_pressure();
                o=wave->tm(p,mat,CVec(n));
            }
        }
        if(mode==2){
            Values empty=p;
            empty["power"]=0;
            auto coils=mat;
            for(auto& d:coils)d.source=0.;
            o=wave->te(empty,coils,CVec(n));
            if(!no_drive)o.warnings.push_back("open_load");
        }
        auto&r=o.stats;
        r["extinct"]=1.;r["converged"]=0;r["unpowered"]=no_drive;
        r["iterations"]=it;r["residual"]=get(v,"residual",1.);
        r["ne_avg"]=r["ne_max"]=r["bias_power"]=r["absorbed"]=0.;
        for(std::string key:{"ne","N","N2_A","Ar_meta","N_plus","N2_plus","Ar_plus","q_rf","space_charge"})
            o.nodes[key]=Vec(m.n);
        for(int j=3;j<n_ions;++j)o.nodes[ions[j]]=Vec(m.n);
        o.nodes["Ar"]=m.extend(Vec(n,(1.-fraction)*pressure/(kb*Tin)));
        o.nodes["N2"]=m.extend(Vec(n,fraction*pressure/(kb*Tin)));
        o.nodes["Tg"]=m.extend(Vec(n,Tin));
        for(int i=0;i<n;++i)if(g.wafer[i]>0){
            o.series["r"].push_back(m.x[m.node[i]][0]);
            o.series["area"].push_back(g.wafer[i]);
            for(std::string key:{"ion_flux","Ar_plus_flux","N2_plus_flux","N_plus_flux","N_flux","Ar_meta_flux","N_recombined"})
                o.series[key].push_back(0.);
            for(int j=3;j<n_ions;++j)o.series[std::string(ions[j])+"_flux"].push_back(0.);
        }
        g.diagnose(o);
        o.warnings.emplace_back(no_drive?"unpowered":"extinction");
        return o;
    }
    // Reconstruct independent sums of all tabulated electron losses over
    // the final grid. Accumulate population weights once per gas/table row,
    // rather than interpolating every channel inside the nonlinear loop.
    void account(){
        // The interpolated channel costs are nonlinear in the weights.
        // Integrate those same costs directly, independently of the loss sum.
        std::map<std::string,double> integrated;
        std::array<Vec,3> occupation;
        for(auto& z:occupation)z.resize(rates.table.size());
        double step=0.,recomb=0.,elastic_W=0.,threshold=0.,nstep=0.;
        for(int i=0;i<n;++i){
            const auto& z=stencils.empty()?standard:stencils[i];
            double t=u.Te[i];
            double amount=q*ne[i]*g.vol[i];
            std::array<double,3> targets={Ar[i],N2[i],u.N[i]};
            double multiplier=kine.empty()?1.:kine[i].loss;
            if(provider){
                moment::Sample sample(positions[i],t);
                for(int s=0;s<3;++s)for(auto& [key,column]:layout.costs[s])
                    integrated[key]+=amount*targets[s]*sample.get(column);
            }else{
                double Te=std::clamp(t,rates.T.front(),rates.T.back());
                size_t j=std::min(rates.T.size()-1,size_t(std::upper_bound(rates.T.begin(),rates.T.end(),Te)-rates.T.begin()));
                double w=(Te-rates.T[j-1])/(rates.T[j]-rates.T[j-1]);
                for(int u=0;u<z.n;++u){
                    size_t index=j+z.row[u]*rates.T.size();
                    double weight=z.weight[u]*amount*multiplier;
                    for(int s=0;s<3;++s){
                        double a=weight*targets[s];
                        occupation[s][index-1]+=a*(1.-w);
                        occupation[s][index]+=a*w;
                    }
                }
            }
            auto k=local_rates(i,t);
            step+=amount*4.2*u.ArM[i]*k.step;
            if(ar_two_state)step+=amount*stepwise_energy(i,k,0);
            if(n_resolved)nstep+=amount*stepwise_energy(i,k,2);
            recomb+=amount*1.5*t*alpha(t)*u.ni[1][i];
            if(cluster)recomb+=amount*1.5*t*cluster_recombination(i,t);
            elastic_W+=amount*elastic(i,t,k);
            if(!kine.empty()){
                auto base=rates(t,z);
                for(int s=0;s<3;++s)threshold+=amount*(k.loss[s]-base.loss[s]*multiplier)*targets[s];
            }
        }
        double sum=step+recomb+elastic_W+threshold+q*dot(rx.energy,g.vol)+nstep;
        v["cost_Ar_step_W"]=step;
        if(n_resolved)v["cost_N_step_W"]=nstep;
        v["cost_recombination_W"]=recomb;
        v["cost_elastic_W"]=elastic_W;
        v["cost_network_W"]=q*dot(rx.energy,g.vol);
        if(!kine.empty())v["cost_mc_threshold_W"]=threshold;
        for(auto& [key,value]:integrated){
            v["cost_"+key+"_W"]=value;
            sum+=value;
        }
        for(auto [key,entry]:rates.ledger){
            double value=dot(occupation[entry.first],*entry.second);
            v["cost_"+key+"_W"]=value;
            sum+=value;
        }
        double scale=std::max(1.e-12,sum);
        if(get(p,"rotation_reversible")){
            double gross=0.;
            for(auto& [k,value]:v)if(k.starts_with("cost_") && k.ends_with("_W"))gross+=std::abs(value);
            scale=std::max(scale,gross);
            if(v.contains("gas_rotation_W")){
                double err=v.at("gas_rotation_W")-get(v,"cost_N2_rotation_W");
                v["rotation_transfer_error_W"]=err;
                v["rotation_transfer_error"]=err/scale;
            }
        }
        v["cost_error"]=(sum-v["electron_volume_loss"])/scale;
    }
    // Phase 2A/2B read-only diagnostics at the frozen final state.
    void excited_diagnostics(){
        double volume=sum(g.vol);
        if(ar_two_state){
            constexpr double level_ev[2]={11.62,11.83};
            const char* names[2]={"ar_res4","ar_res2"};
            double light=0.,a_max=0.;
            for(int level=0;level<2;++level){
                const auto& density=u.aux[level?idx_res2:idx_res4];
                Vec tau(n),eta(n);
                double escaped=0.,ionized=0.;
                for(int i=0;i<n;++i){
                    auto t=resonance(i,level);
                    auto k=local_rates(i,u.Te[i]);
                    tau[i]=t.tau;eta[i]=t.eta;a_max=std::max(a_max,t.a);
                    escaped+=t.A*t.eta*density[i]*g.vol[i];
                    ionized+=ne[i]*(level?k.step2:k.step4)*density[i]*g.vol[i];
                }
                light+=level_ev[level]*escaped;
                std::string s=names[level];
                v["tau_"+s+"_avg"]=dot(tau,g.vol)/volume;
                v["eta_"+s+"_avg"]=dot(eta,g.vol)/volume;
                v["tau_"+s+"_max"]=maximum(tau);
                v["event_"+s+"_radiation_s"]=escaped;
                v["event_"+s+"_step_s"]=ionized;
                result.nodes["tau_"+s]=m.extend(tau);
                result.nodes["eta_"+s]=m.extend(eta);
            }
            v["ar_resonance_radiation_W"]=q*light;
            v["ar_res_voigt_a_max"]=a_max;
            v["ar_res_L_eff"]=L_eff;
        }
        if(n_resolved){
            double ionized=0.;
            for(int i=0;i<n;++i)ionized+=ne[i]*stepwise(i,local_rates(i,u.Te[i]),2)*g.vol[i];
            v["event_N_excited_step_s"]=ionized;
        }
    }
    // Q, RF losses and projected fluxes have been prepared for this
    // candidate. No factorization, artificial Newton sink or state update.
    double evaluate_final_state(const State& state,bool report=false){
        Vec diffusion(n),rhs(n),zero(n);
        for(int i=0;i<n;++i){
            double t=state.Te[i],kappa=q*t/(me*nu[i]);
            if(get(p,"swarm_transport") && local_rates(i,t).DN>0.)kappa=local_rates(i,t).DN/neutral[i];
            diffusion[i]=2.5*ne[i]*kappa;
            rhs[i]=(Q[i]+Qrf[i])*g.vol[i]/q+(charge?electric_work[i]:0.)
                -ne[i]*g.vol[i]*electron_loss(i,t)-edge_loss(i,t);
            if(prior_step)rhs[i]-=stored_energy(i,t);
        }
        Operator audit(g);
        audit.assemble(diffusion,zero,nullptr,false,charge?&enthalpy:nullptr);
        auto lhs=audit.flux(state.Te);
        if(report){
            double inventory=0.,cold=0.,vol=0.,rot=0.;
            int count=0;
            Vec extra(n),defect_density,rotation_density;
            if(fraction>0.){defect_density.resize(n);rotation_density.resize(n);}
            v["electron_temperature_floor_eV"]=electron_floor;
            v["energy_local_goal"]=energy_goal;
            v["Te_min"]=minimum(state.Te);
            for(auto key:{"floor_nodes","floor_volume","floor_inventory","floor_absolute_W","floor_signed_W",
                          "floor_transport_W","floor_wall_W","floor_rotation_W","floor_vibration_W","floor_elastic_W",
                          "floor_heating_W","floor_min_update_eV"})v[key]=0.;
            for(int i=0;i<n;++i){
                double t=state.Te[i],amount=g.vol[i]*ne[i];
                auto k=local_rates(i,t);
                inventory+=amount;
                // Frozen, signed control-volume balance. A positive defect
                // means losses plus outward transport exceed heating.
                double defect=(lhs[i]-rhs[i])*q;
                double multiplier=kine.empty()?1.:kine[i].loss;
                double rotation=q*ne[i]*N2[i]*k.rot*multiplier;
                if(fraction>0.){
                    defect_density[i]=defect/g.vol[i];
                    rotation_density[i]=rotation;
                }
                if(k.cold>0.){
                    extra[i]=k.cold;++count;vol+=g.vol[i];
                    cold+=amount*k.cold;rot+=q*amount*N2[i]*k.cold_rot;
                }
                if(t>electron_floor+1.e-12)continue;
                v["floor_nodes"]+=1.;v["floor_volume"]+=g.vol[i];v["floor_inventory"]+=amount;
                v["floor_signed_W"]+=defect;v["floor_absolute_W"]+=std::abs(defect);
                v["floor_transport_W"]+=lhs[i]*q;
                v["floor_wall_W"]+=edge_loss(i,t)*q;
                v["floor_rotation_W"]+=rotation*g.vol[i];
                v["floor_vibration_W"]+=q*amount*N2[i]*(k.vibr+k.super);
                v["floor_elastic_W"]+=q*amount*elastic(i,t,k);
                v["floor_heating_W"]+=(Q[i]+Qrf[i])*g.vol[i]+(charge?q*electric_work[i]:0.);
                if(!unconstrained_te.empty())v["floor_min_update_eV"]=std::min(v["floor_min_update_eV"],unconstrained_te[i]-t);
            }
            v["floor_inventory_fraction"]=v["floor_inventory"]/std::max(1.,inventory);
            if(fraction>0.){
                result.nodes["q_energy_defect"]=m.extend(defect_density);
                result.nodes["q_N2_rotation"]=m.extend(rotation_density);
            }
            if(get(p,"extended_rates")){
                v["cold_nodes"]=count;v["cold_volume"]=vol;v["cold_inventory_fraction"]=cold/std::max(1.,inventory);
                v["cold_rotation_weighted_W"]=rot;
                if(!vib.active){
                    result.nodes["eedf_extrapolation"]=m.extend(extra);
                    if(v["cold_inventory_fraction"]>1.e-10)result.warnings.push_back("cold_eedf");
                }
            }
        }
        double normalization=dot(Q,g.vol)+rf.heat+get(v,"electron_pressure_work");
        if(prior_step){
            double storage=0.;
            for(int i=0;i<n;++i)storage+=q*stored_energy(i,state.Te[i]);
            normalization=std::max({std::abs(normalization),std::abs(storage),1.e-12});
        }
        return imbalance(lhs,rhs,normalization/q);
    }
    void advance_state(bool correct,int budget){
        v.try_emplace("final_residual_retries",0.);
        v["energy_exact_at_exit"]=!energy_inexact;
        v["transport_exact_at_exit"]=transport_tol==transport_goal;
        v["transport_rel_tol_at_exit"]=transport_tol;
        v["rf_exact_at_exit"]=full_rf && !rf_reused;
        if(!bias)v["bias_field_exact"]=1.;
        result=Output{};
        v.erase("reservoir_limited");
        transport_tol=transport_goal;
        v["transport_final_rel_tol"]=transport_tol;
        std::vector<Vec> changes,images;
        Anderson local;
        for(int step=0;;++step){
            update();project_current(true);excitation(true);
            if(!correct || step>=std::min(12,budget))break;
            double defect=evaluate_final_state(u);
            if(defect<energy_goal)break;
            // Strict block correction. All feedback, current, RF and source
            // terms are rebuilt before accepting the changed temperature.
            if(!std::isfinite(defect))break;
            auto next=energy(true);
            Vec change(n);
            for(int i=0;i<n;++i)change[i]=next[i]-u.Te[i];
            changes.push_back(change);
            images.push_back(next);
            if(step){
                std::vector<Vec> delta(step,Vec(n));
                for(int j=0;j<step;++j)for(int i=0;i<n;++i)
                    delta[j][i]=changes[j+1][i]-changes[j][i];
                Vec weights(step);Int skip(step);
                if(local.filtered_qr(delta,change,weights,skip)){
                    for(int j=0;j<step;++j)for(int i=0;i<n;++i)
                        next[i]-=weights[j]*(images[j+1][i]-images[j][i]);
                }
            }
            for(int i=0;i<n;++i)u.Te[i]=admissible_Te(std::clamp(next[i],.95*u.Te[i],1.05*u.Te[i]));
            timer("seconds_electron_energy");
            ++v["final_energy_corrections"];
        }
    }
    Output finish(int it,bool converged,bool extinct){
        const auto mask=ActiveEquations{mode<=2,bool(charge),get(p,"gas_heat")!=0,gas_mix.active,vib.active,
                                        get(p,"periodic_ions")!=0,get(p,"tolerance",.001),vib.v4_active};
        // Read-only balances at the frozen candidate.
        last_tick=Steady::now();
        heat(primary,v,true);
        v["seconds_neutral_heat_eq"]+=std::chrono::duration<double>(Steady::now()-last_tick).count();
        timer("seconds_neutral_heat");
        // Preserve the separate diagnostic solve on exhausted runs.
        energy(true,converged);
        v["energy_local_residual"]=evaluate_final_state(u,true);
        v["energy_exact_at_exit"]=v["energy_local_residual"]<energy_goal &&
                                 !energy_inexact && get(v,"energy_exact_at_exit");
        timer("seconds_electron_energy");
        rx.diagnostics(result,g);
        account();
        if(std::abs(get(v,"rotation_transfer_error"))>1.e-10)converged=false;
        if(!extinct){
            balances();
            if(triplet_system){
                NeutralResult a,b,c;
                triplet_block({&a,&b,&c},true);
                for(auto key:{"triplet_local_residual","triplet_global_residual"}){
                    v[key]=a.stats.at(key);
                    if(v[key]>=mask.tolerance)converged=false;
                }
            }
            if(gas_mix.active && !charge)particles(u.Te,true);
            for(int j=0;j<3+(int)u.aux.size();++j){
                NeutralResult r;
                heavy(j,primary,r,true);
                collect(r);
            }
            if(gas_mix.active){
                gas_mix.solve(op,Ar,N2,u.Tg,flow,v,true);
                result.nodes["element_divergence"]=m.extend(gas_mix.local);
                Vec f(n);
                for(int i=0;i<n;++i)f[i]=N2[i]/(Ar[i]+N2[i]);
                v["ground_N2_min"]=minimum(f);
                v["ground_N2_max"]=maximum(f);
                result.nodes["ground_N2_fraction"]=m.extend(f);
            }
        }
        if(!extinct){
            vibration(true);
            if(vibration_inexact)converged=false;
        }
        if(ar_two_state || n_resolved)excited_diagnostics();
        if(two_group || r25_rate || r26_rate || r27_rate){
            double low=0.,total=0.,r25=0.,r26=0.,r27=0.,back=0.;
            for(int i=0;i<n;++i){
                double molecular=u.ni[1][i]*g.vol[i],atomic=u.ni[2][i]*g.vol[i];
                r25+=freq_12[i]*molecular;
                r26+=freq_26(i)*atomic;
                r27+=r27_rate*u.N2A[i]*atomic;
                back+=freq_10[i]*molecular;
                total+=molecular;
                if(two_group && Da_h[i]<10.)low+=molecular;
            }
            if(r25_rate)v["event_R25_s"]=r25;
            if(r26_rate)v["event_R26_s"]=r26;
            if(r27_rate)v["event_R27_s"]=r27;
            if(two_group){
                v["event_reverse_ct_s"]=back;
                v["Da_h_min"]=minimum(Da_h);
                v["Da_h_low_fraction"]=total>0.?low/total:0.;
                result.nodes["n2plus_hot_fraction"]=m.extend(hot);
                result.nodes["k_N2_reverse_ct"]=m.extend(reverse);
                result.nodes["Da_h"]=m.extend(Da_h);
            }
        }
        if(charge)charge->fields(result,{u.phi,u.electron,u.ni},coefficients(u.Te));
        auto &o=result;auto &r=o.stats;
        if(cluster){
            // Species-resolved wafer and total wall fluxes of the cluster ions.
            double wafer_ions=dot(bohm,g.wafer),charge_total=dot(ne,g.vol);
            for(int j=3;j<n_ions;++j){
                std::string name=ions[j];
                double wafer=dot(surface[j],g.wafer);
                r[name+"_wafer_flux_s"]=wafer;
                r[name+"_wall_flux_s"]=dot(surface[j],g.wall);
                r[name+"_fraction_avg"]=dot(u.ni[j],g.vol)/charge_total;
                r[name+"_wafer_flux_fraction"]=wafer_ions>0.?wafer/wafer_ions:0.;
            }
            for(int j=0;j<3;++j){
                r[std::string(ions[j])+"_wafer_flux_s"]=dot(surface[j],g.wafer);
                r[std::string(ions[j])+"_wall_flux_s"]=dot(surface[j],g.wall);
            }
            for(int j=0;j<n_ions;++j)r[std::string(ions[j])+"_inventory"]=dot(u.ni[j],g.vol);
        }
        for(auto &[name,value]:v)if(!r.contains(name))r[name]=value;
        r["iterations"]=it;r["converged"]=converged;r["extinct"]=extinct;
        r["ne_avg"]=dot(ne,g.vol)/sum(g.vol);r["Te_max"]=maximum(u.Te);
        r["ne_max"]=maximum(ne);r["Tg_max"]=maximum(u.Tg);
        for(auto &[name,x]:u.fields())if(name!="phi_bulk" && name!="electron")o.nodes[name]=m.extend(x);
        Vec ionization(n),field_td(n),cei(n);
        for(int i=0;i<n;++i){
            ionization[i]=ne[i]/neutral[i];
            if(rates.X.size()>1 || rates.local || vib.active){
                auto k=local_rates(i,u.Te[i]);
                field_td[i]=k.field;cei[i]=k.ei*neutral[i];
            }
        }
        o.nodes["ionization_fraction"]=m.extend(ionization);
        r["ionization_max"]=maximum(ionization);
        r["ionization_avg"]=dot(ne,g.vol)/dot(neutral,g.vol);
        if(rates.local || vib.active){
            double outside=0.;
            for(int i=0;i<n;++i)if(stencils[i].outside)outside+=ne[i]*g.vol[i];
            r["rate_grid_outside"]=outside/dot(ne,g.vol);
            if(outside>0.)o.warnings.push_back("rate_grid");
        }
        if(rates.X.size()>1 || rates.local || vib.active){
            o.nodes["eedf_field_td"]=m.extend(field_td);
            o.nodes["nu_ei"]=m.extend(cei);
            if(rates.X.size()>1 && r["ionization_max"]>rates.X.back())o.warnings.push_back("ionization_range");
        }
        o.nodes["ne"]=m.extend(ne);o.nodes["nu_m"]=m.extend(nu);
        o.nodes["nu_ac"]=m.extend(ac_loss);o.nodes["ac_inertia"]=m.extend(ac_mass);
        o.nodes["Ar"]=m.extend(Ar);o.nodes["N2"]=m.extend(N2);
        o.nodes["potential"]=m.extend(potential());o.nodes["q_rf"]=m.extend(Qrf);
        if(charge){
            Vec work(n);for(int i=0;i<n;++i)work[i]=q*electric_work[i]/g.vol[i];
            o.nodes["q_pressure"]=m.extend(work);
        }
        o.nodes["q_loss"]=m.extend(loss);o.nodes["q_gas"]=m.extend(Qi);
        Vec mfp(n),debye(n),diss(n),nflux(n),metaflux(n),e_relax(n);
        for(int i=0;i<n;++i){
            mfp[i]=std::sqrt(8*q*u.Te[i]/(pi*me))/nu[i];
            debye[i]=std::sqrt(eps0*u.Te[i]/(ne[i]*q));
            nflux[i]=thermal(u.Tg[i],masses[2])*u.N[i];
            metaflux[i]=thermal(u.Tg[i],masses[0])*u.ArM[i];
            diss[i]=u.N[i]/std::max(1.,2*N2[i]+u.N[i]);
            e_relax[i]=std::sqrt(1.5*sq(u.Te[i])*q/(me*nu[i]*std::max(electron_loss(i,u.Te[i]),1.)));
        }
        o.nodes["mfp"]=m.extend(mfp);o.nodes["lambda_D"]=m.extend(debye);o.nodes["energy_relaxation"]=m.extend(e_relax);
        o.nodes["dissociation"]=m.extend(diss);
        r["kn_max"]=maximum(mfp)/get(p,"gap");r["energy_kn_max"]=maximum(e_relax)/get(p,"gap");
        for(int i=0;i<n;++i)if(g.wafer[i]>0){
            o.series["r"].push_back(m.x[m.node[i]][0]);o.series["area"].push_back(g.wafer[i]);
            o.series["ion_flux"].push_back(bohm[i]);
            for(int j=0;j<n_ions;++j)o.series[std::string(ions[j])+"_flux"].push_back(surface[j][i]);
            double arriving=wafer_flux(i,2,u.N[i]);
            o.series["N_flux"].push_back(arriving);
            o.series["Ar_meta_flux"].push_back(wafer_flux(i,0,u.ArM[i]));
            o.series["N2_A_flux"].push_back(wafer_flux(i,1,u.N2A[i]));
            o.series["N_recombined"].push_back(arriving*rx.probability(2,0));
            for(size_t j=0;j<u.aux.size();++j){
                const auto& state=rx.tracers[j];
                o.series[state.name+"_flux"].push_back(wafer_flux(i,(int)j+3,u.aux[j][i]));
            }
        }
        g.diagnose(o);
        if(get(p,"nonlocal_broadening")>0)o.warnings.emplace_back("broadening");
        r["sheath_height"]=get(p,"sheath_height");
        if(r["sheath_height"]>0)o.warnings.emplace_back("sheath_displaced");
        if(r["sheath_width"]>.1*get(p,"gap"))o.warnings.emplace_back("thick_sheath");
        if(extinct)o.warnings.push_back("extinction");
        else if(!converged)o.warnings.push_back("not_converged");
        if(r["kn_max"]>.1 || r["energy_kn_max"]>.1)o.warnings.push_back("nonlocal");
        if(minimum(u.Te)<rates.T.front() || maximum(u.Te)>rates.T.back())o.warnings.push_back("rate_range");
        if(r["reservoir_limited"])o.warnings.push_back("reservoir_limited");
        if(get(p,"periodic_ions") && r["sheath_wafer_transit"]*get(p,"bias_frequency")<1.)
            o.warnings.push_back("rf_ion_time");
        if(r["rf_balance_error"]>.01)o.warnings.push_back("rf_time_resolution");
        if(get(p,"flow_sccm") && !flow)o.warnings.push_back("sealed");
        certify_final(o,&mask);
        return std::move(result);
    }
};
// Keep the complete progress trace when the RF/chemistry iteration stalls.
// Each attempt owns its solver state; the first is destroyed before the retry.
struct RotationRestart {
    Fields history;
    int spent=0;
    double residual=0.,seconds=0.,relaxation=0.;
    int shortened=0;
    double short_residual=0.,short_seconds=0.;
};
Output discharge_attempt(const Mesh&m,const Values&p,const Media&mat,const Fields&r,const Fields&init,
                         const Progress& callback,StageCache* cache,moment::Provider* provider,RotationRestart& restart){
    using Clock=std::chrono::steady_clock;
    auto t=Clock::now();
    if(get(p,"glow_lfa"))return glow(m,p,r,init,callback);
    Plasma a(m,p,mat,r,init,cache);
    if(provider){
        require(a.kine.empty(),"Hybrid MCC does not use a frozen rate view");
        a.provider=provider;
        a.lookups.resize(omp_get_max_threads());
        a.requests.resize(a.n);
        a.rates.local=get(p,"cache_local")!=0;
        a.stencils.resize(a.n);
    }
    const int offset=restart.spent;
    int limit=(int)get(p,"max_iterations",120)-offset;
    int it=0;
    double relax=get(p,"relaxation",.35);
    bool warm=get(p,"fmg_transfer") && init.contains("Te");
    bool ok=false,extinct=a.unpowered();
    auto& trace=restart.history;
    Anderson accel;
    int depth=(int)get(p,"anderson");
    constexpr int short_history=4;
    if(restart.shortened){
        a.v["rotation_restart_iteration"]=restart.shortened;
        a.v["rotation_restart_residual"]=restart.short_residual;
        a.v["rotation_restart_depth"]=short_history;
    }
    if(restart.relaxation){
        relax=restart.relaxation;
        a.v["coupling_restart_iteration"]=offset;
        a.v["coupling_restart_residual"]=restart.residual;
        a.v["coupling_restart_relaxation"]=relax;
    }else if(restart.shortened)depth=short_history;
    bool qr=get(p,"anderson_qr")!=0 && depth>0;
    // The cold-start recoveries change only the mixing strategy. Never
    // discard a supplied seed, an adaptive view or an FMG/sheath transfer.
    const bool independent=!offset && init.empty() && !cache && !provider && !a.nested && a.mode==1;
    const bool feedback=independent && a.bias && a.triplet_system && qr && depth>short_history &&
        get(p,"extended_rates") && get(p,"n2_rotation_restart",1.);
    const bool can_restart=feedback && get(p,"rotation_reversible");
    const bool recovery=independent && get(p,"swp_recovery",1.) && qr;
    if(get(p,"rotation_reversible") || feedback || offset)
        a.v["rotation_restart_eligible"]=can_restart || (feedback && recovery && relax<.2) || offset>0;
    const int window=std::max(24,4*depth);
    double progress_best=INFINITY;
    int last_gain=0;
    double best=1.e90;
    // A loose predictor may fail the saved-state ion balance after
    // restoring the exact electron energy and current equations.
    double target=get(p,"tolerance",1.e-3);
    int improved=0,anderson_restarts=0,recover_steps=0;
    double recover_base=1.e90;
    Output o;
    for(;it<limit && !extinct;){
        ++it;
        if(get(p,"space_charge") && !a.charge && (it>Plasma::startup_steps || (it>=4 && a.v["residual"]<.06))){
            a.start_charge();accel.reset();
        }
        // Use one harmonic during startup on a uniform seed. The full
        // nonlinear circuit is required before accepting convergence.
        if(!a.full_rf && (it>Plasma::startup_steps || (it>=4 && a.v["residual"]<.06))){
            a.full_rf=true;accel.reset();
            a.v["rf_harmonic_start"]=it;
        }
        auto before=depth?a.u.packed():Vec{};
        std::vector<Vec*> profiles;
        if(qr && !a.wafer_history.empty()){
            profiles={&a.wafer_history,&a.ground_history};
            for(auto profile:profiles)before.insert(before.end(),profile->begin(),profile->end());
        }
        if(recovery && qr && a.charge && it>limit/2 && it>=4*window &&
           !get(a.v,"final_residual_retries")){
            double prev=get(a.v,"residual",1.);
            // With driven sheaths, allow slowly decaying RF transients to
            // settle without changing the original path near convergence.
            const double stalled=get(p,"bias_type")?std::max(.1,2*target):2*target;
            if(!a.fraction && it==limit/2+1 && prev>stalled && relax<.3 && get(p,"periodic_ions")){
                // Align the base Picard step with the QR step already used
                // below. Discard secants belonging to the former map.
                accel.reset();relax=.3;
                a.v["coupling_relaxation_iteration"]=it;
                a.v["coupling_relaxation"]=relax;
            }
            if(!get(p,"bias_type") && it>3*limit/4 && a.triplet_system && get(a.v,"triplet_ptc_steps") &&
               prev<2*target && !a.strict_inner){
                a.strict_inner=true;
                a.v.try_emplace("coupling_strict_iteration",it);
            }
        }
        double e=a.iterate(relax);
        bool map_changed=a.triplet_damping(e);
        if(map_changed)accel.reset();
        a.v["outer_iterations"]+=1.;
        // Allow one shorter QR history after up to eight strict Picard steps.
        if(recover_steps>0){
            if(--recover_steps==0 || e<.5*recover_base){
                depth=std::min(depth,4);
                best=e;improved=it;recover_steps=0;
                a.strict_inner=false;
            }
        }else if(qr && a.full_rf){
            if(e<.8*best){best=e;improved=it;}
            else if(best<.03 && it-improved>=std::max(24,4*depth)){
                a.strict_inner=true;
                accel.reset();
                if(!anderson_restarts){
                    ++anderson_restarts;
                    recover_steps=8;recover_base=e;
                    a.v["anderson_restarts"]=anderson_restarts;
                }else{
                    qr=false;depth=0;
                    a.v["anderson_fallback_iteration"]=it;
                }
            }
        }
        if(!map_changed && !recover_steps && e>=target && it<limit && it>=(warm?1:6) && depth>0){
            double beta=qr && a.full_rf && get(p,"periodic_ions") ? std::clamp(.3/relax,1.,2.) : 1.;
            accel.mix(a.u,before,e,depth,qr,profiles,beta);
        }
        for(auto key:{"residual","ne_avg","absorbed","dc_bias","Te_max","energy_error","particle_error","density_ratio","rf_orders_solved","rf_profile_residual"})
            trace[std::string("history_")+key].push_back(a.v[key]);
        if(get(p,"ion_momentum"))trace["history_ion_momentum_residual"].push_back(get(a.v,"ion_momentum_residual",1.));
        if(a.vib.active)trace["history_vibration_error"].push_back(get(a.v,"vibration_error"));
        if(a.arn)trace["history_arn_balance_error"].push_back(get(a.v,"arn_balance_error"));
        if(a.gas_mix.active)trace["history_element_error"].push_back(get(a.v,"element_error"));
        a.v["elapsed"]=restart.seconds+std::chrono::duration<double>(Clock::now()-t).count();
        ok=e<target;
        extinct=a.v["ne_avg"]<1.e10 || get(a.v,"extinct")>0.;
        ok=ok && a.transport_tol==transport_goal && !a.energy_inexact && !a.vibration_inexact && a.full_rf && !a.rf_reused && !extinct && get(a.v,"thermal_limited")==0 && (!get(p,"space_charge") || a.charge);
        // A transferred gas field can still be cooling when the plasma
        // residual crosses tolerance. Keep iterating with exact inner solves.
        if(ok && get(p,"fmg_fine") && std::abs(get(a.v,"gas_energy_error"))>=get(p,"tolerance",1e-3))
            ok=false;
        bool refined=false;
        if(a.nested){
            trace["history_wave_nodes"].push_back(a.v["wave_nodes"]);
            if(ok && !a.nested->complete()){
                ok=false;
                if(it<limit){
                    a.refine_wave();
                    refined=true;accel.reset();best=1.e90;
                }
            }
        }
        if(!extinct && (ok || it==limit)){
            auto trial_T=a.u.Te,trial_phi=a.u.phi;
            auto trial_rf=a.rf;
            int corrections=int(get(a.v,"final_energy_corrections"));
            a.advance_state(ok,limit-it);
            it+=int(get(a.v,"final_energy_corrections"))-corrections;
            o=a.finish(it,ok,false);
            if(ok && !get(o.stats,"converged") && it<limit){
                ok=false;
                a.strict_inner=true;
                a.u.Te=std::move(trial_T);
                a.u.phi=std::move(trial_phi);
                a.rf=std::move(trial_rf);
                target=std::max(target*.2,std::min(target,1.e-6));
                if(!map_changed && !recover_steps && depth>0 && !before.empty()){
                    double beta=qr && a.full_rf && get(p,"periodic_ions") ? std::clamp(.3/relax,1.,2.) : 1.;
                    accel.mix(a.u,before,e,depth,qr,profiles,beta);
                }
                ++a.v["final_residual_retries"];
                for(auto [key,val]:o.stats)if(key.starts_with("post_finish_") && val)++a.v["retry_"+key];
            }
        }
        if(callback){
            if(it%10==0 || it==limit || ok || extinct || refined){
                auto state=a.u.fields();
                if(a.nested)a.nested->save(state);
                callback(offset+it,a.v,&state);
            }else callback(offset+it,a.v,nullptr);
        }
        if(ok || extinct)break;
        const bool forward_stall=recovery && feedback && !can_restart && it==limit/2 &&
            it>=4*window && get(a.v,"triplet_ptc_steps") && e>=.03;
        // A shortened QR history may itself remain unstable on an
        // incident-power load. Try a less damped map only after a full
        // observation window, with at least half this attempt left.
        const bool short_stall=restart.shortened && !restart.relaxation && get(p,"swp_recovery",1.) &&
            !get(p,"power_reference") && it==std::max(4*window,(limit+offset)/2-offset) &&
            it<=limit/2 && e>=.05 && best>=.03;
        if((forward_stall || short_stall) && a.full_rf && !get(a.v,"final_residual_retries") &&
           e>target && relax<.2){
            // Persistent oscillation on the coupled RF map. The restart
            // changes only the damping, never the rotational exchange.
            restart.relaxation=.2;
            restart.seconds=a.v["elapsed"];
            restart.spent=offset+it;
            restart.residual=e;
            return {};
        }
        if(can_restart && a.full_rf && it<=limit/2 && !get(a.v,"final_residual_retries")){
            if(e<.8*progress_best){progress_best=e;last_gain=it;}
            // A slowly improving stationary solution is not by itself
            // evidence of unstable feedback. Require a previous attempt
            // to damp the triplet or reset the Anderson history.
            bool unstable=get(a.v,"triplet_ptc_steps")>0. ||
                          (anderson_restarts && e>1.4*progress_best);
            // Below the triplet release threshold the steady map can
            // finish on its own. Discarding it can double the work.
            if(unstable && it>=2*window && it-last_gain>=window &&
               e>=Plasma::steady_triplet_threshold && e>target){
                restart.short_seconds=restart.seconds=a.v["elapsed"];
                restart.shortened=restart.spent=it;
                restart.short_residual=restart.residual=e;
                return {};
            }
        }
    }
    if(extinct)o=a.vacuum(it,a.unpowered());
    if(cache && get(o.stats,"converged")){
        if(get(p,"charge_stage_reuse")){
            if(a.charge)a.charge->save(*cache);
            cache->pattern=std::make_unique<Pattern>(std::move(a.g.pattern));
        }
        if(get(p,"fmg_transfer")){
            cache->wafer=std::move(a.wafer_history);
            cache->ground=std::move(a.ground_history);
            cache->spectrum=std::move(a.rf.spectrum);
        }
    }
    o.stats["core_seconds"]=std::chrono::duration<double>(Clock::now()-t).count();
    if(a.pattern)for(auto& [k,x]:a.pattern->info())o.stats["wave_"+k]=x;
    if(a.wave)o.stats["seconds_wave_factor"]=a.wave->a.factor_seconds;
    if(provider)for(auto& item:a.lookups){
        o.stats["interpolation_hits"]+=item.calls;
        o.stats["seconds_lookup"]+=item.seconds;
    }
    o.stats["anderson_calls"]=accel.calls;
    o.stats["anderson_resets"]=accel.resets;
    o.stats["anderson_rejected"]=accel.rejected;
    o.stats["anderson_dropped_cols"]=accel.dropped;
    o.stats["anderson_rejected_norm"]=accel.rejected_norm;
    o.stats["anderson_rejected_rank"]=accel.rejected_rank;
    o.stats["anderson_norm_retries"]=accel.norm_retries;
    o.stats["seconds_bias_assemble"]=a.bias?a.bias->assemble_seconds:0.;
    o.stats["seconds_bias_factor"]=a.bias?a.bias->factor_seconds:0.;
    o.stats["seconds_bias_solve"]=a.bias?a.bias->solve_seconds:0.;
    o.stats["seconds_bias_lift"]=a.bias?a.bias->lift_seconds:0.;
    o.series.merge(trace);
    if(offset){
        o.stats["iterations"]+=offset;
        o.stats["outer_iterations"]+=offset;
        if(restart.shortened)o.stats["rotation_restart_seconds"]=restart.short_seconds;
        if(restart.relaxation)o.stats["coupling_restart_seconds"]=restart.seconds-restart.short_seconds;
    }
    return o;
}
} // namespace

// Unrelaxed Picard image for the pure-Ar Newton comparison. Rebuild the
// inner solvers at each call so that Jv differences share no Krylov history.
// This is an iteration, not a discharge result. In particular it has not
// undergone the final field recovery and steady conservation checks.
std::pair<Fields,Values> argon_iteration(const Mesh&m,Values p,const Media&mat,
                                        const Fields&rates,const Fields&init){
    require(get(p,"discharge")==2 && get(p,"fraction_n2")==0 && !get(p,"bias_type") &&
            get(p,"space_charge") && !get(p,"pulse_dt") && !get(p,"ion_momentum") &&
            !get(p,"reactive_mixture") && !get(p,"gas_heat"),
            "Expected an isothermal pure Ar ICP with Poisson charge transport");
    for(auto key:{"Ar_plus","Ar_meta","Ar_res4","Ar_res2","electron","Te","phi_bulk"})
        require(init.contains(key),"Incomplete Ar ICP state");
    p["ar_res_dt_scale"]=0.;
    Plasma a(m,p,mat,rates,init);
    require(a.ar_coupled && a.charge && !a.vib.active && a.kine.empty(),
            "Expected coupled resonant Ar states and tabulated electron transport");
    a.strict_inner=a.full_rf=true;
    a.iterate(1.);
    require(!get(a.v,"extinct") && !get(a.v,"thermal_limited"),"Inadmissible Ar trial");
    return {a.u.fields(),std::move(a.v)};
}

Output discharge(const Mesh&m,const Values&p,const Media&mat,const Fields&r,const Fields&init,
                 Progress callback,StageCache* cache,moment::Provider* provider){
    using Clock=std::chrono::steady_clock;
    auto start=Clock::now();
    RotationRestart restart;
    Output out;
    // At most one shorter history and one change of relaxation. Each
    // attempt spends part of the same iteration budget.
    int used;
    do{
        used=restart.spent;
        out=discharge_attempt(m,p,mat,r,init,callback,cache,provider,restart);
    }while(used<restart.spent);
    if(restart.spent)out.stats["core_seconds"]=std::chrono::duration<double>(Clock::now()-start).count();
    return out;
}
} // namespace ef
