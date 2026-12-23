#include "kinetic.hpp"
#include "gpu_opencl.hpp"

namespace ef::kinetic {
namespace {
// Voltage in a moving RF sheath. x=0 is the most distant excursion of
// the sheath edge, x=L the wafer. The spatial exponent is consistent
// with the wall displacement supplied by the periodic circuit.
struct Profile{
    int n,segments;
    double L,dx,scale,max_field=0;
    Vec potential;
    bool fixed;
    Profile(const Vec& V, const Vec& width,const Vec& shape,int M,const Fields& rf):
       n((int)V.size()),segments(M),L(*std::max_element(width.begin(),width.end())),dx(L/M),
       scale(M/L),potential(n*(M+1)),fixed(true) {
        Vec charge(M+1);
        bool matched=rf.contains("sheath_position");
        if(matched){
            const auto& pos=rf.at("sheath_position");const auto& sigma=rf.at("ion_coordinate");
            require(pos.size()>1 && pos.size()==sigma.size() && std::is_sorted(pos.begin(),pos.end()) &&
                std::is_sorted(sigma.begin(),sigma.end()) && pos.front()==0 && sigma.front()==0,"Invalid ion profile");
            auto integrated_charge=[&](double x){
                int i=std::clamp(int(std::upper_bound(pos.begin(),pos.end(),x)-pos.begin()),1,(int)pos.size()-1);
                return sigma[i-1]+(x-pos[i-1])/(pos[i]-pos[i-1])*(sigma[i]-sigma[i-1]);
            };
            for(int j=0;j<=M;++j)charge[j]=integrated_charge((M-j)*dx);
        }
        for(int k=0;k<n;++k){
            if(V[k]!=V[0] || width[k]!=width[0] || shape[k]!=shape[0])fixed=false;
            require(std::isfinite(shape[k]) && shape[k]>=1. && shape[k]<=3.,"Sheath exponent out of range");
            require(std::isfinite(V[k]) && V[k]<1e8 && width[k]>=0,"Invalid sheath sample");
            if(V[k]<=0 || width[k]==0)continue;
            if(matched){
                // Field in the charged part is proportional to the
                // difference of integrated ion charges. Enforce the
                // circuit voltage, including the Debye interpolation.
                const auto& sigma=rf.at("wall_coordinate");
                require((int)sigma.size()==n,"Invalid sheath coordinate waveform");
                double scale=0,peak=0;
                for(int j=1;j<=M;++j){
                    double E=std::max(0.,sigma[k]-.5*(charge[j]+charge[j-1]));
                    scale+=E*dx;peak=std::max(peak,E);
                    potential[k*(M+1)+j]=scale;
                }
                if(scale>0){
                    for(int j=1;j<=M;++j)potential[k*(M+1)+j]*=V[k]/scale;
                    max_field=std::max(max_field,peak*V[k]/scale);
                }else{
                    potential[k*(M+1)+M]=V[k];
                    max_field=std::max(max_field,V[k]/dx);
                }
                continue;
            }
            for(int j=1;j<=M;++j){
                double y=1.-(M-j)*dx/width[k];
                if(y>0)potential[k*(M+1)+j]=V[k]*std::pow(y,shape[k]);
            }
            max_field=std::max(max_field,shape[k]*V[k]/width[k]);
        }
        require(std::isfinite(L) && L>0 && max_field>0,"Positive ion sheath required");
    }
    double field(double x,double time)const{
        // Interpolate the derivative of a linear potential. Use a half-cell
        // shift to avoid a one-sided gradient estimate inside the sheath.
        double j=std::clamp(x*scale-.5,0.,segments-1.0000000001);
        int idx=(int)j;
        auto E=[&](int k){
            const auto p=potential.data()+k*(segments+1)+idx;
            return ((p[1]-p[0])+(j-idx)*(p[2]-2*p[1]+p[0]))*scale;
        };
        if(fixed)return E(0);
        int k=(int)time;
        double f=time-k;
        k%=n;
        return (1.-f)*E(k)+f*E(k+1==n?0:k+1);
    }
};
}
Fields ion_trace(const Values& p,const Fields& rf){
    const auto& V=rf.at("voltage");
    const auto& width=rf.at("width");
    const auto& exponent=rf.at("exponent");
    require(!V.empty() && V.size()<=4096 && width.size()==V.size() && exponent.size()==V.size(),"Invalid RF waveform");
    int segments=(int)get(p,"segments",256),count=(int)get(p,"count");
    int steps=(int)get(p,"phase_steps",64),max_steps=(int)get(p,"max_steps",50000);
    int species=(int)get(p,"species");
    require(count>0 && count<=500000 && segments>=16 && segments<=2048 && steps>=8 && steps<=1024 &&
        max_steps>0 && max_steps<=1000000 && species>=0 && species<5,"Invalid ion trace controls");
    Profile profile(V,width,exponent,segments,rf);
    double te=get(p,"Te"),tg=get(p,"Tg"),Ti=get(p,"Ti",tg);
    double frequency=get(p,"frequency"),pressure=get(p,"pressure");
    double fraction=get(p,"fraction_n2"),cx=get(p,"cx",5e-19),iso=get(p,"iso",1.e-19);
    require(te>0 && tg>0 && Ti>=0 && frequency>0 && pressure>=0 && fraction>=0 && fraction<=1 && cx>=0 && iso>=0,"Invalid ion parameters");
    constexpr double mass_amu[]={39.948,28.0134,14.0067,56.0268,42.0201};
    double mass=mass_amu[species]*amu;
    double qm=q/mass, thermal=std::sqrt(kb*Ti/mass);
    double vs=std::sqrt(qm*te),A=qm*profile.max_field;
    double period=1/frequency,L=profile.L;
    double N=pressure/(kb*tg);
    bool fit=get(p,"phelps")>0;
    IonGas ar(N*(1-fraction),tg,39.948*amu,mass,iso,species==0?cx:0.,species==0 && fit);
    IonGas n2(N*fraction,tg,28.0134*amu,mass,iso,species==1?cx:0.,false);
    auto seed=static_cast<uint64_t>(get(p,"seed"));
    Fields out;
    for(auto key:{"energy","angle","time","phase","cx","scattering","steps","status"})out[key].resize(count);
    auto &energy=out["energy"],&angle=out["angle"],&flight=out["time"],&phase=out["phase"];
    auto &cx_count=out["cx"],&iso_count=out["scattering"],&status=out["status"],&used=out["steps"];
    const double max_dx=L*std::min(.025,4./segments);
    const double max_dt=profile.fixed?1.e9:period/steps;
    double gpu_mode=get(p,"compute_gpu",0.);
    // The OpenCL kernel mirrors the loop below, including the Phelps Ar+/Ar
    // fit of IonGas, and uses the same per-history SplitMix64 streams.
    if(gpu_mode>=0. && ef::gpu::available() && (gpu_mode>0.?count>=256:count>=4096)){
        ef::gpu::IonTraceParams gp;
        gp.potential=profile.potential.data();
        gp.n_phase=profile.n;
        gp.segments=segments;
        gp.count=count;
        gp.max_steps=max_steps;
        gp.fixed=profile.fixed?1:0;
        gp.L=L;gp.scale_m=profile.scale;gp.qm=qm;gp.vs=vs;
        gp.thermal=thermal;gp.A_max=A;gp.period=period;gp.freq=frequency;
        gp.max_dx=max_dx;gp.max_dt=max_dt;
        gp.N_ar=ar.density;gp.m_ar=ar.target_mass;gp.th_ar=ar.stdv;
        gp.iso_ar=ar.iso;gp.cx_ar=ar.exchange;
        gp.phelps_ar=ar.argon?1:0;gp.iso_rate_ar=ar.iso_rate;
        gp.N_n2=n2.density;gp.m_n2=n2.target_mass;gp.th_n2=n2.stdv;
        gp.iso_n2=n2.iso;gp.cx_n2=n2.exchange;
        gp.mass_ion=mass;gp.seed=seed;
        if(ef::gpu::trace_ions_fp64(gp,energy.data(),angle.data(),flight.data(),phase.data(),
                                    cx_count.data(),iso_count.data(),used.data(),status.data())){
            out["gpu_used"]={1.};
            return out;
        }
        // Belt and braces: the CPU loop accumulates cx/scattering counts and
        // only writes impact fields on absorption, so start from zero.
        for(auto* f:{&energy,&angle,&flight,&phase,&cx_count,&iso_count,&used,&status})
            std::fill(f->begin(),f->end(),0.);
    }
    #pragma omp parallel for schedule(dynamic,64) if(count>=512)
    for(int i=0;i<count;++i){
        Random rng(seed+UINT64_C(0xd1b54a32d192ed03)*(i+1));
        double t=period*rng.uniform(),t0=t,x=0.;
        V3 v{0.,0.,vs};
        if(thermal){rng.gaussian2(v.x,v.y);v.x*=thermal;v.y*=thermal;}
        // Exponential optical depth of the next candidate collision.
        double depth=rng.exponential();
        for(int step=0;step<max_steps;++step){
            used[i]=step+1;
            double a0=qm*profile.field(x,t*frequency*profile.n);
            double dt=std::min(max_dt,2*max_dx/(std::abs(v.z)+std::sqrt(v.z*v.z+2*(a0+1.e-8*A)*max_dx)));
            double rate=0,rar=0;
            bool collision=false;
            if(N>0){
                double vmax=v.norm()+A*dt;
                rar=ar.bound(vmax);rate=rar+n2.bound(vmax);
                if(depth<rate*dt){dt=depth/rate;collision=true;}
                else depth-=rate*dt;
            }
            // Implicit-midpoint predictor for energy gain. Solve the last
            // constant-acceleration substep up to the physical impact time.
            double mid_x=x+.5*dt*(v.z+.25*dt*a0);
            double a=qm*profile.field(mid_x,(t+.5*dt)*frequency*profile.n);
            double xnew=x+dt*(v.z+.5*dt*a);
            if(xnew>=L){
                double dz=L-x;
                dt=2*dz/(v.z+std::sqrt(v.z*v.z+2*a*dz));
                a=qm*profile.field(x+.5*dt*(v.z+.25*dt*a),(t+.5*dt)*frequency*profile.n);
                v.z=std::sqrt(v.z*v.z+2*a*dz);
                t+=dt;
                energy[i]=.5*v.norm2()/qm;
                angle[i]=std::atan2(std::hypot(v.x,v.y),v.z)*(180./pi);
                flight[i]=t-t0;phase[i]=360*(t*frequency-std::floor(t*frequency));
                status[i]=1.;
                break;
            }
            t+=dt;v.z+=a*dt;x=xnew;
            if(x<0.){status[i]=-1.;break;}
            if(collision){
                bool first=rate*rng.uniform()<rar;
                int event=(first?ar:n2).candidate(v,first?rar:rate-rar,rng);
                if(event==1)++iso_count[i];
                if(event==2)++cx_count[i];
                depth=rng.exponential();
            }
        }
    }
    return out;
}
} // namespace ef::kinetic
