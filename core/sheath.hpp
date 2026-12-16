#pragma once
#include "ion_profile.hpp"

namespace ef {
// Periodic two-sheath + series bulk Drude impedance + blocking capacitor.
// The current is sinusoidal. Harmonics of the voltage are retained. Positive
// current enters through the powered electrode. Vw,g are plasma-to-wall drops.
struct Sheath {
    IonProfile ions;
    double area, Te, ne, Ii, Ie;
    double alpha, vf, q0,cx=0;
    static constexpr double mach2=1.1025;
    Sheath(double a,double t,double n,double ion,double secondary):
      area(a),Te(t),ne(n),Ii(ion*(1+secondary)),
      Ie(a*q*n*std::sqrt(q*t/(2*pi*me))),
      alpha(a*std::sqrt(2*eps0*q*n*t)),vf(t*std::log(std::max(Ie/Ii,1.001))),q0(0.){q0=charge(vf);}
    void collisions(double mfp,double secondary){
        // Collisional Child law j=(2/3) eps0 (5/3)^(3/2)
        // sqrt(e lambda / M) V^(3/2) s^(-5/2), Ewall=5V/(3s).
        double j=Ii/((1+secondary)*area),M=q*Te/sq(j/(ne*q));
        cx=area*eps0*(5./3.)*std::pow(j/((2./3.)*eps0*std::pow(5./3.,1.5)*std::sqrt(q*mfp/M)),.4);
        q0=charge(vf);
    }
    void profile(const Vec& history,double mfp,int cells){
        ions.build(history,cells,Te,ne,area,mfp);
        q0=charge(vf);
    }
    double advance_profile(Vec& history,const Vec& v,double relax)const{
        Vec y(v.size());
        for(size_t i=0;i<v.size();++i)y[i]=charge(v[i])/ions.qref;
        return relax_profile(history,std::move(y),relax);
    }
    // Smooth fourth-norm join of the two asymptotes. The charge-exchange
    // current law is suppressed in the Debye transition region.
    double cx_charge(double v)const{
        return cx>0 && v>0 ? cx*std::pow(v,.4)*v/(v+3*Te) : 0.;
    }
    // First integral of 1D Poisson with cold Bohm ions and Boltzmann electrons.
    // A Debye capacitance continues the law through sheath collapse.
    double charge(double v)const{
        if(ions.active())return ions.charge(v/Te);
        double u=v/Te;
        if(u<1e-6)return alpha*u*std::sqrt(.5*(1.-1./mach2));
        double cl=alpha*std::sqrt(std::max(0.,2*u/(std::sqrt(1+2*u/mach2)+1)+std::expm1(-u)));
        if(!cx)return cl;
        return std::sqrt(std::hypot(cl*cl,sq(cx_charge(v))));
    }
    double capacitance(double v,double Q)const{
        if(ions.active())return ions.capacitance(Q,Te);
        if(v/Te<1e-6)return alpha/Te*std::sqrt(.5*(1.-1./mach2));
        double cl=.5*alpha*alpha/(Q*Te)*(1/std::sqrt(1+2*v/(mach2*Te))-std::exp(-v/Te));
        if(!cx)return cl;
        double c=cx_charge(v),w=std::min(1.,sq(sq(c/Q)));
        return cl*std::sqrt(1.-w)+w*Q*(1.4/v-1/(v+3*Te));
    }
    double electrons(double v)const{
        return Ie*(v>=0 ? std::exp(-v/Te) : 1.-v/Te);
    }
    double effective_width(double v)const{
        // Effective thickness from peak field with Child-Langmuir shape factor.
        if(v<=0)return 0;
        if(ions.active())return ions.width(v/Te);
        double Q=charge(v);
        return (4.+sq(sq(cx_charge(v)/Q)))/3.*eps0*area*v/std::max(Q,1.e-38);
    }
    double cycle(double peak,double dt,const Vec &cosine,Vec &voltage)const{
        dt*=.5; // implicit midpoint charge update
        double Qstart=q0;
        double mismatch=0.;
        for(int rep=0;rep<20;++rep){
            double Q=Qstart,derivative=1.,v=vf;
            for(size_t k=0;k<cosine.size();++k){
                double target=Q-dt*(Ii+peak*cosine[k]);
                double lo=std::min(-Te,(target-dt*Ie)/(capacitance(0,0)+dt*Ie/Te)-Te);
                double hi=std::max(v+Te,2*vf);
                while(charge(hi)-dt*electrons(hi)<target){
                    hi*=2;if(hi>1.e9)throw std::runtime_error("RF sheath voltage diverged");
                }
                double next=0,cap=0,slope=0;
                for(int iter=0;iter<48;++iter){
                    next=charge(v);cap=capacitance(v,next);
                    double f=next-dt*electrons(v)-target;
                    slope=cap+dt*electrons(std::max(0.,v))/Te;
                    if(std::abs(f)<1e-12*(q0+std::abs(target)+dt*Ii))break;
                    if(f>0)hi=v;else lo=v;
                    auto u=v-f/slope;
                    v=(u>lo && u<hi)?u:.5*(lo+hi);
                }
                Q=2*next-Q;voltage[k]=v;derivative*=(2*cap/slope-1);
            }
            mismatch=(Q-Qstart)/(2*dt*Ii*cosine.size());
            if(std::abs(mismatch)<1e-9)break;
            double delta=(Q-Qstart)/std::max(1.-derivative,.001);
            Qstart+=std::clamp(delta,-std::abs(Qstart)-q0,10.*(std::abs(Qstart)+q0));
        }
        return mismatch;
    }
};
struct RFState {
    double external=0,harmonic_error=0;
    Vec spectrum;
    double stochastic=0,bulk_drop=0,charge_offset=0;
    int evaluations=0;
    double dc=0,bulk=0,delivered=0,wafer=0,ground=0,amp=0,peakV=0,balance=0,closure=0;
    double wall_e=0,ground_e=0,heat=0,thickness=0;
    Vec Vw,Vg,Va,current,phase,thickness_t,wafer_voltage,capacitor_voltage,wafer_q,electron_current,displacement;
    void append(Output &o)const{
        o.stats["bias_external_loss"]=external;
        o.stats["bias_secondary"]=std::max(0.,heat-bulk-stochastic);
        o.stats["bias_to_electrons"]=heat;
        o.stats["bias_to_ions"]=delivered-heat-external;
        o.stats["rf_harmonic_error"]=harmonic_error;
        if(amp>0.){
            auto& order=o.series["rf_order"];
            auto& ip=o.series["rf_current_amplitude"];auto& vp=o.series["rf_voltage_amplitude"];
            auto& pc=o.series["rf_harmonic_power"];
            for(size_t h=1;h<=std::min<size_t>(64,Va.size()/2-1);++h){
                C v=0.,i=0.;
                for(size_t j=0;j<Va.size();++j){
                    C y=std::polar(2./Va.size(),-double(h)*(phase[j]*pi/180.));
                    i+=y*current[j];v+=y*Va[j];
                }
                order.push_back(double(h));ip.push_back(std::abs(i));vp.push_back(std::abs(v));
                pc.push_back(.5*std::real(v*std::conj(i)));
            }
            o.stats["bias_current_rms"]=std::sqrt(dot(current,current)/current.size());
            o.stats["bias_current_thd"]=std::sqrt(std::max(0.,2*dot(current,current)/current.size()/sq(amp)-1.));
            double thd=std::sqrt(std::max(0.,2*dot(Va,Va)/Va.size()/sq(peakV)-1.));
            o.stats["bias_voltage_thd"]=thd;
            if(thd>.03 && spectrum.size()>2)o.warnings.push_back("rf_harmonics");
        }
        o.stats["bias_stochastic"]=stochastic;
        o.stats["rf_evaluations"]=evaluations;
        o.stats["bulk_drop"]=bulk_drop;
        o.stats["blocking_charge"]=charge_offset;
        o.stats["sheath_width_max"]=*std::max_element(thickness_t.begin(),thickness_t.end());
        o.series["sheath_width"]=thickness_t;o.series["wafer_voltage"]=wafer_voltage;
        o.series["capacitor_voltage"]=capacitor_voltage;o.series["wafer_charge"]=wafer_q;
        o.series["electron_current"]=electron_current;o.series["displacement_current"]=displacement;
        o.stats["dc_bias"]=dc;o.stats["bias_power"]=delivered;o.stats["bias_bulk"]=bulk;
        o.stats["bias_current_fundamental"]=amp;
        o.stats["bias_current_peak"]=std::abs(*std::max_element(current.begin(),current.end(),
            [](double a,double b){return std::abs(a)<std::abs(b);}));o.stats["bias_voltage_fundamental"]=peakV;
        o.stats["sheath_wafer_mean"]=wafer;o.stats["sheath_ground_mean"]=ground;
        o.stats["sheath_width"]=thickness;o.stats["rf_charge_error"]=closure;
        o.stats["rf_balance_error"]=balance;
        o.series["phase_deg"]=phase;o.series["wafer_drop"]=Vw;o.series["ground_drop"]=Vg;
        o.series["generator_voltage"]=Va;o.series["current"]=current;
        if(closure>1e-5)o.warnings.push_back("rf_periodic");
        if(*std::min_element(Vw.begin(),Vw.end())<0.)o.warnings.push_back("sheath_collapse");
    }
};
inline RFState circuit(const Values &p,const Sheath &wa,const Sheath &gr,double L,double R,int samples,double guess=0.,double bulk_drop=0.){
    RFState r;
    r.Vw.resize(samples);r.Vg.resize(samples);r.Va.resize(samples);r.phase.resize(samples);r.current.resize(samples);
    r.thickness_t.resize(samples);r.wafer_voltage.resize(samples);r.capacitor_voltage.resize(samples);
    r.wafer_q.resize(samples);r.electron_current.resize(samples);r.displacement.resize(samples);
    double w=2*pi*get(p,"bias_frequency"),cap=get(p,"blocking_capacitance"),dt=2*pi/(w*samples);
    require(cap>0 && w>0 && samples>=16,"Invalid RF circuit");
    int type=(int)get(p,"bias_type");
    double target=(type==1?get(p,"bias_power"):get(p,"bias_voltage"));
    Vec cs(samples),sn(samples);
    for(int k=0;k<samples;++k){
        r.phase[k]=360.*k/samples;cs[k]=std::cos(2*pi*k/samples);sn[k]=std::sin(2*pi*k/samples);
    }
    if(get(p,"discharge")==4){
        double v=get(p,"voltage"),lo=std::max(v,0.),hi=lo+500.;
        for(int k=0;k<80;++k){
            double x=.5*(lo+hi);
            if(wa.electrons(x-v)+gr.electrons(x)>wa.Ii+gr.Ii)lo=x;else hi=x;
        }
        r.dc=v;r.ground=.5*(lo+hi);r.wafer=r.ground-v;
        double i=wa.electrons(r.wafer)-wa.Ii;
        r.delivered=i*v;r.bulk=i*i*R;
        r.heat=std::min(r.delivered,r.bulk+get(p,"secondary_emission")/(1+get(p,"secondary_emission"))*
            (r.wafer*wa.Ii+r.ground*gr.Ii));
        r.wall_e=wa.electrons(r.wafer)*r.wafer/wa.Ii;
        r.ground_e=gr.electrons(r.ground)*r.ground/gr.Ii;
        r.thickness=wa.effective_width(r.wafer);
        for(int k=0;k<samples;++k){
            r.Vw[k]=r.wafer;r.Vg[k]=r.ground;r.current[k]=i;r.Va[k]=v;
            r.wafer_voltage[k]=v;r.wafer_q[k]=wa.charge(r.wafer);r.thickness_t[k]=r.thickness;
            r.electron_current[k]=wa.electrons(r.wafer);
        }
        return r;
    }
    // Hard-wall stochastic term, adjustable for collisional suppression.
    auto hard_wall=[&](const Sheath& s){return get(p,"stochastic_factor")*me*
        std::sqrt(8*q*s.Te/(pi*me))/(sq(q)*s.ne*s.area);};
    double stochastic=hard_wall(wa)+hard_wall(gr);
    auto run=[&](double current){
        ++r.evaluations;
        r.amp=current;
        if(current==0.){
            std::fill(r.Vw.begin(),r.Vw.end(),wa.vf);std::fill(r.Vg.begin(),r.Vg.end(),gr.vf);
        }else r.closure=std::max(std::abs(wa.cycle(current,dt,cs,r.Vw)),
                                 std::abs(gr.cycle(-current,dt,cs,r.Vg)));
        r.wafer=std::accumulate(r.Vw.begin(),r.Vw.end(),0.)/samples;
        r.ground=std::accumulate(r.Vg.begin(),r.Vg.end(),0.)/samples;
        r.dc=r.ground-r.wafer;
        r.bulk=.5*R*sq(current);r.stochastic=.5*stochastic*sq(current);
        r.thickness=0;r.wall_e=r.ground_e=0.;
        for(int k=0;k<samples;++k){
            r.current[k]=current*cs[k];
            r.Va[k]=r.Vg[k]-r.Vw[k]-r.dc+(R+stochastic)*r.current[k]+current*(1/(w*cap)-w*L)*sn[k];
            r.thickness_t[k]=wa.effective_width(r.Vw[k]);
            r.thickness+=r.thickness_t[k]/samples;
            r.wall_e+=wa.electrons(r.Vw[k])*r.Vw[k]/(wa.Ii*samples);
            r.ground_e+=gr.electrons(r.Vg[k])*r.Vg[k]/(gr.Ii*samples);
        }
        double vcos=2*dot(r.Va,cs)/samples,vsin=2*dot(r.Va,sn)/samples;
        r.peakV=std::hypot(vcos,vsin);
        r.delivered=.5*current*vcos;
        double directed=wa.Ii*(r.wafer-r.wall_e)+gr.Ii*(r.ground-r.ground_e);
        r.balance=std::abs(r.delivered-r.bulk-r.stochastic-directed)/std::max(1.,r.delivered);
        r.heat=r.bulk+r.stochastic+std::max(0.,directed)*get(p,"secondary_emission")/(1+get(p,"secondary_emission"));
        return type==1?r.delivered:r.peakV;
    };
    if(!type || target<=0)run(0.);
    else {
        // Use the previous nonlinear iterate as a continuation guess.
        // A safeguarded Illinois iteration preserves a root bracket even
        // when the effective load changes by orders of magnitude.
        double hi=guess>0?guess:std::max(.01,wa.Ii),lo=0;
        double a=-target,b=run(hi)-target;
        if(std::abs(b)>target*1e-7){
            while(b<0.){
                lo=hi;a=b;hi*=guess>0?1.32:2.;
                if(hi>1e5)throw std::runtime_error("Cannot match requested RF bias");
                b=run(hi)-target;
            }
            if(!lo && guess>0 && b>target*.02){
                while(hi>1.e-10){
                    lo=.72*hi;a=run(lo)-target;
                    if(a<=0)break;
                    hi=lo;b=a;
                }
            }
            int side=0;
            for(int it=0;it<48;++it){
                double f=std::clamp(-a/(b-a),1e-5,1.-1e-5);
                double mid=lo+(hi-lo)*f;
                double y=run(mid)-target;
                if(std::abs(y)<target*1e-7)break;
                if(y>0){
                    hi=mid;b=y;
                    if(side>0)a*=.5;
                    side=1;
                }else{
                    lo=mid;a=y;
                    if(side<0)b*=.5;
                    side=-1;
                }
                if(it==47)throw std::runtime_error("The prescribed RF amplitude is not resolved");
            }
        }
    }
    r.bulk_drop=bulk_drop;
    r.dc+=bulk_drop;
    r.charge_offset=-cap*r.dc;
    for(int k=0;k<samples;++k){
        r.electron_current[k]=wa.electrons(r.Vw[k]);
        r.displacement[k]=r.current[k]+wa.Ii-r.electron_current[k];
        r.wafer_q[k]=wa.charge(r.Vw[k]);
        r.capacitor_voltage[k]=r.amp*sn[k]/(w*cap)-r.dc;
        r.wafer_voltage[k]=r.Va[k]-r.capacitor_voltage[k];
    }
    return r;
}
} // namespace ef
