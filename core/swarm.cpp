#include "electron.hpp"
#include <chrono>
#include <exception>

namespace ef::kinetic {
namespace {
// Pulsed-Townsend ensemble. E points along -z. The acceleration is
// positive at the crest of the applied cosine (omega=0 for DC).
constexpr double kev=me/(2*q);
struct Electron{
    V3 x{},v{};
    double t=0.;
};
struct SwarmCase{
    const ETable& xs;
    Densities N;
    int size,batches,burn,frames;
    double density,tg,omega,amplitude,dt,rate;
    const Vec& energies;
    const Vec& cumulative;
    SwarmCase(const Values& p,const ETable& table,const Vec& targets,const Vec& energy,const Vec& CDF)
        :xs(table),size(int(get(p,"per_batch"))),batches(int(get(p,"batches"))),
          burn(int(get(p,"burn"))),frames(int(get(p,"frames"))),
          tg(get(p,"temperature")),omega(2*pi*get(p,"frequency")),
          amplitude(get(p,"field_rms")*(omega?std::sqrt(2.):1.)*q/me),
          dt(get(p,"interval")),energies(energy),cumulative(CDF){
        require(targets.size()==3 && targets[0]>=0 && targets[1]>=0 && targets[2]>=0,
                "Invalid swarm gas density");
        N={targets[0],targets[1],targets[2]};density=N[0]+N[1]+N[2];rate=xs.bound(N);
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
        explicit Block(int bins):hist(bins){}
    };
    void check(double en,Block& b)const{
        require(en>=0. && en<xs.n*xs.de,"Swarm exceeded the collision energy grid. Increase max_ev");
        b.max_energy=std::max(b.max_energy,en);
    }
    // Exact free flight to an arbitrary event time. The quadrature
    // projection integral is int v_z sin(omega*t) dt. A short-interval
    // series avoids cancellation in the displacement.
    void push(Electron& p,double t,Block& b)const{
        double h=t-p.t;
        if(h<=0.)return;
        double v=p.v.z,dz=h*v;
        if(omega==0.){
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
        double wait=1./(size*rate);
        for(double t=t0+wait*rng.exponential();t<t1;t+=wait*rng.exponential()){
            auto& a=atoms[int(rng.uniform()*size)];
            push(a,t,b);
            double old=kev*a.v.norm2();
            V3 v;
            ElectronEvent event;
            ++b.attempts;
            if(xs.collide(N,tg,rate,a.v,v,rng,event)){
                ++b.ncoll;
                if(event.type==Momentum)b.elastic+=old-kev*a.v.norm2();
                else b.loss+=event.loss;
                if(!event.creates_ion())continue;
                ++b.births;
                // Uniform removal from the N+1 post-reaction states.
                // An existing particle must be advanced before discarding it.
                int id=int(rng.uniform()*(size+1));
                if(id==size)b.removal+=kev*v.norm2();
                else{
                    auto& victim=atoms[id];
                    push(victim,t,b);
                    b.removal+=kev*victim.v.norm2();
                    victim=Electron{a.x,v,t};
                }
            }
        }
    }
    struct Moments{
        double energy=0.,mean=0.,drift=0.,long_var=0.,trans_var=0.;
        double D_l=0.,D_t=0.,kion=0.,kdiss=0.,kmeta=0.;
    };
    Moments sample(std::vector<Electron>& atoms,double t,Block& b,bool use)const{
        Moments d;
        V3 X,V;
        for(auto& p:atoms){
            push(p,t,b);
            X=X+p.x;V=V+p.v;
            double energy=kev*p.v.norm2();d.energy+=energy;
            if(!use)continue;
            int i=xs.bin(energy);b.hist[i]++;
            double v=std::sqrt(energy/kev);
            const auto& a=xs.partial[i];
            d.kion+=v*(N[0]*a[0].ion+N[1]*(a[1].ion+a[1].di)+N[2]*a[2].ion);
            d.kdiss+=v*a[1].diss;
            d.kmeta+=v*a[0].meta;
        }
        X=X*(1./size);V=V*(1./size);
        for(auto& p:atoms){
            V3 x=p.x-X,v=p.v-V;
            d.long_var+=x.z*x.z;d.trans_var+=.5*(x.x*x.x+x.y*x.y);
            d.D_l+=x.z*v.z;d.D_t+=.5*(x.x*v.x+x.y*v.y);
        }
        d.energy/=size;d.mean=X.z;d.drift=V.z;
        d.long_var/=size-1;d.trans_var/=size-1;d.D_l/=size-1;d.D_t/=size-1;
        d.kion/=size*density;d.kdiss/=size;d.kmeta/=size;
        return d;
    }
    Block simulate(uint64_t seed)const{
        Random rng(seed);
        std::vector<Electron> swarm(size);
        for(auto& p:swarm){
            auto it=std::lower_bound(cumulative.begin(),cumulative.end(),rng.uniform());
            auto j=std::min<size_t>(it-cumulative.begin(),energies.size()-1);
            p.v=random_unit(rng)*std::sqrt(energies[j]/kev);
        }
        Block b(xs.n);
        if(burn)candidates(swarm,rng,0.,burn*dt,b);
        auto init=sample(swarm,burn*dt,b,false);
        // Start transport moments at zero displacement after thermalization.
        for(auto& p:swarm)p.x={};
        b=Block(xs.n);
        auto& a=b.values;
        Moments f;
        double sum_E=0.,E1=0.;
        b.history.reserve(frames);
        for(int j=0;j<frames;j++){
            double time=(burn+j+1)*dt;
            candidates(swarm,rng,(burn+j)*dt,time,b);
            f=sample(swarm,time,b,true);
            sum_E+=f.energy;if(j<frames/2)E1+=f.energy;
            a["flux_D_l_N"]+=f.D_l*density/frames;
            a["flux_D_t_N"]+=f.D_t*density/frames;
            a["ion_m3s"]+=f.kion/frames;
            a["N2_diss_m3s"]+=f.kdiss/frames;
            a["Ar_meta_m3s"]+=f.kmeta/frames;
            b.history.push_back(f.energy);
        }
        double T=frames*dt,field=amplitude*me/q/(omega?std::sqrt(2.):1.);
        double W=b.work/size,U=(b.elastic+b.loss+b.removal)/size;
        a["mean_ev"]=sum_E/frames;
        a["first_ev"]=E1/(frames/2);
        a["last_ev"]=(sum_E-E1)/(frames-frames/2);
        a["absorbed_ev_s"]=W/T;
        a["elastic_ev_s"]=b.elastic/(size*T);
        a["inelastic_ev_s"]=b.loss/(size*T);
        a["dilution_ev_s"]=b.removal/(size*T);
        a["storage_ev_s"]=(f.energy-init.energy)/T;
        a["energy_error"]=std::abs(init.energy+W-U-f.energy)/
                           std::max(1.e-30,init.energy+std::abs(W)+std::abs(U));
        a["mobility_N"]=density*W/(field*field*T);
        a["mobility_imag_N"]=omega?-std::sqrt(2.)*density*b.reactive/(size*field*T):0.;
        a["event_ion_m3s"]=b.births/(size*density*T);
        a["bulk_velocity"]=f.mean/T;
        a["bulk_D_l_N"]=.5*density*f.long_var/T;
        a["bulk_D_t_N"]=.5*density*f.trans_var/T;
        if(omega==0.)a["flux_velocity"]=W/(field*T);
        for(auto& y:b.hist)y/=size*double(frames)*xs.de;
        return b;
    }
};
} // namespace

Output swarm_mc(const Values& cfg,const ETable& xs,const Vec& density,const Vec& energy,const Vec& cdf){
    auto start=std::chrono::steady_clock::now();
    SwarmCase spec(cfg,xs,density,energy,cdf);
    int count=spec.batches;
    std::vector<SwarmCase::Block> trials(count,SwarmCase::Block(0));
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
    for(const auto& b:trials){
        for(const auto& [key,v]:b.values)a[key]+=v/count;
        a["ions"]+=b.births;
        a["candidates"]+=b.attempts;
        a["collisions"]+=b.ncoll;
        a["maximum_ev"]=std::max(a["maximum_ev"],b.max_energy);
        for(int j=0;j<xs.n;j++)f[j]+=b.hist[j]/count;
        for(int j=0;j<spec.frames;j++)mean[j]+=b.history[j]/count;
    }
    for(const auto& [key,unused]:trials.front().values){
        double s=0.;
        for(const auto& b:trials)s+=sq(b.values.at(key)-a.at(key));
        a["se_"+key]=count<2?0.:std::sqrt(s/(count*(count-1.)));
    }
    a["seconds"]=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    return out;
}
} // namespace ef::kinetic
