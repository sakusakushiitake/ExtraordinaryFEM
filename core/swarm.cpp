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
    double t=0.,r0=0.,r1=0.;
    int founder=0;
};
struct SwarmCase{
    const ETable& xs;
    Densities N;
    int size,batches,burn,frames;
    bool branching,opb;
    double density,tg,omega,amplitude,dt,rate;
    const Vec& energies;
    const Vec& cumulative;
    SwarmCase(const Values& p,const ETable& table,const Vec& targets,const Vec& energy,const Vec& CDF)
        :xs(table),size(int(get(p,"per_batch"))),batches(int(get(p,"batches"))),
          burn(int(get(p,"burn"))),frames(int(get(p,"frames"))),
          branching(get(p,"branching")!=0),opb(get(p,"opb")!=0),
          tg(get(p,"temperature")),omega(2*pi*get(p,"frequency")),
          amplitude(get(p,"field_rms")*(omega?std::sqrt(2.):1.)*q/me),
          dt(get(p,"interval")),energies(energy),cumulative(CDF){
        require(targets.size()==3 && targets[0]>=0 && targets[1]>=0 && targets[2]>=0,
                "Invalid swarm gas density");
        require(!branching || omega==0.,"Branching reference requires DC");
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
        bool measuring=false;
        // Event-time centre and mean velocity for the source decomposition.
        double t=0.,centre=0.,velocity=0.,drift=0.,source=0.,birth_jump=0.,jump=0.;
        double exposure=0.,inv0=0.,inv1=0.,weighted_work=0.,frame_start=0.;
        double draws=0.;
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
        double D_l=0.,D_t=0.,kion=0.,kdiss=0.,kmeta=0.;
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
        b.t=b.frame_start=t;b.inv0=b.inv1=0.;
        b.centre=d.mean;b.velocity=d.drift;
        d.long_var/=size-1;d.trans_var/=size-1;d.D_l/=size-1;d.D_t/=size-1;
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
        auto init=sample(swarm,burn*dt,b,false);
        // Start transport moments at zero displacement after thermalization.
        for(auto& p:swarm)p.x={};
        int initial=(int)swarm.size();
        b=Block(xs.n);
        b.measuring=true;b.t=b.frame_start=burn*dt;b.velocity=init.drift;
        auto& a=b.values;
        Moments f;
        double sum_E=0.,E1=0.,slope=0.,variance_slope=0.,mean_v=0.,late_slope=0.;
        b.history.reserve(frames);
        for(int j=0;j<frames;j++){
            double time=(burn+j+1)*dt;
            candidates(swarm,rng,(burn+j)*dt,time,b);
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
            a["N2_diss_m3s"]+=f.kdiss/frames;
            a["Ar_meta_m3s"]+=f.kmeta/frames;
            b.history.push_back(f.energy);
        }
        double T=frames*dt,field=amplitude*me/q/(omega?std::sqrt(2.):1.);
        double population=branching?b.exposure/T:size;
        double W=b.work/population,U=(b.elastic+b.loss+b.removal)/population;
        double start_energy=init.energy*initial/population,end_energy=f.energy*swarm.size()/population;
        Vec family_count(size);
        for(auto& e:swarm)++family_count[e.founder];
        a["effective_founders"]=sq(double(swarm.size()))/dot(family_count,family_count);
        a["initial_population"]=initial;
        a["final_population"]=swarm.size();
        a["growth_m3s"]=branching?std::log(double(swarm.size())/initial)/(density*T):b.births*std::log1p(1./size)/(density*T);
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
            a["finite_population_term"]=(b.birth_jump-b.source)/T;
            a["deletion_noise"]=(b.jump-b.birth_jump)/T;
            a["bulk_flux_gap"]=(f.mean-b.drift)/T;
            a["centroid_defect"]=std::abs(f.mean-b.drift-b.jump)/T;
            a["work_velocity_defect"]=std::abs(b.drift/T-a["flux_velocity"]);
        }
        for(auto& y:b.hist)y/=(branching?1.:size)*double(frames)*xs.de;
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
    // For a growing swarm pool independent trees before normalizing the
    // endpoint centre. Leave-one-batch-out errors account for related offspring.
    if(spec.branching){
        double z=0.,weight=0.;
        for(const auto& b:trials){
            double w=b.values.at("final_population");
            z+=w*b.values.at("bulk_velocity");weight+=w;
        }
        a["pooled_bulk_velocity"]=z/weight;
        if(count>1){
            Vec leave;
            for(const auto& b:trials){
                double w=b.values.at("final_population");
                leave.push_back((z-w*b.values.at("bulk_velocity"))/(weight-w));
            }
            double mean=std::accumulate(leave.begin(),leave.end(),0.)/count;
            double sum=0.;
            for(double x:leave)sum+=sq(x-mean);
            a["se_pooled_bulk_velocity"]=std::sqrt(sum*(count-1)/count);
        }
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
