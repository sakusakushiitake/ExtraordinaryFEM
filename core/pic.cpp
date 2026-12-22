#include "electron.hpp"
#include "transport.hpp"
#include <chrono>
#include <omp.h>

namespace ef::kinetic {
std::array<double,2> pic_ion_cross_sections(double lab,bool phelps_ion){
    // Figure 3(b) from Becker follows an exponent of 2.0. The 1994
    // Phelps fit uses 2.3. The benchmark uses a 0.1 eV lower limit.
    double e=std::max(.1,lab);
    double term=1+e/3;
    double iso=2.e-19/(std::sqrt(e)*(1+e))+3.e-19*e/(phelps_ion?std::pow(term,2.3):term*term);
    double back=.5*(1.15e-18*std::pow(e,-.1)*std::pow(1+.015/e,.6)-iso);
    return {iso,back};
}
namespace {
struct Marker{
    double x; // in units of dz
    V3 v;     // physical velocity, z is the discharge axis
};
using Markers=std::vector<Marker>;
constexpr double argon=39.948*amu;
struct Counters {
    long long source=0,hit_e[2]{},hit_i[2]{},secondary=0,secondary_left=0;
    double wall=0,loss=0,ion_ev[2]{},electron_ev[2]{},power=0;
    double work_e=0.,work_i=0.,injection=0.;
};
struct Worker {
    Random rng{0};
    Markers electrons,ions,births;
    Vec ne,ni,ion_pdf,temperature,age,source,eedf;
    Counters c;
    double accumulated=0.,max_rate=0.,max_courant=0.,max_ion_step=0.;
    int loss_of_tail=0;
};
struct PIC : Worker {
    using Clock=std::chrono::steady_clock;
    Clock::time_point start=Clock::now();
    const Values& p;
    const ETable& xs;
    Progress cb;
    Output o;
    int cells,n,nt,nion,cycles,average,phase_bins;
    double gap,dz,dt,period,ng,Tg,charge,per_area,per_volume,vamp,dc,Cs;
    double temp_i,ion_heat=0.,sigma=0.,electrode=0.,current=0.;
    double nu,secondary,se_temp,reference_energy=0.,reference_charge=0.;
    double initial_ions=0.,initial_electrons=0.;
    double max_wdt=0.,peak_density=0.;
    int max_particles;
    long long histories=0;
    bool phelps_ion,fitted,centered,measurement=false;
    Vec E,bulk,signal,ion_density,el_density,old_ions,new_ions;
    int cycle=0;
    PIC(const Values& config,const ETable& table,const Fields& init,Progress notify):
      p(config),xs(table),cb(notify){
        rng=Random((uint64_t)get(config,"random_seed",17));
        nt=(int)get(p,"pic_steps",1024);
        nion=(int)get(p,"pic_ion_stride",16);
        cells=(int)get(p,"pic_cells",128);n=cells+1;
        cycles=(int)get(p,"pic_cycles",200);average=(int)get(p,"pic_average",40);
        phase_bins=(int)get(p,"pic_phases",64);
        max_particles=(int)get(p,"pic_limit",500000);
        int np=(int)get(p,"pic_particles",20000);
        require(nt>=64 && nt<=65536 && cells>=16 && cells<=4096 && cycles>0 && cycles<=50000 &&
                np>=100 && max_particles>=np && max_particles<=10000000 &&
                average>=2 && average<=cycles && nion>=1 && nt%nion==0 &&
                phase_bins>=4 && phase_bins<=nt && nt%phase_bins==0,"Invalid PIC resolution or sampling window");
        gap=get(p,"gap",.025);dz=gap/cells;
        period=1./get(p,"bias_frequency",13.56e6);dt=period/nt;
        Tg=get(p,"gas_temperature",300.);
        ng=get(p,"pressure",20.)/(kb*Tg);
        vamp=get(p,"bias_voltage",90.);dc=get(p,"voltage",0.);
        per_area=get(p,"ne_initial",4.e15)*gap/np;
        charge=q*per_area;per_volume=per_area/dz;
        temp_i=std::sqrt(kb*Tg/argon);
        secondary=get(p,"secondary_emission");se_temp=get(p,"pic_secondary_energy",2.);
        fitted=get(p,"pic_phelps",1.)>0.;
        phelps_ion=get(p,"pic_ion_1994")>0;
        centered=get(p,"pic_symmetric",1.)>0.;
        Cs=get(p,"pic_blocking")?get(p,"blocking_capacitance")/(pi*sq(get(p,"wafer_radius"))):0.;
        require(gap>0 && period>0 && ng>=0 && Tg>0 && per_area>0 && Cs>=0,"Invalid PIC conditions");
        nu=ng*xs.nu_max[0];
        for(auto a:{&ne,&ni,&E,&bulk,&ion_density,&el_density,&old_ions,&new_ions,&temperature,&age})
            a->resize(n);
        for(auto key:{"pic_potential","pic_field","pic_ionization"})o.series[key].resize(n);
        for(auto key:{"pic_xt_ne","pic_xt_ni","pic_xt_field"})o.series[key].resize(n*phase_bins);
        for(auto key:{"pic_voltage","pic_current","pic_drive"})o.series[key].resize(nt);
        o.series["pic_eedf"].resize(xs.n);
        signal.resize(nt);ion_pdf.resize(500);
        for(int k=0;k<nt;++k)signal[k]=dc+vamp*std::sin(2*pi*k/nt);
        double thermal=std::sqrt(q*get(p,"te_initial",2.58666667)/me);
        if(init.contains("pic_cycle")){
            auto load=[&](Markers& list,const Vec& a){
                require(a.size()%4==0 && a.size()/4<=(size_t)max_particles,"Invalid PIC checkpoint particle count");
                for(size_t k=0;k<a.size();k+=4){
                    require(a[k]>=0 && a[k]<cells,"Invalid PIC position");
                    list.push_back({a[k],{a[k+1],a[k+2],a[k+3]}});
                }
            };
            load(ions,init.at("pic_ions"));load(electrons,init.at("pic_electrons"));
            auto& state=init.at("pic_cycle");
            cycle=(int)state.at(0);accumulated=state.at(1);
            rng.state=((uint64_t)state.at(2)<<32)|(uint64_t)state.at(3);
            require(cycle>=0 && cycle<=cycles-average,"PIC checkpoint must precede the averaging window");
        }else{
            electrons.reserve(np*2);ions.reserve(np*2);
            // Pair positions for a quiet charge start.
            for(int i=0;i<np;++i){
                double x=cells*rng.uniform();
                electrons.push_back({x,thermal_velocity(rng,thermal)});
                ions.push_back({x,thermal_velocity(rng,temp_i)});
            }
        }
        deposit(electrons,ne);deposit(ions,ni);
        poisson(signal[0]);
    }
    static void scatter(Vec& a,double x,double value){
        int j=(int)x;double y=x-j;
        a[j]+=value*(1-y);a[j+1]+=value*y;
    }
    static double gather(const Vec& a,double x){
        int j=(int)x;
        return a[j]+(a[j+1]-a[j])*(x-j);
    }
    void deposit(const Markers& a,Vec& density){
        std::fill(density.begin(),density.end(),0.);
        for(auto& b:a)scatter(density,b.x,1.);
    }
    double energy()const{
        double total=0,e=0,i=0;
        for(const auto& a:electrons)e+=a.v.norm2();
        for(const auto& a:ions)i+=a.v.norm2();
        total=.5*per_area*(me*e+argon*i);
        // The potential drop in each interval is set by all charge sheets
        // through its left endpoint. The nodal field used by the mover
        // averages two such fluxes and would underestimate field energy.
        double sheet=sigma;
        for(int j=0;j<cells;++j){
            sheet+=charge*(ni[j]-ne[j]);
            total+=.5*dz*sheet*sheet/eps0;
        }
        return total;
    }
    void poisson(double drive){
        // Charge is stored as particles per grid vertex. Integrate Gauss'
        // law, then impose the exact voltage drop. Endpoint density uses
        // half cells. The optional capacitor conserves net electrode charge.
        double Q=0,moment=0;
        for(int j=0;j<n;++j){
            double dq=ni[j]-ne[j];
            E[j]=Q+.5*dq;Q+=dq;
            moment+=(cells-j)*dq;
        }
        double induced=moment*charge/cells;
        electrode=Cs>0?(Cs*drive+accumulated+induced)/(Cs+eps0/gap):drive;
        sigma=eps0*electrode/gap-induced;
        E[0]=sigma/eps0;
        for(int j=1;j<cells;++j)E[j]=(sigma+charge*E[j])/eps0;
        E[cells]=(sigma+charge*Q)/eps0;
    }
    void record_fields(int k){
        auto& s=o.series;
        auto& field=s["pic_field"];auto& voltage=s["pic_potential"];
        auto& fh=s["pic_xt_field"];auto& eh=s["pic_xt_ne"];auto& ih=s["pic_xt_ni"];
        int offset=n*(k*phase_bins/nt);
        double v=electrode,sheet=sigma;
        for(int j=0;j<n;++j){
            double fix=(j==0||j==cells)?2.:1.;
            double e=ne[j]*fix,i=ni[j]*fix;
            el_density[j]+=e;ion_density[j]+=i;
            (cycle<cycles-average/2?old_ions:new_ions)[j]+=i;
            field[j]+=E[j];voltage[j]+=v;
            fh[offset+j]+=E[j];eh[offset+j]+=e;ih[offset+j]+=i;
            sheet+=charge*(ni[j]-ne[j]);
            if(j<cells)v-=dz*sheet/eps0;
            peak_density=std::max(peak_density,e*per_volume);
        }
        s["pic_voltage"][k]+=electrode;s["pic_drive"][k]+=signal[k];
    }
    void record_particles(Worker& w,Vec& f){
        // Sampling the electron energy histogram four times per RF period
        // would alias its harmonics. Use 64 phases, or all steps if coarser.
        for(auto& a:w.electrons){
            double ev=.5*me*a.v.norm2()/q;
            if(ev<xs.n*xs.de)++f[xs.bin(ev)];
            else ++w.loss_of_tail;
            scatter(w.temperature,a.x,ev);
            scatter(w.age,a.x,1.);
            w.max_courant=std::max(w.max_courant,std::abs(a.v.z)*dt/dz);
        }
    }
    void absorb_electron(Worker& w,const Marker& a){
        int side=a.x<0?0:1;
        ++w.c.hit_e[side];
        double ev=.5*me*a.v.norm2()/q;
        w.c.electron_ev[side]+=ev;w.c.wall+=ev;
        if(!side)w.accumulated-=charge;
    }
    void advance_electrons(Worker& w,Vec& source){
        // Symmetric drift / collision / drift. A collision at x(t+dt)
        // instead of x(t+dt/2) introduces an O(nu dt) phase lag between
        // the current and the field. Apply null collisions at mid-flight.
        // The union of the marker Poisson processes is sampled by walking
        // through particle index space. Multiple collisions are allowed.
        std::fill(w.ne.begin(),w.ne.end(),0.);
        w.births.clear();
        const double acc=-q*dt/me,shift=dt/dz,mean=1./std::max(nu*dt,1.e-60);
        double next=w.rng.exponential()*mean,work=0.;
        size_t end=0;
        for(size_t j=0;j<w.electrons.size();){
            auto& a=w.electrons[j];
            double kick=acc*gather(E,a.x);
            work+=kick*(a.v.z+.5*kick);
            a.v.z+=kick;
            if(++end>next){
                a.x+=.5*shift*a.v.z;
                bool inside=a.x>=0 && a.x<cells;
                do {
                    if(inside){
                        double before=.5*me*a.v.norm2()/q;
                        ElectronEvent ev;
                        V3 child{};
                        if(xs.collide({ng,0,0},Tg,nu,a.v,child,w.rng,ev)){
                            w.c.loss+=before-.5*me*(a.v.norm2()+child.norm2())/q;
                            if(ev.creates_ion()){
                                ++w.c.source;
                                if(measurement)scatter(source,a.x,1.);
                                V3 ion=thermal_velocity(w.rng,temp_i);
                                w.c.injection+=.5*argon*ion.norm2()/q;
                                w.ions.push_back({a.x,ion});scatter(w.ni,a.x,1.);
                                w.births.push_back({a.x+.5*shift*child.z,child});
                            }
                        }
                    }
                    next+=w.rng.exponential()*mean;
                }while(end>next);
                if(inside)a.x+=.5*shift*a.v.z;
            }else a.x+=shift*a.v.z;
            if(a.x>=0 && a.x<cells){
                scatter(w.ne,a.x,1.);++j;
            }else{
                absorb_electron(w,a);
                a=w.electrons.back();w.electrons.pop_back();
            }
        }
        for(auto& a:w.births){
            if(a.x>=0 && a.x<cells){
                scatter(w.ne,a.x,1.);
                w.electrons.push_back(a);
            }else absorb_electron(w,a);
        }
        w.c.work_e+=work*me/q;
    }
    void push_electrons(Worker& w){
        std::fill(w.ne.begin(),w.ne.end(),0.);
        double acc=-q*dt/me,shift=dt/dz,work=0;
        // In-place unordered removal preserves the statistical weights.
        for(size_t j=0;j<w.electrons.size();){
            Marker& a=w.electrons[j];
            double kick=acc*gather(E,a.x);
            work+=kick*(a.v.z+.5*kick);
            a.v.z+=kick;
            a.x+=shift*a.v.z;
            if(a.x>=0 && a.x<cells){
                scatter(w.ne,a.x,1.);++j;continue;
            }
            absorb_electron(w,a);
            a=w.electrons.back();w.electrons.pop_back();
        }
        w.c.work_e+=work*me/q;
    }
    void ion_candidate(Worker& w,V3& v,double major){
        V3 gas=thermal_velocity(w.rng,temp_i);
        double rel=(v-gas).norm(),a,b;
        if(fitted){
            auto cross=pic_ion_cross_sections(.5*argon*rel*rel/q,phelps_ion);
            a=cross[0];b=cross[1];
        }else{
            double e=std::max(.025,.25*argon*rel*rel/q);
            a=2.16e-19/std::sqrt(e);
            b=5.2e-19/(std::pow(e,.08)*(1+.08/e)*std::pow(1.+e/1000.,.3));
        }
        double r=w.rng.uniform()*major;
        if(r>=(a+b)*rel)return;
        double initial=v.norm2();
        if(r<a*rel)v=elastic(v,gas,argon,argon,w.rng);
        else v=gas;
        w.c.loss+=.5*argon*(initial-v.norm2())/q;
    }
    void ion_neutral(Worker& w,V3& v){
        if(!ng)return;
        double left=nion*dt;
        for(;;){
            double bound=(v.norm()+7.*temp_i)*(fitted?1.25e-18:1.8e-18);
            double rate=ng*bound;
            double opacity=rate*left;
            w.max_rate=std::max(w.max_rate,opacity);
            double u=w.rng.uniform();
            if(u>opacity || (u<1 && u>=-std::expm1(-opacity)))return;
            left+=std::log1p(-u)/rate;
            ion_candidate(w,v,bound);
        }
    }
    void push_ions(Worker& w){
        double acc=q*dt/argon,shift=dt*nion/dz;
        std::fill(w.ni.begin(),w.ni.end(),0.);
        for(size_t j=0;j<w.ions.size();){
            Marker& a=w.ions[j];
            double kick=acc*gather(bulk,a.x);
            w.c.work_i+=kick*(a.v.z+.5*kick)*argon/q;
            a.v.z+=kick;
            w.max_ion_step=std::max(w.max_ion_step,std::abs(shift*a.v.z));
            if(centered){
                a.x+=.5*shift*a.v.z;
                if(a.x>=0 && a.x<cells){
                    ion_neutral(w,a.v);
                    a.x+=.5*shift*a.v.z;
                }
            }else a.x+=shift*a.v.z;
            if(a.x>=0 && a.x<cells){
                scatter(w.ni,a.x,1.);if(!centered)ion_neutral(w,a.v);++j;continue;
            }
            int side=a.x<0?0:1;
            ++w.c.hit_i[side];
            double ev=.5*argon*a.v.norm2()/q;
            w.c.ion_ev[side]+=ev;w.c.wall+=ev;
            if(measurement && !side)++w.ion_pdf[std::min((int)w.ion_pdf.size()-1,(int)(ev/ion_heat))];
            if(!side)w.accumulated+=charge;
            if(secondary && w.rng.uniform()<secondary){
                ++w.c.secondary;w.c.injection+=se_temp;
                if(!side){w.accumulated+=charge;++w.c.secondary_left;}
                double x=side?cells-1.e-8:1.e-8;
                w.electrons.push_back({x,{0.,0.,(side?-1.:1.)*std::sqrt(2*q*se_temp/me)}});
                scatter(w.ne,x,1.);
            }
            a=w.ions.back();w.ions.pop_back();
        }
    }
    void collide(Worker& w,Vec& source){
        // Poisson thinning over particle-time. Sampling with replacement
        // permits multiple electron collisions within one time step.
        if(!nu || w.electrons.empty())return;
        size_t total=w.electrons.size();
        double opacity=nu*dt*total;
        for(double at=w.rng.exponential();at<opacity;at+=w.rng.exponential()){
            Marker& a=w.electrons[(size_t)(w.rng.uniform()*total)];
            ElectronEvent ev;
            double before=.5*me*a.v.norm2()/q;
            V3 child;
            if(xs.collide({ng,0,0},Tg,nu,a.v,child,w.rng,ev)){
                w.c.loss+=before-.5*me*(a.v.norm2()+child.norm2())/q;
                if(!ev.creates_ion())continue;
                ++w.c.source;
                double x=a.x;
                if(measurement)scatter(source,x,1.);
                scatter(w.ne,x,1.);scatter(w.ni,x,1.);
                V3 ion=thermal_velocity(w.rng,temp_i);
                w.c.injection+=.5*argon*ion.norm2()/q;
                w.ions.push_back({x,ion});
                w.electrons.push_back({x,child});
            }
        }
    }
    void merge_worker(const Worker& w){
        const auto& b=w.c;
        c.source+=b.source;c.secondary+=b.secondary;c.secondary_left+=b.secondary_left;
        c.wall+=b.wall;c.loss+=b.loss;c.injection+=b.injection;
        c.work_e+=b.work_e;c.work_i+=b.work_i;
        for(int side=0;side<2;++side){
            c.hit_e[side]+=b.hit_e[side];c.hit_i[side]+=b.hit_i[side];
            c.ion_ev[side]+=b.ion_ev[side];c.electron_ev[side]+=b.electron_ev[side];
        }
        max_rate=std::max(max_rate,w.max_rate);
        max_ion_step=std::max(max_ion_step,w.max_ion_step);
        max_courant=std::max(max_courant,w.max_courant);
        loss_of_tail+=w.loss_of_tail;
        auto add=[](Vec& dst,const Vec& src){
            for(size_t j=0;j<src.size();++j)dst[j]+=src[j];
        };
        add(o.series["pic_ionization"],w.source);add(o.series["pic_eedf"],w.eedf);
        add(temperature,w.temperature);add(age,w.age);add(ion_pdf,w.ion_pdf);
        electrons.insert(electrons.end(),w.electrons.begin(),w.electrons.end());
        ions.insert(ions.end(),w.ions.begin(),w.ions.end());
    }
    void sharded_cycle(std::vector<Worker>& workers,int W){
        workers.resize(W);
        uint64_t cycle_seed=rng.bits();
        for(int index=0;index<W;++index){
            auto& w=workers[index];
            auto split=[&](const Markers& src,Markers& dst){
                dst.assign(src.begin()+src.size()*index/W,src.begin()+src.size()*(index+1)/W);
            };
            split(electrons,w.electrons);split(ions,w.ions);
            w.rng=Random(cycle_seed^(UINT64_C(0x9e3779b97f4a7c15)*(uint64_t(index)+1)));
            w.c=Counters{};
            w.max_rate=w.max_ion_step=w.max_courant=0.;w.loss_of_tail=0;
            w.ne.resize(n);w.ni.resize(n);
            // Each shard retains its ion deposition, including births, until the next ion push.
            deposit(w.ions,w.ni);
            w.source.assign(n,0.);w.temperature.assign(n,0.);w.age.assign(n,0.);
            w.eedf.assign(xs.n,0.);w.ion_pdf.assign(ion_pdf.size(),0.);
        }
        // Prepare the next step while the field is still owned by the
        // reduction thread, saving a second single barrier per step.
        auto begin_step=[&](int step){
            if(measurement)record_fields(step);
            for(int j=0;j<n;++j)bulk[j]+=E[j];
        };
        begin_step(0);
        bool budget_exceeded=false;
        #pragma omp parallel num_threads(W)
        {
            // Logical shards stay fixed even if the runtime supplies fewer threads.
            int tid=omp_get_thread_num(),stride=omp_get_num_threads();
            for(int step=0;step<nt;++step){
                bool ion_step=(step+1)%nion==0;
                for(int index=tid;index<W;index+=stride){
                    auto& w=workers[index];
                    w.accumulated=0.;
                    if(measurement && step%(nt/phase_bins)==0)record_particles(w,w.eedf);
                    if(centered)advance_electrons(w,w.source);else push_electrons(w);
                    if(ion_step)push_ions(w);
                    if(!centered)collide(w,w.source);
                }
                #pragma omp barrier
                #pragma omp single
                {
                    double last=electrode,past=sigma,Qwall=accumulated;
                    if(ion_step)std::fill(bulk.begin(),bulk.end(),0.);
                    std::fill(ne.begin(),ne.end(),0.);
                    std::fill(ni.begin(),ni.end(),0.);
                    size_t nel=0,nion_total=0;
                    for(const auto& w:workers){
                        nel+=w.electrons.size();nion_total+=w.ions.size();
                        accumulated+=w.accumulated;
                        for(int j=0;j<n;++j){
                            ne[j]+=w.ne[j];ni[j]+=w.ni[j];
                        }
                    }
                    budget_exceeded=std::max(nel,nion_total)>(size_t)max_particles;
                    if(!budget_exceeded){
                        poisson(signal[(step+1)%nt]);
                        double j=(sigma-past-(accumulated-Qwall))/dt;
                        c.power+=.5*(last+electrode)*j*dt;
                        if(measurement)o.series["pic_current"][step]+=j;
                        histories+=nel;
                        if(step+1<nt)begin_step(step+1);
                    }
                }
                if(budget_exceeded)break;
            }
        }
        if(budget_exceeded)
            throw std::runtime_error("PIC particle budget exceeded. Check the discharge or increase pic_limit.");
        electrons.clear();ions.clear();
        for(const auto& w:workers)merge_worker(w);
        // Match the summation order used when loading the flat checkpoint.
        deposit(electrons,ne);deposit(ions,ni);
        poisson(signal[0]);
    }
    Fields dump(){
        Fields out;
        auto copy=[](const Markers& source,Vec& x){
            x.reserve(source.size()*4);
            for(const auto& a:source)x.insert(x.end(),{a.x,a.v.x,a.v.y,a.v.z});
        };
        copy(electrons,out["pic_electrons"]);copy(ions,out["pic_ions"]);
        out["pic_cycle"]={double(cycle),accumulated,double(rng.state>>32),double(rng.state&0xffffffff)};
        return out;
    }
    double elapsed()const{return std::chrono::duration<double>(Clock::now()-start).count();}
    Output run(){
        ion_heat=std::max(1.,vamp*1.6+std::abs(dc))/ion_pdf.size();
        bool extinct=false;
        std::vector<Worker> workers;
        int sample_count=0,old_count=0,new_count=0;
        for(;cycle<cycles;){
            measurement=cycle>=cycles-average;
            if(measurement){
                if(!sample_count){
                    reference_energy=energy();reference_charge=accumulated;
                    initial_ions=ions.size();initial_electrons=electrons.size();c=Counters{};
                }
                ++sample_count;
                if(cycle<cycles-average/2)++old_count;else ++new_count;
            }
            double before=ions.size();
            size_t count=std::max(electrons.size(),ions.size());
            int W=count>=4096?std::min({omp_get_max_threads(),16,std::max(1,int(count/2048))}):1;
            if(W>1)sharded_cycle(workers,W);
            else for(int step=0;step<nt;++step){
                if(measurement){
                    record_fields(step);
                    if(step%(nt/phase_bins)==0)record_particles(*this,o.series["pic_eedf"]);
                }
                for(int j=0;j<n;++j)bulk[j]+=E[j];
                double last=electrode,past=sigma,Qwall=accumulated;
                if(centered)advance_electrons(*this,o.series["pic_ionization"]);else push_electrons(*this);
                if((step+1)%nion==0){
                    push_ions(*this);
                    std::fill(bulk.begin(),bulk.end(),0.);
                }
                if(!centered)collide(*this,o.series["pic_ionization"]);
                if(std::max(electrons.size(),ions.size())>(size_t)max_particles)
                    throw std::runtime_error("PIC particle budget exceeded. Check the discharge or increase pic_limit.");
                poisson(signal[(step+1)%nt]);
                double j=(sigma-past-(accumulated-Qwall))/dt;
                c.power+=.5*(last+electrode)*j*dt;
                if(measurement)o.series["pic_current"][step]+=j;
                histories+=electrons.size();
            }
            ++cycle;
            double mean=electrons.size()*per_area/gap;
            o.series["history_ne_avg"].push_back(mean);
            double delta=std::abs(double(ions.size())-before)/std::max(1.,before);
            o.series["history_residual"].push_back(delta);
            o.series["history_ni_avg"].push_back(ions.size()*per_area/gap);
            if(cb && (cycle%5==0 || cycle==cycles || cycle==cycles-average)){
                Values metrics={{"ne_avg",mean},{"elapsed",elapsed()},{"residual",delta},
                                {"pic_particles",double(electrons.size())},{"pic_cycles",(double)cycles}};
                if(cycle<=cycles-average && (cycle%50==0 || cycle==cycles-average)){
                    auto state=dump();cb(cycle,metrics,&state);
                }else cb(cycle,metrics,nullptr);
            }
            if(electrons.empty()){extinct=true;break;}
        }
        return finish(sample_count,old_count,new_count,extinct);
    }
    Output finish(int samples,int count_a,int count_b,bool extinct){
        auto& r=o.stats;auto& s=o.series;
        r["iterations"]=cycle;r["extinct"]=extinct;r["pic_particle_steps"]=double(histories);
        r["pic_period_samples"]=samples;r["core_seconds"]=elapsed();
        r["pic_final_electrons"]=electrons.size();r["pic_final_ions"]=ions.size();
        s["pic_z"].resize(n);
        for(int j=0;j<n;++j)s["pic_z"][j]=j*dz;
        if(extinct || samples==0){
            r["converged"]=0.;r["residual"]=1.;
            r["ne_avg"]=0.;
            o.warnings.emplace_back("extinction");
            return std::move(o);
        }
        double norm=1./(nt*samples);
        double l1=0,total=0.;
        for(int j=0;j<n;++j){
            total+=new_ions[j]/count_b;
            l1+=std::abs(old_ions[j]/count_a-new_ions[j]/count_b);
            el_density[j]*=norm*per_volume;
            ion_density[j]*=norm*per_volume;
            temperature[j]=age[j]>0?temperature[j]/(1.5*age[j]):0.;
            s["pic_potential"][j]*=norm;
            s["pic_field"][j]*=norm;
            s["pic_ionization"][j]*=per_volume/(period*samples)*(j==0||j==cells?2.:1.);
        }
        for(auto& v:s["pic_xt_field"])v*=phase_bins*norm;
        for(auto& v:s["pic_xt_ne"])v*=phase_bins*norm*per_volume;
        for(auto& v:s["pic_xt_ni"])v*=phase_bins*norm*per_volume;
        s["pic_ne"]=el_density;s["pic_ni"]=ion_density;s["pic_Te"]=temperature;
        double wdt=std::sqrt(peak_density*sq(q)/(eps0*me))*dt;
        double lambda=std::sqrt(eps0*std::max(.01,temperature[cells/2])/(q*std::max(1.,el_density[cells/2])));
        r["pic_omega_dt"]=wdt;r["pic_dz_over_debye"]=dz/lambda;
        r["pic_nu_dt"]=nu*dt;r["pic_ion_majorant_dt"]=max_rate;
        r["pic_max_courant"]=max_courant;r["pic_max_ion_courant"]=max_ion_step;r["pic_overflow"]=loss_of_tail;
        r["pic_energy_resolution"]=xs.de;
        double energy_end=energy();
        double energy_delta=energy_end-reference_energy;
        double supplied=c.power+c.injection*charge,spent=(c.wall+c.loss)*charge;
        r["energy_error"]=(supplied-spent-energy_delta)/std::max({std::abs(supplied),std::abs(spent),1.e-25});
        r["pic_source_J_m2"]=supplied;r["pic_losses_J_m2"]=spent;
        r["pic_delta_J_m2"]=energy_delta;
        double t=period*samples,area=pi*sq(get(p,"wafer_radius"));
        r["pic_current_area"]=area;r["pic_W_m2"]=c.power/t;
        r["bias_power"]=c.power/t*area;r["pic_wall_W_m2"]=c.wall*charge/t;
        r["pic_collision_W_m2"]=c.loss*charge/t;
        r["pic_particle_work_W_m2"]=(c.work_e+c.work_i)*charge/t;
        r["pic_ion_flux"]=per_area*c.hit_i[0]/t;
        r["pic_ion_energy_ev"]=c.ion_ev[0]/std::max(1LL,c.hit_i[0]);
        r["pic_ion_hits"]=c.hit_i[0];r["pic_electron_hits"]=c.hit_e[0];
        r["production_s"]=per_area*c.source*area/t;
        double lost_i=c.hit_i[0]+c.hit_i[1],lost_e=c.hit_e[0]+c.hit_e[1];
        double balance_e=electrons.size()-initial_electrons-c.source-c.secondary+lost_e;
        double balance_i=ions.size()-initial_ions-c.source+lost_i;
        r["particle_error"]=(std::abs(balance_i)+std::abs(balance_e))/std::max(1.,initial_ions+initial_electrons);
        r["pic_charge_error"]=(accumulated-reference_charge-charge*(c.hit_i[0]-c.hit_e[0]+c.secondary_left))/
                    std::max(1.e-30,charge*initial_ions);
        r["pic_secondary_count"]=c.secondary;
        r["pic_secondary_left"]=c.secondary_left;
        r["pic_source_imbalance"]=(c.source-lost_i)/std::max({lost_i,1.,double(c.source)});
        r["pic_population_drift"]=std::abs(ions.size()-initial_ions)/std::max(1.,initial_ions);
        r["residual"]=l1/std::max(total,1.);
        r["pic_periodic"]=r["residual"]<get(p,"pic_tolerance",.03) && r["pic_population_drift"]<get(p,"pic_tolerance",.03)
                     && std::abs(r["pic_source_imbalance"])<.15 && c.hit_i[0]>100;
        r["converged"]=r["pic_periodic"] && !loss_of_tail;
        r["ne_avg"]=(std::accumulate(el_density.begin(),el_density.end(),0.)-.5*(el_density.front()+el_density.back()))/cells;
        r["ne_max"]=*std::max_element(el_density.begin(),el_density.end());
        r["pic_ni_max"]=*std::max_element(ion_density.begin(),ion_density.end());
        r["Te_max"]=*std::max_element(temperature.begin(),temperature.end());
        C ia=0.,va=0.;
        auto& j=s["pic_current"];auto& u=s["pic_voltage"];
        for(int k=0;k<nt;++k){
            u[k]/=samples;j[k]/=samples;s["pic_drive"][k]/=samples;
            r["dc_bias"]+=u[k]/nt;
            ia+=j[k]*std::polar(2./nt,-2*pi*(k+.5)/nt);
            va+=u[k]*std::polar(2./nt,-2*pi*k/nt);
            s["phase_deg"].push_back(360.*k/nt);s["current"].push_back(j[k]*area);
        }
        r["pic_current_density_peak"]=std::abs(ia);
        r["bias_voltage_fundamental"]=std::abs(va);r["bias_current_peak"]=std::abs(ia)*area;
        s["wafer_voltage"]=u;s["generator_voltage"]=s["pic_drive"];
        auto& f=s["pic_eedf"];
        double num=std::accumulate(f.begin(),f.end(),0.);
        for(int k=0;k<xs.n;++k){
            s["energy_ev"].push_back((k+.5)*xs.de);
            f[k]/=std::max(num,1.)*xs.de;
        }
        s["eedf"]=f;
        for(size_t k=0;k<ion_pdf.size();++k){
            s["pic_ion_energy"].push_back((k+.5)*ion_heat);
            s["pic_iedf"].push_back(ion_pdf[k]/(ion_heat*std::max(1LL,c.hit_i[0])));
        }
        if(!r["converged"])o.warnings.emplace_back("pic_periodic");
        if(wdt>.25 || nu*dt>.3 || dz>lambda || max_courant>1.)o.warnings.emplace_back("pic_resolution");
        if(loss_of_tail)o.warnings.emplace_back("mcc_truncation");
        if(std::abs(r["energy_error"])>.01)o.warnings.emplace_back("pic_energy_balance");
        return std::move(o);
    }
};
}
Output pic(const Values& p,const Fields& init,const ETable& table,Progress notify){
    return PIC(p,table,init,notify).run();
}
} // namespace ef::kinetic
