// Coupled charge, energy and reacting flow for the open silane reactor.
#include "coupled.hpp"
#include "discharge_tm.hpp"
#include <omp.h>

namespace ef::coupled {
namespace {
using charged::Layout;
using charged::BoundaryKind;
constexpr double scale=1.e16;

template<int Cn> struct CoupledDriver {
    static_assert(Cn==6 || Cn==7);
    // Only explicit H2+ uses adaptive forcing and guarded nonlinear trials.
    static constexpr bool staged=Cn==7;
    static constexpr int temp=Cn+1;
    using Row=typename Blocks<Cn+2>::V;
    using Mat=typename Blocks<Cn+2>::M;
    using State=typename Blocks<Cn+2>::Vector;
    Vec thresholds;
    Int active_targets,collision_targets,loss_targets;
    bool catalogue=false;
    int qssa=-1;
    double h2_rate=0.,si_rate=0.;
    // Contiguous native ABI: electron, positive ions, one negative,
    // then neutrals. Resolve the mechanism once, before entering OpenMP.
    static constexpr int width=Cn+2;
    int h2_source=-1;
    std::vector<std::string> names;
    static Values flow_options(Values options){
        // Silicon chemistry owns its own variable-density Stokes factor.
        options["flow_sccm"]=0.;
        return options;
    }
    const Mesh& m;
    const Values& p;
    const Media& media;
    const chem::Network& net;
    moment::Provider& provider;
    Gas g;
    int n;
    Operator op;
    bool microwave;
    Pattern em;
    Wave wave;
    Layout layout;
    Charge<Cn+1> solver;
    Blocks<Cn+2>& J;
    std::unique_ptr<ReactingGas> gas;
    Vec charged_flux;
    State state;
    std::vector<Cell> cells;
    moment::View view;
    Int columns,rate_slots;
    int attachment_slot=-1;
    double seconds_interp=0.,seconds_chem=0.;
    chem::VolumePlan events;
    std::vector<chem::VolumeWorkspace> work;
    std::vector<moment::Sample> samples;
    std::vector<std::exception_ptr> failures;
    int workers;
    bool analytic;
    std::vector<std::string> channels;
    double feed,pressure,Tin,emission,eta=1.;
    Vec K0,Q,Tg,heating;
    std::array<Vec,Cn-1> ions;
    Output field;
    Values report;
    Vec drops,window_drops;
    // At a floating dielectric the barrier is determined by current
    // balance. Only nodes touching grounded patches require phi >= 0.
    std::vector<bool> signed_phi;
    bool mixed;

    int resets=0;
    CoupledDriver(const Mesh& mesh,const Values& cfg,const Media& media_,const chem::Network& network,
                  const Fields& init,moment::Provider& cache)
      :m(mesh),p(cfg),media(media_),net(network),provider(cache),g(m,flow_options(p)),n(g.n),op(g),
       microwave(get(p,"discharge")==1.),em(m,microwave && get(p,"modal_port"),microwave?pressure_fields(p):0,p),
       wave(m,em,microwave,microwave && get(p,"radial_basis")),layout(Int(net.invariants[net.nel].begin(),net.invariants[net.nel].begin()+Cn)),solver(g,get(p,"charge_mixed")!=0),J(solver.J),charged_flux(g.links.size()),state(n),cells(n),events(net.events,Cn),failures(n),feed(p.at("fraction_n2")),
       pressure(p.at("pressure")),Tin(p.at("gas_temperature")),emission(p.at("secondary_emission")),
       K0(init.at("K0")),Q(n),Tg(n,Tin),heating(n),
       drops(n),window_drops(n),mixed(get(p,"charge_mixed")){
        require(net.names.size()==size_t(net.n) && net.elements.size()==size_t(net.nel),"Missing R1 species IDs");
        names.assign(net.names.begin(),net.names.begin()+net.gas);names.front()="ne";
        require(net.gas==int(names.size()) && net.gas>=Cn && feed>=0 && feed<=1,"Invalid coupling layout");
        for(int i=0;i<Cn;++i)require(layout.charge[i]==(i==0||i==Cn-1?-1:1),"Invalid charge ordering");
        for(auto& c:cells){c.n.resize(net.gas);c.mobility.resize(Cn-1);}
        gas=std::make_unique<ReactingGas>(g,p,net,init);
        if(get(p,"r1_signed_potential")){
            signed_phi.assign(n,true);
            for(int slot:gas->batch.order){
                auto& pt=gas->grid.boundary[slot];
                if(pt.patch!=Interface)for(int i:pt.nodes)signed_phi[i]=false;
            }
        }
        for(auto& r:net.events){
            int slot=r.moment.empty()?-1:9+int(channels.size());
            if(slot>=0)channels.push_back(r.moment);
            rate_slots.push_back(slot);
            if(r.moment=="k/SiH4/5")attachment_slot=slot;
        }
        catalogue=init.contains("active_targets");
        require(K0.size()==Cn-1 || K0.size()==(Cn-1)*gas->layout.neutral.size(),"Expected R1 or Blanc mobility table");
        h2_source=int(get(p,"h2_source_index",-1.));
        if constexpr(Cn==7)require(h2_source>=0 && h2_source<int(channels.size()) && gas->layout.h2ion>0,
                                    "Missing H2+ ionization source");
        qssa=int(get(p,"qssa_index",-1.));
        if(qssa>=0){
            require(catalogue && qssa+1<int(channels.size()) && channels[qssa]==channels[qssa+1],
                    "QSSA requires paired branches of one ionization channel");
            h2_rate=p.at("qssa_h2");si_rate=p.at("qssa_si");
            require(h2_rate>0 && si_rate>0,"Invalid QSSA reaction rate");
        }
        if(catalogue){
            auto ids=[&](const std::string& key){
                Int ids;
                for(double v:init.at(key)){
                    require(v>=Cn && v<net.gas && v==int(v),"Invalid C2 target index");
                    ids.push_back(int(v));
                }
                return ids;
            };
            active_targets=ids("active_targets");
            collision_targets=ids("collision_targets");
            require(collision_targets.size()==channels.size(),"Collision slot count mismatch");
        }else require(attachment_slot>=0,"Missing attachment channel");
        workers=std::min(32,omp_get_max_threads());
        // The 4A2 oracle includes the secant Jacobian in its finite-tolerance
        // trajectory. New physical closures select the analytic IFT path.
        analytic=get(p,"analytic_sheath",0.)!=0;
        solver.linear_tol=get(p,"r1_linear_tolerance",1.e-5);
        solver.target=solver.linear_tol;
        for(int j=0;j<workers;++j){work.emplace_back(Cn);samples.emplace_back();}
        for(auto& c:cells){
            c.rates=chem::Rates(net.n,int(net.events.size()));
            c.rates.jac=Vec(Cn*Cn);
            c.moments.resize(9+channels.size());c.sensitivity.resize(c.moments.size());
        }
        for(auto& [key,values]:init)if(key!="K0" && key!="feed" && key!="thresholds" && key!="impact_formation" && key!="transport_table" && key!="collision_targets" && key!="active_targets"){
            require(values.size()==size_t(n),"Continuation node count mismatch");
            for(int i=0;i<n;++i)
                require(std::isfinite(values[i]) && (values[i]>=0. ||
                    (!signed_phi.empty() && key=="potential" && signed_phi[i])),"Invalid continuation data");
        }
        for(auto& u:ions)u.resize(g.links.size());
        for(int i=0;i<n;++i){
            auto [r,z]=m.x[m.node[i]];
            double t=p.at("te_initial"),a=p.at("ne_initial")/scale;
            double e=a*(1.-.88*sq(r/p.at("radius")))*(.18+.82*std::sin(pi*(z+p.at("stage"))/(p.at("stage")+p.at("gap"))));
            auto& x=state[i];
            x.setZero();x[0]=t*(5.+std::log(e/a));x[1]=e;x[temp]=t;
            for(int k:gas->layout.positive){
                if(names[k]=="Ar_plus")x[1+k]=(1-feed)*e;
                else if(names[k]=="SiH3_plus")x[1+k]=.7*feed*e;
                else if(names[k]=="SiH2_plus")x[1+k]=.2*feed*e;
                else if(names[k]=="H3_plus")x[1+k]=.1*feed*e;
            }
            if(init.contains("ne")){
                auto value=[&](const std::string& key){return init.at(key).at(i);};
                for(int j=0;j<Cn;++j)x[1+j]=value(names[j])/scale;
                x[0]=value("potential");x[temp]=value("Te");Tg[i]=get(p,"gas_heat")?value("Tg"):Tin;
            }
        }
        thresholds=init.at("thresholds");
        require(thresholds.size()==channels.size(),"Missing impact thresholds");
        report=g.profile;
        report["analytic_sheath"]=analytic;
        for(auto& [k,v]:em.info())report["wave_"+k]=v;
        report["charge_factor_precision"]=mixed?32:64;
    }
    void freeze(bool fixed=false);
    void local(int i,moment::Sample& sample);
    void volume(CVec& sigma);
    // Charged face fluxes and energy; E dot particle current is split
    // equally on the neighbouring volumes. Only Te columns need the
    // transport coefficient sensitivities.
    void face(size_t edge,double& work,double& ion_work){
        auto [i,jj,di,dj,slot,w]=g.links[edge];
        auto& l=state[i];auto& r=state[jj];auto& a=cells[i];auto& b=cells[jj];
        auto& diag=J.diagonal;auto& rhs=J.b;
        Row flux=Row::Zero();
        Mat A=Mat::Zero(),B=Mat::Zero();
        double dv=l[0]-r[0];
        flux[0]=dv*w;
        A(0,0)=1.*w;B(0,0)=-1.*w;
        double relative_mass=0.,ion_current=0.,charged_density=0.;
        for(int j=0;j<Cn;++j){
            double mobility_j=j?.5*(a.mobility[j-1]+b.mobility[j-1]):.5*(a.mu+b.mu);
            double theta=j==Cn-1?a.tm:kb*a.Tg/q;
            double tl=j?theta:a.D/a.mu,tr=j?(j==Cn-1?b.tm:kb*b.Tg/q):b.D/b.mu;
            auto f=layout.face(j,l[j+1],r[j+1],1.*w,dv,tl,tr,mobility_j);
            flux[j+1]=f.value(l[j+1],r[j+1]);
            relative_mass+=net.mass[j]*scale*flux[j+1];
            double v=gas->volume_flow[edge];
            charged_density+=net.mass[j]*scale*.5*(l[j+1]+r[j+1]);
            flux[j+1]+=.5*v*(l[j+1]+r[j+1]);
            f.to+=.5*v;f.from-=.5*v;
            A(j+1,0)=f.derivative;B(j+1,0)=-f.derivative;
            A(j+1,j+1)=f.to;B(j+1,j+1)=-f.from;
            if(j){ions[j-1][edge]=scale*flux[j+1];ion_work+=dv*layout.charge[j]*flux[j+1];ion_current+=layout.charge[j]*flux[j+1];}
            else{
                double t=.5*(tl+tr),x=std::log(tr/tl)+dv/t;
                auto deriv=[&](double dtl,double dtr,double dm){
                    double dt=.5*(dtl+dtr);
                    double dPe=dtr/tr-dtl/tl-dv*dt/sq(t);
                    return (flux[1]-.5*gas->volume_flow[edge]*(l[1]+r[1]))*(dt/t+dm/mobility_j)+mobility_j*t*w*dPe*
                        (l[1]*bernoulli_derivative(x,bernoulli(x))+r[1]*bernoulli_derivative(-x,bernoulli(-x)));
                };
                A(1,temp)=deriv((a.dD-tl*a.dmu)/a.mu,0.,.5*a.dmu);
                B(1,temp)=deriv(0.,(b.dD-tr*b.dmu)/b.mu,.5*b.dmu);
            }
        }
        double meanT=.5*(l[temp]+r[temp]),diffT=(l[temp]-r[temp])*w;
        double k=.5*(l[1]*a.D+r[1]*b.D);
        flux[temp]=2.5*(meanT*flux[1]+k*diffT);
        {
            A.row(temp)=2.5*meanT*A.row(1);B.row(temp)=2.5*meanT*B.row(1);
            A(temp,1)+=1.25*a.D*diffT;B(temp,1)+=1.25*b.D*diffT;
            A(temp,temp)+=2.5*(.5*flux[1]+k*w+.5*l[1]*a.dD*diffT);
            B(temp,temp)+=2.5*(.5*flux[1]-k*w+.5*r[1]*b.dD*diffT);
            diag[i]+=A;J.above[slot]+=B;J.below[slot]-=A;diag[jj]-=B;
            auto add=[&](Mat& M,const Mat& d,double sign){
                M.row(temp)+=.5*dv*d.row(1);
                M(temp,0)+=sign*.5*flux[1];
            };
            add(diag[i],A,1.);add(J.above[slot],B,-1.);
            add(J.below[slot],A,1.);add(diag[jj],B,-1.);
        }
        rhs[i]+=flux;rhs[jj]-=flux;
        rhs[i][temp]+=.5*dv*flux[1];rhs[jj][temp]+=.5*dv*flux[1];
        work-=dv*flux[1];
        charged_flux[edge]=relative_mass+charged_density*gas->volume_flow[edge];
        double heat=.5*q*scale*dv*ion_current;
        heating[i]+=heat;heating[jj]+=heat;
    }
    void apply_surfaces(double& ewall,double& jc,double& jd,double& ji,double& current_work,
                        double& wa,double& wn,double& edge,double& wallneg,Vec& gross){
        Stopwatch clock;
        auto& batch=gas->batch;auto& points=gas->grid.boundary;
        const double tw=get(p,"wall_temperature"),unit=q*scale;
        const int count=int(batch.order.size());
        #pragma omp parallel for schedule(static) num_threads(workers)
        for(int slot=0;slot<count;++slot)try{
            auto& pt=points[batch.order[slot]];
            int i=pt.nodes[0],j=pt.nodes[1];
            double a=pt.shape[0],b=pt.shape[1],tm=a*cells[i].tm+b*cells[j].tm;
            Row x=a*state[i]+b*state[j];
            auto kind=pt.patch==Interface?BoundaryKind::dielectric:BoundaryKind::grounded;
            auto& v=batch.state[slot];
            Row f; Mat jac;
            f=charged::matched_flux(x,tm,kind,net.mass,emission,v.drop,analytic?&jac:nullptr);
            if(!analytic)for(int l=0;l<=temp;++l){
                Row y=x;double h=1.e-7*std::max(1.e-6,x[l]),unused;
                y[l]+=h;
                jac.col(l)=(charged::matched_flux<Row,Mat>(y,tm,kind,net.mass,emission,unused,nullptr)-f)/h;
            }
            v.f.template head<width>()=f;
            v.jac.template topLeftCorner<width,width>()=jac;
            double arrivals[16]={},densities[16],energy[16]={};
            for(int k=0;k<net.gas;++k)densities[k]=a*cells[i].n[k]+b*cells[j].n[k];
            v.pos=v.energy=0.;
            for(int k=0;k<Cn;++k){
                arrivals[k]=scale*f[k+1];
                energy[k]=k>0 && k<Cn-1?v.drop+(densities[k]?net.mass[k]*sq(arrivals[k]/densities[k])/(2*q):0.):2*(k?tm:x[temp]);
                if(k>0 && k<Cn-1){v.pos+=arrivals[k];v.energy+=arrivals[k]*energy[k];}
            }
            v.alpha=densities[Cn-1]/densities[0];
            if constexpr(Cn==7)v.h2_energy=energy[gas->layout.h2ion];
            v.result=chem::linear_wall(net,events.surface,densities,arrivals,energy,x[temp],a*Tg[i]+b*Tg[j],tw,
                    batch.site_events.data()+slot*net.events.size(),!gas->wafer_only || pt.patch==Wafer);
            for(int k=0;k<Cn;++k)if(std::abs(v.result.flux[k]-arrivals[k])>1.e-12*std::max(1.,arrivals[k]))
                throw std::domain_error("Missing wall neutralization");
        }catch(...){batch.failure[slot]=std::current_exception();}
        for(auto& fail:batch.failure)if(fail)std::rethrow_exception(fail);
        gas->scatter_surface();
        for(int slot=0;slot<count;++slot){
            auto& pt=points[batch.order[slot]];auto& v=batch.state[slot];auto& f=v.f;
            double pos=0.;for(int k=2;k<Cn;++k)pos+=f[k];
            double current=unit*pt.area*(pos-f[1]-f[Cn]);
            (pt.patch==Interface?jd:jc)+=current;
            current_work+=(pt.shape[0]*state[pt.nodes[0]][0]+pt.shape[1]*state[pt.nodes[1]][0])*current;
            ji+=unit*pt.area*pos;wallneg+=pt.area*scale*f[Cn];
            wa+=pt.area;wn+=pt.area*v.alpha;edge=std::max(edge,v.alpha);
            ewall+=unit*pt.area*f[temp];
            for(int l=0;l<Cn;++l)gross[l]+=pt.area*std::abs(f[l+1]);
        }
        #pragma omp parallel for schedule(static) num_threads(workers)
        for(int i=0;i<n;++i){
            double area_g=0.,area_w=0.;
            window_drops[i]=drops[i]=0.;
            for(int a=batch.begin[i];a<batch.begin[i+1];++a){
                int slot=batch.points[a],l=batch.ends[a];
                auto& pt=points[batch.order[slot]];
                bool window=pt.patch==Interface;
                auto& v=batch.state[slot];double w=pt.area*pt.shape[l];
                J.b[i]+=w*v.f.template head<width>();
                (window?area_w:area_g)+=w;
                (window?window_drops:drops)[i]+=w*v.drop;
                for(int k=0;k<2;++k){
                    int j=pt.nodes[k],s=g.pattern.at(i,j);
                    auto& block=i==j?J.diagonal[i]:i<j?J.above[s]:J.below[s];
                    block+=w*pt.shape[k]*v.jac.template topLeftCorner<width,width>();
                }
            }
            if(area_g)drops[i]/=area_g;
            if(area_w)window_drops[i]/=area_w;
        }
        report["seconds_surface"]+=clock.lap();
    }
    double assemble(double inv){
        J.clear();
        constexpr double unit=q*scale;
        Vec gross(Cn),balance(Cn);
        double el=0.,att=0.,inelastic=0.,ewall=0.,current_work=0.,jc=0.,jd=0.,ji=0.;
        double wa=0.,wn=0.,wallneg=0.,edge=0.,volume=0.,storage=0.;
        for(int i=0;i<n;++i){
            auto& x=state[i];auto& c=cells[i];auto& r=J.b[i];auto& A=J.diagonal[i];
            double v=g.vol[i],t=x[temp];
            volume+=v*(x[1]*c.cost);
            bool transient=inv>0. && !anchor.empty();
            auto loc=layout.local(c.rates,c.n,transient?ptc_density[i]:c.n,Cn,v,inv);
            storage+=std::abs(loc.accumulation);
            r[0]=Layout::poisson(loc.charge,v);
            for(int j=0;j<Cn;++j){
                A(0,j+1)=Layout::poisson(scale*layout.charge[j],v);
                r[j+1]=loc.residual[j]/scale;
                for(int k=0;k<Cn;++k)A(j+1,k+1)=loc.jac[j*Cn+k];
                A(j+1,temp)=-v*c.rates.dTe[j]/scale;
                gross[j]+=v*(c.rates.production[j]+c.rates.loss[j])/scale;
            }
            r[temp]=v*(x[1]*c.cost-Q[i]/unit);
            if(transient)r[temp]+=1.5*inv*v*(x[1]*t-anchor[i][1]*anchor[i][temp]);
            A(temp,1)=v*(c.cost+1.5*inv*t);
            A(temp,temp)=v*x[1]*(c.dcost+1.5*inv);
            heating[i]=unit*v*x[1]*c.elastic;
            el+=heating[i];att+=unit*v*x[1]*c.att;
            inelastic+=unit*v*x[1]*(c.cost-c.att-c.elastic);
        }
        apply_surfaces(ewall,jc,jd,ji,current_work,wa,wn,edge,wallneg,gross);
        double we=0.,wi=0.;
        for(size_t k=0;k<g.links.size();++k)face(k,we,wi);
        double e=0.,charge=0.,poisson=0.,inventory=0.;
        for(int i=0;i<n;++i){
            auto& r=J.b[i];
            poisson+=std::abs(r[0])*eps0/unit;inventory+=g.vol[i]*state[i][1];
            for(int j=0;j<Cn;++j)balance[j]+=std::abs(r[1+j]);
            e+=std::abs(r[temp])*unit;
            layout.current_row(r);layout.current_row(J.diagonal[i]);charge+=std::abs(r[1]);
        }
        for(auto& link:g.links){
            layout.current_row(J.below[link.slot]);layout.current_row(J.above[link.slot]);
        }
        double species=0.,total=0.;
        for(int j=0;j<Cn;++j){
            total+=gross[j];
            double err=balance[j]/std::max(gross[j],1.e-25);
            report[names[j]+"_residual"]=err;species=std::max(species,err);
        }
        double input=dot(g.vol,Q);
        report["ptc_charge_storage_s"]=storage;
        report["ptc_charge_storage_peak_s"]=std::max(report["ptc_charge_storage_peak_s"],storage);
        report["electron_residual"]=report["ne_residual"];
        report["species_error"]=species;report["poisson_error"]=poisson/inventory;
        report["charge_error"]=charge/total;
        report["current_error"]=(std::abs(jc)+std::abs(jd))/ji;
        report["ground_current_A"]=jc;report["dielectric_current_A"]=jd;
        report["positive_current_A"]=ji;report["negative_wall_s"]=wallneg;
        report["alpha_s"]=wn/wa;report["alpha_s_max"]=edge;
        report["electron_wall_loss"]=ewall;report["electron_pressure_work"]=we*unit;
        report["ion_pressure_work"]=wi*unit;report["sheath_current_work_W"]=current_work;
        report["cost_elastic_W"]=el;report["cost_inelastic_W"]=inelastic;
        report["cost_recombination_W"]=0.;report["cost_attachment_W"]=att;
        report["electron_volume_loss"]=el+inelastic+att;
        report["cost_error"]=(unit*volume-report["electron_volume_loss"])/input;
        report["energy_error"]=(input+we*unit-ewall-report["electron_volume_loss"])/input;
        report["energy_local_residual"]=e/input;
        // Prefix a conservative current row; no gauge row is needed with grounded metal.
        return std::max({species,poisson/inventory,charge/total,e/input,report["current_error"]});
    }

    std::vector<Vec> residuals,images;
    Vec pending;
    State anchor;
    std::vector<Vec> ptc_density;
    double motion_limit=1.;
    int cooldown=0,consecutive_rejects=0;
    unsigned last_active=0;
    int previous_branch=-1;
    void anchor_time();
    void unpack_all(const Vec&);
    int track_front(std::vector<bool>&,Vec&,double&);
    double evaluate(double,double,std::vector<Vec>&,bool,bool=true);
    double guarded(double,double,std::vector<Vec>&);

    Vec pack_all()const;
    void accelerate_all(const Vec& x);
    void iterate(const Progress& cb){
        bool warm=get(p,"warm");
        double inv=warm?0.:5.e5;
        double ramp=warm?1.:0.;
        eta=p.at("attachment");
        std::vector<bool> front(n);
        Vec fraction;
        double inventory=0.;
        const bool continuation=staged && warm;
        double previous_err=0.;
        if(continuation){
            inv=5.e4;
            anchor_time();
            ++report["ptc_restarts"];
        }
        int limit=int(p.at("max_iterations"));
        double err=1.;
        bool exact=!staged;
        const double tolerance=get(p,"driver_tol",5.e-7);
        report["charge_repeat_factors"]=0.;report["coupled_fallbacks"]=0.;
        report["anderson_rejected"]=0.;report["anderson_accepted"]=0.;
        report["strict_linear_steps"]=0.;report["inexact_linear_steps"]=0.;
        Stopwatch loop;
        for(int it=1;it<=limit;++it){
            Stopwatch timer;
            std::vector<Vec> next;
            err=guarded(inv,ramp,next);
            report["inductive_fraction"]=ramp;report["residual"]=err;report["iterations"]=it;
            if(microwave)report["tm_fraction"]=ramp;
            report["ramp"]=ramp;report["eta"]=eta;report["pseudo_inverse_dt"]=inv;
            int motion=track_front(front,fraction,inventory);
            if constexpr(staged){
                if(motion==2 && !images.empty())++resets;
            }else if(motion==2 || ramp<1.)++resets;
            report["anderson_resets"]=resets;
            report["seconds_chem_eval"]=seconds_chem;
            report["seconds_moment_interp"]=seconds_interp;
            if(cb){timer.lap();cb(it,report,nullptr);report["seconds_callback"]+=timer.lap();}
            if(err<get(p,"driver_tol",5.e-7))gas->audit(cells,ions,report);
            report["linear_exact_at_exit"]=double(exact);
            if(exact && ramp==1 && inv==0 && err<tolerance
               && report["element_local_error"]<1.e-5){
                report["converged"]=1.;break;
            }
            if(it==limit)break;
            timer.lap();
            solver.target=solver.linear_tol;
            if(staged && err>10.*tolerance)
                solver.target=std::min(1.e-2,std::max(solver.linear_tol,.05*err));
            exact=solver.target==solver.linear_tol;
            report["linear_target"]=solver.target;
            ++report[exact?"strict_linear_steps":"inexact_linear_steps"];
            auto dx=solver.linear(op.a,report);
            report["seconds_linear"]+=timer.lap();
            double step=it<5 && !warm?.72:(err<.01?.8:.57);
            for(int i=0;i<n;++i){
                auto& x=state[i];
                for(int j=0;j<=temp;++j){
                    if((!feed && j>=3 && j<=Cn) || (feed==1 && j==2) || (j==Cn && !eta)){dx[i][j]=0.;continue;}
                    if(!j && !signed_phi.empty() && signed_phi[i])continue;
                    if(j>=2 && j<=Cn && dx[i][j]>.6*x[j]){
                        // Smooth positive retraction for a receding ion front.
                        // Identity in the Newton neighborhood, no density floor.
                        double b=.4*x[j];
                        dx[i][j]=x[j]-b*b/(dx[i][j]-.6*x[j]+b);
                    }else step=Layout::positive_step(x[j],-dx[i][j],step);
                    if(j==1 && std::abs(dx[i][j])>.55*x[j])
                        step=std::min(step,.55*x[j]/std::abs(dx[i][j]));
                    if(j==temp && std::abs(dx[i][j])>.65)
                        step=std::min(step,.65/std::abs(dx[i][j]));
                }
                for(auto& v:cells[i].pos){
                    double d=dx[i][temp];
                    if(d>0)step=std::min(step,.95*(x[temp]-v.curve->T.front())/d);
                    if(d<0)step=std::min(step,.95*(v.curve->T.back()-x[temp])/-d);
                }
            }
            report["step"]=step;
            double maxdelta=0.;
            for(int i=0;i<n;++i)if(std::abs(dx[i][0])>maxdelta){
                maxdelta=std::abs(dx[i][0]);
                report["rstep"]=m.x[m.node[i]][0];report["zstep"]=m.x[m.node[i]][1];
                report["astep"]=state[i][Cn]/state[i][1];
            }
            report["dstep"]=maxdelta;
            if(step<1.e-8){report["step_failed"]=1.;break;}
            Vec before;
            bool mixer=get(p,"anderson")>0 && ramp==1. && motion<2 &&
                       (!staged || !inv) && step>.25;
            if(mixer)before=pack_all();
            else if(!staged || motion==2 || inv>0 || ramp<1.){images.clear();residuals.clear();}
            step=std::min(step,get(p,"charge_step",.65));
            for(int i=0;i<n;++i)state[i]-=step*dx[i];
            for(int i=0;i<n;++i){
                double w=get(p,"neutral_step",.58);
                for(int k:gas->layout.neutral)gas->Y[k][i]+=w*(next[k][i]-gas->Y[k][i]);
                Tg[i]+=w*(next.back()[i]-Tg[i]);
                gas->Tg[i]=Tg[i];
            }
            if(mixer)accelerate_all(before);
            if(it>=4)ramp=std::min(1.,ramp+.19*step);
            if(continuation && inv>0.){
                ++report["ptc_steps"];
                if(err<1.e-3 || inv<10.){
                    inv=0.;anchor.clear();ptc_density.clear();
                }else if(it%2==0){
                    // Two corrections per backward Euler anchor. Both
                    // charge and energy storage use that same old state.
                    double change=std::clamp(err/std::max(previous_err,1.e-30),.3,1.25);
                    inv*=.56*change;
                    anchor_time();
                }
                previous_err=err;
            }else inv=inv<10 || err<1.e-3?0.:inv/(1.+.6*step);
        }
        double accounted=0.;
        for(auto name:{"prepare","moment_interp","chem_eval","maxwell","surface","stokes","neutrals",
                       "charge_factor","charge_solve","j_apply","h_factor","h_solve","gcr_ortho","coupled_fallback","callback"}){
            auto t=report[std::string("seconds_")+name];
            report[std::string("seconds_excl_")+name]=t;
            accounted+=t;
        }
        report["seconds_excl_assembly"]=report["seconds_assembly"]-report["seconds_surface"];
        report["seconds_excl_other"]=loop.lap()-accounted-report["seconds_excl_assembly"];
    }
    Output finish(){
        Output o=std::move(field);
        o.stats["negative_edge_weight_fraction"]=g.clipped;
        if(g.clipped>.01)o.warnings.emplace_back("mesh_transmissibility");
        auto& s=o.stats;
        report["volume_workers"]=workers;
        for(auto& [key,v]:report)s[key]=v;
        for(int j=0;j<net.gas;++j){
            Vec u(n);
            for(int i=0;i<n;++i)u[i]=cells[i].n[j];
            o.nodes[names[j]]=m.extend(u);
            s[names[j]+"_avg"]=dot(g.vol,u)/std::accumulate(g.vol.begin(),g.vol.end(),0.);
        }
        gas->finish(o,charged_flux);
        gas->audit(cells,ions,s,&o);
        // Integrate the exact cost columns used by the final frozen view.
        // The paired H2+ slots already carry the local branching factors.
        auto cost=[&](int target,int slot,double factor){
            double W=0.;
            for(int i=0;i<n;++i){
                auto& c=cells[i];
                W+=g.vol[i]*q*c.n[0]*c.n[target]*factor*c.moments[slot];
            }
            return W;
        };
        for(size_t j=0;j<channels.size();++j){
            int k=catalogue?collision_targets[j]:gas->layout.silane;
            s["impact_loss_W_"+std::to_string(j)]=cost(k,9+int(j),thresholds[j]);
        }
        if(catalogue){
            for(size_t j=0;j<loss_targets.size();++j){
                int k=loss_targets[j];
                s[std::string(k<0?"attachment_W_":"excitation_W_")+names[std::abs(k)]]
                    =cost(std::abs(k),9+int(channels.size()+j),1.);
            }
        }else{
            s["excitation_W_Ar"]=cost(gas->layout.ar,5,1.);
            s["attachment_W_SiH4"]=cost(gas->layout.silane,6,eta);
        }
        s["charge_block_size"]=Cn+1;s["full_block_size"]=width;
        if(qssa>=0 || h2_source>=0){
            Vec source(n);
            for(int i=0;i<n;++i){
                auto& c=cells[i];
                source[i]=c.n[0]*c.n[gas->layout.hydrogen]*(qssa>=0?
                    c.moments[9+qssa]+c.moments[10+qssa]:c.moments[9+h2_source]);
            }
            o.nodes["H2_plus_source"]=m.extend(source);
        }
        for(auto& row:events.bulk){
            double rate=0.;
            for(int i=0;i<n;++i)rate+=cells[i].rates.rates[row.id]*g.vol[i];
            s["events_s_"+std::to_string(row.id)]=rate;
        }
        Vec phi(n),t(n),alpha(n);
        Vec edge_alpha(n),z2(n),space(n);
        double V=0.,dist=INFINITY,front=0.,sumQ=0.;
        for(int i=0;i<n;++i){
            auto [r,z]=m.x[m.node[i]];
            phi[i]=state[i][0];t[i]=state[i][temp];alpha[i]=state[i][Cn]/state[i][1];
            V+=g.vol[i];
            if(g.wall[i]>0)edge_alpha[i]=alpha[i];
            for(int k=1;k<Cn;++k)z2[i]+=scale*state[i][k+1];
            space[i]=q*(z2[i]-scale*(state[i][1]+2*state[i][Cn]));
            double d=std::hypot(r,z-.5*p.at("gap"));
            if(d<dist){dist=d;s["alpha_0"]=alpha[i];}
            if(z>.75*p.at("gap"))sumQ+=Q[i]*g.vol[i];
        }
        // Outermost axial alpha=1 crossing, measured from the wafer.
        for(auto& l:g.links){
            auto a=m.x[m.node[l.i]],b=m.x[m.node[l.j]];
            if(a[0]==0 && b[0]==0 && alpha[l.i]!=alpha[l.j] && (alpha[l.i]-1)*(alpha[l.j]-1)<=0){
                front=std::max(front,a[1]+(b[1]-a[1])*(1-alpha[l.i])/(alpha[l.j]-alpha[l.i]));
                s["front_detected"]=1.;
            }
        }
        s["front_position"]=front;s["top_quarter_absorption"]=sumQ/s["absorbed"];
        s["alpha_inventory"]=s[names[Cn-1]+"_avg"]/s["ne_avg"];s["alpha_local_avg"]=dot(g.vol,alpha)/V;
        s["Te_volume_average"]=dot(g.vol,t)/V;s["Tg_avg"]=dot(g.vol,Tg)/V;
        o.nodes["Te"]=m.extend(t);o.nodes["Tg"]=m.extend(Tg,get(p,"gas_heat")?0.:Tin);
        o.nodes["potential"]=m.extend(phi);o.nodes["alpha"]=m.extend(alpha);
        o.nodes["alpha_s"]=m.extend(edge_alpha);o.nodes["ion_z2_density"]=m.extend(z2);
        o.nodes["space_charge"]=m.extend(space);
        o.nodes["window_drop"]=m.extend(window_drops);
        o.nodes["ground_drop"]=m.extend(drops);
        for(int i=0;i<n;++i)if(!drops[i])drops[i]=window_drops[i];
        o.nodes["sheath_drop"]=m.extend(drops);
        return o;
    }
};

#include "coupled_prepare.hpp"
#include "coupled_nonlinear.hpp"
} // namespace
Output discharge(const Mesh& m,const Values& p,const Media& media,const chem::Network& net,
                 const Fields& initial,moment::Provider& provider,Progress cb){
    require(net.gas<=16 && net.surf==2 && (net.n==net.gas+3 || net.n==net.gas+4) && !get(p,"secondary_emission"),"Invalid silane mechanism");
    int count=std::count_if(net.invariants[net.nel].begin(),net.invariants[net.nel].begin()+net.gas,
                            [](int z){return z!=0;});
    if(count==7){
        CoupledDriver<7> solver(m,p,media,net,initial,provider);
        solver.iterate(cb);
        return solver.finish();
    }
    require(count==6,"Unsupported charge layout");
    CoupledDriver<6> solver(m,p,media,net,initial,provider);
    solver.iterate(cb);
    return solver.finish();
}
} // namespace ef::coupled
