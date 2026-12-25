// General electropositive/electronegative discharge on Gas control volumes.
// Densities in the Newton vector are in units of scale. Te, D/mu and
// potentials are in volts. All transport rows are integrated, not per m3.
#include "plasma.hpp"
#include "electronegative.hpp"
#include "discharge_tm.hpp"
#include "block_charge_solver.hpp"
#include "charged_face.hpp"
#include "boundary_patch.hpp"
#include "mixture.hpp"
#include "timing.hpp"
#include <array>
#include <stdexcept>
#include <omp.h>

namespace ef {
namespace {
using charged::Layout;
using Wall=charged::Boundary;
using charged::IncidentLaw;
using charged::BoundaryKind;
constexpr double scale=1.e16;

// Unknowns at each node: potential, electron density, the ion densities,
// Te. The neutral complement consists of the two ground states, one
// atomic fragment and three excited states. Keep the small block size of
// the existing oxygen problem when the hydride/triatomic rows are absent.
template<int nions>
struct GeneralPlasma {
    static constexpr bool hydrogen=nions==6;
    static constexpr int nc=1+nions, temp=nc+1, block=temp+1, stride=block+6;
    static constexpr int base=nc,molecule=base+1,atom=base+2,nspecies=atom+4;
    using Full=Blocks<block>;
    using Row=typename Full::V;
    using ChargedRows=typename Full::Vector;
    struct PhysicalState {
        ChargedRows charged;
        std::array<Vec,4> trace;
        Vec molecular_fraction;
        Vec gas_temperature;

        PhysicalState(int n,double fraction,double temperature)
            :charged(n),molecular_fraction(n,fraction),gas_temperature(n,temperature){
            for(auto& u:trace)u.resize(n);
        }
    };
    struct StepContext {
        const PhysicalState* accepted=nullptr;
        double inv_dt=0.0;
        double time_s=0.0;

        void require_steady()const{
            if(accepted!=nullptr || inv_dt>0.0)
                throw std::invalid_argument("GeneralPlasma transient physical stepping is not implemented yet");
        }
    };
    struct Local {
        Vec n=Vec(nspecies),point;
        moment::Position pos;
        double mu,D,dmu,dD,N,tm,Tg,elastic,att,cost,dcost;
        std::array<double,nions> mobility;
        chem::Rates rates{0,0};
        C sigma;
        double detachment_cost=0.;
    };
    const Mesh& m;
    const Values& p;
    const Media& media;
    const chem::Network& net;
    std::vector<std::string> names;
    // The last charged row transports O-, H- or He2+. Its sign also changes
    // the current, Bohm condition, wall products and conserved inventories.
    bool helium_nitrogen;
    moment::Provider& provider;
    Gas g;
    int n;
    Mixture mixture;
    Operator op;
    bool microwave;
    Pattern em;
    Wave wave;
    Layout layout;
    Full J;
    std::vector<Local> cells;
    moment::View view;
    Int columns,rate_slots;
    int attachment_slot=-1;
    double seconds_interp=0.,seconds_chem=0.;
    std::vector<std::string> channels;
    double molecular_feed_fraction,flow,pressure,Tin,emission,eta=1.;
    int dr;
    Vec K0,Q;
    PhysicalState physical;
    Vec heating;
    std::array<Vec,nions> ions;
    Output field;
    Values report;
    std::vector<Row> walls;
    Vec drops,window_drops;
    bool mixed;
    int resets=0;
    // Native keys "fraction_n2" and "gamma_O" carry the molecular feed fraction and atom recombination probability.
    GeneralPlasma(const Mesh& mesh,const Values& cfg,const Media& media_,const chem::Network& network,
                  const Fields& init,moment::Provider& cache)
      :m(mesh),p(cfg),media(media_),net(network),names(net.names),helium_nitrogen(get(p,"helium_nitrogen")!=0),
       provider(cache),g(m,p),n(g.n),mixture(g,p),op(g),
       microwave(get(p,"discharge")==1.),em(m,microwave && get(p,"modal_port"),microwave?pressure_fields(p):0,p),
       wave(m,em,microwave,get(p,"radial_basis")),layout(hydrogen?Int{-1,1,1,1,1,1,-1}:Int{-1,1,1,1,helium_nitrogen?1:-1}),
       J(g.pattern),cells(n),molecular_feed_fraction(p.at("fraction_n2")),
       pressure(p.at("pressure")),Tin(p.at("gas_temperature")),emission(p.at("secondary_emission")),
       dr(int(p.at("recomb_index"))),K0(init.at("K0")),Q(n),
       physical(n,molecular_feed_fraction,Tin),heating(n),
       walls(n),drops(n),window_drops(n),mixed(get(p,"charge_mixed")){
        require(net.n==nspecies && net.gas==nspecies && K0.size()==3*nions && mixture.active && molecular_feed_fraction>=0 && molecular_feed_fraction<=1 &&
                dr>=0 && dr<int(net.events.size()),"Invalid binary gas mechanism or transport data");
        std::string diluent=get(p,"helium_carrier")?"He":"Ar";
        if(hydrogen){
            require(microwave && !helium_nitrogen && names==std::vector<std::string>{
                "e",diluent+"_plus","H2_plus","H_plus","H3_plus",diluent+"H_plus","H_minus",
                diluent,"H2","H","H2_v1",diluent+"_meta","H2_v2"},"Invalid hydrogen species layout");
        }else if(helium_nitrogen){
            require(microwave && diluent=="He" && names==std::vector<std::string>{
                "e","He_plus","N2_plus","N_plus","He2_plus","He","N2","N","N2_A","He_meta","N2_B"},
                "Invalid helium/nitrogen species layout");
        }else require(names==std::vector<std::string>{"e",diluent+"_plus","O2_plus","O_plus","O_minus",
                diluent,"O2","O","O2_a",diluent+"_meta","O_D"},"Invalid oxygen species layout");
        names[0]="ne";
        for(int j=0;j<nc;++j)require(layout.charge[j]==net.invariants[net.nel][j],"Charge layout mismatch");
        J.plan_solve();
        for(auto& r:net.events){
            int slot=r.moment.empty()?-1:9+int(channels.size());
            if(slot>=0)channels.push_back(r.moment);
            rate_slots.push_back(slot);
            if(r.moment==(hydrogen?"k/H2/26":"k/O2/52"))attachment_slot=slot;
        }
        require(helium_nitrogen || attachment_slot>=0,"Missing attachment channel");
        flow=get(p,"flow_sccm")*1.e-6/60*101325./pressure*Tin/273.15;
        for(auto& [key,values]:init)if(key!="K0"){
            require(values.size()==size_t(n),"Continuation node count mismatch");
            for(double value:values)require(std::isfinite(value) && value>=0.,"Invalid continuation data");
        }
        for(auto& u:ions)u.resize(g.links.size());
        for(int i=0;i<n;++i){
            auto [r,z]=m.x[m.node[i]];
            double t=p.at("te_initial"),a=p.at("ne_initial")/scale;
            double e=a*(1.-.88*sq(r/p.at("radius")))*(.18+.82*std::sin(pi*(z+p.at("stage"))/(p.at("stage")+p.at("gap"))));
            double neg=.08*molecular_feed_fraction*e;
            auto& x=physical.charged[i];
            if constexpr(hydrogen){
                neg=.0001*molecular_feed_fraction*e;
                double pos=e+neg,hydride=.05*molecular_feed_fraction*(1.-molecular_feed_fraction);
                x<<t*(5.+std::log(e/a)),e,(1-molecular_feed_fraction-hydride)*pos,molecular_feed_fraction*.15*pos,molecular_feed_fraction*.05*pos,
                   molecular_feed_fraction*.8*pos,hydride*pos,neg,t;
            }else x<<t*(5.+std::log(e/a)),e,(1-molecular_feed_fraction)*(e+neg),molecular_feed_fraction*.95*(e+neg),molecular_feed_fraction*.05*(e+neg),neg,t;
            if(helium_nitrogen){
                x[2]=(1-molecular_feed_fraction)*.99*e;
                x[3]=molecular_feed_fraction*.95*e;
                x[4]=molecular_feed_fraction*.05*e;
                x[5]=(1-molecular_feed_fraction)*.01*e;
            }
            physical.trace[0][i]=.04*molecular_feed_fraction*pressure/(kb*Tin);
            if(init.contains("ne")){
                auto value=[&](const std::string& key){return init.at(key).at(i);};
                for(int j=0;j<nc;++j)x[1+j]=value(names[j])/scale;
                x[0]=value("potential");x[temp]=value("Te");physical.gas_temperature[i]=get(p,"gas_heat")?value("Tg"):Tin;
                for(int k=0;k<4;++k)physical.trace[k][i]=value(names[atom+k]);
                physical.molecular_fraction[i]=value(names[molecule]+"_equivalent");
            }
        }
        report=g.profile;
        for(auto& [k,v]:em.info())report["wave_"+k]=v;
        report["charge_factor_precision"]=mixed?32:64;
    }
    struct Inventory {
        double total,noble,molecular;
        bool valid(double y)const{
            return total>0. && (1.-y)*total>=noble && y*total>=molecular;
        }
    };
    // Eliminate both ground states by total pressure and nuclear inventories.
    // W counts each noble nucleus and each pair of O or N nuclei. The
    // helium dimer is one particle but carries two noble nuclei.
    Inventory inventory(double density,const Vec& a)const{
        if constexpr(hydrogen){
            // H3+ and XH+ each carry one half equivalent beyond a single
            // gas particle. Atomic H, H+ and H- carry one half each.
            double atoms=.5*(a[3]+a[6]+a[atom]);
            return {density-atoms+.5*(a[4]+a[5]),a[1]+a[5]+a[atom+2],
                    a[2]+1.5*a[4]+.5*a[5]+atoms+a[atom+1]+a[atom+3]};
        }
        if(helium_nitrogen){
            double atoms=.5*(a[3]+a[7]);
            return {density-atoms+a[4],a[1]+a[9]+2.*a[4],a[2]+a[8]+a[10]+atoms};
        }
        double atoms=.5*(a[3]+a[4]+a[7]+a[10]);
        return {density-atoms,a[1]+a[9],a[2]+a[8]+atoms};
    }
    void freeze(){
        moment::Requests query;
        for(int i=0;i<n;++i){
            auto& c=cells[i];auto& x=physical.charged[i];
            c.Tg=physical.gas_temperature[i];c.N=pressure/(kb*physical.gas_temperature[i]);
            c.tm=kb/q*(get(p,"negative_ion_temperature")?get(p,"negative_ion_temperature"):physical.gas_temperature[i]);
            auto& a=c.n;
            for(int j=0;j<nc;++j)a[j]=scale*x[j+1];
            for(int j=0;j<4;++j)a[j+atom]=physical.trace[j][i];
            auto inventory0=inventory(c.N,a);
            double W=mixture.W[i]=inventory0.total;
            mixture.bound_molecular_equivalents[i]=inventory0.molecular;
            a[base]=(helium_nitrogen || hydrogen)?(1.-physical.molecular_fraction[i])*W-inventory0.noble:(1.-physical.molecular_fraction[i])*W-a[1]-a[atom+2];
            a[molecule]=physical.molecular_fraction[i]*W-mixture.bound_molecular_equivalents[i];
            require(a[base]>=0 && a[molecule]>=0 && W>0,"Ground-state depletion: reduce continuation step");
            double sum=a[base]+a[molecule]+a[atom];
            for(int j=0;j<nions;++j)c.mobility[j]=nstp*sum/(c.N*(a[base]/K0[j*3]+a[atom]/K0[j*3+1]+a[molecule]/K0[j*3+2]));
            double fragment=a[molecule]+a[atom];
            c.point={fragment/sum,fragment>0?a[atom]/fragment:0.,physical.gas_temperature[i]};
            if(get(p,"cache_coulomb")){
                c.point.push_back(a[0]/c.N);
                c.point.push_back(std::accumulate(a.begin()+1,a.begin()+nc,0.)/c.N);
            }
            query.add(provider.axes,c.point,x[temp]);
            c.pos.clear();
        }
        view.reset();
        view=provider.prepare(query.rows());
        columns.clear();
        for(auto& key:{"mobility_N","diffusion_N","recoil_energy_N","mobility_ac_real_N","mobility_ac_imag_N"})
            columns.push_back(view->columns.at(key));
        for(int i=base;i<=atom;++i)columns.push_back(view->columns.at("loss/"+names[i]));
        columns.push_back(view->columns.at(helium_nitrogen?"attachment_energy_N":hydrogen?"loss/H2/26":"loss/O2/52"));
        for(auto& key:channels)columns.push_back(view->columns.at(key));
        if constexpr(hydrogen)for(auto key:{"loss/v1","loss/v2","k/Hminus/detach"})
            columns.push_back(view->columns.at(key));
        for(auto& c:cells)c.pos=view->locate(c.point);
    }
    void local(int i,double* t_interp=nullptr,double* t_chem=nullptr){
        auto& c=cells[i];auto& x=physical.charged[i];auto& a=c.n;
        for(int j=0;j<nc;++j)a[j]=scale*x[j+1];
        Stopwatch timer;
        moment::LocalMoments v(c.pos,x[temp],columns,view->linear);
        auto& w=v.value;auto& d=v.derivative;
        c.mu=w[0]/c.N;c.dmu=d[0]/c.N;c.D=w[1]/c.N;c.dD=d[1]/c.N;
        c.sigma=q*a[0]*C(w[3],w[4])/c.N;
        c.elastic=w[2]*c.N;c.att=w[8]*a[molecule]*eta;
        c.cost=c.elastic+c.att;c.dcost=d[2]*c.N+d[8]*a[molecule]*eta;
        for(int j=0;j<3;++j){c.cost+=w[5+j]*a[base+j];c.dcost+=d[5+j]*a[base+j];}
        if(attachment_slot>=0){w[attachment_slot]*=eta;d[attachment_slot]*=eta;}
        if constexpr(hydrogen){
            // The trace vibrational states have their own electron losses
            // and superelastic gain, calculated on the local distribution.
            int k=int(w.size())-3;
            c.detachment_cost=.754*w[k+2];
            c.cost+=w[k]*a[atom+1]+w[k+1]*a[atom+3]+c.detachment_cost*a[nions];
            c.dcost+=d[k]*a[atom+1]+d[k+1]*a[atom+3]+.754*d[k+2]*a[nions];
        }
        if(t_interp)*t_interp+=timer.lap();
        chem::MomentSlots packed{rate_slots,w,d};
        c.rates=net.evaluate(a,physical.gas_temperature[i],x[temp],false,nullptr,&packed);
        if(t_chem)*t_chem+=timer.lap();
    }
    double positive_sum(const Row& x)const{
        double sum=x[2]+x[3]+x[4];
        if(helium_nitrogen)sum+=x[5];
        if constexpr(hydrogen)sum+=x[5]+x[6];
        return sum;
    }
    Row wall(const Row& x,int i,BoundaryKind kind,double& drop)const{
        auto& c=cells[i];
        auto u=hydrogen?
            Wall::bohm({net.mass[1],net.mass[2],net.mass[3],net.mass[4],net.mass[5]},{1.,1.,1.,1.,1.},
                       {x[2],x[3],x[4],x[5],x[6]},x[1],x[temp],x[nc]/c.tm):helium_nitrogen?
            Wall::bohm({net.mass[1],net.mass[2],net.mass[3],net.mass[4]},{1.,1.,1.,1.},
                       {x[2],x[3],x[4],x[5]},x[1],x[temp],0.):
            Wall::bohm({net.mass[1],net.mass[2],net.mass[3]},{1.,1.,1.},{x[2],x[3],x[4]},x[1],x[temp],x[5]/c.tm);
        Row f=Row::Zero();
        for(size_t j=0;j<u.size();++j)f[2+j]=x[2+j]*u[j];
        double pos=positive_sum(f);
        Wall b{kind==BoundaryKind::dielectric?BoundaryKind::floating_conductor:kind,0.,0.,emission};
        drop=kind==BoundaryKind::dielectric?b.drop(pos,x[1],helium_nitrogen?0.:x[nc],x[temp],c.tm,net.mass[nions]):x[0];
        if(!helium_nitrogen)f[nc]=Wall::incident(IncidentLaw::negative_ion_barrier,x[nc],net.mass[nions],c.tm,drop);
        double emitted=pos*emission;
        f[1]=Wall::incident(IncidentLaw::electron_barrier,x[1],me,x[temp],drop)-emitted;
        f[temp]=f[1]*(2*x[temp]+drop)+2*x[temp]*emitted;
        return f;
    }
    void face(size_t edge,double& work,double& ion_work){
        const auto& link=g.links[edge];
        charged::assemble_face<block,false>(layout,link,edge,physical.charged,J,
            charged::FaceTransport(cells[link.i]),charged::FaceTransport(cells[link.j]),
            ions,{work,ion_work,heating},scale);
    }
    double assemble(double pseudo_inv_dt,const StepContext& ctx){
        ctx.require_steady();
        J.clear();
        constexpr double unit=q*scale;
        Vec gross(nc),balance(nc);
        double el=0.,att=0.,recomb=0.,inelastic=0.,ewall=0.,current_work=0.,jc=0.,jd=0.,ji=0.;
        double wa=0.,wn=0.,wallneg=0.,edge=0.,volume=0.;
        for(int i=0;i<n;++i){
            auto& x=physical.charged[i];auto& c=cells[i];auto& r=J.b[i];auto& A=J.diagonal[i];
            double v=g.vol[i],t=x[temp];
            // Molecular DR removes Te per event in this closure. Use the
            // same event rates in the energy ledger and the Newton rows.
            double extra_dr=helium_nitrogen?c.rates.rates.at(int(p.at("dimer_dr"))):0.;
            if constexpr(hydrogen)extra_dr=c.rates.rates.at(int(p.at("tri_dr")))+c.rates.rates.at(int(p.at("hydride_dr")));
            volume+=v*(x[1]*c.cost+(c.rates.rates[dr]+extra_dr)*t/scale);
            auto loc=layout.local(c.rates,c.n,c.n,net.n,v,pseudo_inv_dt);
            r[0]=Layout::poisson(loc.charge,v);
            for(int j=0;j<nc;++j){
                A(0,j+1)=Layout::poisson(scale*layout.charge[j],v);
                r[j+1]=loc.residual[j]/scale;
                for(int k=0;k<nc;++k)A(j+1,k+1)=loc.jac[j*nc+k];
                A(j+1,temp)=-v*c.rates.dTe[j]/scale;
                gross[j]+=v*(c.rates.production[j]+c.rates.loss[j])/scale;
            }
            double drloss=v*c.rates.rates[dr]*t/scale;
            r[temp]=drloss+v*(x[1]*c.cost-Q[i]/unit);
            A(temp,1)=v*(c.cost+1.5*pseudo_inv_dt*t)+drloss/x[1];
            if(x[3]>0.)A(temp,3)=drloss/x[3];
            A(temp,temp)=v*x[1]*(c.dcost+1.5*pseudo_inv_dt)+(1.+net.events[dr].params[1])*drloss/t;
            auto extra_recombination=[&](int ion,int event){
                double loss=v*c.rates.rates.at(event)*t/scale;
                r[temp]+=loss;
                A(temp,1)+=loss/x[1];
                if(x[ion]>0.)A(temp,ion)=loss/x[ion];
                A(temp,temp)+=(1.+net.events.at(event).params[1])*loss/t;
                drloss+=loss;
            };
            if(helium_nitrogen)extra_recombination(5,int(p.at("dimer_dr")));
            if constexpr(hydrogen){
                extra_recombination(5,int(p.at("tri_dr")));
                extra_recombination(6,int(p.at("hydride_dr")));
                A(temp,nc)+=v*x[1]*scale*c.detachment_cost;
            }
            heating[i]=unit*v*x[1]*c.elastic;
            el+=heating[i];att+=unit*v*x[1]*c.att;recomb+=unit*drloss;
            inelastic+=unit*v*x[1]*(c.cost-c.att-c.elastic);
            walls[i].setZero();
            for(auto kind:{BoundaryKind::grounded,BoundaryKind::dielectric}){
                bool window=kind==BoundaryKind::dielectric;
                const auto patch=charged::nodal_patch(g,i,kind);
                double area=patch.area;
                if(area<=0.)continue;
                double drop=0.;
                Row f=wall(x,i,kind,drop);
                if(window)window_drops[i]=drop;
                else drops[i]=drop;
                walls[i]+=area*f;
                double positive=positive_sum(f);
                double netj=patch.current(unit,positive,f[1],helium_nitrogen?0.:f[nc]);
                patch.current_sum(jc,jd)+=netj;
                current_work+=x[0]*netj;
                ji+=unit*area*positive;
                wa+=area;
                if(!helium_nitrogen){
                    wallneg+=scale*area*f[nc];
                    wn+=area*x[nc]/x[1];edge=std::max(edge,x[nc]/x[1]);
                }
                for(int j=0;j<block;++j){
                    Row z=x;
                    double h=1.e-7*std::max(1.e-6,x[j]);
                    z[j]+=h;
                    A.col(j)+=(area/h)*(wall(z,i,kind,drop)-f);
                }
            }
            r+=walls[i];ewall+=unit*walls[i][temp];
            for(int j=0;j<nc;++j)gross[j]+=std::abs(walls[i][j+1]);
        }
        double we=0.,wi=0.;
        for(size_t k=0;k<g.links.size();++k)face(k,we,wi);
        double e=0.,charge=0.,poisson=0.,inventory=0.;
        for(int i=0;i<n;++i){
            auto& r=J.b[i];
            poisson+=std::abs(r[0])*eps0/unit;inventory+=g.vol[i]*physical.charged[i][1];
            for(int j=0;j<nc;++j)balance[j]+=std::abs(r[1+j]);
            e+=std::abs(r[temp])*unit;
            layout.current_row(r);layout.current_row(J.diagonal[i]);charge+=std::abs(r[1]);
        }
        for(auto& link:g.links){
            layout.current_row(J.below[link.slot]);layout.current_row(J.above[link.slot]);
        }
        double species=0.,total=0.;
        for(int j=0;j<nc;++j){
            total+=gross[j];
            double err=balance[j]/std::max(gross[j],1.e-25);
            report[names[j]+"_residual"]=err;species=std::max(species,err);
        }
        double input=dot(g.vol,Q);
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
        report["cost_recombination_W"]=recomb;report["cost_attachment_W"]=att;
        report["electron_volume_loss"]=el+inelastic+recomb+att;
        report["cost_error"]=(unit*volume-report["electron_volume_loss"])/input;
        report["energy_error"]=(input+we*unit-ewall-report["electron_volume_loss"])/input;
        report["energy_local_residual"]=e/input;
        // Prefix a conservative current row; no gauge row is needed with grounded metal.
        return std::max({species,poisson/inventory,charge/total,e/input,report["current_error"]});
    }

    // Reuse the same face integrals for tracer transport, the binary
    // complement and diagnostics. Each ion face flux carries its actual
    // number of noble atoms and diatomic feed equivalents.
    std::vector<Vec> neutrals(const StepContext& ctx){
        ctx.require_steady();
        Vec D(n),src(n),sink(n),old(n);
        double aout=std::accumulate(g.exit.begin(),g.exit.end(),0.);
        double ain=std::accumulate(g.inlet.begin(),g.inlet.end(),0.);
        double maxerr=0.,atom_recombination_probability=p.at("gamma_O"),recombined=0.;
        std::vector<Vec> trial;
        mixture.reset();
        for(int k=0;k<nions;++k){
            if(hydrogen && k==3)mixture.add(ions[k],0.,1.5);
            else if(hydrogen && k==4)mixture.add(ions[k],1.,.5);
            else if(helium_nitrogen && k==3)mixture.add(ions[k],2.,0.);
            else mixture.add(ions[k],k==0,k==0?0.:k==1?1.:.5);
        }
        struct SpeciesOut{double err=0.,recomb=0.;Vec edge,next;};
        std::array<SpeciesOut,4> out_sp;
        std::array<std::exception_ptr,4> sp_err;
        int nworkers=std::min(4,omp_get_max_threads());
        #pragma omp parallel for schedule(static,1) num_threads(nworkers) if(nworkers>1 && !omp_in_parallel())
        for(int k=0;k<4;++k)try{
            Operator local_op(g);
            Vec lD(n),lsrc(n),lsink(n),lold(n);
            int j=atom+k;
            double production=0.,loss=0.,rec=0.;
            for(int i=0;i<n;++i){
                auto& c=cells[i];
                double W=mixture.W[i],v=g.vol[i];
                double speed=std::sqrt(kb*physical.gas_temperature[i]/(2*pi*net.mass[j]));
                bool atomic=k==0 || (k==3 && !helium_nitrogen && !hydrogen);
                double prob=atomic?atom_recombination_probability:1.;
                double out=flow?flow*mixture.Nin*g.exit[i]/aout:0.;
                lD[i]=W*p.at("binary_diffusion")*std::pow(physical.gas_temperature[i]/300.,1.75)*101325./pressure;
                double returned=walls[i][4]+(helium_nitrogen?0.:walls[i][nc]);
                if constexpr(hydrogen)returned+=walls[i][5]+walls[i][6];
                lsrc[i]=c.rates.production[j]*v+(k==0?scale*returned:0.);
                double rate=c.n[j]>0?c.rates.loss[j]/c.n[j]:0.;
                lsink[i]=W*(rate*v+speed*prob*g.wall[i])+out;
                lold[i]=c.n[j]/W;
                production+=lsrc[i];loss+=lold[i]*lsink[i];
                if(atomic)rec+=.5*speed*prob*g.wall[i]*c.n[j];
            }
            local_op.assemble(lD,lsink,nullptr,false,&mixture.convection);
            auto flux=local_op.flux(lold);
            double defect=0.;
            for(int i=0;i<n;++i)defect+=std::abs(flux[i]-lsrc[i]);
            out_sp[k].err=defect/std::max(production+loss,1.);
            out_sp[k].recomb=rec;
            out_sp[k].edge=local_op.edge_flux(lold);
            Vec next(n);
            if(production>0.){
                next=local_op.solve(lsrc,1.e-23);
                for(int i=0;i<n;++i)next[i]*=mixture.W[i];
            }
            out_sp[k].next=std::move(next);
        }catch(...){sp_err[k]=std::current_exception();}
        for(int k=0;k<4;++k)if(sp_err[k])std::rethrow_exception(sp_err[k]);
        for(int k=0;k<4;++k){
            int j=atom+k;
            report[names[j]+"_residual"]=out_sp[k].err;
            maxerr=std::max(maxerr,out_sp[k].err);
            recombined+=out_sp[k].recomb;
            mixture.add(out_sp[k].edge,k==2,k==2?0.:(k==1 || ((helium_nitrogen || hydrogen) && k==3))?1.:.5);
            trial.push_back(std::move(out_sp[k].next));
        }
        report["neutral_residual"]=maxerr;
        report["wall_"+names[molecule]+"_recombined_s"]=recombined;
        Vec noble(n),diatomic(n);
        for(int i=0;i<n;++i){noble[i]=cells[i].n[base];diatomic[i]=cells[i].n[molecule];}
        Vec equivalent=mixture.solve(op,noble,diatomic,physical.gas_temperature,flow,report);
        require(!get(report,"mixture_limited"),"Equivalent flux exceeds available ground-state inventory");
        trial.push_back(std::move(equivalent));
        double heat_error=0.;
        if(get(p,"gas_heat")){
            Vec drift=mixture.convection;
            double cp=(2.5+molecular_feed_fraction)*kb;
            for(auto& x:drift)x*=cp;
            double gaswall=0.,exhaust=0.,total=0.;
            for(int i=0;i<n;++i){
                double h=0.;
                for(int j=base;j<nspecies;++j)h+=2*kb*cells[i].n[j]*std::sqrt(kb*physical.gas_temperature[i]/(2*pi*net.mass[j]));
                double out=flow?cp*mixture.Nin*flow*g.exit[i]/aout:0.;
                double in=flow?cp*mixture.Nin*flow*g.inlet[i]/ain:0.;
                double conductivity=get(p,"helium_carrier")?.15531*(1.-molecular_feed_fraction)+(helium_nitrogen?.0258:.0262)*molecular_feed_fraction:.0177+.0085*molecular_feed_fraction;
                if constexpr(hydrogen)conductivity=(get(p,"helium_carrier")?.15531:.0177)*(1.-molecular_feed_fraction)+.186*molecular_feed_fraction;
                D[i]=conductivity*std::pow(physical.gas_temperature[i]/300.,.7);
                sink[i]=g.wall[i]*h+out;
                src[i]=heating[i]+g.wall[i]*h*p.at("wall_temperature")+in*Tin;
                gaswall+=g.wall[i]*h*(physical.gas_temperature[i]-p.at("wall_temperature"));
                exhaust+=out*physical.gas_temperature[i]-in*Tin;total+=heating[i];
            }
            op.assemble(D,sink,nullptr,false,&drift);
            auto f=op.flux(physical.gas_temperature);
            for(int i=0;i<n;++i)heat_error+=std::abs(f[i]-src[i]);
            heat_error/=std::max(1.,std::abs(total));
            report["gas_walls_W"]=gaswall;report["gas_exhaust_W"]=exhaust;
            trial.push_back(op.solve(src,1.e-24));
        }else trial.push_back(physical.gas_temperature);
        report["gas_energy_error"]=heat_error;
        return trial;
    }
    // Right block-triangular preconditioner. Use a charge
    // factor plus the symmetric part of the electron heat operator. GCR
    // always applies the full coupled Jacobian, including energy columns.
    // Adaptive factor reuse (as in coupled::Charge<K>): the factored
    // diagonal blocks, and the GCR length/contraction of the last accept.
    BlockChargeWorkspace<temp> workspace;
    ChargedRows linear(){
        auto& [A,age,reference,iterations,contraction]=workspace;
        scale_poisson_rows<temp>(g,J,scale);
        auto& a=workspace.prepare(g,J,report);
        // Estimate rebuild cost in triangular-solve equivalents. Never use
        // noisy wall-clock measurements to select a nonlinear trajectory.
        double amortize=std::clamp(6.*g.pattern.updates/(4.*g.pattern.start.back()),4.,24.);
        double chi=0.;
        if(age)for(int i=0;i<n;++i){
            auto diagonal=J.diagonal[i].template topLeftCorner<temp,temp>();
            chi=std::max(chi,(diagonal-reference[i]).norm()/std::max(1.e-80,reference[i].norm()));
        }
        report["charge_chi_max"]=std::max(chi,report["charge_chi_max"]);
        report["factor_cost_steps"]=amortize;
        // Refactor only when the operator drifted AND the last accepted
        // solve contracted slowly enough that the excess iterations, spread
        // over four upcoming corrections, exceed the rebuild cost.
        if(age && chi>.35 && contraction>.45 && 4*(iterations-8)>amortize){
            ++report["charge_chi_resets"];age=0;
        }
        auto& H=op.a;
        assemble_charge_blocks<temp>(g,J,a,H);
        Stopwatch phase;
        H.factor();
        double tf=0.,ts=0.,tj=0.,to=0.,th=0.;
        report["seconds_h_factor"]+=phase.lap();
        auto account=[&](){
            report["seconds_charge_factor"]+=tf;
            report["seconds_charge_solve"]+=ts;
            report["seconds_j_apply"]+=tj;
            report["seconds_gcr_ortho"]+=to;
            report["seconds_h_solve"]+=th;
        };
        // Fused serial kernels below 16k nodes, one parallel region per
        // Gram-Schmidt step above; node-ordered sums, so the iterates are
        // bit-identical for every thread count (and to the former kernel).
        BlockKrylov<ChargedRows> krylov(n);
        auto inner=[&](const ChargedRows& x,const ChargedRows& y){return krylov.inner(x,y);};
        bool fresh=false;
        for(int attempt=0;attempt<2;++attempt){
            if(attempt)++report["charge_retries"];
            // A retry after a fresh factor would rebuild the identical
            // (deterministic) factor: keep it and only extend the Krylov cap.
            if(!age || (attempt && !fresh)){
                phase.lap();a.factor(mixed);tf+=phase.lap();age=1;
                fresh=true;
                reference=a.diagonal;
                report["charge_factorizations"]++;
                report["charge_double_fallbacks"]+=a.precision_fallback;
                report["charge_factor_bytes"]=double(a.bytes());
            }
            ChargedRows r=J.b,dx(n,Row::Zero());
            std::vector<ChargedRows> U,V;
            double norm=inner(r,r);
            if(norm==0)return dx;
            double previous=norm;
            const int limit=attempt?26:18;
            for(int step=0;step<limit;++step){
                report["charge_krylov_steps"]++;
                auto [u,w,v]=apply_triangular_preconditioner<temp>(a,H,J,r,{phase,ts,tj,th});
                auto [vv,vr]=krylov.orthogonalize(u,v,U,V,r);
                double d=std::sqrt(vv);
                if(!(d>0 && std::isfinite(d)))break;
                double t=vr/d;
                double rr=krylov.step(u,v,r,dx,d,t);
                to+=phase.lap();
                if(rr<norm*1.e-10){
                    auto [defect,check]=true_linear_defect<temp>(J,dx,norm,krylov,phase,tj);
                    if(defect<1.e-5){
                        report["linear_defect"]=defect;
                        if(age>1)report["factor_reuses"]++;
                        report["max_factor_age"]=std::max(report["max_factor_age"],double(age));
                        iterations=step+1;
                        contraction=std::pow(defect,1./iterations);
                        ++age;
                        account();return dx;
                    }
                    break;
                }
                // At four-step checkpoints give a contracting Krylov space
                // its remaining iterations; abort only a stale reused factor:
                // on stagnation, or when the average contraction so far,
                // extrapolated to the cap, misses the target by 3x (in the
                // residual norm; rr is squared). The retry restarts from
                // dx=0 with a fresh factor of the same Jacobian.
                if(age>1 && (step+1)%4==0){
                    if(step>=7 && rr>.70*previous && rr>=norm*1.e-10){
                        ++report["charge_stagnation"];break;
                    }
                    if(step>=7 && std::log(rr/norm)*limit/(step+1)>std::log(1.e-9)){
                        ++report["charge_projected_aborts"];break;
                    }
                    previous=rr;
                }
                U.push_back(std::move(u));V.push_back(std::move(v));
            }
        }
        // Near ignition the frozen-Te charge submatrix can be singular.
        // Keep Te fully coupled with pivoting inside each nodal block.
        age=0;A.reset();reference.clear();iterations=0;contraction=0.;
        report["coupled_fallbacks"]++;
        double defect=0.;
        account();phase.lap();
        auto dx=J.checked_solve(J.b,mixed,1.e-7,defect);
        report["seconds_coupled_fallback"]+=phase.lap();
        report["charge_double_fallbacks"]+=J.precision_fallback;
        report["linear_defect"]=defect;
        J.full.release();J.reduced.release();
        return dx;
    }
    // Depth-one Anderson on the coupled map, including trace species.
    // Extrapolations are accepted only in the same positive rate domain.
    Vec last_image,last_delta;
    void mix(const Vec& before){
        auto image=pack();
        Vec delta(image.size());
        for(size_t k=0;k<image.size();++k)delta[k]=image[k]-before[k];
        if(!last_delta.empty()){
            double a=0.,b=0.;
            for(size_t k=0;k<image.size();++k){
                double d=delta[k]-last_delta[k];
                a+=delta[k]*d;b+=d*d;
            }
            if(b>0 && std::abs(a)<1.6*b){
                Vec trial=image;
                for(size_t k=0;k<trial.size();++k)trial[k]-=a/b*(image[k]-last_image[k]);
                bool ok=true;
                for(int i=0;i<n && ok;++i){
                    auto z=trial.data()+stride*i;
                    for(int k=0;k<stride;++k)if(!(z[k]>=0.))ok=false;
                    if(z[1]<=0. || z[stride-2]>1. || z[stride-1]<=0.)ok=false;
                    for(auto& v:cells[i].pos)
                        if(z[temp]<v.curve->T.front() || z[temp]>v.curve->T.back())ok=false;
                }
                if(ok){
                    for(int i=0;i<n;++i){
                        auto z=trial.data()+stride*i;
                        for(int j=0;j<block;++j)physical.charged[i][j]=z[j];
                        for(int j=0;j<4;++j)physical.trace[j][i]=z[block+j]*mixture.Nin;
                        physical.molecular_fraction[i]=z[stride-2];physical.gas_temperature[i]=z[stride-1]*Tin;
                    }
                    report["anderson_accepted"]++;
                }
            }
        }
        last_image.swap(image);last_delta.swap(delta);
    }
    Vec pack()const{
        Vec z;
        z.reserve(n*stride);
        for(int i=0;i<n;++i){
            for(int j=0;j<block;++j)z.push_back(physical.charged[i][j]);
            for(int j=0;j<4;++j)z.push_back(physical.trace[j][i]/mixture.Nin);
            z.push_back(physical.molecular_fraction[i]);z.push_back(physical.gas_temperature[i]/Tin);
        }
        return z;
    }
    void iterate(const Progress& cb,const StepContext& ctx){
        ctx.require_steady();
        bool warm=get(p,"warm");
        double pseudo_inv_dt=warm?0.:5.e5;
        double ramp=warm?1.:0.;
        eta=!helium_nitrogen && molecular_feed_fraction>0 && !warm?.15:1.;
        std::vector<bool> front(n);
        int limit=int(p.at("max_iterations"));
        double err=1.;
        for(int it=1;it<=limit;++it){
            Stopwatch timer;
            freeze();
            report["seconds_prepare"]+=timer.lap();
            CVec sigma(n);
            double ti_sum=0.,tc_sum=0.;
            #pragma omp parallel for schedule(static) reduction(+:ti_sum,tc_sum) if(n>=512 && !omp_in_parallel())
            for(int i=0;i<n;++i){local(i,&ti_sum,&tc_sum);sigma[i]=cells[i].sigma;}
            int used_t=(n>=512 && !omp_in_parallel())?std::max(1,omp_get_max_threads()):1;
            seconds_interp+=ti_sum/used_t;
            seconds_chem+=tc_sum/used_t;
            report["seconds_lookup"]+=timer.lap();
            field=microwave?discharge_tm(wave,p,media,sigma,physical.charged,temp,scale):wave.te(p,media,sigma,true);
            Q=m.localize(field.nodes.at("q_mw"));
            if(ramp<1.){
                double density=dot(g.vol,Q)/std::accumulate(g.vol.begin(),g.vol.end(),0.);
                for(double& q0:Q)q0=ramp*q0+(1-ramp)*density;
            }
            report["seconds_maxwell"]+=timer.lap();
            double charge=assemble(pseudo_inv_dt,ctx);
            report["seconds_assembly"]+=timer.lap();
            auto next=neutrals(ctx);
            report["seconds_neutrals"]+=timer.lap();
            err=std::max({charge,report["element_error"],report["neutral_residual"],report["gas_energy_error"]});
            report["inductive_fraction"]=ramp;report["residual"]=err;report["iterations"]=it;
            if(microwave)report["tm_fraction"]=ramp;
            report["ramp"]=ramp;report["eta"]=eta;report["pseudo_inverse_dt"]=pseudo_inv_dt;
            int moved=0;
            for(int i=0;i<n;++i){
                bool inside=!helium_nitrogen && physical.charged[i][nc]>=physical.charged[i][1];
                moved+=front[i]!=inside;front[i]=inside;
            }
            bool accelerate=pseudo_inv_dt==0 && ramp==1 && eta==1 && !moved && err<.05 && get(p,"anderson");
            if(!accelerate){last_delta.clear();last_image.clear();++resets;}
            report["anderson_resets"]=resets;
            report["seconds_chem_eval"]=seconds_chem;
            report["seconds_moment_interp"]=seconds_interp;
            if(cb){timer.lap();cb(it,report,nullptr);report["seconds_callback"]+=timer.lap();}
            if(ramp==1 && pseudo_inv_dt==0 && eta==1 && err<5.e-7 && report["element_local_error"]<1.e-5){
                report["converged"]=1.;break;
            }
            if(it==limit)break;
            timer.lap();
            auto dx=linear();
            report["seconds_linear"]+=timer.lap();
            double step=it<5 && !warm?.72:(err<.01?.8:.57);
            // The resonant field is reassembled at the next iterate, not
            // in the charged Newton block. Limit that lagged correction.
            if(microwave)step=std::min(step,get(p,"relaxation",.16));
            // Observe strict reductions only. The Newton update is x - step*dx.
            int li=-1,lj=-1,kind=0;
            auto observe=[&](double before,int i,int j,int reason){
                if(step<before){li=i;lj=j;kind=reason;}
            };
            for(int i=0;i<n;++i){
                auto& x=physical.charged[i];
                for(int j=0;j<=temp;++j){
                    if((!molecular_feed_fraction && j>=3 && j<=nc && !(helium_nitrogen && j==5)) ||
                            (molecular_feed_fraction==1 && (j==2 || (helium_nitrogen && j==5) || (hydrogen && j==6)))){
                        dx[i][j]=0.;continue;
                    }
                    double before=step;
                    if(j>=2 && j<=nc && dx[i][j]>.6*x[j]){
                        // Smooth positive retraction for a receding ion front.
                        // Identity in the Newton neighborhood, no density floor.
                        double b=.4*x[j];
                        dx[i][j]=x[j]-b*b/(dx[i][j]-.6*x[j]+b);
                    }else step=Layout::positive_step(x[j],-dx[i][j],step);
                    observe(before,i,j,j==0?1:j==temp?3:2);
                    before=step;
                    if(j==1 && std::abs(dx[i][j])>.55*x[j])
                        step=std::min(step,.55*x[j]/std::abs(dx[i][j]));
                    if(j==temp && std::abs(dx[i][j])>.65)
                        step=std::min(step,.65/std::abs(dx[i][j]));
                    observe(before,i,j,j==1?4:5);
                }
                for(auto& v:cells[i].pos){
                    double before=step;
                    double d=dx[i][temp];
                    if(d>0)step=std::min(step,.95*(x[temp]-v.curve->T.front())/d);
                    if(d<0)step=std::min(step,.95*(v.curve->T.back()-x[temp])/-d);
                    observe(before,i,temp,d>0?6:7);
                }
            }
            const double candidate=step;
            int inventory_node=-1;
            if(microwave){
                // Keep the *trial* state's neutral complement positive.
                // A high dissociation source at ignition can otherwise
                // remove more than the available molecules in one Picard pass.
                auto feasible=[&](double a){
                    Vec trial(nspecies);
                    for(int i=0;i<n;++i){
                        for(int j=1;j<=nions;++j)trial[j]=scale*(physical.charged[i][j+1]-a*dx[i][j+1]);
                        for(int j=0;j<4;++j)trial[atom+j]=physical.trace[j][i]+a*(next[j][i]-physical.trace[j][i]);
                        double density=pressure/(kb*(physical.gas_temperature[i]+a*(next[5][i]-physical.gas_temperature[i])));
                        double f=physical.molecular_fraction[i]+a*(next[4][i]-physical.molecular_fraction[i]);
                        if(!inventory(density,trial).valid(f)){inventory_node=i;return false;}
                    }
                    return true;
                };
                while(step>=1.e-8 && !feasible(step))step*=.5;
            }
            if(inventory_node>=0){li=inventory_node;lj=-1;kind=8;}
            report["limiter_kind"]=kind;
            report["limiter_alpha_cand"]=candidate;
            report["limiter_alpha_final"]=step;
            report["limiter_node"]=li<0?-1:m.node[li];
            report["limiter_var"]=lj;
            if(li<0){
                for(auto key:{"r_m","z_m","value","dval","trial_phi","Te","ne","alpha_neg","wall_tag",
                              "sheath_drop","poisson_scaled","current_scaled","area_wafer","area_ground",
                              "area_window","area_inlet","area_exit","area_total","wall_mixed",
                              "grounded_drop","window_drop","grounded_current_A","window_current_A"})
                    report.erase(std::string("limiter_")+key);
            }else{
                const auto& x=physical.charged[li];
                const double units=lj>=1 && lj<=nc?scale:1.;
                report["limiter_r_m"]=m.x[m.node[li]][0];
                report["limiter_z_m"]=m.x[m.node[li]][1];
                report["limiter_value"]=lj<0?0.:units*x[lj];
                report["limiter_dval"]=lj<0?0.:-units*dx[li][lj];
                report["limiter_trial_phi"]=x[0]-step*dx[li][0];
                report["limiter_Te"]=x[temp];
                report["limiter_ne"]=scale*x[1];
                report["limiter_alpha_neg"]=helium_nitrogen?0.:x[nc]/x[1];
                report["limiter_wall_tag"]=static_cast<int>(charged::primary_patch(g,li));
                report["limiter_sheath_drop"]=g.wall[li]==g.window[li]?window_drops[li]:drops[li];
                report["limiter_poisson_scaled"]=J.b[li][0];
                report["limiter_current_scaled"]=J.b[li][1];
                report["limiter_area_wafer"]=g.wafer[li];
                report["limiter_area_ground"]=g.ground[li];
                report["limiter_area_window"]=g.window[li];
                report["limiter_area_inlet"]=g.inlet[li];
                report["limiter_area_exit"]=g.exit[li];
                report["limiter_area_total"]=g.wall[li];
                report["limiter_wall_mixed"]=charged::mixed_boundary(g,li);
                report["limiter_grounded_drop"]=drops[li];
                report["limiter_window_drop"]=window_drops[li];
                auto current=[&](BoundaryKind kind){
                    const auto patch=charged::nodal_patch(g,li,kind);
                    if(patch.area<=0.)return 0.;
                    double drop=0.;
                    Row f=wall(x,patch.index,kind,drop);
                    return patch.current(q*scale,positive_sum(f),f[1],helium_nitrogen?0.:f[nc]);
                };
                report["limiter_grounded_current_A"]=current(BoundaryKind::grounded);
                report["limiter_window_current_A"]=current(BoundaryKind::dielectric);
            }
            report["step"]=step;
            double maxdelta=0.;
            for(int i=0;i<n;++i)if(std::abs(dx[i][0])>maxdelta){
                maxdelta=std::abs(dx[i][0]);
                report["rstep"]=m.x[m.node[i]][0];report["zstep"]=m.x[m.node[i]][1];
                report["astep"]=physical.charged[i][nc]/physical.charged[i][1];
            }
            report["dstep"]=maxdelta;
            if(step<1.e-8){report["step_failed"]=1.;break;}
            Vec before=accelerate?pack():Vec{};
            for(int i=0;i<n;++i)physical.charged[i]-=step*dx[i];
            double relax=microwave?step:std::min(.68,step+.04);
            for(int i=0;i<n;++i){
                for(int j=0;j<4;++j)physical.trace[j][i]+=relax*(next[j][i]-physical.trace[j][i]);
                physical.molecular_fraction[i]+=relax*(next[4][i]-physical.molecular_fraction[i]);physical.gas_temperature[i]+=relax*(next[5][i]-physical.gas_temperature[i]);
            }
            if(accelerate)mix(before);
            if(it>=4)ramp=std::min(1.,ramp+.19*step);
            if(eta<1. && it>=8)eta=std::min(1.,eta+.09*step);
            pseudo_inv_dt=pseudo_inv_dt<10 || err<1.e-3?0.:pseudo_inv_dt/(1.+.6*step);
        }
    }
    void wall_audit(Values& s,const std::string& label,const Vec& surface,bool dielectric)const{
        const std::string key="wall_"+label+"_";
        double area=0.,a=0.,peak=0.,drop=0.,current=0.,error=0.,positive=0.,particles=0.;
        for(int i=0;i<n;++i){
            double w=surface[i];
            if(!(w>0))continue;
            double d=0.;
            const auto& x=physical.charged[i];
            auto f=wall(x,i,dielectric?BoundaryKind::dielectric:BoundaryKind::grounded,d);
            double alpha=helium_nitrogen?0.:x[nc]/x[1],pos=positive_sum(f);
            double j=pos-f[1]-(helium_nitrogen?0.:f[nc]);
            area+=w;a+=alpha*w;peak=std::max(peak,alpha);drop+=w*d;
            positive+=pos*w*scale;particles+=w*scale*positive_sum(x);
            current+=q*scale*w*j;
            error=std::max(error,std::abs(j)/std::max(1.e-100,pos));
            for(int k=0;k<nc;++k)s[key+names[k]+"_s"]+=scale*w*f[k+1];
        }
        s[key+"area_m2"]=area;
        s[key+"alpha_s"]=area?a/area:0.;
        s[key+"alpha_s_max"]=peak;
        s[key+"current_A"]=current;
        s[key+"drop_V"]=area?drop/area:0.;
        s[key+"bohm_m_s"]=particles?positive/particles:0.;
        if(dielectric)s["dielectric_current_max_relative"]=error;
    }
    Output finish(){
        Output o=std::move(field);
        g.diagnose(o);
        auto& s=o.stats;
        for(auto& [key,v]:report){
            if(key.starts_with("N_") && !helium_nitrogen)s[names[atom]+"_"+key.substr(2)]=v;
            else if(key.starts_with("Ar_") && get(p,"helium_carrier"))s["He_"+key.substr(3)]=v;
            else s[key]=v;
        }
        for(int j=0;j<nspecies;++j){
            Vec u(n);
            for(int i=0;i<n;++i)u[i]=cells[i].n[j];
            o.nodes[names[j]]=m.extend(u);
            s[names[j]+"_avg"]=dot(g.vol,u)/std::accumulate(g.vol.begin(),g.vol.end(),0.);
        }
        wall_audit(s,"wafer",g.wafer,false);
        wall_audit(s,"side",g.ground,false);
        wall_audit(s,"window",g.window,true);
        wall_audit(s,"inlet",g.inlet,false);
        wall_audit(s,"exit",g.exit,false);
        if(!helium_nitrogen && !hydrogen)for(auto key:{"att","det","mutual"}){
            double sum=0.;
            int index=int(p.at(std::string(key)+"_index"));
            int second=int(p.at("mutual2_index")),third=int(p.at("mutual3_index"));
            bool mutual=key==std::string_view("mutual");
            for(int i=0;i<n;++i){
                auto& r=cells[i].rates.rates;
                sum+=g.vol[i]*(r.at(index)+(mutual?r.at(second)+r.at(third):0.));
            }
            s[std::string("R_")+key+"_s"]=sum;
        }
        if constexpr(hydrogen){
            for(auto key:{"att","det","mutual"}){
                double total=0.;
                for(int j=0;j<int(p.at(std::string(key)+"_count"));++j){
                    auto id=int(p.at(std::string(key)+"_index"+std::to_string(j)));
                    for(int i=0;i<n;++i)total+=g.vol[i]*cells[i].rates.rates.at(id);
                }
                s[std::string("R_")+key+"_s"]=total;
            }
            s["H2_excited_fraction"]=(s["H2_v1_avg"]+s["H2_v2_avg"])/
                std::max(1.,s["H2_avg"]+s["H2_v1_avg"]+s["H2_v2_avg"]);
        }
        if(get(p,"helium_carrier") && !hydrogen){
            // Report the omitted dimer association as a competing
            // timescale. It is not added to the reaction ledger.
            double ionization=0.,penning=0.,dimer=0.,primary=0.;
            for(int i=0;i<n;++i){
                auto& c=cells[i];
                auto rate=[&](const char* name){return c.rates.rates.at(int(p.at(name)));};
                ionization+=g.vol[i]*c.rates.production[0];
                penning+=g.vol[i]*(rate("penning_mol")+rate("penning_atom"));
                dimer+=g.vol[i]*(1.1e-43*c.n[1]*sq(c.n[5])+1.5e-15*sq(c.n[9]));
                primary+=g.vol[i]*c.rates.production[1];
            }
            s["penning_s"]=penning;
            s["penning_electron_source_fraction"]=penning/std::max(ionization,1.e-30);
            if(!helium_nitrogen)s["omitted_dimer_ratio"]=dimer/std::max(primary,1.e-30);
        }
        Vec phi(n),t(n),alpha(n);
        Vec edge_alpha(n),z2(n),space(n);
        double V=0.,dist=INFINITY,front=0.,sumQ=0.;
        for(int i=0;i<n;++i){
            auto [r,z]=m.x[m.node[i]];
            phi[i]=physical.charged[i][0];t[i]=physical.charged[i][temp];alpha[i]=helium_nitrogen?0.:physical.charged[i][nc]/physical.charged[i][1];
            V+=g.vol[i];
            if(g.wall[i]>0)edge_alpha[i]=alpha[i];
            double ionic=0.;
            for(int j=2;j<=nc;++j)ionic+=physical.charged[i][j];
            z2[i]=scale*ionic;
            space[i]=q*(z2[i]-scale*(physical.charged[i][1]+(helium_nitrogen?0.:2*physical.charged[i][nc])));
            double d=std::hypot(r,z-.5*p.at("gap"));
            if(!helium_nitrogen && d<dist){dist=d;s["alpha_0"]=alpha[i];}
            if(z>.75*p.at("gap"))sumQ+=Q[i]*g.vol[i];
            if(g.wafer[i]>0){
                auto& a=o.series;
                a["r"].push_back(r);a["area"].push_back(g.wafer[i]);
                double drop=0.;
                auto f=wall(physical.charged[i],i,BoundaryKind::grounded,drop);
                for(int j=0;j<nc;++j)a[names[j]+"_flux"].push_back(scale*f[j+1]);
                a["ion_flux"].push_back(scale*positive_sum(f));
                a[names[atom]+"_flux"].push_back(physical.trace[0][i]*std::sqrt(kb*physical.gas_temperature[i]/(2*pi*net.mass[atom])));
                if(helium_nitrogen || hydrogen)for(int j=1;j<4;++j)
                    a[names[atom+j]+"_flux"].push_back(physical.trace[j][i]*std::sqrt(kb*physical.gas_temperature[i]/(2*pi*net.mass[atom+j])));
            }
        }
        // Outermost axial alpha=1 crossing, measured from the wafer.
        for(auto& l:g.links){
            auto a=m.x[m.node[l.i]],b=m.x[m.node[l.j]];
            if(a[0]==0 && b[0]==0 && alpha[l.i]!=alpha[l.j] && (alpha[l.i]-1)*(alpha[l.j]-1)<=0){
                front=std::max(front,a[1]+(b[1]-a[1])*(1-alpha[l.i])/(alpha[l.j]-alpha[l.i]));
                s["front_detected"]=1.;
            }
        }
        s["top_quarter_absorption"]=sumQ/s["absorbed"];
        if(!helium_nitrogen){
            s["front_position"]=front;
            s["alpha_inventory"]=s[names[nions]+"_avg"]/s["ne_avg"];s["alpha_local_avg"]=dot(g.vol,alpha)/V;
        }
        s["Te_volume_average"]=dot(g.vol,t)/V;s["Tg_avg"]=dot(g.vol,physical.gas_temperature)/V;
        o.nodes["Te"]=m.extend(t);o.nodes["Tg"]=m.extend(physical.gas_temperature,get(p,"gas_heat")?0.:Tin);
        o.nodes["potential"]=m.extend(phi);
        if(!helium_nitrogen){
            o.nodes["alpha"]=m.extend(alpha);
            o.nodes["alpha_s"]=m.extend(edge_alpha);
        }
        o.nodes["ion_z2_density"]=m.extend(z2);
        o.nodes["space_charge"]=m.extend(space);
        o.nodes["window_drop"]=m.extend(window_drops);
        o.nodes["ground_drop"]=m.extend(drops);
        for(int i=0;i<n;++i)if(g.wall[i]==g.window[i])drops[i]=window_drops[i];
        o.nodes["sheath_drop"]=m.extend(drops);o.nodes[names[molecule]+"_equivalent"]=m.extend(physical.molecular_fraction);
        return o;
    }
};

template<int nions> bool independent_state_copy(){
    typename GeneralPlasma<nions>::PhysicalState accepted(2,.25,300.);
    for(auto& row:accepted.charged)row.setConstant(2.);
    for(auto& tracer:accepted.trace)tracer[0]=3.;

    auto trial=accepted;
    if(trial.charged[0][0]!=2. || trial.molecular_fraction[0]!=.25 ||
       trial.gas_temperature[0]!=300.)return false;
    trial.charged[0][0]=5.;
    trial.molecular_fraction[0]=.5;
    trial.gas_temperature[0]=400.;
    for(size_t k=0;k<trial.trace.size();++k){
        if(trial.trace[k][0]!=3.)return false;
        trial.trace[k][0]=7.;
        if(accepted.trace[k][0]!=3.)return false;
    }
    return accepted.charged[0][0]==2. && accepted.molecular_fraction[0]==.25 &&
           accepted.gas_temperature[0]==300.;
}
} // namespace

bool verify_general_plasma_state_copy(){
    return independent_state_copy<4>() && independent_state_copy<6>();
}

Output general_plasma(const Mesh& m,const Values& p,const Media& media,const chem::Network& net,
                      const Fields& initial,moment::Provider& provider,Progress cb){
    if(get(p,"hydrogen_carrier")){
        GeneralPlasma<6> solve(m,p,media,net,initial,provider);
        solve.iterate(cb,GeneralPlasma<6>::StepContext{});
        return solve.finish();
    }
    GeneralPlasma<4> solve(m,p,media,net,initial,provider);
    solve.iterate(cb,GeneralPlasma<4>::StepContext{});
    return solve.finish();
}
} // namespace ef
