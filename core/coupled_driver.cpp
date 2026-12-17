// Common charge/energy discretization for the binary verification path
// and the open silane reactor. Binary closure follows the C3c equations.
#include "coupled.hpp"
#include <omp.h>

namespace ef::coupled {
namespace {
using charged::Layout;
using Wall=charged::Boundary;
using charged::IncidentLaw;
using charged::BoundaryKind;
constexpr double scale=1.e16;

template<int Cn> struct CoupledDriver {
    static constexpr bool silane=Cn>=6;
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
        if constexpr(silane)options["flow_sccm"]=0.;
        return options;
    }
    const Mesh& m;
    const Values& p;
    const Media& media;
    const chem::Network& net;
    moment::Provider& provider;
    Gas g;
    int n;
    Mixture mixture;
    Operator op;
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
    bool analytic,serial_surface;
    std::vector<std::string> channels;
    double feed,flow,pressure,Tin,emission,eta=1.;
    int dr;
    bool plan;
    Vec K0,Q,y,Tg,heating;
    std::array<Vec,4> trace;
    std::array<Vec,Cn-1> ions;
    Output field;
    Values report;
    std::vector<Row> walls;
    Vec drops,window_drops;
    // At a floating dielectric the barrier is determined by current
    // balance. Only nodes touching grounded patches require phi >= 0.
    std::vector<bool> signed_phi;
    bool mixed;

    int resets=0;
    CoupledDriver(const Mesh& mesh,const Values& cfg,const Media& media_,const chem::Network& network,
                  const Fields& init,moment::Provider& cache)
      :m(mesh),p(cfg),media(media_),net(network),provider(cache),g(m,flow_options(p)),n(g.n),mixture(g,p),op(g),
       em(m,false,0,p),wave(m,em,false),layout(Int(net.invariants[net.nel].begin(),net.invariants[net.nel].begin()+Cn)),solver(g,get(p,"charge_mixed")!=0),J(solver.J),charged_flux(g.links.size()),state(n),cells(n),events(net.events,Cn),failures(n),feed(p.at("fraction_n2")),
       pressure(p.at("pressure")),Tin(p.at("gas_temperature")),emission(p.at("secondary_emission")),
       dr(int(p.at("recomb_index"))),plan(get(p,"plan_solve",1.)!=0.),K0(init.at("K0")),Q(n),y(n,feed),Tg(n,Tin),heating(n),
       walls(n),drops(n),window_drops(n),mixed(get(p,"charge_mixed")){
        if constexpr(silane){
            require(net.names.size()==size_t(net.n) && net.elements.size()==size_t(net.nel),"Missing R1 species IDs");
            names.assign(net.names.begin(),net.names.begin()+net.gas);names.front()="ne";
        }else names={"ne","Ar_plus","O2_plus","O_plus","O_minus","Ar","O2","O","O2_a","Ar_meta","O_D"};
        require(net.gas==int(names.size()) && net.gas>=Cn && feed>=0 && feed<=1,"Invalid coupling layout");
        for(int i=0;i<Cn;++i)require(layout.charge[i]==(i==0||i==Cn-1?-1:1),"Invalid charge ordering");
        for(auto& c:cells){c.n.resize(net.gas);c.mobility.resize(Cn-1);}
        if constexpr(silane)gas=std::make_unique<ReactingGas>(g,p,net,init);
        else require(K0.size()==12 && mixture.active,"Missing binary reference data");
        if constexpr(silane)if(get(p,"r1_signed_potential")){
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
            if(r.moment==(silane?"k/SiH4/5":"k/O2/52"))attachment_slot=slot;
        }
        catalogue=init.contains("active_targets");
        if constexpr(silane){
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
        workers=get(p,"serial_volume")?1:std::min(6,omp_get_max_threads());
        serial_surface=get(p,"serial_surface")!=0;
        // The 4A2 oracle includes the secant Jacobian in its finite-tolerance
        // trajectory. New physical closures select the analytic IFT path.
        analytic=get(p,"analytic_sheath",0.)!=0;
        if constexpr(silane)solver.linear_tol=get(p,"r1_linear_tolerance",1.e-5);
        solver.adaptive=silane && get(p,"adaptive_factor",1.);
        for(int j=0;j<workers;++j){work.emplace_back(Cn);samples.emplace_back();}
        for(auto& c:cells){
            c.rates=chem::Rates(net.n,int(net.events.size()));
            c.rates.jac=Vec(Cn*Cn);
            c.moments.resize(9+channels.size());c.sensitivity.resize(c.moments.size());
        }
        flow=get(p,"flow_sccm")*1.e-6/60*101325./pressure*Tin/273.15;
        for(auto& [key,values]:init)if(key!="K0" && key!="feed" && key!="thresholds" && key!="impact_formation" && key!="transport_table" && key!="collision_targets" && key!="active_targets"){
            require(values.size()==size_t(n),"Continuation node count mismatch");
            for(int i=0;i<n;++i)
                require(std::isfinite(values[i]) && (values[i]>=0. ||
                    (!signed_phi.empty() && key=="potential" && signed_phi[i])),"Invalid continuation data");
        }
        for(auto& u:trace)u.resize(n);
        for(auto& u:ions)u.resize(g.links.size());
        for(int i=0;i<n;++i){
            auto [r,z]=m.x[m.node[i]];
            double t=p.at("te_initial"),a=p.at("ne_initial")/scale;
            double e=a*(1.-.88*sq(r/p.at("radius")))*(.18+.82*std::sin(pi*(z+p.at("stage"))/(p.at("stage")+p.at("gap"))));
            double neg=.08*feed*e;
            auto& x=state[i];
            if constexpr(silane){
                x.setZero();x[0]=t*(5.+std::log(e/a));x[1]=e;x[temp]=t;
                for(int k:gas->layout.positive){
                    if(names[k]=="Ar_plus")x[1+k]=(1-feed)*e;
                    else if(names[k]=="SiH3_plus")x[1+k]=.7*feed*e;
                    else if(names[k]=="SiH2_plus")x[1+k]=.2*feed*e;
                    else if(names[k]=="H3_plus")x[1+k]=.1*feed*e;
                }
            }else x<<t*(5.+std::log(e/a)),e,(1-feed)*(e+neg),feed*.95*(e+neg),feed*.05*(e+neg),neg,t;
            trace[0][i]=.04*feed*pressure/(kb*Tin);
            if(init.contains("ne")){
                auto value=[&](const std::string& key){return init.at(key).at(i);};
                for(int j=0;j<Cn;++j)x[1+j]=value(names[j])/scale;
                x[0]=value("potential");x[temp]=value("Te");Tg[i]=get(p,"gas_heat")?value("Tg"):Tin;
                if constexpr(!silane){
                for(int k=0;k<4;++k)trace[k][i]=value(names[7+k]);
                y[i]=value("O2_equivalent");}
            }
        }
        if constexpr(silane){
            thresholds=init.at("thresholds");
            require(thresholds.size()==channels.size(),"Missing impact thresholds");
        }
        report=g.profile;
        report["analytic_sheath"]=silane && analytic;
        for(auto& [k,v]:em.info())report["wave_"+k]=v;
        report["charge_factor_precision"]=mixed?32:64;
    }
    void freeze(){
        Stopwatch stage;
        double request_time=0.,gas_time=0.;
        moment::Requests query;
        if constexpr(silane){
            for(int i=0;i<n;++i)for(int j=0;j<Cn;++j)cells[i].n[j]=scale*state[i][j+1];
            Stopwatch gas_timer;
            gas->freeze(cells);
            gas_time=gas_timer.lap();
            if(gas->fixed_feed)Tg=gas->Tg;
        }
        for(int i=0;i<n;++i){
            auto& c=cells[i];auto& x=state[i];
            c.Tg=Tg[i];c.N=pressure/(kb*Tg[i]);
            c.tm=kb/q*(get(p,"negative_ion_temperature")?get(p,"negative_ion_temperature"):Tg[i]);
            auto& a=c.n;
            for(int j=0;j<Cn;++j)a[j]=scale*x[j+1];
            if constexpr(silane){
                for(int j=0;j<Cn-1;++j){
                    if(K0.size()==Cn-1)c.mobility[j]=nstp*K0.at(j)/c.N;
                    else{
                        double resistance=0.;
                        for(int k=Cn;k<net.gas;++k)resistance+=a[k]/K0[gas->layout.neutral.size()*j+k-Cn];
                        require(resistance>0.,"Invalid Blanc mixture");
                        c.mobility[j]=nstp/resistance;
                    }
                }
                auto& id=gas->layout;
                double ar=a[id.ar],si=a[id.silane],rest=0.,inverse=0.;
                for(int k:id.neutral)if(k!=id.ar && k!=id.silane){
                    rest+=a[k];inverse+=a[k]*amu/net.mass[k];
                }
                // Inactive spectators are grouped with H2. For the promoted
                // elastic family the two sufficient statistics are count
                // and inverse-mass weighted count.
                c.point={ar/(ar+(si+rest)),si+rest>0?si/(si+rest):0.,Tg[i]};
                if(catalogue){
                    // Stick coordinates give nonnegative, unit-sum vertices even
                    // on absent-species faces. The residual group maps to H2.
                    for(size_t l=0;l<active_targets.size();++l){
                        double tail=0.;
                        for(int k:id.neutral)if(k!=id.ar && k!=id.silane &&
                            std::find(active_targets.begin(),active_targets.begin()+l,k)==active_targets.begin()+l)tail+=a[k];
                        c.point.push_back(tail?a[active_targets[l]]/tail:0.);
                    }
                }else if(get(p,"promoted"))c.point.push_back(rest?inverse/rest:amu/net.mass[id.hydrogen]);
            }else{
            for(int j=0;j<4;++j)a[j+7]=trace[j][i];
            double atoms=.5*(a[3]+a[4]+a[7]+a[10]);
            double W=mixture.W[i]=c.N-atoms;
            mixture.nitrogen_bound[i]=a[2]+a[8]+atoms;
            a[5]=(1.-y[i])*W-a[1]-a[9];
            a[6]=y[i]*W-mixture.nitrogen_bound[i];
            require(a[5]>=0 && a[6]>=0 && W>0,"Ground-state depletion: reduce continuation step");
            double sum=a[5]+a[6]+a[7];
            for(int j=0;j<4;++j)c.mobility[j]=nstp*sum/(c.N*(a[5]/K0[j*3]+a[7]/K0[j*3+1]+a[6]/K0[j*3+2]));
            c.point={(a[6]+a[7])/sum,a[6]+a[7]>0?a[7]/(a[6]+a[7]):0.,Tg[i]};
            }
            if(get(p,"cache_coulomb")){
                c.point.push_back(a[0]/c.N);
                c.point.push_back((a[1]+a[2]+a[3]+a[4])/c.N);
            }
            Stopwatch request;
            query.add(provider.axes,c.point,x[temp]);
            request_time+=request.lap();
            c.pos.clear();
        }
        double nodes=stage.lap();
        auto rows=query.rows();
        double flatten=stage.lap();
        view.reset();
        view=provider.prepare(rows);
        double provider_time=stage.lap();
        columns.clear();
        if constexpr(silane){
            for(auto& key:{"mobility_N","diffusion_N","recoil_energy_N","mobility_ac_real_N","mobility_ac_imag_N",
                           "loss/Ar","loss/SiH4/5","field_td","ionization_N"})
                columns.push_back(catalogue && !view->columns.contains(key)?view->columns.at("field_td"):view->columns.at(key));
        }else for(auto& key:{"mobility_N","diffusion_N","recoil_energy_N","mobility_ac_real_N","mobility_ac_imag_N",
                       "loss/Ar","loss/O2","loss/O","loss/O2/52"})columns.push_back(view->columns.at(key));
        for(auto& key:channels)columns.push_back(view->columns.at(key));
        if(catalogue){
            loss_targets.clear();
            for(int k=Cn;k<net.gas;++k)for(bool attachment:{false,true}){
                auto key=(attachment?"attachment/":"unassigned/")+names[k];
                if(view->columns.contains(key)){
                    loss_targets.push_back(attachment?-k:k);columns.push_back(view->columns.at(key));
                }
            }
            for(auto& c:cells){c.moments.resize(columns.size());c.sensitivity.resize(columns.size());}
        }
        double mapping=stage.lap();
        for(auto& c:cells)c.pos=view->locate(c.point);
        report["seconds_prepare_locate"]+=stage.lap();
        report["seconds_prepare_properties"]+=gas_time;
        report["seconds_prepare_composition"]+=nodes-request_time-gas_time;
        report["seconds_prepare_requests"]+=request_time+flatten;
        report["seconds_prepare_provider"]+=provider_time;
        report["seconds_prepare_columns"]+=mapping;
        report["prepare_vertices"]+=double(rows.size());
    }
    void local(int i,moment::Sample& sample){
        auto& c=cells[i];auto& x=state[i];auto& a=c.n;
        auto& w=c.moments;auto& d=c.sensitivity;
        sample.reset(c.pos,x[temp]);
        for(size_t j=0;j<columns.size();++j){
            int col=columns[j];
            w[j]=sample.get(col,false,!view->linear[col]);
            d[j]=sample.get(col,true,!view->linear[col]);
        }
        c.mu=w[0]/c.N;c.dmu=d[0]/c.N;c.D=w[1]/c.N;c.dD=d[1]/c.N;
        c.sigma=q*a[0]*C(w[3],w[4])/c.N;
        if constexpr(silane){
            c.elastic=w[2]*c.N;
            if(catalogue){
                // H2+ is eliminated locally. Both slots refer to the same
                // EEDF integral. Split its derivative and threshold cost once.
                if(qssa>=0){
                    int j=9+qssa;
                    double r=h2_rate*a[gas->layout.hydrogen],s=si_rate*a[gas->layout.silane],f=(r+s)>0.?r/(r+s):0.;
                    w[j]*=f;d[j]*=f;w[j+1]*=1.-f;d[j+1]*=1.-f;
                }
                c.cost=c.elastic;c.dcost=d[2]*c.N;c.att=0.;
                for(size_t k=0;k<channels.size();++k){
                    double weight=a[collision_targets[k]]*thresholds[k];
                    c.cost+=weight*w[9+k];c.dcost+=weight*d[9+k];
                }
                for(size_t k=0;k<loss_targets.size();++k){
                    int col=int(9+channels.size()+k),target=loss_targets[k];
                    double v=a[std::abs(target)];
                    c.cost+=v*w[col];c.dcost+=v*d[col];
                    if(target<0)c.att+=v*w[col];
                }
            }else{
            c.att=w[6]*a[gas->layout.silane]*eta;
            c.cost=c.elastic+c.att+w[5]*a[gas->layout.ar];
            c.dcost=d[2]*c.N+d[6]*a[gas->layout.silane]*eta+d[5]*a[gas->layout.ar];
            for(size_t k=0;k<thresholds.size();++k){
                if(thresholds[k]>0){
                    c.cost+=thresholds[k]*a[gas->layout.silane]*w[k+9];
                    c.dcost+=thresholds[k]*a[gas->layout.silane]*d[k+9];
                }
            }
            }
        }else{
        c.elastic=w[2]*c.N;c.att=w[8]*a[6]*eta;
        c.cost=c.elastic+c.att;c.dcost=d[2]*c.N+d[8]*a[6]*eta;
        for(int j=5;j<8;++j){c.cost+=w[j]*a[j];c.dcost+=d[j]*a[j];}
        }
        if(!catalogue){w[attachment_slot]*=eta;d[attachment_slot]*=eta;}
    }
    void volume(CVec& sigma){
        size_t width=0;
        for(int i=0;i<n;++i){
            auto& c=cells[i];width=std::max(width,c.pos.size());
            for(auto& v:c.pos)if(!(state[i][temp]>=v.curve->T.front() && state[i][temp]<=v.curve->T.back()))
                throw std::invalid_argument("needs_refinement: temperature at "+std::to_string(i));
            for(double u:c.n)if(!(u>=0 && std::isfinite(u)))throw std::invalid_argument("Invalid concentration");
        }
        for(auto& s:samples)s.cells.reserve(width);
        Stopwatch timer;
        #pragma omp parallel for num_threads(workers) schedule(static)
        for(int i=0;i<n;++i){
            local(i,samples[omp_get_thread_num()]);
            sigma[i]=cells[i].sigma;
        }
        seconds_interp+=timer.lap();
        #pragma omp parallel for num_threads(workers) schedule(static)
        for(int i=0;i<n;++i)try{
            auto& c=cells[i];
            events.apply(net.events,c.n,Tg[i],state[i][temp],{rate_slots,c.moments,c.sensitivity},
                         c.rates,work[omp_get_thread_num()]);
        }catch(...){failures[i]=std::current_exception();}
        for(auto& failure:failures)if(failure)std::rethrow_exception(failure);
        seconds_chem+=timer.lap();
    }
    Row wall(const Row& x,double tm,BoundaryKind kind,double& drop)const{
        Vec mass,z,ions_at_edge;
        for(int j=1;j<Cn-1;++j){
            mass.push_back(net.mass[j]);z.push_back(layout.charge[j]);ions_at_edge.push_back(x[1+j]);
        }
        auto u=Wall::bohm(mass,z,ions_at_edge,x[1],x[temp],x[Cn]/tm);
        Row f=Row::Zero();
        double pos=0.;
        for(int j=1;j<Cn-1;++j){f[1+j]=x[1+j]*u[j-1];pos+=f[1+j];}
        Wall b{kind==BoundaryKind::dielectric?BoundaryKind::floating_conductor:kind,0.,0.,emission};
        drop=kind==BoundaryKind::dielectric?b.drop(pos,x[1],x[Cn],x[temp],tm,net.mass[Cn-1]):x[0];
        f[Cn]=Wall::incident(IncidentLaw::negative_ion_barrier,x[Cn],net.mass[Cn-1],tm,drop);
        double emitted=pos*emission;
        f[1]=Wall::incident(IncidentLaw::electron_barrier,x[1],me,x[temp],drop)-emitted;
        f[temp]=f[1]*(2*x[temp]+drop)+2*x[temp]*emitted;
        return f;
    }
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
            if constexpr(silane){
                relative_mass+=net.mass[j]*scale*flux[j+1];
                double v=gas->volume_flow[edge];
                charged_density+=net.mass[j]*scale*.5*(l[j+1]+r[j+1]);
                flux[j+1]+=.5*v*(l[j+1]+r[j+1]);
                f.to+=.5*v;f.from-=.5*v;
            }
            A(j+1,0)=f.derivative;B(j+1,0)=-f.derivative;
            A(j+1,j+1)=f.to;B(j+1,j+1)=-f.from;
            if(j){ions[j-1][edge]=scale*flux[j+1];ion_work+=dv*layout.charge[j]*flux[j+1];ion_current+=layout.charge[j]*flux[j+1];}
            else{
                double t=.5*(tl+tr),x=std::log(tr/tl)+dv/t;
                auto deriv=[&](double dtl,double dtr,double dm){
                    double dt=.5*(dtl+dtr);
                    double dPe=dtr/tr-dtl/tl-dv*dt/sq(t);
                    return (flux[1]-(silane?.5*gas->volume_flow[edge]*(l[1]+r[1]):0.))*(dt/t+dm/mobility_j)+mobility_j*t*w*dPe*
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
        if constexpr(silane)charged_flux[edge]=relative_mass+charged_density*gas->volume_flow[edge];
        double heat=.5*q*scale*dv*ion_current;
        heating[i]+=heat;heating[jj]+=heat;
    }
    void apply_surfaces(double& ewall,double& jc,double& jd,double& ji,double& current_work,
                        double& wa,double& wn,double& edge,double& wallneg,Vec& gross){
        Stopwatch clock;
        auto& batch=gas->batch;auto& points=gas->grid.boundary;
        const double tw=get(p,"wall_temperature"),unit=q*scale;
        const int count=int(batch.order.size());
        #pragma omp parallel for schedule(static) num_threads(workers) if(!serial_surface)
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
        #pragma omp parallel for schedule(static) num_threads(workers) if(!serial_surface)
        for(int i=0;i<n;++i){
            double area_g=0.,area_w=0.;
            window_drops[i]=drops[i]=0.;
            for(int a=batch.begin[i];a<batch.begin[i+1];++a){
                int slot=batch.points[a],l=batch.ends[a];
                auto& pt=points[batch.order[slot]];
                bool window=pt.patch==Interface;
                auto& v=batch.state[slot];double w=pt.area*pt.shape[l];
                J.b[i]+=w*v.f.template head<width>();walls[i]+=w*v.f.template head<width>();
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
        double el=0.,att=0.,recomb=0.,inelastic=0.,ewall=0.,current_work=0.,jc=0.,jd=0.,ji=0.;
        double wa=0.,wn=0.,wallneg=0.,edge=0.,volume=0.;
        for(int i=0;i<n;++i){
            auto& x=state[i];auto& c=cells[i];auto& r=J.b[i];auto& A=J.diagonal[i];
            double v=g.vol[i],t=x[temp];
            volume+=v*(x[1]*c.cost+(silane?0.:c.rates.rates[dr]*t/scale));
            auto loc=layout.local(c.rates,c.n,c.n,Cn,v,inv);
            r[0]=Layout::poisson(loc.charge,v);
            for(int j=0;j<Cn;++j){
                A(0,j+1)=Layout::poisson(scale*layout.charge[j],v);
                r[j+1]=loc.residual[j]/scale;
                for(int k=0;k<Cn;++k)A(j+1,k+1)=loc.jac[j*Cn+k];
                A(j+1,temp)=-v*c.rates.dTe[j]/scale;
                gross[j]+=v*(c.rates.production[j]+c.rates.loss[j])/scale;
            }
            double drloss=silane?0.:v*c.rates.rates[dr]*t/scale;
            r[temp]=drloss+v*(x[1]*c.cost-Q[i]/unit);
            A(temp,1)=v*(c.cost+1.5*inv*t)+drloss/x[1];
            if(x[3]>0.)A(temp,3)=drloss/x[3];
            A(temp,temp)=v*x[1]*(c.dcost+1.5*inv)+.5*drloss/t;
            heating[i]=unit*v*x[1]*c.elastic;
            el+=heating[i];att+=unit*v*x[1]*c.att;recomb+=unit*drloss;
            inelastic+=unit*v*x[1]*(c.cost-c.att-c.elastic);
            walls[i].setZero();
            if constexpr(!silane)for(auto kind:{BoundaryKind::grounded,BoundaryKind::dielectric}){
                bool window=kind==BoundaryKind::dielectric;
                double area=window?g.window[i]:g.wall[i]-g.window[i];
                if(area<=0.)continue;
                double drop=0.;
                Row f=wall(x,c.tm,kind,drop);
                if(window)window_drops[i]=drop;
                else drops[i]=drop;
                walls[i]+=area*f;
                double netj=unit*area*(f[2]+f[3]+f[4]-f[1]-f[5]);
                (window?jd:jc)+=netj;
                current_work+=x[0]*netj;
                ji+=unit*area*(f[2]+f[3]+f[4]);
                wallneg+=scale*area*f[5];
                wa+=area;wn+=area*x[5]/x[1];edge=std::max(edge,x[5]/x[1]);
                for(int j=0;j<7;++j){
                    Row z=x;
                    double h=1.e-7*std::max(1.e-6,x[j]);
                    z[j]+=h;
                    A.col(j)+=(area/h)*(wall(z,c.tm,kind,drop)-f);
                }
            }
            r+=walls[i];ewall+=unit*walls[i][temp];
            for(int j=0;j<Cn;++j)gross[j]+=std::abs(walls[i][j+1]);
        }
        if constexpr(silane)apply_surfaces(ewall,jc,jd,ji,current_work,wa,wn,edge,wallneg,gross);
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
    // complement and diagnostics. A returned O2 molecule accounts for two
    // lost O atoms, via the conserved oxygen inventory.
    std::vector<Vec> neutrals(){
        Vec D(n),src(n),sink(n),old(n);
        double aout=std::accumulate(g.exit.begin(),g.exit.end(),0.);
        double ain=std::accumulate(g.inlet.begin(),g.inlet.end(),0.);
        double maxerr=0.,gamma=p.at("gamma_O"),recombined=0.;
        std::vector<Vec> trial;
        mixture.reset();
        for(int k=0;k<4;++k)mixture.add(ions[k],k==0,k==0?0.:k==1?1.:.5);
        for(int k=0;k<4;++k){
            int j=7+k;
            double production=0.,loss=0.;
            for(int i=0;i<n;++i){
                auto& c=cells[i];
                double W=mixture.W[i],v=g.vol[i];
                double speed=std::sqrt(kb*Tg[i]/(2*pi*net.mass[j]));
                double prob=k==0 || k==3?gamma:1.;
                double out=flow?flow*mixture.Nin*g.exit[i]/aout:0.;
                D[i]=W*p.at("binary_diffusion")*std::pow(Tg[i]/300.,1.75)*101325./pressure;
                src[i]=c.rates.production[j]*v+(k==0?scale*(walls[i][4]+walls[i][5]):0.);
                double rate=c.n[j]>0?c.rates.loss[j]/c.n[j]:0.;
                sink[i]=W*(rate*v+speed*prob*g.wall[i])+out;
                old[i]=c.n[j]/W;
                production+=src[i];loss+=old[i]*sink[i];
                if(k==0 || k==3)recombined+=.5*speed*prob*g.wall[i]*c.n[j];
            }
            op.assemble(D,sink,nullptr,false,&mixture.convection);
            auto flux=op.flux(old);
            double defect=0.;
            for(int i=0;i<n;++i)defect+=std::abs(flux[i]-src[i]);
            double err=defect/std::max(production+loss,1.);
            report[names[j]+"_residual"]=err;maxerr=std::max(maxerr,err);
            mixture.add(op.edge_flux(old),k==2,k==2?0.:k==1?1.:.5);
            Vec next(n);
            if(production>0.){
                next=op.solve(src,1.e-23);
                for(int i=0;i<n;++i)next[i]*=mixture.W[i];
            }
            trial.push_back(std::move(next));
        }
        report["neutral_residual"]=maxerr;
        report["wall_O2_recombined_s"]=recombined;
        Vec ar(n),o2(n);
        for(int i=0;i<n;++i){ar[i]=cells[i].n[5];o2[i]=cells[i].n[6];}
        Vec equivalent=mixture.solve(op,ar,o2,Tg,flow,report);
        require(!get(report,"mixture_limited"),"O2 equivalent flux exceeds available ground-state inventory");
        trial.push_back(std::move(equivalent));
        double heat_error=0.;
        if(get(p,"gas_heat")){
            Vec drift=mixture.convection;
            double cp=(2.5+feed)*kb;
            for(auto& x:drift)x*=cp;
            double gaswall=0.,exhaust=0.,total=0.;
            for(int i=0;i<n;++i){
                double h=0.;
                for(int j=5;j<11;++j)h+=2*kb*cells[i].n[j]*std::sqrt(kb*Tg[i]/(2*pi*net.mass[j]));
                double out=flow?cp*mixture.Nin*flow*g.exit[i]/aout:0.;
                double in=flow?cp*mixture.Nin*flow*g.inlet[i]/ain:0.;
                D[i]=(.0177+.0085*feed)*std::pow(Tg[i]/300.,.7);
                sink[i]=g.wall[i]*h+out;
                src[i]=heating[i]+g.wall[i]*h*p.at("wall_temperature")+in*Tin;
                gaswall+=g.wall[i]*h*(Tg[i]-p.at("wall_temperature"));
                exhaust+=out*Tg[i]-in*Tin;total+=heating[i];
            }
            op.assemble(D,sink,nullptr,false,&drift);
            auto f=op.flux(Tg);
            for(int i=0;i<n;++i)heat_error+=std::abs(f[i]-src[i]);
            heat_error/=std::max(1.,std::abs(total));
            report["gas_walls_W"]=gaswall;report["gas_exhaust_W"]=exhaust;
            trial.push_back(op.solve(src,1.e-24));
        }else trial.push_back(Tg);
        report["gas_energy_error"]=heat_error;
        return trial;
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
                    auto z=trial.data()+13*i;
                    for(int k=0;k<13;++k)if(!(z[k]>=0.))ok=false;
                    if(z[1]<=0. || z[11]>1. || z[12]<=0.)ok=false;
                    for(auto& v:cells[i].pos)
                        if(z[6]<v.curve->T.front() || z[6]>v.curve->T.back())ok=false;
                }
                if(ok){
                    for(int i=0;i<n;++i){
                        auto z=trial.data()+13*i;
                        for(int j=0;j<7;++j)state[i][j]=z[j];
                        for(int j=0;j<4;++j)trace[j][i]=z[7+j]*mixture.Nin;
                        y[i]=z[11];Tg[i]=z[12]*Tin;
                    }
                    report["anderson_accepted"]++;
                }
            }
        }
        last_image.swap(image);last_delta.swap(delta);
    }
    Vec pack()const{
        Vec z;
        z.reserve(n*13);
        for(int i=0;i<n;++i){
            for(int j=0;j<7;++j)z.push_back(state[i][j]);
            for(int j=0;j<4;++j)z.push_back(trace[j][i]/mixture.Nin);
            z.push_back(y[i]);z.push_back(Tg[i]/Tin);
        }
        return z;
    }
    // Multisecant mixing on the full accepted state. Preserve positivity,
    // carrier closure and rate domain. Changing the active collision basis
    // creates a new driver, including its Krylov and nonlinear histories.
    std::vector<Vec> residuals,images;
    Vec pack_all()const{
        int stride=net.gas+3;
        Vec z;z.reserve(stride*n);
        for(int i=0;i<n;++i){
            for(int j=0;j<width;++j)z.push_back(state[i][j]);
            for(int k:gas->layout.neutral)z.push_back(gas->Y[k][i]);
            z.push_back(Tg[i]);
        }
        return z;
    }
    void accelerate_all(const Vec& x){
        int stride=net.gas+3;
        auto y=pack_all();
        Vec r(x.size());
        for(size_t i=0;i<r.size();++i)r[i]=y[i]-x[i];
        int depth=std::min(8,int(p.at("anderson")));
        auto d=int(residuals.size());
        if(d){
            Vec factors(stride);
            for(size_t k=0;k<y.size();++k)factors[k%stride]=std::max(factors[k%stride],std::abs(x[k]));
            for(auto& a:factors)a=1./std::max(a,1.e-4);
            Vec q(x.size()),step(x.size());
            std::vector<Vec> basis,changes;
            for(int j=d-1;j>=0;--j){
                Vec diff(x.size());
                for(size_t k=0;k<x.size();++k){
                    q[k]=(r[k]-residuals[j][k])*factors[k%stride];
                    diff[k]=y[k]-images[j][k];
                }
                double orig=dot(q,q);
                for(size_t a=0;a<basis.size();++a){
                    double w=dot(basis[a],q);
                    for(size_t k=0;k<q.size();++k){q[k]-=w*basis[a][k];diff[k]-=w*changes[a][k];}
                }
                double s=std::sqrt(dot(q,q));
                if(!(s>1.e-6*std::sqrt(orig)))continue;
                double h=0.;
                for(size_t k=0;k<x.size();++k){
                    q[k]/=s;diff[k]/=s;h+=q[k]*r[k]*factors[k%stride];
                }
                for(size_t k=0;k<x.size();++k)step[k]+=h*diff[k];
                basis.push_back(q);changes.push_back(std::move(diff));
            }
            double lambda=1.;
            for(size_t k=0;k<x.size();++k){
                if(step[k]>0. && (signed_phi.empty() || k%stride || !signed_phi[k/stride]))lambda=std::min(lambda,.75*y[k]/step[k]);
                if(std::abs(step[k])>0)lambda=std::min(lambda,.30/(factors[k%stride]*std::abs(step[k])));
            }
            if(lambda>.02){
                Vec trial=y;
                for(size_t k=0;k<x.size();++k)trial[k]-=lambda*step[k];
                bool ok=true;
                for(int i=0;i<n;++i){
                    for(auto& a:cells[i].pos)if(trial[stride*i+temp]<=a.curve->T.front() || trial[stride*i+temp]>=a.curve->T.back())ok=false;
                }
                if(ok){
                    for(int i=0;i<n;++i){
                        auto* z=trial.data()+stride*i;
                        for(int j=0;j<width;++j)state[i][j]=z[j];
                        double total=0.;
                        for(int k:gas->layout.neutral)total+=z[k+2];
                        for(int k:gas->layout.neutral)gas->Y[k][i]=z[k+2]/total;
                        gas->Tg[i]=Tg[i]=z[stride-1];
                    }
                    report["anderson_accepted"]++;
                }
            }
        }
        if(d==depth){residuals.erase(residuals.begin());images.erase(images.begin());}
        images.push_back(std::move(y));residuals.push_back(std::move(r));
    }
    void iterate(const Progress& cb){
        bool warm=get(p,"warm");
        double inv=warm?0.:5.e5;
        double ramp=warm?1.:0.;
        eta=feed>0 && !warm?.15:1.;
        if constexpr(silane)eta=p.at("attachment");
        std::vector<bool> front(n);
        int limit=int(p.at("max_iterations"));
        double err=1.;
        Stopwatch loop;
        for(int it=1;it<=limit;++it){
            Stopwatch timer;
            freeze();
            report["seconds_prepare"]+=timer.lap();
            CVec sigma(n);
            volume(sigma);
            report["seconds_lookup"]+=timer.lap();
            field=wave.te(p,media,sigma,true);
            Q=m.localize(field.nodes.at("q_mw"));
            if(ramp<1.){
                double density=dot(g.vol,Q)/std::accumulate(g.vol.begin(),g.vol.end(),0.);
                for(double& q0:Q)q0=ramp*q0+(1-ramp)*density;
            }
            report["seconds_maxwell"]+=timer.lap();
            double charge=assemble(inv);
            report["seconds_assembly"]+=timer.lap();
            std::vector<Vec> next;
            if constexpr(silane){
                double stokes=report["seconds_stokes"];
                next=gas->advance(cells,charged_flux,heating,report);
                report["seconds_neutrals"]-=report["seconds_stokes"]-stokes;
            }else next=neutrals();
            report["seconds_neutrals"]+=timer.lap();
            err=std::max({charge,report["element_error"],report["neutral_residual"],report["gas_energy_error"]});
            if constexpr(silane)err=std::max({err,report["flow_update"],report["momentum_residual"],
                                             report["continuity_residual"],report["mass_error"]});
            report["inductive_fraction"]=ramp;report["residual"]=err;report["iterations"]=it;
            report["ramp"]=ramp;report["eta"]=eta;report["pseudo_inverse_dt"]=inv;
            int moved=0;
            for(int i=0;i<n;++i){
                bool inside=state[i][Cn]>=state[i][1];
                moved+=front[i]!=inside;front[i]=inside;
            }
            report["front_flips"]+=moved;
            report["front_reset_steps"]+=double(moved!=0);
            bool accelerate=!silane && inv==0 && ramp==1 && eta==1 && !moved && err<.05 && get(p,"anderson");
            if(!accelerate){last_delta.clear();last_image.clear();if(!silane || moved || ramp<1.)++resets;}
            report["anderson_resets"]=resets;
            report["seconds_chem_eval"]=seconds_chem;
            report["seconds_moment_interp"]=seconds_interp;
            if(cb){timer.lap();cb(it,report,nullptr);report["seconds_callback"]+=timer.lap();}
            if constexpr(silane){
                if(err<get(p,"driver_tol",5.e-7))gas->audit(cells,ions,report);
            }
            if(ramp==1 && inv==0 && (silane || eta==1) && err<get(p,"driver_tol",5.e-7)
               && report["element_local_error"]<1.e-5){
                report["converged"]=1.;break;
            }
            if(it==limit)break;
            timer.lap();
            auto dx=solver.linear(op.a,report);
            report["seconds_linear"]+=timer.lap();
            double step=it<5 && !warm?.72:(err<.01?.8:.57);
            for(int i=0;i<n;++i){
                auto& x=state[i];
                for(int j=0;j<=temp;++j){
                    if((!feed && j>=3 && j<=Cn) || (feed==1 && j==2) || (silane && j==Cn && !eta)){dx[i][j]=0.;continue;}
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
            Vec before=accelerate?pack():Vec{};
            bool mixer=silane && get(p,"anderson")>0 && ramp==1. && !moved && step>.25;
            if constexpr(silane){
                if(mixer)before=pack_all();
                else{images.clear();residuals.clear();}
            }
            if constexpr(silane)step=std::min(step,get(p,"charge_step",.65));
            for(int i=0;i<n;++i)state[i]-=step*dx[i];
            double relax=std::min(.68,step+.04);
            for(int i=0;i<n;++i){
                if constexpr(silane){
                    double w=get(p,"neutral_step",.58);
                    for(int k:gas->layout.neutral)gas->Y[k][i]+=w*(next[k][i]-gas->Y[k][i]);
                    Tg[i]+=w*(next.back()[i]-Tg[i]);
                    gas->Tg[i]=Tg[i];
                }else{
                for(int j=0;j<4;++j)trace[j][i]+=relax*(next[j][i]-trace[j][i]);
                y[i]+=relax*(next[4][i]-y[i]);Tg[i]+=relax*(next[5][i]-Tg[i]);
                }
            }
            if constexpr(silane){if(mixer)accelerate_all(before);}
            else if(accelerate)mix(before);
            if(it>=4)ramp=std::min(1.,ramp+.19*step);
            if(!silane && eta<1. && it>=8)eta=std::min(1.,eta+.09*step);
            inv=inv<10 || err<1.e-3?0.:inv/(1.+.6*step);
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
        if constexpr(!silane)g.diagnose(o);
        else{
            o.stats["negative_edge_weight_fraction"]=g.clipped;
            if(g.clipped>.01)o.warnings.emplace_back("mesh_transmissibility");
        }
        auto& s=o.stats;
        report["volume_workers"]=workers;
        for(auto& [key,v]:report){
            if(key.starts_with("N_"))s["O_"+key.substr(2)]=v;
            else s[key]=v;
        }
        for(int j=0;j<net.gas;++j){
            Vec u(n);
            for(int i=0;i<n;++i)u[i]=cells[i].n[j];
            o.nodes[names[j]]=m.extend(u);
            s[names[j]+"_avg"]=dot(g.vol,u)/std::accumulate(g.vol.begin(),g.vol.end(),0.);
        }
        if constexpr(silane){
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
        }
        else{
            // Diagnostic snapshot for pointwise validation against the
            // pre-existing map-based kinetics and C3b signed face kernel.
            for(int i=0;i<n;++i){
                auto& c=cells[i];
                moment::LocalMoments values(c.pos,state[i][temp],columns,view->linear);
                for(size_t k=0;k<channels.size();++k)
                    o.series["coefficient_"+channels[k]].push_back(values.value[k+9]*(int(k+9)==attachment_slot?eta:1.));
                auto& a=o.series["volume_events"];
                a.insert(a.end(),c.rates.rates.begin(),c.rates.rates.end());
                o.series["negative_temperature"].push_back(c.tm);
                for(int k=0;k<4;++k)o.series["mu"+std::to_string(k)].push_back(c.mobility[k]);
            }
            for(size_t e=0;e<g.links.size();++e){
                auto& l=g.links[e];
                auto& a=o.series["charge_faces"];
                a.insert(a.end(),{double(l.i),double(l.j),l.weight});
                for(auto& v:ions)a.push_back(v[e]);
            }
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
        o.nodes["sheath_drop"]=m.extend(drops);if constexpr(!silane)o.nodes["O2_equivalent"]=m.extend(y);
        return o;
    }
};
} // namespace
Output discharge(const Mesh& m,const Values& p,const Media& media,const chem::Network& net,
                 const Fields& initial,moment::Provider& provider,Progress cb){
    if(net.gas==11){
        CoupledDriver<5> solver(m,p,media,net,initial,provider);
        solver.iterate(cb);
        return solver.finish();
    }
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
