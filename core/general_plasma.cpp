// General electropositive/electronegative discharge on Gas control volumes.
// Densities in the Newton vector are in units of scale. Te, D/mu and
// potentials are in volts. All transport rows are integrated, not per m3.
#include "electronegative.hpp"
#include "block.hpp"
#include "mixture.hpp"
#include "timing.hpp"
#include <omp.h>

namespace ef {
namespace {
using charged::Layout;
using Wall=charged::Boundary;
using charged::IncidentLaw;
using charged::BoundaryKind;
using Full=Blocks<7>;
using Row=Full::V;
using Mat=Full::M;
using State=Full::Vector;
constexpr double scale=1.e16;
constexpr int temp=6;
const std::array<std::string,11> names={"ne","Ar_plus","O2_plus","O_plus","O_minus","Ar","O2","O","O2_a","Ar_meta","O_D"};

struct Local {
    Vec n=Vec(11),point;
    moment::Position pos;
    double mu,D,dmu,dD,N,tm,Tg,elastic,att,cost,dcost;
    std::array<double,4> mobility;
    chem::Rates rates{0,0};
    C sigma;
};
struct GeneralPlasma {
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
    Layout layout{{-1,1,1,1,-1}};
    Full J;
    State state;
    std::vector<Local> cells;
    moment::View view;
    Int columns,rate_slots;
    int attachment_slot=-1;
    double seconds_interp=0.,seconds_chem=0.;
    std::vector<std::string> channels;
    double feed,flow,pressure,Tin,emission,eta=1.;
    int dr;
    bool plan;
    Vec K0,Q,y,Tg,heating;
    std::array<Vec,4> trace,ions;
    Output field;
    Values report;
    std::vector<Row> walls;
    Vec drops,window_drops;
    bool mixed;
    int resets=0;
    GeneralPlasma(const Mesh& mesh,const Values& cfg,const Media& media_,const chem::Network& network,
                  const Fields& init,moment::Provider& cache)
      :m(mesh),p(cfg),media(media_),net(network),provider(cache),g(m,p),n(g.n),mixture(g,p),op(g),
       em(m,false,0,p),wave(m,em,false),J(g.pattern),state(n),cells(n),feed(p.at("fraction_n2")),
       pressure(p.at("pressure")),Tin(p.at("gas_temperature")),emission(p.at("secondary_emission")),
       dr(int(p.at("recomb_index"))),plan(get(p,"plan_solve",1.)!=0.),K0(init.at("K0")),Q(n),y(n,feed),Tg(n,Tin),heating(n),
       walls(n),drops(n),window_drops(n),mixed(get(p,"charge_mixed")){
        require(net.n==11 && net.gas==11 && K0.size()==12 && mixture.active && feed>=0 && feed<=1 &&
                dr>=0 && dr<int(net.events.size()),"Invalid oxygen mechanism or transport data");
        for(int j=0;j<5;++j)require(layout.charge[j]==net.invariants[net.nel][j],"Charge layout mismatch");
        if(plan)J.plan_solve();
        for(auto& r:net.events){
            int slot=r.moment.empty()?-1:9+int(channels.size());
            if(slot>=0)channels.push_back(r.moment);
            rate_slots.push_back(slot);
            if(r.moment=="k/O2/52")attachment_slot=slot;
        }
        require(attachment_slot>=0,"Missing O2 attachment channel");
        flow=get(p,"flow_sccm")*1.e-6/60*101325./pressure*Tin/273.15;
        for(auto& [key,values]:init)if(key!="K0"){
            require(values.size()==size_t(n),"Continuation node count mismatch");
            for(double value:values)require(std::isfinite(value) && value>=0.,"Invalid continuation data");
        }
        for(auto& u:trace)u.resize(n);
        for(auto& u:ions)u.resize(g.links.size());
        for(int i=0;i<n;++i){
            auto [r,z]=m.x[m.node[i]];
            double t=p.at("te_initial"),a=p.at("ne_initial")/scale;
            double e=a*(1.-.88*sq(r/p.at("radius")))*(.18+.82*std::sin(pi*(z+p.at("stage"))/(p.at("stage")+p.at("gap"))));
            double neg=.08*feed*e;
            auto& x=state[i];
            x<<t*(5.+std::log(e/a)),e,(1-feed)*(e+neg),feed*.95*(e+neg),feed*.05*(e+neg),neg,t;
            trace[0][i]=.04*feed*pressure/(kb*Tin);
            if(init.contains("ne")){
                auto value=[&](const std::string& key){return init.at(key).at(i);};
                for(int j=0;j<5;++j)x[1+j]=value(names[j])/scale;
                x[0]=value("potential");x[temp]=value("Te");Tg[i]=get(p,"gas_heat")?value("Tg"):Tin;
                for(int k=0;k<4;++k)trace[k][i]=value(names[7+k]);
                y[i]=value("O2_equivalent");
            }
        }
        report=g.profile;
        for(auto& [k,v]:em.info())report["wave_"+k]=v;
        report["charge_factor_precision"]=mixed?32:64;
    }
    // The two equivalent carriers count Ar nuclei and pairs of O nuclei.
    // Eliminate both ground states by total pressure and elemental inventory.
    void freeze(){
        moment::Requests query;
        for(int i=0;i<n;++i){
            auto& c=cells[i];auto& x=state[i];
            c.Tg=Tg[i];c.N=pressure/(kb*Tg[i]);
            c.tm=kb/q*(get(p,"negative_ion_temperature")?get(p,"negative_ion_temperature"):Tg[i]);
            auto& a=c.n;
            for(int j=0;j<5;++j)a[j]=scale*x[j+1];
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
            if(get(p,"cache_coulomb")){
                c.point.push_back(a[0]/c.N);
                c.point.push_back((a[1]+a[2]+a[3]+a[4])/c.N);
            }
            query.add(provider.axes,c.point,x[temp]);
            c.pos.clear();
        }
        view.reset();
        view=provider.prepare(query.rows());
        columns.clear();
        for(auto& key:{"mobility_N","diffusion_N","recoil_energy_N","mobility_ac_real_N","mobility_ac_imag_N",
                       "loss/Ar","loss/O2","loss/O","loss/O2/52"})columns.push_back(view->columns.at(key));
        for(auto& key:channels)columns.push_back(view->columns.at(key));
        for(auto& c:cells)c.pos=view->locate(c.point);
    }
    void local(int i,double* t_interp=nullptr,double* t_chem=nullptr){
        auto& c=cells[i];auto& x=state[i];auto& a=c.n;
        for(int j=0;j<5;++j)a[j]=scale*x[j+1];
        Stopwatch timer;
        moment::LocalMoments v(c.pos,x[temp],columns,view->linear);
        auto& w=v.value;auto& d=v.derivative;
        c.mu=w[0]/c.N;c.dmu=d[0]/c.N;c.D=w[1]/c.N;c.dD=d[1]/c.N;
        c.sigma=q*a[0]*C(w[3],w[4])/c.N;
        c.elastic=w[2]*c.N;c.att=w[8]*a[6]*eta;
        c.cost=c.elastic+c.att;c.dcost=d[2]*c.N+d[8]*a[6]*eta;
        for(int j=5;j<8;++j){c.cost+=w[j]*a[j];c.dcost+=d[j]*a[j];}
        w[attachment_slot]*=eta;d[attachment_slot]*=eta;
        if(t_interp)*t_interp+=timer.lap();
        chem::MomentSlots packed{rate_slots,w,d};
        c.rates=net.evaluate(a,Tg[i],x[temp],false,nullptr,&packed);
        if(t_chem)*t_chem+=timer.lap();
    }
    Row wall(const Row& x,int i,BoundaryKind kind,double& drop)const{
        auto& c=cells[i];
        auto u=Wall::bohm({net.mass[1],net.mass[2],net.mass[3]},{1.,1.,1.},{x[2],x[3],x[4]},x[1],x[temp],x[5]/c.tm);
        Row f=Row::Zero();
        for(int j=0;j<3;++j)f[2+j]=x[2+j]*u[j];
        double pos=f[2]+f[3]+f[4];
        Wall b{kind==BoundaryKind::dielectric?BoundaryKind::floating_conductor:kind,0.,0.,emission};
        drop=kind==BoundaryKind::dielectric?b.drop(pos,x[1],x[5],x[temp],c.tm,net.mass[4]):x[0];
        f[5]=Wall::incident(IncidentLaw::negative_ion_barrier,x[5],net.mass[4],c.tm,drop);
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
        for(int j=0;j<5;++j){
            double mobility_j=j?.5*(a.mobility[j-1]+b.mobility[j-1]):.5*(a.mu+b.mu);
            double theta=j==4?a.tm:kb*a.Tg/q;
            double tl=j?theta:a.D/a.mu,tr=j?(j==4?b.tm:kb*b.Tg/q):b.D/b.mu;
            auto f=layout.face(j,l[j+1],r[j+1],1.*w,dv,tl,tr,mobility_j);
            flux[j+1]=f.value(l[j+1],r[j+1]);
            A(j+1,0)=f.derivative;B(j+1,0)=-f.derivative;
            A(j+1,j+1)=f.to;B(j+1,j+1)=-f.from;
            if(j){ions[j-1][edge]=scale*flux[j+1];ion_work+=dv*layout.charge[j]*flux[j+1];}
            else{
                double t=.5*(tl+tr),x=std::log(tr/tl)+dv/t;
                auto deriv=[&](double dtl,double dtr,double dm){
                    double dt=.5*(dtl+dtr);
                    double dPe=dtr/tr-dtl/tl-dv*dt/sq(t);
                    return flux[1]*(dt/t+dm/mobility_j)+mobility_j*t*w*dPe*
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
        double heat=.5*q*dv*(ions[0][edge]+ions[1][edge]+ions[2][edge]-ions[3][edge]);
        heating[i]+=heat;heating[jj]+=heat;
    }
    double assemble(double inv){
        J.clear();
        constexpr double unit=q*scale;
        Vec gross(5),balance(5);
        double el=0.,att=0.,recomb=0.,inelastic=0.,ewall=0.,current_work=0.,jc=0.,jd=0.,ji=0.;
        double wa=0.,wn=0.,wallneg=0.,edge=0.,volume=0.;
        for(int i=0;i<n;++i){
            auto& x=state[i];auto& c=cells[i];auto& r=J.b[i];auto& A=J.diagonal[i];
            double v=g.vol[i],t=x[temp];
            volume+=v*(x[1]*c.cost+c.rates.rates[dr]*t/scale);
            auto loc=layout.local(c.rates,c.n,c.n,net.n,v,inv);
            r[0]=Layout::poisson(loc.charge,v);
            for(int j=0;j<5;++j){
                A(0,j+1)=Layout::poisson(scale*layout.charge[j],v);
                r[j+1]=loc.residual[j]/scale;
                for(int k=0;k<5;++k)A(j+1,k+1)=loc.jac[j*5+k];
                A(j+1,temp)=-v*c.rates.dTe[j]/scale;
                gross[j]+=v*(c.rates.production[j]+c.rates.loss[j])/scale;
            }
            double drloss=v*c.rates.rates[dr]*t/scale;
            r[temp]=drloss+v*(x[1]*c.cost-Q[i]/unit);
            A(temp,1)=v*(c.cost+1.5*inv*t)+drloss/x[1];
            if(x[3]>0.)A(temp,3)=drloss/x[3];
            A(temp,temp)=v*x[1]*(c.dcost+1.5*inv)+.5*drloss/t;
            heating[i]=unit*v*x[1]*c.elastic;
            el+=heating[i];att+=unit*v*x[1]*c.att;recomb+=unit*drloss;
            inelastic+=unit*v*x[1]*(c.cost-c.att-c.elastic);
            walls[i].setZero();
            for(auto kind:{BoundaryKind::grounded,BoundaryKind::dielectric}){
                bool window=kind==BoundaryKind::dielectric;
                double area=window?g.window[i]:g.wall[i]-g.window[i];
                if(area<=0.)continue;
                double drop=0.;
                Row f=wall(x,i,kind,drop);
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
                    A.col(j)+=(area/h)*(wall(z,i,kind,drop)-f);
                }
            }
            r+=walls[i];ewall+=unit*walls[i][temp];
            for(int j=0;j<5;++j)gross[j]+=std::abs(walls[i][j+1]);
        }
        double we=0.,wi=0.;
        for(size_t k=0;k<g.links.size();++k)face(k,we,wi);
        double e=0.,charge=0.,poisson=0.,inventory=0.;
        for(int i=0;i<n;++i){
            auto& r=J.b[i];
            poisson+=std::abs(r[0])*eps0/unit;inventory+=g.vol[i]*state[i][1];
            for(int j=0;j<5;++j)balance[j]+=std::abs(r[1+j]);
            e+=std::abs(r[temp])*unit;
            layout.current_row(r);layout.current_row(J.diagonal[i]);charge+=std::abs(r[1]);
        }
        for(auto& link:g.links){
            layout.current_row(J.below[link.slot]);layout.current_row(J.above[link.slot]);
        }
        double species=0.,total=0.;
        for(int j=0;j<5;++j){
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
        struct SpeciesOut{double err=0.,recomb=0.;Vec edge,next;};
        std::array<SpeciesOut,4> out_sp;
        std::array<std::exception_ptr,4> sp_err;
        int nworkers=std::min(4,omp_get_max_threads());
        #pragma omp parallel for schedule(static,1) num_threads(nworkers) if(nworkers>1 && !omp_in_parallel())
        for(int k=0;k<4;++k)try{
            Operator local_op(g);
            Vec lD(n),lsrc(n),lsink(n),lold(n);
            int j=7+k;
            double production=0.,loss=0.,rec=0.;
            for(int i=0;i<n;++i){
                auto& c=cells[i];
                double W=mixture.W[i],v=g.vol[i];
                double speed=std::sqrt(kb*Tg[i]/(2*pi*net.mass[j]));
                double prob=k==0 || k==3?gamma:1.;
                double out=flow?flow*mixture.Nin*g.exit[i]/aout:0.;
                lD[i]=W*p.at("binary_diffusion")*std::pow(Tg[i]/300.,1.75)*101325./pressure;
                lsrc[i]=c.rates.production[j]*v+(k==0?scale*(walls[i][4]+walls[i][5]):0.);
                double rate=c.n[j]>0?c.rates.loss[j]/c.n[j]:0.;
                lsink[i]=W*(rate*v+speed*prob*g.wall[i])+out;
                lold[i]=c.n[j]/W;
                production+=lsrc[i];loss+=lold[i]*lsink[i];
                if(k==0 || k==3)rec+=.5*speed*prob*g.wall[i]*c.n[j];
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
            int j=7+k;
            report[names[j]+"_residual"]=out_sp[k].err;
            maxerr=std::max(maxerr,out_sp[k].err);
            recombined+=out_sp[k].recomb;
            mixture.add(out_sp[k].edge,k==2,k==2?0.:k==1?1.:.5);
            trial.push_back(std::move(out_sp[k].next));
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
    // Right block-triangular preconditioner. Use a six-variable charge
    // factor plus the symmetric part of the electron heat operator. GCR
    // always applies the full coupled Jacobian, including energy columns.
    // Adaptive factor reuse (as in coupled::Charge<K>): the factored
    // diagonal blocks, and the GCR length/contraction of the last accept.
    std::unique_ptr<Blocks<6>> A;
    int age=0;
    std::vector<Blocks<6>::M> reference;
    int iterations=0;
    double contraction=0.;
    State linear(){
        // Scale the Poisson row to the order of a particle row (s^-1).
        double k=eps0/(q*scale)*1.e5;
        for(int i=0;i<n;++i){J.diagonal[i].row(0)*=k;J.b[i][0]*=k;}
        for(auto& l:g.links){J.above[l.slot].row(0)*=k;J.below[l.slot].row(0)*=k;}
        if(!A){
            A=std::make_unique<Blocks<6>>(g.pattern);
            if(plan)A->plan_solve();
            report["charge_split"]=A->split;
            report["coupled_split"]=J.split;
        }
        auto& a=*A;
        // Estimate rebuild cost in triangular-solve equivalents. Never use
        // noisy wall-clock measurements to select a nonlinear trajectory.
        double amortize=std::clamp(6.*g.pattern.updates/(4.*g.pattern.start.back()),4.,24.);
        double chi=0.;
        if(age)for(int i=0;i<n;++i){
            auto block=J.diagonal[i].topLeftCorner<6,6>();
            chi=std::max(chi,(block-reference[i]).norm()/std::max(1.e-80,reference[i].norm()));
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
        H.clear();
        for(int i=0;i<n;++i){
            a.diagonal[i]=J.diagonal[i].topLeftCorner<6,6>();
            H(i,i)=J.diagonal[i](6,6);
        }
        for(auto& l:g.links){
            int s=l.slot;
            a.above[s]=J.above[s].topLeftCorner<6,6>();
            a.below[s]=J.below[s].topLeftCorner<6,6>();
            H.a[s]=.5*(J.above[s](6,6)+J.below[s](6,6));
        }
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
        BlockKrylov<State> krylov(n);
        auto inner=[&](const State& x,const State& y){return krylov.inner(x,y);};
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
            State r=J.b,dx(n,Row::Zero());
            std::vector<State> U,V;
            double norm=inner(r,r);
            if(norm==0)return dx;
            double previous=norm;
            const int limit=attempt?26:18;
            for(int step=0;step<limit;++step){
                report["charge_krylov_steps"]++;
                for(int i=0;i<n;++i)a.b[i]=r[i].head<6>();
                phase.lap();auto x=a.solve(a.b);ts+=phase.lap();
                State u(n);
                for(int i=0;i<n;++i){u[i].head<6>()=x[i];u[i][6]=0.;}
                phase.lap();auto w=J.apply(u);tj+=phase.lap();
                Vec h(n);
                for(int i=0;i<n;++i)h[i]=r[i][6]-w[i][6];
                phase.lap();h=H.solve(h);th+=phase.lap();
                for(int i=0;i<n;++i)u[i][6]=h[i];
                phase.lap();auto v=J.apply(u);tj+=phase.lap();
                auto [vv,vr]=krylov.orthogonalize(u,v,U,V,r);
                double d=std::sqrt(vv);
                if(!(d>0 && std::isfinite(d)))break;
                double t=vr/d;
                double rr=krylov.step(u,v,r,dx,d,t);
                to+=phase.lap();
                if(rr<norm*1.e-10){
                    phase.lap();auto check=J.apply(dx);tj+=phase.lap();
                    for(int i=0;i<n;++i)check[i]-=J.b[i];
                    double defect=std::sqrt(inner(check,check)/norm);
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
    void iterate(const Progress& cb){
        bool warm=get(p,"warm");
        double inv=warm?0.:5.e5;
        double ramp=warm?1.:0.;
        eta=feed>0 && !warm?.15:1.;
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
            field=wave.te(p,media,sigma,true);
            Q=m.localize(field.nodes.at("q_mw"));
            if(ramp<1.){
                double density=dot(g.vol,Q)/std::accumulate(g.vol.begin(),g.vol.end(),0.);
                for(double& q0:Q)q0=ramp*q0+(1-ramp)*density;
            }
            report["seconds_maxwell"]+=timer.lap();
            double charge=assemble(inv);
            report["seconds_assembly"]+=timer.lap();
            auto next=neutrals();
            report["seconds_neutrals"]+=timer.lap();
            err=std::max({charge,report["element_error"],report["neutral_residual"],report["gas_energy_error"]});
            report["inductive_fraction"]=ramp;report["residual"]=err;report["iterations"]=it;
            report["ramp"]=ramp;report["eta"]=eta;report["pseudo_inverse_dt"]=inv;
            int moved=0;
            for(int i=0;i<n;++i){
                bool inside=state[i][5]>=state[i][1];
                moved+=front[i]!=inside;front[i]=inside;
            }
            bool accelerate=inv==0 && ramp==1 && eta==1 && !moved && err<.05 && get(p,"anderson");
            if(!accelerate){last_delta.clear();last_image.clear();++resets;}
            report["anderson_resets"]=resets;
            report["seconds_chem_eval"]=seconds_chem;
            report["seconds_moment_interp"]=seconds_interp;
            if(cb){timer.lap();cb(it,report,nullptr);report["seconds_callback"]+=timer.lap();}
            if(ramp==1 && inv==0 && eta==1 && err<5.e-7 && report["element_local_error"]<1.e-5){
                report["converged"]=1.;break;
            }
            if(it==limit)break;
            timer.lap();
            auto dx=linear();
            report["seconds_linear"]+=timer.lap();
            double step=it<5 && !warm?.72:(err<.01?.8:.57);
            for(int i=0;i<n;++i){
                auto& x=state[i];
                for(int j=0;j<=6;++j){
                    if((!feed && j>=3 && j<=5) || (feed==1 && j==2)){dx[i][j]=0.;continue;}
                    if(j>=2 && j<=5 && dx[i][j]>.6*x[j]){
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
                    double d=dx[i][6];
                    if(d>0)step=std::min(step,.95*(x[6]-v.curve->T.front())/d);
                    if(d<0)step=std::min(step,.95*(v.curve->T.back()-x[6])/-d);
                }
            }
            report["step"]=step;
            double maxdelta=0.;
            for(int i=0;i<n;++i)if(std::abs(dx[i][0])>maxdelta){
                maxdelta=std::abs(dx[i][0]);
                report["rstep"]=m.x[m.node[i]][0];report["zstep"]=m.x[m.node[i]][1];
                report["astep"]=state[i][5]/state[i][1];
            }
            report["dstep"]=maxdelta;
            if(step<1.e-8){report["step_failed"]=1.;break;}
            Vec before=accelerate?pack():Vec{};
            for(int i=0;i<n;++i)state[i]-=step*dx[i];
            double relax=std::min(.68,step+.04);
            for(int i=0;i<n;++i){
                for(int j=0;j<4;++j)trace[j][i]+=relax*(next[j][i]-trace[j][i]);
                y[i]+=relax*(next[4][i]-y[i]);Tg[i]+=relax*(next[5][i]-Tg[i]);
            }
            if(accelerate)mix(before);
            if(it>=4)ramp=std::min(1.,ramp+.19*step);
            if(eta<1. && it>=8)eta=std::min(1.,eta+.09*step);
            inv=inv<10 || err<1.e-3?0.:inv/(1.+.6*step);
        }
    }
    void wall_audit(Values& s,const std::string& label,const Vec& surface,bool dielectric)const{
        const std::string key="wall_"+label+"_";
        double area=0.,a=0.,peak=0.,drop=0.,current=0.,error=0.,positive=0.,particles=0.;
        for(int i=0;i<n;++i){
            double w=surface[i];
            if(!(w>0))continue;
            double d=0.;
            const auto& x=state[i];
            auto f=wall(x,i,dielectric?BoundaryKind::dielectric:BoundaryKind::grounded,d);
            double alpha=x[5]/x[1],pos=f[2]+f[3]+f[4];
            double j=pos-f[1]-f[5];
            area+=w;a+=alpha*w;peak=std::max(peak,alpha);drop+=w*d;
            positive+=pos*w*scale;particles+=w*scale*(x[2]+x[3]+x[4]);
            current+=q*scale*w*j;
            error=std::max(error,std::abs(j)/std::max(1.e-100,pos));
            for(int k=0;k<5;++k)s[key+names[k]+"_s"]+=scale*w*f[k+1];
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
            if(key.starts_with("N_"))s["O_"+key.substr(2)]=v;
            else s[key]=v;
        }
        for(int j=0;j<11;++j){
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
        for(auto key:{"att","det","mutual"}){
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
        Vec phi(n),t(n),alpha(n);
        Vec edge_alpha(n),z2(n),space(n);
        double V=0.,dist=INFINITY,front=0.,sumQ=0.;
        for(int i=0;i<n;++i){
            auto [r,z]=m.x[m.node[i]];
            phi[i]=state[i][0];t[i]=state[i][temp];alpha[i]=state[i][5]/state[i][1];
            V+=g.vol[i];
            if(g.wall[i]>0)edge_alpha[i]=alpha[i];
            z2[i]=scale*(state[i][2]+state[i][3]+state[i][4]+state[i][5]);
            space[i]=q*(z2[i]-scale*(state[i][1]+2*state[i][5]));
            double d=std::hypot(r,z-.5*p.at("gap"));
            if(d<dist){dist=d;s["alpha_0"]=alpha[i];}
            if(z>.75*p.at("gap"))sumQ+=Q[i]*g.vol[i];
            if(g.wafer[i]>0){
                auto& a=o.series;
                a["r"].push_back(r);a["area"].push_back(g.wafer[i]);
                double drop=0.;
                auto f=wall(state[i],i,BoundaryKind::grounded,drop);
                for(int j=0;j<5;++j)a[names[j]+"_flux"].push_back(scale*f[j+1]);
                a["ion_flux"].push_back(scale*(f[2]+f[3]+f[4]));
                a["O_flux"].push_back(trace[0][i]*std::sqrt(kb*Tg[i]/(2*pi*net.mass[7])));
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
        s["front_position"]=front;s["top_quarter_absorption"]=sumQ/s["absorbed"];
        s["alpha_inventory"]=s["O_minus_avg"]/s["ne_avg"];s["alpha_local_avg"]=dot(g.vol,alpha)/V;
        s["Te_volume_average"]=dot(g.vol,t)/V;s["Tg_avg"]=dot(g.vol,Tg)/V;
        o.nodes["Te"]=m.extend(t);o.nodes["Tg"]=m.extend(Tg,get(p,"gas_heat")?0.:Tin);
        o.nodes["potential"]=m.extend(phi);o.nodes["alpha"]=m.extend(alpha);
        o.nodes["alpha_s"]=m.extend(edge_alpha);o.nodes["ion_z2_density"]=m.extend(z2);
        o.nodes["space_charge"]=m.extend(space);
        o.nodes["window_drop"]=m.extend(window_drops);
        o.nodes["ground_drop"]=m.extend(drops);
        for(int i=0;i<n;++i)if(g.wall[i]==g.window[i])drops[i]=window_drops[i];
        o.nodes["sheath_drop"]=m.extend(drops);o.nodes["O2_equivalent"]=m.extend(y);
        return o;
    }
};
} // namespace

Output general_plasma(const Mesh& m,const Values& p,const Media& media,const chem::Network& net,
                      const Fields& initial,moment::Provider& provider,Progress cb){
    GeneralPlasma solve(m,p,media,net,initial,provider);
    solve.iterate(cb);
    return solve.finish();
}
} // namespace ef
