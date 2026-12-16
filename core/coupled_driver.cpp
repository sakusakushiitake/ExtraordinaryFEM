// Common charge/energy discretization for the binary verification path
// and the open silane reactor. Binary closure follows the C3c equations.
#include "coupled.hpp"

namespace ef::coupled {
namespace {
using charged::Layout;
using Wall=charged::Boundary;
using charged::IncidentLaw;
using charged::BoundaryKind;
constexpr double scale=1.e16;

template<int Cn> struct CoupledDriver {
    static constexpr bool silane=Cn==6;
    static constexpr int temp=Cn+1;
    using Row=typename Blocks<Cn+2>::V;
    using Mat=typename Blocks<Cn+2>::M;
    using State=typename Blocks<Cn+2>::Vector;
    Vec thresholds;
    const std::vector<std::string> names=silane?
        std::vector<std::string>{"ne","Ar_plus","SiH3_plus","SiH2_plus","H3_plus","SiH3_minus",
            "Ar","Ar_meta","SiH4","SiH3","SiH2","SiH","H2","H","Si2H6"}:
        std::vector<std::string>{"ne","Ar_plus","O2_plus","O_plus","O_minus","Ar","O2","O","O2_a","Ar_meta","O_D"};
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
    bool mixed;

    int resets=0;
    CoupledDriver(const Mesh& mesh,const Values& cfg,const Media& media_,const chem::Network& network,
                  const Fields& init,moment::Provider& cache)
      :m(mesh),p(cfg),media(media_),net(network),provider(cache),g(m,flow_options(p)),n(g.n),mixture(g,p),op(g),
       em(m,false,0,p),wave(m,em,false),layout(Int(net.invariants[net.nel].begin(),net.invariants[net.nel].begin()+Cn)),solver(g,get(p,"charge_mixed")!=0),J(solver.J),charged_flux(g.links.size()),state(n),cells(n),feed(p.at("fraction_n2")),
       pressure(p.at("pressure")),Tin(p.at("gas_temperature")),emission(p.at("secondary_emission")),
       dr(int(p.at("recomb_index"))),plan(get(p,"plan_solve",1.)!=0.),K0(init.at("K0")),Q(n),y(n,feed),Tg(n,Tin),heating(n),
       walls(n),drops(n),window_drops(n),mixed(get(p,"charge_mixed")){
        require(net.gas==int(names.size()) && net.gas>=Cn && feed>=0 && feed<=1,"Invalid coupling layout");
        for(int i=0;i<Cn;++i)require(layout.charge[i]==(i==0||i==Cn-1?-1:1),"Invalid charge ordering");
        for(auto& c:cells){c.n.resize(net.gas);c.mobility.resize(Cn-1);}
        if constexpr(silane)gas=std::make_unique<ReactingGas>(g,p,net,init);
        else require(K0.size()==12 && mixture.active,"Missing binary reference data");
        for(auto& r:net.events){
            int slot=r.moment.empty()?-1:9+int(channels.size());
            if(slot>=0)channels.push_back(r.moment);
            rate_slots.push_back(slot);
            if(r.moment==(silane?"k/SiH4/5":"k/O2/52"))attachment_slot=slot;
        }
        require(attachment_slot>=0,"Missing attachment channel");
        flow=get(p,"flow_sccm")*1.e-6/60*101325./pressure*Tin/273.15;
        for(auto& [key,values]:init)if(key!="K0" && key!="feed" && key!="thresholds"){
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
            if constexpr(silane){
                x<<t*(5.+std::log(e/a)),e,(1-feed)*e,.7*feed*e,.2*feed*e,.1*feed*e,0.,t;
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
        for(auto& [k,v]:em.info())report["wave_"+k]=v;
        report["charge_factor_precision"]=mixed?32:64;
    }
    void freeze(){
        moment::Requests query;
        if constexpr(silane){
            for(int i=0;i<n;++i)for(int j=0;j<Cn;++j)cells[i].n[j]=scale*state[i][j+1];
            gas->freeze(cells);
        }
        for(int i=0;i<n;++i){
            auto& c=cells[i];auto& x=state[i];
            c.Tg=Tg[i];c.N=pressure/(kb*Tg[i]);
            c.tm=kb/q*(get(p,"negative_ion_temperature")?get(p,"negative_ion_temperature"):Tg[i]);
            auto& a=c.n;
            for(int j=0;j<Cn;++j)a[j]=scale*x[j+1];
            if constexpr(silane){
                for(int j=0;j<Cn-1;++j)c.mobility[j]=nstp*K0.at(j)/c.N;
                double ar=a[6],si=a[8],rest=0.,inverse=0.;
                for(int k=6;k<net.gas;++k)if(k!=6 && k!=8){
                    rest+=a[k];inverse+=a[k]*amu/net.mass[k];
                }
                // Inactive spectators are grouped with H2. For the promoted
                // elastic family the two sufficient statistics are count
                // and inverse-mass weighted count.
                c.point={ar/(ar+(si+rest)),si+rest>0?si/(si+rest):0.,Tg[i]};
                if(get(p,"promoted"))c.point.push_back(rest?inverse/rest:amu/net.mass[12]);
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
            query.add(provider.axes,c.point,x[temp]);
            c.pos.clear();
        }
        view.reset();
        view=provider.prepare(query.rows());
        columns.clear();
        if constexpr(silane){
            for(auto& key:{"mobility_N","diffusion_N","recoil_energy_N","mobility_ac_real_N","mobility_ac_imag_N",
                           "loss/Ar","loss/SiH4/5","field_td","ionization_N"})columns.push_back(view->columns.at(key));
        }else for(auto& key:{"mobility_N","diffusion_N","recoil_energy_N","mobility_ac_real_N","mobility_ac_imag_N",
                       "loss/Ar","loss/O2","loss/O","loss/O2/52"})columns.push_back(view->columns.at(key));
        for(auto& key:channels)columns.push_back(view->columns.at(key));
        for(auto& c:cells)c.pos=view->locate(c.point);
    }
    void local(int i){
        auto& c=cells[i];auto& x=state[i];auto& a=c.n;
        for(int j=0;j<Cn;++j)a[j]=scale*x[j+1];
        Stopwatch timer;
        moment::LocalMoments v(c.pos,x[temp],columns,view->linear);
        auto& w=v.value;auto& d=v.derivative;
        c.mu=w[0]/c.N;c.dmu=d[0]/c.N;c.D=w[1]/c.N;c.dD=d[1]/c.N;
        c.sigma=q*a[0]*C(w[3],w[4])/c.N;
        if constexpr(silane){
            c.elastic=w[2]*c.N;
            c.att=w[6]*a[8]*eta;
            c.cost=c.elastic+c.att+w[5]*a[6];
            c.dcost=d[2]*c.N+d[6]*a[8]*eta+d[5]*a[6];
            for(size_t k=0;k<thresholds.size();++k){
                if(thresholds[k]>0){
                    c.cost+=thresholds[k]*a[8]*w[k+9];
                    c.dcost+=thresholds[k]*a[8]*d[k+9];
                }
            }
        }else{
        c.elastic=w[2]*c.N;c.att=w[8]*a[6]*eta;
        c.cost=c.elastic+c.att;c.dcost=d[2]*c.N+d[8]*a[6]*eta;
        for(int j=5;j<8;++j){c.cost+=w[j]*a[j];c.dcost+=d[j]*a[j];}
        }
        w[attachment_slot]*=eta;d[attachment_slot]*=eta;
        seconds_interp+=timer.lap();
        chem::MomentSlots packed{rate_slots,w,d};
        c.rates=net.evaluate(a,Tg[i],x[temp],false,nullptr,&packed);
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
            auto loc=layout.local(c.rates,c.n,c.n,net.n,v,inv);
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
        if constexpr(silane){
            Stopwatch clock;
            gas->reset_wall();
            Vec area_w(n),area_g(n);
            std::fill(drops.begin(),drops.end(),0.);
            std::fill(window_drops.begin(),window_drops.end(),0.);
            for(auto& pt:gas->grid.boundary){
                // Ideal particle screens at gas ports (zero charged flux).
                if(pt.patch==Inlet || pt.patch==Exhaust)continue;
                int i=pt.nodes[0],j=pt.nodes[1];
                double a=pt.shape[0],b=pt.shape[1],tm=a*cells[i].tm+b*cells[j].tm;
                Row x=a*state[i]+b*state[j];
                bool window=pt.patch==Interface;
                auto kind=window?BoundaryKind::dielectric:BoundaryKind::grounded;
                double drop;
                Row f=wall(x,tm,kind,drop);
                Vec flux(Cn),densities(net.gas);
                for(int l=0;l<Cn;++l)flux[l]=scale*f[l+1];
                for(int l=0;l<net.gas;++l)densities[l]=a*cells[i].n[l]+b*cells[j].n[l];
                gas->surface_point(pt,densities,flux,x[temp],a*Tg[i]+b*Tg[j],x[0],drop,report);
                double pos=f[2]+f[3]+f[4]+f[5];
                double current=unit*pt.area*(pos-f[1]-f[Cn]);
                (window?jd:jc)+=current;
                current_work+=x[0]*current;
                ji+=unit*pt.area*pos;wallneg+=pt.area*flux[Cn-1];
                wa+=pt.area;wn+=pt.area*x[Cn]/x[1];edge=std::max(edge,x[Cn]/x[1]);
                ewall+=unit*pt.area*f[temp];
                Mat jac;
                for(int l=0;l<=temp;++l){
                    Row y=x;double h=1.e-7*std::max(1.e-6,x[l]),unused;
                    y[l]+=h;jac.col(l)=(wall(y,tm,kind,unused)-f)/h;
                }
                for(int l=0;l<2;++l){
                    int u=pt.nodes[l];double w=pt.area*pt.shape[l];
                    J.b[u]+=w*f;walls[u]+=w*f;
                    (window?area_w:area_g)[u]+=w;
                    (window?window_drops:drops)[u]+=w*drop;
                    for(int k=0;k<2;++k){
                        int v=pt.nodes[k],s=g.pattern.at(u,v);
                        auto& block=u==v?J.diagonal[u]:u<v?J.above[s]:J.below[s];
                        block+=w*pt.shape[k]*jac;
                    }
                }
                for(int l=0;l<Cn;++l)gross[l]+=pt.area*std::abs(f[l+1]);
            }
            for(int i=0;i<n;++i){
                if(area_g[i])drops[i]/=area_g[i];
                if(area_w[i])window_drops[i]/=area_w[i];
            }
            report["seconds_surface"]+=clock.lap();
        }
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
        Vec z;z.reserve(18*n);
        for(int i=0;i<n;++i){
            for(int j=0;j<8;++j)z.push_back(state[i][j]);
            for(int k:gas->layout.neutral)z.push_back(gas->Y[k][i]);
            z.push_back(Tg[i]);
        }
        return z;
    }
    void accelerate_all(const Vec& x){
        auto y=pack_all();
        Vec r(x.size());
        for(size_t i=0;i<r.size();++i)r[i]=y[i]-x[i];
        int depth=std::min(8,int(p.at("anderson")));
        auto d=int(residuals.size());
        if(d){
            Vec factors(18);
            for(size_t k=0;k<y.size();++k)factors[k%18]=std::max(factors[k%18],std::abs(x[k]));
            for(auto& a:factors)a=1./std::max(a,1.e-4);
            Vec q(x.size()),step(x.size());
            std::vector<Vec> basis,changes;
            for(int j=d-1;j>=0;--j){
                Vec diff(x.size());
                for(size_t k=0;k<x.size();++k){
                    q[k]=(r[k]-residuals[j][k])*factors[k%18];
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
                    q[k]/=s;diff[k]/=s;h+=q[k]*r[k]*factors[k%18];
                }
                for(size_t k=0;k<x.size();++k)step[k]+=h*diff[k];
                basis.push_back(q);changes.push_back(std::move(diff));
            }
            double lambda=1.;
            for(size_t k=0;k<x.size();++k){
                if(step[k]>0.)lambda=std::min(lambda,.75*y[k]/step[k]);
                if(std::abs(step[k])>0)lambda=std::min(lambda,.30/(factors[k%18]*std::abs(step[k])));
            }
            if(lambda>.02){
                Vec trial=y;
                for(size_t k=0;k<x.size();++k)trial[k]-=lambda*step[k];
                bool ok=true;
                for(int i=0;i<n;++i){
                    for(auto& a:cells[i].pos)if(trial[18*i+7]<=a.curve->T.front() || trial[18*i+7]>=a.curve->T.back())ok=false;
                }
                if(ok){
                    for(int i=0;i<n;++i){
                        auto* z=trial.data()+18*i;
                        for(int j=0;j<8;++j)state[i][j]=z[j];
                        double total=0.;
                        for(int k:gas->layout.neutral)total+=z[k+2];
                        for(int k:gas->layout.neutral)gas->Y[k][i]=z[k+2]/total;
                        gas->Tg[i]=Tg[i]=z[17];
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
        for(int it=1;it<=limit;++it){
            Stopwatch timer;
            freeze();
            report["seconds_prepare"]+=timer.lap();
            CVec sigma(n);
            for(int i=0;i<n;++i){local(i);sigma[i]=cells[i].sigma;}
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
            bool accelerate=!silane && inv==0 && ramp==1 && eta==1 && !moved && err<.05 && get(p,"anderson");
            if(!accelerate){last_delta.clear();last_image.clear();if(!silane || moved || ramp<1.)++resets;}
            report["anderson_resets"]=resets;
            report["seconds_chem_eval"]=seconds_chem;
            report["seconds_moment_interp"]=seconds_interp;
            if(cb){timer.lap();cb(it,report,nullptr);report["seconds_callback"]+=timer.lap();}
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
    }
    Output finish(){
        Output o=std::move(field);
        g.diagnose(o);
        auto& s=o.stats;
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
        if constexpr(silane)gas->finish(o);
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
    require(net.gas==15 && net.surf==2 && net.n==18 && !get(p,"secondary_emission"),"Invalid silane mechanism");
    CoupledDriver<6> solver(m,p,media,net,initial,provider);
    solver.iterate(cb);
    return solver.finish();
}
} // namespace ef::coupled
