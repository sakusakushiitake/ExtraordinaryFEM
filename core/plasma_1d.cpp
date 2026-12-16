#include "electronegative.hpp"
#include <Eigen/Dense>

namespace ef::charged {
// Constant pair source S, cold ions born at rest. Length unit L=n0*cs/S,
// t=x/L, psi=(phi0-phi)/Te, H=(u/cs)^2. Continuity gives Gamma=t,
// and the inertial momentum equation is (t^2 H)'=2 t^2 psi'.
// The first absorbing wall that meets the specified voltage or current
// closes the free-length problem. No acoustic condition enters this solve.
Fields sheath_reference(const Values& p){
    double T=p.at("Te"),Tm=p.at("Tminus"),n0=p.at("ne"),mass=p.at("mass"),S=p.at("source");
    double alpha=p.at("alpha"),D=get(p,"electron_D"),resolution=p.at("step_debye");
    bool drift=get(p,"sg")!=0;
    require(n0>0 && T>Tm && Tm>0 && mass>0 && S>0 && alpha>=0 &&
        resolution>0 && resolution<=.3 && (!drift || D>0),"Invalid sheath reference");
    double cs=std::sqrt(q*T/mass),length=n0*cs/S;
    double delta=std::sqrt(eps0*T/(q*n0))/length;
    double h=delta*resolution,thermal=std::sqrt(mass/(2*pi*me)),tau=Tm/T;
    bool floating=!p.contains("wall_drop");
    double voltage=get(p,"wall_drop")/T;
    require(floating || voltage>0,"inverse sheath unsupported");
    struct alignas(32) Point1 {double x=0,y=0,E=0,H=0,e=1,p=0,b=0;};
    Point1 a;a.p=1.+alpha;a.b=alpha;
    auto advance=[&](double step){
        double x=a.x+step,r=a.x/x,g=2*(1+r+r*r)/3.;
        double dy=a.x?step*a.E:.75*sq(step/(1.+alpha));
        double k=sq(step/delta),f=drift?(a.x+.5*step)*step*length*cs/D:0.;
        for(int it=0;it<48;++it){
            double H=sq(r)*a.H+g*dy;
            require(H>0,"Inertial flow reversal");
            double pos=x/std::sqrt(H);
            // SG inversion for the known electron flux S*x; zero normal
            // negative-ion flux (fully reflecting) gives the exact exponential.
            double B=bernoulli(-dy);
            double e=a.e*std::exp(-dy)-f/B;
            double b=drift?a.b*bernoulli(dy/tau)/bernoulli(-dy/tau):a.b*std::exp(-dy/tau);
            double res=dy-step*a.E-k*(pos-e-b);
            if(std::abs(res)<2.e-15){
                require(e>0 && dy>0,"Nonmonotone or electron-starved sheath");
                return Point1{x,a.y+dy,dy/step,H,e,pos,b};
            }
            double de=-a.e*std::exp(-dy)-f*bernoulli_derivative(-dy,B)/sq(B);
            dy-=res/(1.+k*(.5*g*pos/H+de-b/tau));
        }
        throw std::runtime_error("Sheath step failed. Refine the Debye grid");
    };
    auto wall=[&](Point1 s){return floating?s.x-thermal*s.e:s.y-voltage;};
    Fields out;
    auto add=[&](Point1 s){
        out["x"].push_back(s.x*length);out["potential_drop"].push_back(s.y*T);
        out["positive"].push_back(s.p*n0);out["electron"].push_back(s.e*n0);
        out["negative"].push_back(s.b*n0);out["velocity"].push_back(cs*std::sqrt(s.H));
        out["field"].push_back(s.E*T/length);
    };
    add(a);
    double sonic=-1,space=-1,match=-1,curvature=-1,best=-1,front=-1;
    double maxPoisson=0.,maxMomentum=0.,maxContinuity=0.,integral_e=0.,integral_b=0.,local=0.;
    Point1 edge;
    int transitions=0;double first_sonic=-1.;
    auto bohm=[&](Point1 s){return s.H*(s.e+s.b/tau)/s.p-1.;};
    for(int j=1;j<=500000;++j){
        Point1 b=advance(h);
        bool last=wall(b)>=0.;
        if(last){
            double lo=0.,hi=h;
            for(int k=0;k<48;++k){
                double mid=std::midpoint(lo,hi);
                if(wall(advance(mid))>0.)hi=mid;else lo=mid;
            }
            b=advance(hi);
        }
        double dx=b.x-a.x,r=a.x/b.x;
        double rho=b.p-b.e-b.b;
        maxPoisson=std::max(maxPoisson,std::abs((b.E-a.E)*dx-sq(dx/delta)*rho));
        maxMomentum=std::max(maxMomentum,std::abs(b.H-r*r*a.H-2*(1+r+r*r)/3*(b.y-a.y)));
        maxContinuity=std::max(maxContinuity,std::abs(b.p*std::sqrt(b.H)-b.x));
        integral_e+=dx*(a.e+b.e)/2;integral_b+=dx*(a.b+b.b)/2;
        local+=dx*(a.b/a.e+b.b/b.e)/2;
        if(front<0 && a.b>=a.e && b.b<b.e)front=a.x+dx*(a.b-a.e)/(a.b-a.e-b.b+b.e);
        if(space<0 && rho>.01*b.p)space=b.x;
        if(match<0 && rho>.001*b.p)match=b.x;
        if(rho>best){curvature=b.x;best=rho;}
        if(bohm(a)<0 && bohm(b)>=0){
            // Record the outermost sonic transition, including double layers.
            double w=-bohm(a)/(bohm(b)-bohm(a));
            sonic=a.x+w*dx;
            if(!transitions++)first_sonic=sonic;
            edge={sonic,std::lerp(a.y,b.y,w),0.,std::lerp(a.H,b.H,w),std::lerp(a.e,b.e,w),
                  std::lerp(a.p,b.p,w),std::lerp(a.b,b.b,w)};
        }
        a=b;add(a);
        if(last)break;
        if(j==500000)throw std::runtime_error("No wall in reference domain");
    }
    require(sonic>0,"No sonic crossing before wall");
    auto save=[&](std::string key,double x){out[key]={x};};
    save("alpha_0",alpha);save("alpha_s",edge.b/edge.e);
    save("alpha_inventory",integral_b/integral_e);save("alpha_local_avg",local/a.x);
    save("sonic_crossings",transitions);save("first_sonic",length*first_sonic);
    save("x_bohm",length*sonic);save("x_space_charge",length*space);
    save("x_curvature",length*curvature);save("x_quasineutral",length*match);
    if(front>=0)save("x_front",front*length);
    save("wall_position",a.x*length);save("wall_drop",T*a.y);save("sheath_drop",T*(a.y-edge.y));
    save("edge_velocity",cs*std::sqrt(edge.H));save("edge_electron",edge.e*n0);
    save("ion_flux",n0*cs*a.x);save("electron_flux",n0*cs*thermal*a.e);
    save("floating_error",std::abs(a.x-thermal*a.e)/a.x);
    save("poisson_defect",maxPoisson);save("momentum_defect",maxMomentum);save("continuity_defect",maxContinuity);
    save("debye_ratio",delta);
    return out;
}

namespace {
using Row=Eigen::Matrix<double,7,1>;
using Mat=Eigen::Matrix<double,7,7>;
using State=std::vector<Row>;
constexpr int temp=6;
struct Local {
    Vec n;
    double mu,D,cost,attachment,dmu,dD,dcost;
    chem::Rates rates;
};
struct System {
    const chem::Network& net;
    const moment::FrozenRateView& view;
    const Values& cfg;
    const Fields& data;
    int cells;
    double L,dx,scale,N,Tg,Tm,power;
    Layout layout{{-1,1,1,1,-1}};
    moment::Position position;
    Vec mu,reference;
    Int active,ratecol,losscol,losstarget;
    std::vector<std::string> channels;
    int mobility,diffusion,recoil;
    std::vector<Mat> lower,diag,upper;
    State rhs;
    Fields out;
    Vec velocities;
    Boundary wall{BoundaryKind::floating_conductor,0.,0.,0.};

    System(const chem::Network& network,const moment::FrozenRateView& v,const Values& p,const Fields& args)
        :net(network),view(v),cfg(p),data(args),cells(int(p.at("cells"))),L(p.at("length")),dx(L/cells),
         scale(p.at("scale")),N(p.at("density")),Tg(p.at("Tg")),Tm(p.at("Tminus")),power(p.at("power")),
         position(v.locate(args.at("point"))),mu(args.at("mobility")),reference(args.at("density")),
         active(5,1),lower(cells),diag(cells),upper(cells),rhs(cells),velocities(args.at("ratios")){
        require(cells>=4 && cells<=4096 && L>0 && scale>0 && N>0 && Tg>0 && Tm>0 && power>0 &&
                net.gas>=8 && net.gas==net.n && mu.size()==4 && (velocities.empty() || velocities.size()==3),
                "Invalid matched problem");
        chem::nonnegative(reference,net.gas);
        for(double m:mu)require(m>0,"Positive per-charge mobility required");
        for(int i=0;i<5;++i)require(layout.charge[i]==net.invariants[net.nel][i],"Charge layout mismatch");
        for(int i=5;i<net.gas;++i)require(!net.invariants[net.nel][i],"Expected prescribed neutral reservoirs");
        if(reference[5]==0)active[1]=0;
        if(reference[6]==0 && reference[7]==0)active[2]=active[3]=active[4]=0;
        if(reference[6]==0)active[2]=active[4]=0;
        if(reference[7]==0)active[3]=0;
        if(!get(cfg,"eta",1.))active[4]=0;
        recoil=v.columns.at("recoil_energy_N");
        for(auto& r:net.events)if(!r.moment.empty()){
            channels.push_back(r.moment);ratecol.push_back(v.columns.at(r.moment));
        }
        for(auto& [name,id]:v.columns)if(name.starts_with("loss/")){
            int j=name.starts_with("loss/Ar/")?5:name.starts_with("loss/O2/")?6:7;
            losscol.push_back(id);losstarget.push_back(j);
        }
        mobility=v.columns.at("mobility_N");diffusion=v.columns.at("diffusion_N");
        wall.reflection=get(p,"reflection");wall.emission=get(p,"emission");
    }
    Local local(const Row& x)const{
        Vec n=reference;
        for(int i=0;i<5;++i)n[i]=x[i+1]*scale;
        moment::Sample v(position,x[temp]);
        Values rates,derivatives;
        for(size_t i=0;i<channels.size();++i){
            rates[channels[i]]=v.get(ratecol[i]);
            derivatives[channels[i]]=v.get(ratecol[i],true);
        }
        Vec none;
        double z2=n[1]+n[2]+n[3]+n[4];
        chem::RateContext ctx{x[temp],Tg,n[0],z2,rates,derivatives,none};
        auto chemistry=net.evaluate(n,Tg,x[temp],false,&ctx);
        double cost=N*v.get(recoil),dCost=N*v.get(recoil,true);
        for(size_t i=0;i<losscol.size();++i){
            cost+=n[losstarget[i]]*v.get(losscol[i]);
            dCost+=n[losstarget[i]]*v.get(losscol[i],true);
        }
        double att=n[6]*v.get(view.columns.at("loss/O2/52"));
        return {std::move(n),v.get(mobility)/N,v.get(diffusion)/N,cost,att,
                v.get(mobility,true)/N,v.get(diffusion,true)/N,dCost,std::move(chemistry)};
    }
    Row boundary(const Row& x,double& drop)const{
        Vec mass={net.mass[1],net.mass[2],net.mass[3]};
        auto u=Boundary::bohm(mass,{1.,1.,1.},{x[2],x[3],x[4]},x[1],x[temp],x[5]/Tm,velocities);
        Row f=Row::Zero();
        for(int i=0;i<3;++i)f[i+2]=x[2+i]*u[i];
        double pos=f[2]+f[3]+f[4];
        drop=wall.drop(pos,x[1],x[5],x[temp],Tm,net.mass[4]);
        f[5]=Boundary::incident(IncidentLaw::negative_ion_barrier,x[5],net.mass[4],Tm,drop,0.,wall.reflection);
        f[1]=pos-f[5];
        double emitted=pos*wall.emission;
        f[temp]=(f[1]+emitted)*(2*x[temp]+drop)-emitted*(get(cfg,"secondary_energy")+drop);
        return f;
    }
    // Charged face fluxes and energy; E dot particle current is split
    // equally on the neighbouring volumes. Only Te columns need the
    // transport coefficient sensitivities.
    void face(int i,const Row& l,const Row& r,const Local& a,const Local& b,bool jac,double& work){
        Row flux=Row::Zero();
        Mat A=Mat::Zero(),B=Mat::Zero();
        double dv=l[0]-r[0];
        flux[0]=dv/dx;
        A(0,0)=1./dx;B(0,0)=-1./dx;
        for(int j=0;j<5;++j){
            double mobility_j=j?mu[j-1]:.5*(a.mu+b.mu);
            double theta=j==4?Tm:kb*Tg/q;
            double tl=j?theta:a.D/a.mu,tr=j?theta:b.D/b.mu;
            auto f=layout.face(j,l[j+1],r[j+1],1./dx,dv,tl,tr,mobility_j);
            flux[j+1]=f.value(l[j+1],r[j+1]);
            A(j+1,0)=f.derivative;B(j+1,0)=-f.derivative;
            A(j+1,j+1)=f.to;B(j+1,j+1)=-f.from;
            if(!j && jac){
                double t=.5*(tl+tr),x=std::log(tr/tl)+dv/t;
                auto deriv=[&](double dtl,double dtr,double dm){
                    double dt=.5*(dtl+dtr);
                    double dPe=dtr/tr-dtl/tl-dv*dt/sq(t);
                    return flux[1]*(dt/t+dm/mobility_j)+mobility_j*t/dx*dPe*
                        (l[1]*bernoulli_derivative(x,bernoulli(x))+r[1]*bernoulli_derivative(-x,bernoulli(-x)));
                };
                A(1,temp)=deriv((a.dD-tl*a.dmu)/a.mu,0.,.5*a.dmu);
                B(1,temp)=deriv(0.,(b.dD-tr*b.dmu)/b.mu,.5*b.dmu);
            }
        }
        double meanT=.5*(l[temp]+r[temp]),diffT=(l[temp]-r[temp])/dx;
        double k=.5*(l[1]*a.D+r[1]*b.D);
        flux[temp]=2.5*(meanT*flux[1]+k*diffT);
        if(jac){
            A.row(temp)=2.5*meanT*A.row(1);B.row(temp)=2.5*meanT*B.row(1);
            A(temp,1)+=1.25*a.D*diffT;B(temp,1)+=1.25*b.D*diffT;
            A(temp,temp)+=2.5*(.5*flux[1]+k/dx+.5*l[1]*a.dD*diffT);
            B(temp,temp)+=2.5*(.5*flux[1]-k/dx+.5*r[1]*b.dD*diffT);
            diag[i]+=A;upper[i]+=B;lower[i+1]-=A;diag[i+1]-=B;
            auto add=[&](Mat& M,const Mat& d,double sign){
                M.row(temp)+=.5*dv*d.row(1);
                M(temp,0)+=sign*.5*flux[1];
            };
            add(diag[i],A,1.);add(upper[i],B,-1.);
            add(lower[i+1],A,1.);add(diag[i+1],B,-1.);
        }
        rhs[i]+=flux;rhs[i+1]-=flux;
        rhs[i][temp]+=.5*dv*flux[1];rhs[i+1][temp]+=.5*dv*flux[1];
        work-=dv*flux[1];
    }
    double assemble(const State& x,const State& previous,double inv,bool jac,bool audit=false){
        double work=0.,volume_loss=0.,attachment=0.,supply=power/(q*scale);
        double ion_work=0.,recomb_loss=0.,elastic=0.;
        Vec source(net.n),gross(5),events(net.events.size());
        std::vector<Local> data;
        data.reserve(cells);
        for(int i=0;i<cells;++i){
            data.push_back(local(x[i]));
            auto& s=data.back();
            Vec old(5);
            for(int j=0;j<5;++j)old[j]=previous[i][j+1]*scale;
            auto loc=layout.local(s.rates,s.n,old,net.n,dx,inv);
            auto& r=rhs[i];auto& J=diag[i];
            r.setZero();J.setZero();lower[i].setZero();upper[i].setZero();
            r[0]=Layout::poisson(loc.charge,dx);
            for(int j=0;j<5;++j){
                J(0,j+1)=Layout::poisson(scale*layout.charge[j],dx);
                r[j+1]=loc.residual[j]/scale;
                for(int k=0;k<5;++k)J(j+1,k+1)=loc.jac[j*5+k];
                J(j+1,temp)=-dx*s.rates.dTe[j]/scale;
                gross[j]+=dx*(s.rates.production[j]+s.rates.loss[j])/scale;
            }
            for(int j=0;j<net.n;++j)source[j]+=dx*s.rates.source[j];
            if(audit)for(size_t j=0;j<events.size();++j)events[j]+=dx*s.rates.rates[j];
            // For the Maxwellian DR fit k ~ Te^-1/2, the removed mean
            // energy is 1.5 Te + Te^2 d(log k)/dTe = Te.
            double dr=dx*s.rates.rates.at(int(cfg.at("recomb_index")))/scale*x[i][temp];
            recomb_loss+=dr;
            volume_loss+=dx*x[i][1]*s.cost+dr;
            if(audit)elastic+=dx*x[i][1]*N*moment::Sample(position,x[i][temp]).get(recoil);
            attachment+=dx*x[i][1]*s.attachment;
            r[temp]=dr+dx*(x[i][1]*s.cost-supply/L+
                       1.5*inv*(x[i][1]*x[i][temp]-previous[i][1]*previous[i][temp]));
            J(temp,1)=dx*(s.cost+1.5*inv*x[i][temp]);
            J(temp,temp)=dx*x[i][1]*(s.dcost+1.5*inv)+.5*dr/x[i][temp];
            J(temp,1)+=dr/x[i][1];
            if(x[i][3]>0.)J(temp,3)+=dr/x[i][3];
        }
        for(int i=0;i<cells-1;++i)face(i,x[i],x[i+1],data[i],data[i+1],jac,work);
        if(audit)for(int i=0;i+1<cells;++i)for(int j=1;j<5;++j){
            double t=j==4?Tm:kb*Tg/q,dv=x[i][0]-x[i+1][0];
            auto face_j=layout.face(j,x[i][1+j],x[i+1][1+j],1./dx,dv,t,t,mu[j-1]);
            ion_work+=dv*layout.charge[j]*face_j.value(x[i][1+j],x[i+1][1+j]);
        }
        double drop=0.;
        auto wf=boundary(x.back(),drop);
        rhs.back()+=wf;
        if(jac)for(int j=1;j<7;++j){
            Row y=x.back();
            double step=1.e-7*std::max(1.e-5,y[j]),unused;
            y[j]+=step;
            diag.back().col(j)+=(boundary(y,unused)-wf)/step;
        }
        double velocity=std::sqrt(q*3./net.mass[1]);
        double poisson=0.,charge=0.,energy=0.,positive=0.;
        Vec species(5);
        for(int i=0;i<cells;++i){
            auto& r=rhs[i];
            poisson+=std::abs(r[0])*eps0/(q*scale*L);
            for(int j=0;j<5;++j)species[j]+=std::abs(r[j+1]);
            energy+=std::abs(r[temp]);
            layout.current_row(r);
            charge+=std::abs(r[1]);
            if(jac){
                layout.current_row(diag[i]);layout.current_row(lower[i]);layout.current_row(upper[i]);
            }
            for(int j=1;j<5;++j)if(!active[j]){
                r[j+1]=x[i][j+1];
                diag[i].row(j+1).setZero();diag[i](j+1,j+1)=1.;
                upper[i].row(j+1).setZero();lower[i].row(j+1).setZero();
            }
        }
        // Gauge removes only the linearly dependent sum of current rows.
        if(jac){
            rhs[0][1]=x[0][0];diag[0].row(1).setZero();diag[0](1,0)=1.;
            upper[0].row(1).setZero();
        }
        double number=0.;
        for(auto& v:x)number+=v[1]*dx/L;
        double frequency=0.;
        for(int j=0;j<5;++j){
            double norm=gross[j]+std::abs(wf[j+1]);
            frequency+=norm;
            species[j]/=std::max(norm,1.e-14*velocity);
            positive=std::max(positive,species[j]);
        }
        poisson/=number;
        charge/=std::max(frequency,1.e-14);
        energy/=supply;
        if(audit){
            auto save=[&](std::string key,double val){out[key]={val};};
            save("poisson_error",poisson);save("current_error",charge);
            save("electron_residual",species[0]);save("species_error",positive);
            save("energy_local_residual",energy);save("pseudo_inverse_dt",inv);
            save("attachment_W_m2",q*scale*attachment);
            save("volume_loss_W_m2",q*scale*volume_loss);
            save("wall_W_m2",q*scale*wf[temp]);save("electric_work_W_m2",q*scale*work);
            save("ion_work_W_m2",q*scale*ion_work);save("recombination_W_m2",q*scale*recomb_loss);
            save("recoil_W_m2",q*scale*elastic);
            save("total_energy_error",(supply-ion_work-volume_loss-wf[temp])/supply);
            save("power_W_m2",power);save("energy_error",(supply+work-volume_loss-wf[temp])/supply);
            save("sheath_drop",drop);
            out["events"]=events;out["species_residual"]=species;out["integrated_source"]=source;
            double current=0.,total=0.,res=0.,e=0.,b=0.,avg=0.;
            for(int j=0;j<5;++j){
                current+=layout.charge[j]*wf[j+1];
                total+=std::abs(wf[j+1]);
                res+=std::abs(wf[j+1]-source[j]/scale);
                out["wall_flux"].push_back(wf[j+1]*scale);
            }
            save("particle_error",res/frequency);save("wall_current_error",std::abs(current)/total);
            double front=-1.;
            for(int i=0;i<cells;++i){
                double alpha=x[i][5]/x[i][1];
                out["x"].push_back((i+.5)*dx);
                out["alpha"].push_back(alpha);
                out["potential"].push_back(x[i][0]-x.back()[0]+drop);
                out["Te"].push_back(x[i][temp]);
                for(int j=0;j<5;++j)out["n"+std::to_string(j)].push_back(x[i][1+j]*scale);
                if(i && out["alpha"][i-1]>=1. && alpha<1.)
                    front=dx*(i-.5+(out["alpha"][i-1]-1.)/(out["alpha"][i-1]-alpha));
                e+=x[i][1];b+=x[i][5];avg+=alpha;
            }
            save("alpha_0",out["alpha"].front());save("alpha_s",out["alpha"].back());
            save("alpha_inventory",b/e);save("alpha_local_avg",avg/cells);
            if(front>=0.)save("x_front",front);
        }
        return std::max({poisson,charge,energy,positive});
    }
    State direction(){
        State d(cells);
        for(int i=0;i<cells;++i){
            if(i){
                diag[i].noalias()-=lower[i]*upper[i-1];
                rhs[i].noalias()-=lower[i]*d[i-1];
            }
            // Solve the seven diagonal pivots in double, with row equilibration.
            for(int j=0;j<7;++j){
                double weight=diag[i].row(j).cwiseAbs().maxCoeff();
                require(weight>0.,"Zero charge row");
                diag[i].row(j)/=weight;upper[i].row(j)/=weight;rhs[i][j]/=weight;
            }
            auto lu=diag[i].partialPivLu();
            d[i]=lu.solve(rhs[i]);upper[i]=lu.solve(upper[i]).eval();
            require(d[i].allFinite(),"Singular 1D block");
        }
        for(int i=cells-2;i>=0;--i)d[i].noalias()-=upper[i]*d[i+1];
        return d;
    }
    Fields solve(){
        State x(cells),trial(cells);
        auto& seed=data.at("state");
        require(int(seed.size())==cells*7,"Expected nodal states");
        for(int i=0;i<cells;++i)for(int j=0;j<7;++j){
            x[i][j]=seed[7*i+j];
            require(std::isfinite(x[i][j]) && (!j || x[i][j]>=0.) &&
                ((j!=1 && j!=temp) || x[i][j]>0.),"Invalid initial state");
        }
        const auto initial=x;
        double inv=cfg.at("inverse_dt"),tolerance=cfg.at("tolerance");
        int limit=int(cfg.at("limit")),iterations=0;
        bool steady=false,stalled=false;
        while(iterations<limit){
            State old=x;
            for(int k=0;k<20 && iterations<limit;++k){
                ++iterations;
                double before=assemble(x,old,inv,true);
                out["history"].push_back(before);out["history_inverse_dt"].push_back(inv);
                if(before<tolerance){steady=!inv;break;}
                State d=direction();
                double step=1.;
                for(int i=0;i<cells;++i)for(int j=1;j<=temp;++j)
                    if(j==temp || active[j-1])step=Layout::positive_step(x[i][j],-d[i][j],step);
                bool accepted=false;
                for(int l=0;l<32 && step>1.e-14;++l,step*=.5){
                    for(int i=0;i<cells;++i){
                        trial[i]=x[i]-step*d[i];
                        for(int j=1;j<5;++j)if(!active[j])trial[i][j+1]=0.; // eliminated unknowns
                    }
                    try{
                        double after=assemble(trial,old,inv,false);
                        if(after<before*(1.-.0001*step) || after<tolerance){
                            accepted=true;x.swap(trial);break;
                        }
                    }catch(const std::invalid_argument&){/* outside the frozen branch: backtrack */}
                }
                if(!accepted){stalled=true;break;}
            }
            if(stalled && inv>0. && iterations<limit){
                // A transient stage can be harder than the stationary one
                // on a fine grid. Retry the original state once without
                // pseudo time, preserving both history and work budget.
                out["stationary_retry"]={double(iterations)};
                stalled=false;inv=0.;x=initial;continue;
            }
            if(steady || stalled || !inv)break;
            inv=inv<=2.e3?0.:inv*.25;
        }
        double error=assemble(x,x,0.,false,true);
        for(auto& [name,values]:out)for(double value:values)
            require(std::isfinite(value),"Nonfinite diagnostic "+name);
        out["iterations"]={double(iterations)};
        out["converged"]={double(error<tolerance && std::abs(out.at("energy_error")[0])<1.e-5 &&
            std::abs(out.at("total_energy_error")[0])<1.e-5 && out.at("particle_error")[0]<1.e-8 &&
            out.at("current_error")[0]<1.e-9 && out.at("wall_current_error")[0]<1.e-7)};
        out["residual"]={error};out["stalled"]={double(stalled)};
        for(auto& row:x)for(int j=0;j<7;++j)out["state"].push_back(row[j]);
        return out;
    }
};
}
Fields matched(const chem::Network& net,const moment::FrozenRateView& view,const Values& config,const Fields& data){
    require(config.at("cells")>=4 && config.at("cells")<=4096 && config.at("limit")>=1 &&
            config.at("limit")<=2000 && config.at("inverse_dt")>=0 && config.at("tolerance")>0,"Invalid controls");
    return System(net,view,config,data).solve();
}
} // namespace ef::charged
