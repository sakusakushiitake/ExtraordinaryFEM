// Fully implicit RF drift-diffusion and electron energy in a planar gap.
// Densities are positive log variables.  Each element contributes to a
// block tridiagonal system.  All Jacobian entries, including wall fluxes,
// are differentiated locally.  SI throughout, energy units eV per electron.
#include "transport.hpp"
#include <Eigen/Core>
#include <optional>
#include <Eigen/LU>
#include <Eigen/Cholesky>

namespace ef {
namespace rf1d {

constexpr int nv=5;
constexpr double velocity_scale=1000.;
using State=Eigen::Matrix<double,nv,1>;
using Matrix=Eigen::Matrix<double,nv,nv>;
using Line=std::vector<State>;
constexpr double n0=1.e15; // scaling only
enum Index {Electron=0,Ion=1,Energy=2,Potential=3};

struct Jet {
    double v=0;
    std::array<double,2*nv> d{};
    Jet()=default;
    Jet(double a):v(a){}
    Jet(double a,int k):v(a){d[k]=1.;}
    Jet& operator+=(const Jet& b){
        v+=b.v;
        for(int i=0;i<2*nv;++i)d[i]+=b.d[i];
        return *this;
    }
    Jet slope(double a,double b)const{
        Jet out(a);
        for(int i=0;i<2*nv;++i)out.d[i]=b*d[i];
        return out;
    }
    friend Jet operator+(Jet a,const Jet &b){return a+=b;}
    friend Jet operator-(Jet a,const Jet &b){
        a.v-=b.v;
        for(int i=0;i<2*nv;++i)a.d[i]-=b.d[i];
        return a;
    }
    friend Jet operator-(const Jet& a){return a.slope(-a.v,-1.);}
    friend Jet operator*(const Jet& a,const Jet& b){
        Jet c(a.v*b.v);
        for(int i=0;i<2*nv;++i)c.d[i]=a.v*b.d[i]+b.v*a.d[i];
        return c;
    }
    friend Jet operator*(double a,const Jet& b){return b.slope(a*b.v,a);}
    friend Jet operator*(const Jet& a,double b){return b*a;}
    friend Jet operator/(const Jet& a,double b){return a*(1./b);}
    friend Jet operator/(const Jet& a,const Jet& b){
        double t=1./b.v;
        return a*b.slope(t,-t*t);
    }
    friend Jet exp(const Jet& a){double t=std::exp(a.v);return a.slope(t,t);}
};

Jet bernoulli(const Jet& d){
    double t=d.v;
    if(std::abs(t)<.01){
        double u=t*t;
        return d.slope(1.-t*.5+u*(1./12.-u/720.+u*u/30240.),-.5+t*(1./6.-u/180.+u*u/5040.));
    }
    if(t< -50.)return -d;
    if(t>50.)return d*exp(-d);
    double y=t/std::expm1(t);
    return d.slope(y,(y/t)*(1.-y-t));
}

// Piecewise polynomials (ascending powers), energy on the abscissa.
// Tables may have distinct knots and interpolation laws.
struct Table{
    const Vec& x;
    const Vec& c;
    bool extrapolate;
    Table(const Fields& tables,const std::string& name,bool extrap):
        x(tables.at(name+"_energy")),c(tables.at(name+"_coefficients")),extrapolate(extrap){
        require(x.size()>=2 && x.size()<=100000 && c.size()==(x.size()-1)*4,
                "Invalid RF interpolation table: "+name);
        require(std::adjacent_find(x.begin(),x.end(),std::greater_equal<double>{})==x.end(),
                "RF coefficient energy grid must increase");
        for(double v:c)require(std::isfinite(v),"Invalid RF coefficient");
        for(double v:x)require(std::isfinite(v),"Invalid RF energy");
    }
    Jet operator()(const Jet& u) const{
        bool clamp=!extrapolate && (u.v<x.front() || u.v>x.back());
        double energy=clamp?std::clamp(u.v,x.front(),x.back()):u.v;
        int k=std::clamp(int(std::upper_bound(x.begin(),x.end(),energy)-x.begin())-1,0,int(x.size())-2);
        double t=energy-x[k];
        auto a=&c[4*k];
        double y=a[0]+t*(a[1]+t*(a[2]+t*a[3]));
        if(y<=0.)return Jet(0.);
        return u.slope(y,clamp?0.:a[1]+t*(2*a[2]+t*3*a[3]));
    }
};

struct Coefficients{
    Table mobility,diffusion,ionization,loss;
    double ion_cost;
    int moment_type;
    std::optional<Table> pressure,energy_pressure,energy_mobility,energy_diffusion;
    Coefficients(const Fields& t,bool extrap,double cost,int type):
        mobility(t,"mobility",extrap),diffusion(t,"diffusion",extrap),
        ionization(t,"ionization",extrap),loss(t,"loss",extrap),ion_cost(cost),moment_type(type){
        if(type==2){
            pressure.emplace(t,"pressure",false);
            energy_pressure.emplace(t,"energy_pressure",false);
            energy_mobility.emplace(t,"energy_mobility",false);
            energy_diffusion.emplace(t,"energy_diffusion",false);
        }
    }
};

struct Row {
    Matrix left,diag,right;
    State residual;
    void clear(){
        left.setZero();diag.setZero();right.setZero();residual.setZero();
    }
    void add(int side,int k,const Jet& a){
        residual[k]+=a.v;
        Matrix &l=side?left:diag,&u=side?diag:right;
        for(int j=0;j<nv;++j){
            l(k,j)+=a.d[j];u(k,j)+=a.d[j+nv];
        }
    }
    void reset_voltage(){
        residual[Potential]=0.;
        left.row(Potential).setZero();diag.row(Potential).setZero();right.row(Potential).setZero();
    }
};

struct Record {
    // Directions for wall particles are outward. Electric fields and
    // conventional current are positive along the coordinate, left to right.
    double displacement[2]{},current[2]{},electron[2]{},ion[2]{},wall_energy[2]{};
    double source=0.,loss=0.,heating=0.,ion_heating=0.,e_content=0.,i_content=0.,w_content=0.;
    double error=0.,max_mean=0.,min_mean=1.e100;
};

struct Solver{
    const Vec& x;
    int n;
    Coefficients cf;
    bool fem,consistent_mass,inertia,becker,frost;
    double ion_mass,sound,gas_number;
    double charge,permittivity,mass,mui,di,gamma,ground,secondary,cap;
    double dt,omega,amplitude,initial_angle,offset,background,birth_ev;
    double tol,a0=1.,a1=-1.,a2=0.,drive=0.;
    int max_newton,newton_count=0,order;
    int max_depth=0,retries=0,total_substeps=0,deepest=0;
    double thermal_floor,reg_flux=0.,closure_density,closure_energy;
    double nominal_dt,prior_dt=0.,error_floor=0.,residual_e=0.,residual_w=0.,peak_e=0.,peak_w=0.;
    int worst_row=0,worst_var=0;
    Line now,prev,older,change,scales;
    bool trust=false;
    std::vector<Row> rows;
    Record last,old,cur;
    Vec field,sources,joule,heavy;
    double drive1,drive2;
    Solver(const Values& v,const Fields& state,const Fields& tables):
        x(state.at("z")),n((int)x.size()),cf(tables,get(v,"extrapolate")>0,get(v,"ion_cost"),int(get(v,"moment_type"))),
        fem(get(v,"log_fem")>0),consistent_mass(get(v,"conservative_time")>0),
        inertia(get(v,"ion_inertia")>0.),becker(get(v,"becker_wall")>0.),frost(get(v,"ion_frost")>0.),
        ion_mass(39.948*amu),sound(std::sqrt(kb*get(v,"gas_temperature",300.)/ion_mass)),
        gas_number(get(v,"pressure",133.322)/(kb*get(v,"gas_temperature",300.))),
        charge(get(v,"charge",q)),permittivity(get(v,"permittivity",eps0)),mass(get(v,"mass",me)),
        mui(get(v,"mui")),di(get(v,"di")),gamma(get(v,"secondary_emission")),
        ground(get(v,"ground_emission",gamma)),secondary(get(v,"secondary_ev",1.)),cap(get(v,"capacitance_per_area")),
        dt(get(v,"dt")),omega(2*pi*get(v,"bias_frequency")),amplitude(get(v,"bias_voltage")),
        initial_angle(get(v,"initial_angle")),offset(get(v,"offset_voltage")),
        background(get(v,"background_pairs")/n0),birth_ev(get(v,"birth_ev",3.88)),
        tol(get(v,"newton_tolerance",1.e-9)),max_newton(int(get(v,"max_newton",35))),
        order(int(get(v,"time_order",2))),now(n),prev(n),older(n),change(n),scales(n),rows(n),
        field(n),sources(n),joule(n),heavy(n){
        nominal_dt=dt;
        thermal_floor=get(v,"energy_floor")/n0;
        closure_density=get(v,"closure_density")/n0;
        closure_energy=get(v,"closure_energy",3.88);
        require(closure_density>=0. && closure_energy>0.,"Unphysical electron tail closure");
        require(thermal_floor>=0. && (!fem || !thermal_floor),"Energy conduction regularization requires SG");
        max_depth=int(get(v,"step_refinement"));
        trust=get(v,"conservative_newton",double(cf.moment_type==2))>0.;
        error_floor=get(v,"absolute_current_tolerance",0.)/(n0*charge);
        require(max_depth>=0 && max_depth<=16 && error_floor>=0.,"Invalid RF local time stepping");
        require(n>=4 && n<=10001 && dt>0. && omega>=0. && charge>0. && permittivity>0. && mass>0.,
                "RF solver needs a valid line and time step");
        require(mui>=0. && di>0. && gamma>=0. && gamma<=1. && ground>=0. && ground<=1. && cap>=0. && tol>0. &&
                max_newton>0 && max_newton<=300 && (order==1 || order==2),"Invalid RF solver material or iteration settings");
        for(int j=0;j<n;++j)require(std::isfinite(x[j]) && (!j || x[j]>x[j-1]),"RF grid must increase");
        require(gas_number>0. && sound>0. && (!inertia || mui>0.),"Invalid RF ion data");
        require(!fem || (!inertia && !cf.moment_type),"Momentum and moment fluxes require finite volumes");
        if(state.contains("ion_velocity"))require((int)state.at("ion_velocity").size()==n,"Invalid ion velocity length");
        for(int j=0;j<n;++j){
            now[j][4]=state.contains("ion_velocity")&&inertia?state.at("ion_velocity")[j]/velocity_scale:0.;
            require(std::isfinite(now[j][4]),"Invalid ion velocity");
        }
        int k=0;
        for(auto name:{"ne","ni","energy_density","potential"}){
            auto& a=state.at(name);
            require((int)a.size()==n,"RF initial state length mismatch");
            for(int j=0;j<n;++j){
                require(std::isfinite(a[j]) && (k==3 || a[j]>0.),"Invalid RF initial state");
                now[j][k]=k==3?a[j]:std::log(a[j]/n0);
            }
            ++k;
        }
        prev=older=now;
        drive1=drive2=offset+amplitude*std::sin(initial_angle);
    }

    void add_cell(int j,const Jet (&u)[2][nv],double h,const Jet& efield,int kside,
                  const Jet& concentration,const Jet& ion,const Jet& w,
                  const Jet& rate,const Jet& dissipation,const Jet& eflux,
                  const Jet& iflux,const Jet& wflux,double w0,double w1,double wa){
        Jet eh=-eflux*efield,ih=iflux*efield;
        cur.source+=wa*h*rate.v;
        cur.loss+=wa*h*dissipation.v;
        cur.heating+=wa*h*eh.v;
        cur.ion_heating+=wa*h*ih.v;
        cur.e_content+=wa*h*concentration.v;
        cur.i_content+=wa*h*ion.v;
        cur.w_content+=wa*h*w.v;
        sources[j]+=wa*rate.v;
        joule[j]+=wa*eh.v;
        heavy[j]+=wa*ih.v;
        Jet trg[4];
        Jet vars[3]={concentration,ion,w};
        for(int k=0;k<3;++k){
            if(fem){
                Jet d0=a0*u[0][k]+(a1*prev[j][k]+a2*older[j][k]);
                Jet d1=a0*u[1][k]+(a1*prev[j+1][k]+a2*older[j+1][k]);
                if(consistent_mass){
                    double b=std::exp(w0*prev[j][k]+w1*prev[j+1][k]);
                    double c=std::exp(w0*older[j][k]+w1*older[j+1][k]);
                    trg[k]=(a0*vars[k]+a1*b+a2*c)/dt;
                }else trg[k]=(vars[k]/dt)*(w0*d0+w1*d1);
            }else{
                int ix=j+kside;
                trg[k]=(a0*vars[k]+a1*std::exp(prev[ix][k])+a2*std::exp(older[ix][k]))/dt;
            }
        }
        trg[0]=trg[0]-rate;
        trg[1]=trg[1]-rate;
        trg[2]=trg[2]+dissipation-eh;
        trg[3]=(charge*n0/permittivity)*(concentration-ion);
        for(int side=0;side<2;++side){
            Row &row=rows[j+side];
            double vol=h*wa*(side?w1:w0);
            double flux=side?-wa:wa;
            row.add(side,0,vol*trg[0]+flux*eflux);
            row.add(side,1,vol*trg[1]+flux*iflux);
            row.add(side,2,vol*trg[2]+flux*wflux);
            row.add(side,3,vol*trg[3]+flux*efield);
        }
    }

    static Jet drift(const Jet& diff,const Jet& velocity,const Jet& l,const Jet& r,double h){
        Jet pe=(h*velocity)/diff;
        return (diff/h)*(bernoulli(-pe)*l-bernoulli(pe)*r);
    }
    // Drift-diffusion closures in terms of pressure-like moments.
    // In a spatially uniform field these reduce to their tabulated
    // particle and energy mobilities. Nonuniform pressure is differentiated
    // inside the face flux, including gradients of the transport coefficient.
    struct Moment{Jet be,bw,pe,pw,dw;};
    Moment moment(const Jet& u)const{
        Jet be=cf.mobility(u);
        if(cf.moment_type==2){
            Jet bw=cf.energy_mobility.value()(u);
            return {be,bw,cf.pressure.value()(u),cf.energy_pressure.value()(u),cf.energy_diffusion.value()(u)};
        }
        Jet diff=cf.diffusion(u);
        return {be,(5./3.)*be,diff,(5./3.)*diff,1.};
    }
    Jet evaluation_energy(const Jet& w,const Jet& n)const{
        // Optional smooth continuation of pressure and mobility in vacuum.
        // No artificial source is added to either conservation equation.
        if(!closure_density)return exp(w-n);
        return (exp(w)+closure_energy*closure_density)/(exp(n)+closure_density);
    }
    void moment_flux(const Jet (&u)[2][nv],const Jet& ef,double h,Jet& eflux,Jet& wflux)const{
        auto ul=evaluation_energy(u[0][2],u[0][0]),ur=evaluation_energy(u[1][2],u[1][0]);
        auto a=moment(ul),b=moment(ur);
        Jet prod=ul*ur;
        double gm=std::sqrt(prod.v);
        auto avg=moment(prod.slope(gm,.5/gm));
        if(cf.moment_type==2){
            // Becker et al. 2017, Eqs. (4),(5); bw includes the energy
            // drift weight, dw is e/(m nu_w) without the drift weight.
            // Use an interfacial drift for the pressure variable.
            eflux=drift(avg.be,-avg.be*ef/avg.pe,a.pe*exp(u[0][0]),b.pe*exp(u[1][0]),h);
            wflux=drift(avg.dw,-avg.bw*ef/avg.pw,a.pw*exp(u[0][2]),b.pw*exp(u[1][2]),h);
        }else{
            // DDA 5/3, Eqs. (21),(22). Diffusion acts on D n.
            eflux=drift(1.,-avg.be*ef/avg.pe,a.pe*exp(u[0][0]),b.pe*exp(u[1][0]),h);
            wflux=drift(1.,-avg.bw*ef/avg.pw,a.pw*exp(u[0][2]),b.pw*exp(u[1][2]),h);
        }
    }
    // Conservative isothermal ion continuity and momentum. A two-wave
    // HLL flux upwinds both moments through sheath acceleration. There is
    // no injection momentum for an ion born from a stationary neutral.
    Jet drag(const Jet& field)const{
        double rate=charge/(ion_mass*mui);
        if(!frost)return rate;
        // Khrapak (2019) Eq. 4 / Table I, Ar+ in Ar at ~300 K.
        double b=.007*1.e21/gas_number;
        double y=std::pow(b*std::abs(field.v),1.238);
        double nu=rate*std::pow(1.+y,.5/1.238);
        return field.slope(nu,y>0.?nu*.5/field.v*y/(1.+y):0.);
    }
    Jet drift_mobility(const Jet& field)const{
        if(!frost)return mui;
        return (charge/ion_mass)/drag(field);
    }
    Jet ions(int j,const Jet (&u)[2][nv],double h,const Jet& ef){
        Jet a=exp(u[0][1]),b=exp(u[1][1]);
        Jet va=velocity_scale*u[0][4],vb=velocity_scale*u[1][4];
        Jet left=(va.v<vb.v?va:vb)-sound;
        Jet right=(va.v>vb.v?va:vb)+sound;
        if(left.v>0.)left=0.;
        if(right.v<0.)right=0.;
        double thermal=sound*sound;
        Jet ga=a*va,gb=b*vb;
        Jet massflow=(right*ga-left*gb+left*right*(b-a))/(right-left);
        Jet momflow=(right*(va*ga+thermal*a)-left*(vb*gb+thermal*b)
                     +left*right*(gb-ga))/(right-left);
        for(int side=0;side<2;++side){
            int i=j+side;
            Jet den=side?b:a,flux=side?gb:ga;
            Jet inertial=(a0*flux+velocity_scale*(a1*std::exp(prev[i][1])*prev[i][4]+
                           a2*std::exp(older[i][1])*older[i][4]))/dt;
            Jet force=(charge/ion_mass)*ef*den-drag(ef)*flux;
            rows[i].add(side,4,.5*h*(inertial-force)+(side?-momflow:momflow));
        }
        return massflow;
    }

    void interior(int j){
        double h=x[j+1]-x[j];
        Jet u[2][nv];
        for(int side=0;side<2;++side)
            for(int k=0;k<nv;++k)u[side][k]=Jet(now[j+side][k],side*nv+k);
        Jet efield=(u[0][3]-u[1][3])/h;
        field[j]=efield.v;
        sources[j]=joule[j]=heavy[j]=0.;
        Jet eflux,iflux,wflux;
        if(!fem){
            Jet t=exp(.5*(u[0][2]+u[1][2]-u[0][0]-u[1][0]));
            Jet diffusion=cf.diffusion(t),velocity=-cf.mobility(t)*efield;
            if(diffusion.v<=0.)diffusion=1.e-14;
            if(cf.moment_type)moment_flux(u,efield,h,eflux,wflux);
            else{
                eflux=drift(diffusion,velocity,exp(u[0][0]),exp(u[1][0]),h);
                wflux=(5./3.)*drift(diffusion,velocity,exp(u[0][2]),exp(u[1][2]),h);
            }
            if(thermal_floor){
                // Optional conservative conductivity regularization of the
                // mean energy equation in depleted cells. Units 1/(m s).
                Jet delta=(thermal_floor/h)*(exp(u[0][2]-u[0][0])-exp(u[1][2]-u[1][0]));
                reg_flux=std::max(reg_flux,charge*n0*std::abs(delta.v));
                wflux+=delta;
            }
            iflux=inertia?ions(j,u,h,efield):drift(di,drift_mobility(efield)*efield,exp(u[0][1]),exp(u[1][1]),h);
        }
        constexpr double a=.21132486540518711775;
        for(int g=0;g<2;++g){
            double right=fem?(g?1.-a:a):double(g);
            double left=1.-right;
            Jet vars[3];
            for(int k=0;k<3;++k)vars[k]=exp(left*u[0][k]+right*u[1][k]);
            Jet t=vars[2]/vars[0];
            cur.min_mean=std::min(cur.min_mean,t.v);
            cur.max_mean=std::max(cur.max_mean,t.v);
            Jet source=vars[0]*cf.ionization(t),loss=vars[0]*cf.loss(t)+cf.ion_cost*source;
            // Optional, explicitly accounted, uniform pair creation permits
            // a sensitivity check when the electron tail is fully depleted.
            source+=background;
            loss=loss-background*birth_ev;
            if(fem){
                Jet diffusion=cf.diffusion(t),velocity=-cf.mobility(t)*efield;
                eflux=vars[0]*(velocity-diffusion*((u[1][0]-u[0][0])/h));
                iflux=vars[1]*(drift_mobility(efield)*efield-(di/h)*(u[1][1]-u[0][1]));
                wflux=(5./3.)*vars[2]*(velocity-diffusion*((u[1][2]-u[0][2])/h));
            }
            add_cell(j,u,h,efield,g,vars[0],vars[1],vars[2],source,loss,eflux,iflux,wflux,left,right,.5);
        }
    }

    void wall(int side){
        int j=side?n-1:0,k=side?j-1:j,base=side*nv;
        double sign=side?1.:-1.;
        auto& row=rows[j];
        Jet ne(now[j][0],base),ni(now[j][1],base+1),w(now[j][2],base+2);
        Jet phi(now[j][3],base+3);
        Jet edge=(Jet(now[k][3],3)-Jet(now[k+1][3],nv+3))/(x[k+1]-x[k]);
        Jet disp(row.residual[3]);
        Matrix &l=side?row.left:row.diag,&r=side?row.diag:row.right;
        for(int c=0;c<nv;++c){
            disp.d[c]=l(3,c);disp.d[c+nv]=r(3,c);
        }
        // Displacement directed into the slab. The half-cell space
        // charge in this weak boundary reaction is needed for KCL.
        disp=permittivity*disp;
        cur.displacement[side]=disp.v;
        Jet speed=.25*std::sqrt(16.*charge/(3.*pi*mass))*exp(.5*(w-ne));
        Jet outward=fem?sign*edge:-disp/permittivity;
        Jet ion=outward.v>0.?drift_mobility(outward)*outward*exp(ni):Jet();
        if(inertia){
            Jet outward_speed=sign*velocity_scale*Jet(now[j][4],base+4);
            // Pure outflow is extrapolated. For an incoming characteristic,
            // use a thermal absorbing wall, no ion emission.
            Jet speed_out=outward_speed.v>0.?outward_speed:Jet();
            if(speed_out.v<sound){
                double f=1.-speed_out.v/sound;
                speed_out=speed_out+f*sound/std::sqrt(2.*pi);
            }
            ion=speed_out*exp(ni);
            Jet momentum=ion*speed_out+sound*sound*exp(ni);
            row.add(side,4,sign*momentum);
        }
        double yield=side?ground:gamma;
        Jet electron=speed*exp(ne)-yield*ion;
        Jet energy=(5./3.)*(speed*exp(w)-(secondary*yield)*ion);
        if(becker){
            // Becker et al. Eqs. (29),(30), inward wall drift excluded.
            auto transport=moment(evaluation_energy(w,ne));
            Jet drive_out=outward.v<0.?-outward:Jet();
            electron+=transport.be*drive_out*exp(ne);
            energy+=(transport.bw*drive_out-speed/3.)*exp(w);
        }
        row.add(side,0,electron);
        row.add(side,1,ion);
        row.add(side,2,energy);
        cur.ion[side]=ion.v;
        cur.electron[side]=electron.v;
        cur.wall_energy[side]=energy.v;
        Jet current=(charge*n0)*(electron-ion)
            +(a0*disp+a1*last.displacement[side]+a2*old.displacement[side])/dt;
        cur.current[side]=-sign*current.v;
        row.reset_voltage();
        if(!side && cap>0.){
            Jet supply=(cap/dt)*(a0*(drive-phi)+a1*(drive1-prev[0][3])+a2*(drive2-older[0][3]));
            row.add(side,3,(current-supply)*(dt/(cap*a0)));
        }else row.add(side,3,phi-(side?0.:drive));
    }

    double assemble(bool frozen=false){
        for(auto& r:rows)r.clear();
        cur=Record{};
        reg_flux=0.;
        if(!inertia)for(auto& r:rows)r.diag(4,4)=1.;
        for(int j=0;j<n-1;++j)interior(j);
        for(int side=0;side<2;++side)wall(side);
        double error=0.;
        residual_e=0.;residual_w=0.;
        for(auto& r:rows){
            residual_e+=std::abs(r.residual[0]);
            residual_w+=std::abs(r.residual[2]);
            for(int k=0;k<nv;++k){
                double s=std::max({r.diag.row(k).cwiseAbs().maxCoeff(),r.left.row(k).cwiseAbs().maxCoeff(),
                                   r.right.row(k).cwiseAbs().maxCoeff(),1.e-100});
                auto& scale=scales[&r-rows.data()][k];
                if(!frozen)scale=s;
                double e=std::abs(r.residual[k])/(frozen?scale:s);
                if(!std::isfinite(e))return 1.e100;
                if((k==0 || k==2) && std::abs(r.residual[k])<error_floor && s<error_floor/tol){
                    // Absolute residual test on depleted electron variables.
                    // Retain the previous log value until the continuity or
                    // energy residual becomes significant; never add charge.
                    r.left.row(k).setZero();r.right.row(k).setZero();
                    r.diag.row(k).setZero();r.diag(k,k)=1.;
                    r.residual[k]=0.;
                    continue;
                }
                if(e>error){worst_row=int(&r-rows.data());worst_var=k;error=e;}
            }
        }
        return cur.error=error;
    }

    double correction(){
        for(int j=0;j<n;++j){
            auto& r=rows[j];
            if(j>0){
                r.diag.noalias()-=r.left*rows[j-1].right;
                r.residual.noalias()-=r.left*change[j-1];
            }
            Eigen::PartialPivLU<Matrix> lu(r.diag);
            change[j]=lu.solve(r.residual);
            if(j+1<n)r.right=lu.solve(r.right).eval();
        }
        double step=1.;
        for(int j=n-1;j>=0;--j){
            if(j<n-1)change[j].noalias()-=rows[j].right*change[j+1];
            require(change[j].allFinite(),"Singular phase-resolved RF step. Refine the time grid or use a warmer seed.");
            if(!trust)step=std::min(step,1.8/std::max(1.e-6,change[j].head<3>().cwiseAbs().maxCoeff()));
        }
        return step;
    }

    int one_step(double value,bool startup){
        drive=value;
        // Variable-step BDF2. A large step ratio loses zero stability.
        double rstep=prior_dt>0.?dt/prior_dt:1.;
        a2=order==2 && !startup && rstep<=2.00001?rstep*rstep/(1.+rstep):0.;
        a0=a2==0.?1.:(1.+2.*rstep)/(1.+rstep);a1=-a0-a2;
        // Lift the voltage increment over the full gap. Imposing the
        // predicted jump in the first thin wall element alone creates a
        // spurious, very large field in the Newton starting iterate.
        double l=cap==0.?drive-now[0][3]:0.,r=-now.back()[3];
        for(int j=0;j<n;++j){
            double f=(x[j]-x[0])/(x.back()-x[0]);
            now[j][3]+=(1.-f)*l+f*r;
        }
        double err=assemble();
        int iterations=0;
        while(err>tol && iterations<max_newton){
            double step=correction(),applied=0.,next;
            auto trial=[&](int k,double a){
                // Step directly in densities on growth and limit depletion
                // smoothly. This avoids stalling other nodes when a moving
                // sheath repopulates a previously empty control volume.
                if(k>=3 || !trust)return -a;
                if(a<=.65)return std::log1p(-a);
                return std::max(-8.,std::log(.35)-std::log1p((a-.65)/.35));
            };
            for(;;){
                for(int j=0;j<n;++j)for(int k=0;k<nv;++k)
                    now[j][k]+=trial(k,step*change[j][k])-trial(k,applied*change[j][k]);
                applied=step;
                next=assemble(trust);
                if(next<err || step<(trust?.001:.02))break;
                step*=.5;
            }
            ++iterations;
            err=trust?assemble():next;
        }
        if(err>tol)throw std::runtime_error("Nonlinear RF step did not converge (error="+std::to_string(err)+", node="+std::to_string(worst_row)+", variable="+std::to_string(worst_var)+", log(n/n0)="+std::to_string(now[worst_row][0])+", energy="+std::to_string(std::exp(now[worst_row][2]-now[worst_row][0]))+"). Increase resolution or improve the initial state");
        prior_dt=dt;
        peak_e=std::max(peak_e,charge*n0*residual_e);
        peak_w=std::max(peak_w,charge*n0*residual_w);
        ++total_substeps;
        newton_count+=iterations;
        older.swap(prev);prev=now;
        old=last;last=cur;
        drive2=drive1;drive1=drive;
        return iterations;
    }

    int advance(double angle,bool startup,int depth=0){
        dt=std::ldexp(nominal_dt,-depth);
        double value=offset+amplitude*std::sin(angle);
        try{
            int niter=one_step(value,startup);
            deepest=std::max(deepest,depth);
            return niter;
        }catch(const std::exception&){
            if(depth>=max_depth)throw;
            now=prev;
            double half_angle=angle-.5*omega*dt;
            ++retries;
            int count=advance(half_angle,startup,depth+1);
            return count+advance(angle,false,depth+1);
        }
    }

    void save_profile(Fields& s){
        for(int j=0;j<n;++j){
            auto& u=now[j];
            s["rf_ne"].push_back(n0*std::exp(u[0]));
            s["rf_ni"].push_back(n0*std::exp(u[1]));
            s["rf_energy"].push_back(n0*std::exp(u[2]));
            s["rf_phi"].push_back(u[3]);
            if(inertia)s["rf_vi"].push_back(u[4]*velocity_scale);
        }
        for(int j=0;j<n-1;++j){
            s["rf_E"].push_back(field[j]);
            s["rf_iz"].push_back(n0*sources[j]);
            s["rf_heating"].push_back(charge*n0*joule[j]);
            s["rf_ion_heating"].push_back(charge*n0*heavy[j]);
        }
    }

    void save_step(Fields& s,double time,int count){
        auto& v=cur;
        s["rf_time"].push_back(time);
        s["rf_drive"].push_back(drive);
        s["rf_voltage"].push_back(now[0][3]);
        s["rf_newton"].push_back(count);
        s["rf_error"].push_back(v.error);
        s["rf_regularization_W_m2"].push_back(reg_flux);
        s["rf_max_energy"].push_back(v.max_mean);
        s["rf_min_energy"].push_back(v.min_mean);
        s["rf_electron_column"].push_back(n0*v.e_content);
        s["rf_ion_column"].push_back(n0*v.i_content);
        s["rf_stored"].push_back(charge*n0*v.w_content);
        s["rf_loss"].push_back(charge*n0*v.loss);
        s["rf_production"].push_back(n0*v.source);
        s["rf_e_power"].push_back(charge*n0*v.heating);
        s["rf_i_power"].push_back(charge*n0*v.ion_heating);
        for(int d=0;d<2;++d){
            std::string t=d?"_right":"_left";
            s["rf_J"+t].push_back(v.current[d]);
            s["rf_D"+t].push_back(v.displacement[d]);
            s["rf_Ge"+t].push_back(n0*v.electron[d]);
            s["rf_Gi"+t].push_back(n0*v.ion[d]);
            s["rf_Gw"+t].push_back(charge*n0*v.wall_energy[d]);
        }
        save_profile(s);
    }

    Fields snapshot(int cycle)const{
        Fields f;
        for(auto& k:{"ne","ni","energy_density","potential","older_ne","older_ni","older_energy_density","older_potential"})
            f[k].resize(n);
        f["z"]=x;
        for(int j=0;j<n;++j){
            int k=0;
            for(auto name:{"ne","ni","energy_density","potential"}){
                f.at(name)[j]=k<3?n0*std::exp(prev[j][k]):prev[j][k];
                f.at(std::string("older_")+name)[j]=k<3?n0*std::exp(older[j][k]):older[j][k];
                ++k;
            }
        }
        if(inertia)for(int j=0;j<n;++j){
            f["ion_velocity"].push_back(velocity_scale*prev[j][4]);
            f["older_ion_velocity"].push_back(velocity_scale*older[j][4]);
        }
        f["rf_prior_dt"]={prior_dt};
        f["rf_history"]={last.displacement[0],last.displacement[1],old.displacement[0],old.displacement[1],
                         drive1,drive2,double(cycle),amplitude};
        return f;
    }
    void project_poisson(){
        assemble();
        // Initial nodal charge may originate on a different stencil (e.g.
        // after importing a FEM solution onto the SG grid). Enforce Poisson
        // once with unchanged boundary voltages before differentiating D.
        {
            double prefix=0.,sum=0.;
            for(int j=1;j<n-1;++j){
                prefix+=rows[j].residual[3];
                sum+=prefix*(x[j+1]-x[j]);
            }
            double de=sum/(x.back()-x.front()),dphi=0.;
            for(int j=1;j<n-1;++j){
                dphi-=de*(x[j]-x[j-1]);
                now[j][3]+=dphi;
                de-=rows[j].residual[3];
            }
            assemble();
        }
    }

    void initialize(const Fields& state){
        drive=drive1;
        if(!state.contains("rf_history")){
            project_poisson();
            prev=older=now;
        }else assemble();
        last=old=cur;
        if(!state.contains("rf_history"))return;
        int k=0;
        for(auto name:{"older_ne","older_ni","older_energy_density","older_potential"}){
            auto& prev2=state.at(name);
            require((int)prev2.size()==n,"RF history grid mismatch");
            for(int j=0;j<n;++j){
                require(std::isfinite(prev2[j]) && (k==3 || prev2[j]>0.),"Invalid RF history state");
                older[j][k]=k<3?std::log(prev2[j]/n0):prev2[j];
            }
            ++k;
        }
        if(inertia){
            auto& v=state.at("older_ion_velocity");
            require((int)v.size()==n,"Missing ion velocity history");
            for(int j=0;j<n;++j)older[j][4]=v[j]/velocity_scale;
        }
        auto& hist=state.at("rf_history");
        require(hist.size()==8 && std::all_of(hist.begin(),hist.end(),[](double a){return std::isfinite(a);}),
                "Invalid RF time history");
        if(state.contains("rf_prior_dt") && state.at("rf_prior_dt").size()==1)prior_dt=state.at("rf_prior_dt")[0];
        last.displacement[0]=hist[0];last.displacement[1]=hist[1];
        old.displacement[0]=hist[2];old.displacement[1]=hist[3];
        drive1=hist[4];drive2=hist[5];amplitude=hist[7];
    }
};
// Periodic fixed point over two BDF levels. Mix particle and energy
// densities (not log densities) and reconstruct Poisson and displacement
// after extrapolation. Thus acceleration preserves positivity, the imposed
// boundary voltages, and the SG space charge constraint.
using Vector=Eigen::VectorXd;
class Periodic {
    int depth;
    double scale,volts;
    std::vector<Vector> df,dy;
    Vector prev_f,prev_y,weights;
    double prior_error=1.e100;
public:
    Periodic(const Solver& m,int d):depth(d),scale(1.e-6),volts(std::max(m.amplitude,10.)),weights((2*nv*m.n)+3){
        require(depth>=0 && depth<=48,"Invalid RF acceleration depth");
        for(auto& a:m.now)scale=std::max(scale,std::exp(a[0]));
        for(int i=0;i<m.n;++i){
            double w=std::sqrt(.5*(m.x[std::min(i+1,m.n-1)]-m.x[std::max(0,i-1)])/(m.x.back()-m.x.front()));
            for(int t:{0,1}){
                int j=t*m.n*nv+nv*i;
                weights[j]=weights[j+1]=w/scale;
                weights[j+2]=w/(scale*6.);
                weights[j+3]=w/volts;
                weights[j+4]=.5*w;
            }
        }
        weights.tail<3>().setConstant(1./volts);
    }
    static Vector pack(const Solver& m){
        Vector a((2*nv*m.n)+3);
        for(int t:{0,1}){
            const Line& data=t?m.older:m.now;
            for(int i=0;i<m.n;++i){
                int j=t*nv*m.n+i*nv;
                for(int k=0;k<3;++k)a[j+k]=std::exp(data[i][k]);
                a[j+3]=data[i][3];
                a[j+4]=data[i][4];
            }
        }
        a.tail<3>()<<m.drive1,m.drive2,m.amplitude;
        return a;
    }
    void reset(){
        prev_f.resize(0);prev_y.resize(0);df.clear();dy.clear();
    }
    void apply(Solver& m,const Vector& before,double err){
        if(!depth)return;
        Vector y=pack(m);
        Vector f=(y-before).cwiseProduct(weights);
        if(err>2.5*prior_error)reset();
        prior_error=err;
        if(prev_f.size()){
            if(int(df.size())==depth){df.erase(df.begin());dy.erase(dy.begin());}
            df.emplace_back(f-prev_f);
            dy.emplace_back(y-prev_y);
        }
        prev_y=y;
        prev_f=f;
        int d=int(df.size());
        if(!d)return;
        Eigen::MatrixXd gram(d,d);
        Vector b(d);
        for(int i=0;i<d;++i){
            b[i]=df[i].dot(f);
            for(int j=0;j<=i;++j)gram(i,j)=gram(j,i)=df[i].dot(df[j]);
        }
        gram.diagonal().array()+=1.e-11*gram.diagonal().maxCoeff()+1.e-30;
        Vector beta=gram.ldlt().solve(b);
        if(!beta.allFinite() || beta.norm()>2000.){reset();return;}
        Vector delta=-beta[0]*dy[0];
        for(int i=1;i<d;++i)delta-=beta[i]*dy[i];
        double factor=1.;
        for(int i=0;i<(2*nv*m.n);++i){
            double bound=i%nv==4?1.5:(i%nv==3)?.12*volts:(delta[i]<0.?.65:2.)*y[i];
            factor=std::min(factor,bound/std::max(1.e-50,std::abs(delta[i])));
        }
        factor=std::min(factor,.10*std::max(1.,m.amplitude)/std::max(1.e-50,std::abs(delta[delta.size()-1])));
        if(factor<1.e-5){reset();return;}
        y+=factor*delta;
        for(int t:{0,1}){
            auto& data=t?m.older:m.now;
            for(int j=0;j<m.n;++j){
                int z=t*nv*m.n+nv*j;
                for(int k=0;k<3;++k)data[j][k]=std::log(y[z+k]);
                data[j][3]=y[z+3];
                data[j][4]=y[z+4];
            }
        }
        m.drive1=y[(2*nv*m.n)];m.drive2=y[(2*nv*m.n)+1];
        m.amplitude=y[(2*nv*m.n)+2];
        m.older.swap(m.now);m.project_poisson();m.old=m.cur;
        m.older.swap(m.now);m.project_poisson();m.last=m.cur;
        m.prev=m.now;
    }
};
} // namespace rf1d

Output rf_fluid(const Values& v,const Fields& state,const Fields& tables,const Progress& cb){
    using namespace rf1d;
    Solver m(v,state,tables);
    int steps=int(get(v,"steps")),cycles=int(get(v,"cycles",1));
    require(steps>0 && cycles>0 && cycles<=100000 && 1LL*steps*m.n<=2200000,"Invalid RF profile storage size");
    m.initialize(state);
    bool restart=state.contains("rf_history");
    int first=restart?int(state.at("rf_history")[6]):0;
    require(first>=0 && first<cycles,"RF run has no remaining cycles");
    Output out;
    auto& s=out.series;
    auto& st=out.stats;
    double tolerance=get(v,"periodic_tolerance",0.);
    double current_target=get(v,"target_A_m2");
    double target=get(v,"target_W_m2"),gain=get(v,"power_gain",.28);
    int depth=int(get(v,"cycle_mixing"));
    Periodic aa(m,depth);
    require((target<=0. && current_target<=0.) || m.amplitude>0.,"A positive drive seed is required for power control");
    long long step=1LL*steps*first;
    for(int cycle=first;cycle<cycles;++cycle){
        for(auto& [_,vals]:s)if(!_.starts_with("cycle_"))vals.clear();
        Line before=m.now;
        auto packed=Periodic::pack(m);
        st["rf_amplitude"]=m.amplitude;
        for(int k=0;k<steps;++k){
            ++step;
            double angle=m.initial_angle+step*(m.omega*m.nominal_dt);
            int count;
            try{ count=m.advance(angle,step==1 && !restart); }
            catch(const std::exception& e){
                throw std::runtime_error("RF step "+std::to_string(step)+": "+e.what());
            }
            m.save_step(s,m.nominal_dt*step,count);
        }
        double err=0.;
        for(int k=0;k<nv;++k){
            double numerator=0.,den=0.;
            for(int j=0;j<m.n;++j){
                double a=before[j][k],b=m.now[j][k];
                if(k<3){a=std::exp(a);b=std::exp(b);}
                double w=(m.x[std::min(j+1,m.n-1)]-m.x[std::max(0,j-1)])*.5;
                numerator+=w*(b-a)*(b-a);
                den+=w*b*b;
            }
            err=std::max(err,std::sqrt(numerator/std::max(den,1.e-80)));
        }
        auto mean=[&](const std::string& key){
            auto& vals=s.at(key);
            return std::accumulate(vals.begin(),vals.end(),0.)/double(steps);
        };
        double pwr=0.;
        for(int k=0;k<steps;++k)pwr+=s.at("rf_voltage")[k]*s.at("rf_J_left")[k]/steps;
        double balance=std::abs(mean("rf_production")-mean("rf_Gi_left")-mean("rf_Gi_right"))/
                       std::max({mean("rf_production"),mean("rf_Gi_left")+mean("rf_Gi_right"),1.});
        st["rf_ion_balance"]=balance;
        C harmonic{};
        for(int k=0;k<steps;++k)harmonic+=std::polar(1.,-2*pi*k/steps)*s.at("rf_J_left")[k];
        double peak=2.*std::abs(harmonic)/steps;
        st["rf_current_amplitude"]=peak;
        st["rf_target_error"]=current_target>0.?std::abs(peak/current_target-1.):target>0.?std::abs(pwr/target-1.):0.;
        err=std::max(err,st["rf_target_error"]);
        st["iterations"]=cycle+1;
        st["residual"]=err;
        st["converged"]=err<=tolerance && balance<=get(v,"balance_tolerance",1.);
        st["dc_bias"]=mean("rf_voltage");
        st["rf_W_m2"]=pwr;
        st["ne_avg"]=mean("rf_electron_column")/(m.x.back()-m.x.front());
        for(auto key:{"iterations","residual","dc_bias","rf_W_m2","ne_avg","rf_amplitude","rf_ion_balance"})
            s[std::string("cycle_")+key].push_back(st[key]);
        if(!st.at("converged")){
            if(target>0. || current_target>0.){
                double ratio=current_target>0.?current_target/std::max(.1*current_target,peak):target/std::max(.1*target,pwr);
                double factor=std::clamp(gain*std::log(ratio),-.06,.06);
                m.amplitude*=std::exp(factor);
                require(m.amplitude>=.001 && m.amplitude<20000.,"RF power target unreachable");
            }
            if(st["rf_target_error"]>.15)aa.reset();
            else if(depth && cycle>=2)aa.apply(m,packed,err);
        }
        if(cb){
            bool save=(cycle+1)%10==0 || cycle+1==cycles || st.at("converged");
            Fields snap;
            if(save)snap=m.snapshot(cycle+1);
            cb(cycle+1,st,save?&snap:nullptr);
        }
        if(st.at("converged"))break;
    }
    st["rf_max_regularization_W_m2"]=*std::max_element(s["rf_regularization_W_m2"].begin(),s["rf_regularization_W_m2"].end());
    st["rf_refinements"]=m.retries;
    st["rf_max_depth"]=m.deepest;
    st["rf_substeps"]=m.total_substeps;
    st["rf_residual_current_A_m2"]=m.peak_e;
    st["rf_residual_heat_W_m2"]=m.peak_w;
    st["rf_background_pairs_m3s"]=m.background*n0;
    st["rf_background_fraction"]=m.background*n0*(m.x.back()-m.x.front())*steps/
                   std::max(1.,std::accumulate(s["rf_production"].begin(),s["rf_production"].end(),0.));
    st["rf_newton_iterations"]=m.newton_count;
    s["rf_z"]=m.x;
    return out;
}
} // namespace ef
