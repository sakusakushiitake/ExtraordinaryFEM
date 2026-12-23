#pragma once
#include "mesh.hpp"
#include <cstdint>

namespace ef::chem {
// Dense algebra is restricted to the small local site/0D systems. Row-scale
// before pivoting: conservation rows and kinetic rows have different units.
struct LocalLU {
    int n;
    Vec a,scale;
    Int swaps;
    LocalLU(Vec matrix,int count):n(count),a(std::move(matrix)),scale(n),swaps(n){
        for(int i=0;i<n;++i){
            for(int j=0;j<n;++j)scale[i]=std::max(scale[i],std::abs(a[i*n+j]));
            require(scale[i]>0 && std::isfinite(scale[i]),"Underdetermined reactor or site equations");
            for(int j=0;j<n;++j)a[i*n+j]/=scale[i];
        }
        for(int k=0;k<n;++k){
            int p=k;
            for(int i=k+1;i<n;++i)if(std::abs(a[i*n+k])>std::abs(a[p*n+k]))p=i;
            require(std::abs(a[p*n+k])>1.e-15,"Singular reaction Jacobian");
            swaps[k]=p;
            if(p!=k)for(int j=0;j<n;++j)std::swap(a[k*n+j],a[p*n+j]);
            for(int i=k+1;i<n;++i){
                double l=a[i*n+k]/=a[k*n+k];
                for(int j=k+1;j<n;++j)a[i*n+j]-=l*a[k*n+j];
            }
        }
    }
    Vec solve(Vec b)const{
        for(int i=0;i<n;++i)b[i]/=scale[i];
        for(int k=0;k<n;++k)std::swap(b[k],b[swaps[k]]);
        for(int i=0;i<n;++i)for(int k=0;k<i;++k)b[i]-=a[i*n+k]*b[k];
        for(int i=n-1;i>=0;--i){
            for(int k=i+1;k<n;++k)b[i]-=a[i*n+k]*b[k];
            b[i]/=a[i*n+i];
            require(std::isfinite(b[i]),"Nonfinite Newton correction");
        }
        return b;
    }
};

inline double norm_inf(const Vec& x){
    double y=0.;
    for(double v:x){
        require(std::isfinite(v),"Nonfinite reactor residual");
        y=std::max(y,std::abs(v));
    }
    return y;
}
inline void nonnegative(const Vec& x,int size){
    require(int(x.size())==size,"Incorrect state vector length");
    for(double v:x)require(v>=0 && std::isfinite(v),"Invalid density or site activity");
}
struct RateContext {
    double Te,Tg,ne,ion_z2_density;
    const Values &moments,&dTe;
    const Vec& incident;
};
enum class WallEvent { capture,neutralization,reflection,impact_assisted,thermal_desorption,incorporation };
// Independent boundary columns: n[gas], Te,Tg,Tw,phi,drop,Gamma[gas],E[gas].
// dGamma,dEnergy contain additional trace sensitivities, e.g. dE/ddrop.
struct BoundaryRateContext {
    double Te=1.,Tg=300.,Tw=300.,phi=0.,drop=0.;
    Vec incident,energy,dGamma,dEnergy;
    Values moments,dTe;
    int width()const{return 3*int(incident.size())+5;}
};
struct Event {
    bool wall,electron,desorption;
    int incident;
    Vec params;
    std::vector<std::pair<int,int>> delta;
    std::vector<std::pair<int,double>> orders,third;
    std::string moment;
    int electrode=0;
    bool external=false;
    WallEvent kind=WallEvent::capture;
    bool wall_temperature=false;
    double energy_reference=0.;
};
struct Rates {
    double electrode=0.;
    Vec dTe;
    Vec source,production,loss,jac,rates,energy,arrival,taken,returned,desorbed;
    Rates(int n,int nr):dTe(n),source(n),production(n),loss(n),jac(n*n),rates(nr),energy(5),
                        arrival(n),taken(n),returned(n),desorbed(n){}
};
// Resolved once per mechanism. A negative slot marks a thermal reaction.
struct MomentSlots {
    const Int& slots;
    const Vec& values;
    const Vec& derivatives;
};
// Packed mass-action plan: event order is the canonical compilation order.
// Rows not read by the charge solver need no dense derivative storage.
struct VolumeWorkspace {
    Vec derivative;
    explicit VolumeWorkspace(int n):derivative(n){}
};
struct VolumePlan {
    struct Row {int id;Int columns;};
    std::vector<Row> bulk;
    Int surface;
    int stride=0;
    VolumePlan(const std::vector<Event>& events,int active):stride(active){
        for(int j=0;j<int(events.size());++j){
            auto& e=events[j];
            if(e.wall){surface.push_back(j);continue;}
            auto& row=bulk.emplace_back(Row{j,{}});
            for(auto [k,a]:e.orders)if(k<stride)row.columns.push_back(k);
            for(auto [k,a]:e.third)if(k<stride)row.columns.push_back(k);
            std::sort(row.columns.begin(),row.columns.end());
            row.columns.erase(std::unique(row.columns.begin(),row.columns.end()),row.columns.end());
        }
    }
    void apply(const std::vector<Event>& events,const Vec& c,double Tg,double Te,const MomentSlots& packed,
               Rates& v,VolumeWorkspace& workspace)const{
        for(auto* a:{&v.source,&v.production,&v.loss,&v.dTe,&v.jac})std::fill(a->begin(),a->end(),0.);
        auto& derivative=workspace.derivative;
        std::fill(v.energy.begin(),v.energy.end(),0.);
        for(auto& row:bulk){
            auto& e=events[row.id];
            const auto& p=e.params;
            double T=e.electron?Te:Tg;
            double k=p[0]*(p[1]?std::pow(T/p[2],p[1]):1.)*(p[3]?std::exp(-p[3]/(e.electron?T:kb*T/q)):1.);
            double dk=e.electron?k*(p[1]/Te+p[3]/sq(Te)):0.;
            int slot=packed.slots[row.id];
            if(slot>=0){
                double value=packed.values[slot];
                dk=dk*value+k*packed.derivatives[slot];k*=value;
            }
            double M=e.third.empty()?1.:0.,base=k;
            for(auto [i,w]:e.third)M+=w*c[i];
            for(auto [i,a]:e.orders){
                double value=a==1?c[i]:std::pow(c[i],a);
                base*=value;dk*=value;
            }
            double rate=base*M;
            if(!(rate>=0 && std::isfinite(rate)))throw std::domain_error("Invalid volume rate");
            v.rates[row.id]=rate;
            for(int k=0;k<4;++k)v.energy[k]+=p[4+k]*rate;
            for(int i:row.columns)derivative[i]=0.;
            for(auto [i,w]:e.third)if(i<stride)derivative[i]+=base*w;
            for(auto [i,a]:e.orders)if(i<stride){
                if(!c[i] && a<1.)throw std::domain_error("Singular volume derivative");
                double d=k*M*a;
                for(auto [l,b]:e.orders){
                    double power=b-(i==l);
                    if(power)d*=power==1?c[l]:std::pow(c[l],power);
                }
                derivative[i]+=d;
            }
            for(auto [i,d]:e.delta){
                v.source[i]+=d*rate;v.dTe[i]+=d*dk*M;
                if(d>0)v.production[i]+=d*rate;else v.loss[i]-=d*rate;
                if(i<stride)for(int l:row.columns)v.jac[i*stride+l]+=d*derivative[l];
            }
        }
        for(auto* a:{&v.source,&v.dTe,&v.jac})for(double x:*a)if(!std::isfinite(x))
            throw std::domain_error("Nonfinite volume chemistry");
    }
};
struct Network {
    std::vector<std::string> names,elements;
    int gas,surf,n,nel;
    std::vector<Int> invariants;
    Vec mass,sites,formation,cv,capacity;
    Int vacancies;
    std::vector<Event> events;
    bool linear_pair=false;
    void validate(){
        n=int(mass.size());
        require(n>0 && n<=256 && surf>=0 && gas>0 && gas<=n && surf<=n-gas &&
                nel>0 && nel<=64 && sites.size()<=32 && invariants.size()==nel+1+sites.size() &&
                vacancies.size()==sites.size() && formation.size()==mass.size(),"Invalid mechanism dimensions");
        nonnegative(cv,n);nonnegative(mass,n);norm_inf(formation);
        for(auto& row:invariants){
            require(int(row.size())==n,"Invalid invariant size");
            for(int x:row)require(x>=-10000 && x<=10000,"Invalid composition");
        }
        for(int i=0;i<gas;++i)require(mass[i]>0,"Nonpositive gas mass");
        capacity.assign(surf,0.);
        for(size_t j=0;j<sites.size();++j){
            int v=vacancies[j];
            const auto& B=invariants[nel+1+j];
            require(v>=gas && v<gas+surf && B[v]==1 && sites[j]>0 && std::isfinite(sites[j]),"Invalid vacancy");
            for(int i=0;i<n;++i)if(B[i]){
                require(i>=gas && i<gas+surf && B[i]>0,"Invalid site occupancy");
                auto& c=capacity[i-gas];
                double bound=sites[j]/B[i];
                c=c?std::min(c,bound):bound;
            }
        }
        for(double c:capacity)require(c>0,"Missing site type");
        linear_pair=surf==2 && sites.size()==1;
    }
    void add(const Int& left,const Int& right,const Vec& orders,const Vec& third,const Vec& params,const Int& flags,std::string moment={},int electrode=0,bool external=false){
        require(int(left.size())==n && right.size()==left.size() && flags.size()==4 &&
                params.size()==8 && params[0]>=0 && params[2]>0 && flags[2]>=-1 && flags[2]<gas &&
                events.size()<2048,"Invalid compiled reaction");
        norm_inf(params);nonnegative(orders,n);nonnegative(third,n);
        Event e{bool(flags[0]),bool(flags[1]),bool(flags[3]),flags[2],params,{},{},{},std::move(moment),electrode,external};
        require(!electrode || e.wall,"Electrode transfer in a volume reaction");
        require(!external || (e.wall && e.incident>=0),"Invalid external incident flux");
        double site_order=0;
        for(int i=0;i<n;++i){
            require(left[i]>=0 && left[i]<=10000 && right[i]>=0 && right[i]<=10000,"Bad stoichiometry");
            require(i<gas || (third[i]==0 && (e.wall || !(left[i]||right[i]||orders[i]))),"Invalid phase");
            if(right[i]!=left[i])e.delta.emplace_back(i,right[i]-left[i]);
            if(orders[i]){
                require(i<gas+surf,"Solid activity is unity");
                e.orders.emplace_back(i,orders[i]);
                if(i>=gas){
                    site_order+=orders[i];
                    if(orders[i]!=1.)linear_pair=false;
                }
            }
            if(third[i])e.third.emplace_back(i,third[i]);
        }
        if(site_order>1.)linear_pair=false;
        for(const auto& row:invariants){
            int64_t sum=0;
            for(auto [i,d]:e.delta)sum+=int64_t(row[i])*d;
            if(&row==&invariants[nel])sum+=e.electrode;
            require(sum==0,"Compiled reaction violates a conservation law");
        }
        events.push_back(std::move(e));
    }
    // Concentrations are number densities; surface activities are dimensionless.
    Rates evaluate(const Vec& c,double Tg,double Te,bool wall=false,const RateContext* ctx=nullptr,
                   const MomentSlots* packed=nullptr)const{
        nonnegative(c,gas+(wall?surf:0));
        require(Tg>0 && Te>0 && std::isfinite(Te+Tg),"Invalid reactor temperatures");
        Rates v(n,int(events.size()));
        Vec derivative(n);
        for(size_t j=0;j<events.size();++j){
            auto& e=events[j];
            if(e.wall!=wall)continue;
            auto& p=e.params;
            double T=e.electron?Te:Tg;
            double k=p[0]*(p[1]?std::pow(T/p[2],p[1]):1.)*(p[3]?std::exp(-p[3]/(e.electron?T:kb*T/q)):1.);
            double dk=e.electron?k*(p[1]/Te+p[3]/sq(Te)):0.;
            if(packed){
                int slot=packed->slots.at(j);
                if(slot>=0){
                    double m=packed->values.at(slot);
                    dk=dk*m+k*packed->derivatives.at(slot);
                    k*=m;
                }
            }else if(!e.moment.empty()){
                require(ctx && ctx->moments.contains(e.moment),"Missing electron moment "+e.moment);
                dk=dk*ctx->moments.at(e.moment)+k*get(ctx->dTe,e.moment);
                k*=ctx->moments.at(e.moment);
            }
            if(e.external){
                require(ctx && int(ctx->incident.size())==gas,"External incident flux required");
                v.arrival[e.incident]=ctx->incident[e.incident];
                k*=v.arrival[e.incident];
            }else if(e.incident>=0){
                double speed=std::sqrt(kb*Tg/(2*pi*mass[e.incident]));
                v.arrival[e.incident]=speed*c[e.incident];
                k*=speed;
            }
            double M=e.third.empty()?1.:0.;
            for(auto [i,w]:e.third)M+=w*c[i];
            double base=k;
            for(auto [i,a]:e.orders){
                if(e.external && e.incident==i)continue;
                double value=a==1?c[i]:std::pow(c[i],a);
                base*=value;dk*=value;
            }
            double rate=base*M;
            require(rate>=0 && std::isfinite(rate),"Invalid event rate");
            v.rates[j]=rate;
            v.electrode+=e.electrode*rate;
            if(e.incident>=0 && e.kind!=WallEvent::impact_assisted && e.kind!=WallEvent::reflection){
                double count=1.;
                if(e.external)for(auto [i,d]:e.delta)if(i==e.incident && d<0)count=-d;
                v.taken[e.incident]+=count*rate;
            }
            std::fill(derivative.begin(),derivative.end(),0.);
            for(auto [i,w]:e.third)derivative[i]+=base*w;
            // Exclusion product remains valid at zero reactant concentration.
            for(auto [i,a]:e.orders){
                if(e.external && e.incident==i)continue;
                require(c[i]>0 || a>=1,"Singular fractional order at zero concentration");
                double d=k*M*a;
                for(auto [l,b]:e.orders){
                    if(e.external && e.incident==l)continue;
                    double power=b-(i==l);
                    if(power)d*=power==1?c[l]:std::pow(c[l],power);
                }
                derivative[i]+=d;
            }
            for(auto [i,d]:e.delta){
                v.source[i]+=d*rate;
                v.dTe[i]+=d*dk*M;
                if(d>0 && e.desorption && i<gas)v.desorbed[i]+=d*rate;
                if(d>0)v.production[i]+=d*rate;else v.loss[i]-=d*rate;
                for(int l=0;l<gas+surf;++l)v.jac[i*n+l]+=d*derivative[l];
                v.energy[4]+=d*rate*formation[i];
            }
            for(int l=0;l<4;++l)v.energy[l]+=p[4+l]*rate;
        }
        for(int i=0;i<gas;++i){
            require(v.taken[i]<=v.arrival[i]*(1.+1e-12),"Sticking exceeds incident flux");
            v.returned[i]=v.arrival[i]-v.taken[i];
        }
        norm_inf(v.source);norm_inf(v.jac);norm_inf(v.energy);
        return v;
    }
    Fields context(const Vec& c,double Tg,double Te,const Values& moments,const Values& deriv,const Vec& incident)const{
        nonnegative(c,gas);
        if(!incident.empty())nonnegative(incident,gas);
        double z2=0.;
        for(int i=1;i<gas;++i)z2+=sq(invariants[nel][i])*c[i];
        RateContext ctx{Te,Tg,c[0],z2,moments,deriv,incident};
        auto a=evaluate(c,Tg,Te,!incident.empty(),&ctx);
        return {{"source",a.source},{"jacobian",a.jac},{"rates",a.rates},{"dTe",a.dTe},
                {"electrode",{a.electrode}},{"energy_ev",a.energy},{"ion_z2_density",{z2}}};
    }
    Fields bulk(const Vec& c,double Tg,double Te)const{
        auto a=evaluate(c,Tg,Te);
        return {{"source",a.source},{"production",a.production},{"loss",a.loss},{"rates",a.rates},
                {"jacobian",a.jac},{"energy_ev",a.energy}};
    }
    Fields wall(const Vec& c,Vec initial,double dt,const BoundaryRateContext& ctx)const;
    Fields wall(const Vec& c,Vec initial,double dt,double Tg,double Te)const{
        nonnegative(c,gas);nonnegative(initial,surf);
        require(dt>=0 && std::isfinite(dt),"Invalid site time step");
        Int constraint(surf,-1);
        for(int j=0;j<int(sites.size());++j){
            int k=vacancies[j]-gas;
            constraint[k]=j;
            double free=1.;
            for(int i=0;i<surf;++i)if(i!=k)
                free-=initial[i]*capacity[i]*invariants[nel+1+j][gas+i]/sites[j];
            require(free>=-1.e-13,"Site capacity exceeded");
            initial[k]=std::max(0.,free);
        }
        Vec x=initial,rhs(surf),matrix(surf*surf);
        Rates v(n,0);
        double inv=dt?1./dt:0.;
        auto assemble=[&](const Vec& theta){
            Vec state=c;
            state.insert(state.end(),theta.begin(),theta.end());
            v=evaluate(state,Tg,Te,true);
            double error=0;
            for(int i=0;i<surf;++i){
                int j=constraint[i],s=gas+i;
                if(j>=0){
                    rhs[i]=-1.;
                    for(int l=0;l<surf;++l){
                        double a=invariants[nel+1+j][gas+l]*capacity[l]/sites[j];
                        matrix[i*surf+l]=a;rhs[i]+=a*theta[l];
                    }
                    error=std::max(error,std::abs(rhs[i]));
                }else{
                    double storage=capacity[i]*inv;
                    rhs[i]=(theta[i]-initial[i])*storage-v.source[s];
                    for(int l=0;l<surf;++l)
                        matrix[i*surf+l]=(l==i?storage:0.)-v.jac[s*n+gas+l];
                    // The total site density can be many orders of magnitude
                    // above a newly adsorbed radical. Use its own inventory
                    // in the transient residual, including an empty surface.
                    double scale=storage*std::max(theta[i],initial[i])+v.production[s]+v.loss[s];
                    error=std::max(error,std::abs(rhs[i])/std::max(1.e-100,scale));
                }
            }
            return error;
        };
        double error=assemble(x);
        int it=0;
        if(linear_pair){
            // k_ads * vacant - k_loss * occupied. Eliminate the vacant
            // fraction exactly, including the backward Euler storage term.
            int vacant=vacancies[0]-gas,i=1-vacant;
            double a=matrix[2*i+i]-matrix[2*i+vacant]*matrix[2*vacant+i];
            require(a>0.,"No unique stable two-state coverage");
            x[i]-=rhs[i]/a;
            x[vacant]=1.-matrix[2*vacant+i]*x[i];
            for(auto& y:x)if(y<0 && y>-1.e-14)y=0.;
            error=assemble(x);
        }
        while(error>2.e-12 && it++<45){
            Vec delta=LocalLU(matrix,surf).solve(rhs);
            double step=1.;
            for(int i=0;i<surf;++i)if(delta[i]>x[i])step=std::min(step,.995*x[i]/delta[i]);
            bool accepted=false;
            for(int j=0;j<28 && step>0.;++j,step*=.5){
                Vec trial=x;
                for(int i=0;i<surf;++i)trial[i]-=step*delta[i];
                double next=assemble(trial);
                if(next<error || (j==0 && next==error && error>=.99)){
                    x=std::move(trial);error=next;accepted=true;break;
                }
            }
            require(accepted,"Surface Newton stalled");
        }
        require(error<=2.e-12,"Surface Newton not converged");
        LocalLU factor(matrix,surf);
        Vec jac(gas*gas),theta_c(surf*gas),flux(gas),storage(surf),solid,stefan(gas);
        double mass_net=0.,ads=0.,deposition=0.,rho=0.;
        for(int k=0;k<gas;++k){
            Vec b(surf);
            for(int i=0;i<surf;++i)if(constraint[i]<0)b[i]=v.jac[(gas+i)*n+k];
            auto d=factor.solve(b);
            for(int i=0;i<surf;++i)theta_c[i*gas+k]=d[i];
            for(int i=0;i<gas;++i){
                double a=v.jac[i*n+k];
                for(int j=0;j<surf;++j)a+=v.jac[i*n+gas+j]*d[j];
                jac[i*gas+k]=-a;
            }
            flux[k]=-v.source[k];mass_net+=mass[k]*flux[k];rho+=mass[k]*c[k];
        }
        for(int j=0;j<surf;++j){
            storage[j]=capacity[j]*(x[j]-initial[j])*inv;
            ads+=storage[j]*mass[gas+j];
        }
        for(int j=gas+surf;j<n;++j){
            solid.push_back(v.source[j]);deposition+=mass[j]*v.source[j];
        }
        for(int j=0;j<gas;++j)
            stefan[j]=mass[j]*(flux[j]-(rho?c[j]*mass_net/rho:0.));
        v.production.resize(gas);v.loss.resize(gas);v.desorbed.resize(gas);
        for(int i=0;i<gas;++i)v.production[i]-=v.desorbed[i];
        v.arrival.resize(gas);v.returned.resize(gas);v.taken.resize(gas);
        return {{"coverage",x},{"theta_c",theta_c},{"jacobian",jac},{"net_gas_flux",flux},
                {"incident",v.arrival},{"reflected",v.returned},{"adsorbed",v.taken},
                {"desorbed",v.desorbed},{"gas_products",v.production},{"gas_consumed",v.loss},{"surface_storage",storage},
                {"solid",solid},{"diffusive_mass_flux",stefan},{"rates",v.rates},{"energy_ev",v.energy},
                {"mass",{mass_net,ads,deposition}},{"solver",{double(linear_pair),double(it),error}}};
    }
};
struct SiteResponse {
    std::array<double,20> flux{},arrival{},taken{};
    double coverage=0.,error=0.,electrode=0.,mass=0.,solid=0.,heat=0.;
};
// Exact two-state elimination at frozen incident rates. Supported events
// are linear in vacancy or occupancy, including catalytic triggers.
inline SiteResponse linear_wall(const Network& net,const Int& events,const double* c,const double* incoming,
        const double* energy,double te,double tg,double tw,double* integrated=nullptr,bool grow=true){
    SiteResponse out;
    if(!net.linear_pair || net.n>int(out.flux.size()) || (net.n!=net.gas+3 && net.n!=net.gas+4) || net.vacancies[0]!=net.gas || net.capacity[0]!=net.capacity[1])
        throw std::invalid_argument("Expected R1 two-state surface");
    const int occupied=net.gas+1,solid=net.gas+net.surf;
    double coef[2]={},exclusive[16]={},turnover=0.;
    for(int pass=0;pass<2;++pass){
        for(int id:events){
            auto& e=net.events[id];auto& p=e.params;
            if(!grow && e.kind==WallEvent::incorporation){
                // The radical still arrives and reflects on a passive patch.
                int j=e.incident;
                if(j>=0)out.arrival[j]=e.external?incoming[j]:c[j]*std::sqrt(kb*tg/(2*pi*net.mass[j]));
                if(integrated)integrated[id]=0.;
                continue;
            }
            double t=e.wall_temperature?tw:e.electron?te:tg;
            double k=p[0]*std::pow(t/p[2],p[1])*std::exp(-p[3]*(e.electron?1.:q/kb)/t);
            int site=-1;
            for(auto [j,o]:e.orders)if(j!=e.incident){
                if(j>=net.gas)site=j-net.gas;
                else k*=o==1.?c[j]:std::pow(c[j],o);
            }
            if(!e.third.empty() || !e.moment.empty())throw std::invalid_argument("Unsupported R1 surface order");
            if(pass && site>=0)k*=site?out.coverage:1.-out.coverage;
            if(e.incident>=0){
                int j=e.incident;
                double arrival=e.external?incoming[j]:c[j]*std::sqrt(kb*tg/(2*pi*net.mass[j]));
                if(e.energy_reference>0.)k*=energy[j]/e.energy_reference;
                int consumed=0;
                for(auto [s,d]:e.delta)if(s==j)consumed=-d;
                if(pass && e.kind!=WallEvent::impact_assisted)exclusive[j]+=k*std::max(1,consumed);
                k*=arrival;
                out.arrival[j]=arrival;
                if(pass)out.taken[j]+=consumed*k;
            }
            for(auto [j,d]:e.delta){
                if(pass){out.flux[j]-=d*k;if(j==occupied)turnover+=std::abs(d)*k;}
                else if(j==occupied){
                    // A prescribed abstraction probability is an affine
                    // loss, independent of coverage. Reject H starvation.
                    if(site<0){coef[0]+=d*k;coef[1]+=d*k;}
                    else coef[site]+=d*k;
                }
            }
            if(pass){
                out.electrode+=e.electrode*k;out.heat+=p[5]*k;
                if(integrated)integrated[id]=k;
            }
        }
        if(!pass){
            double scale=std::max(coef[0],-coef[1]);
            if(coef[0]<0.)throw std::domain_error("Insufficient adsorbed H for prescribed abstraction");
            if(!(scale>0 && coef[0]>=0 && coef[1]<=0))throw std::domain_error("surface_nonunique");
            double a=coef[0]/scale;
            out.coverage=a/(-coef[1]/scale+a);
        }
    }
    for(int j=0;j<net.gas;++j){
        if(exclusive[j]>1.+1.e-12)throw std::domain_error("Wall probability exceeds unity");
        out.mass+=net.mass[j]*out.flux[j];
    }
    out.error=std::max(std::abs((-1.+(1.-out.coverage))+out.coverage),
                       std::abs(out.flux[occupied])/std::max(1.e-100,turnover));
    out.solid=-out.flux[solid];
    return out;
}
// Oriented face flow, kg/s. "diff" is the corrected diffusive part.
// Geometry enters only via the area/distance factor.
Vec face_flux(const Vec&,const Vec&,const Vec&,const Vec&,double,double,double,Vec&);
inline double species_residual(double outward,double inward,double wall,double production){
    return outward-inward+wall-production;
}
Fields reactor(const Network&,const Values&,const Fields&);
Fields reacting_flow(const Network&,const Values&,const Fields&);
} // namespace ef::chem
