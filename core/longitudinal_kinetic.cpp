// Independent 1D1V Vlasov--Poisson/BGK reference for a driven local slab.
// Dimensionless position x/L, velocity v/sqrt(e*Te/m), time omega*t.
// f[i,j] is the j-th velocity bin's density, divided by n_critical.
#include "mesh.hpp"

namespace ef {
namespace {
double slope(double l,double c,double r){
    double a=c-l,b=r-c;
    if(a*b<=0.)return 0.;
    return std::copysign(std::min({2*std::abs(a),2*std::abs(b),.5*std::abs(a+b)}),a);
}
}

Fields longitudinal_kinetic(const Values& p){
    for(auto& [name,value]:p)require(std::isfinite(value),"Non-finite layer parameter");
    auto integer=[&](const char* name,int lo,int hi){
        double x=get(p,name);
        require(lo<=x && x<=hi && std::floor(x)==x,"Invalid kinetic layer resolution");
        return int(x);
    };
    const int n=integer("cells",8,512),m=integer("velocity_bins",16,1024);
    const int phases=integer("phases",16,512),cycles=integer("cycles",1,2000);
    const int max_steps=integer("max_steps",16,2000000);
    const double speed=get(p,"speed"),vmax=get(p,"vmax"),drive=get(p,"drive");
    const double mean=get(p,"mean"),g=get(p,"gradient"),nu=get(p,"damping"),tol=get(p,"tolerance");
    require(m%2==0 && speed>0 && vmax>=4 && vmax<=16 && drive>=0 && g>=0 && mean>.5*g &&
            nu>0 && tol>0 && tol<=.01,"Invalid kinetic layer controls");
    const double dx=1./n,dv=2*vmax/m,period=2*pi;
    Vec v(m),base(m),edge(m+1),N(n),wave(n),f(n*m),stage(n*m),rhs(n*m),rhs2(n*m);
    Vec left(n*m),right(n*m),field(n),density(n);
    for(int j=0;j<=m;++j)edge[j]=std::exp(-.5*sq((j-.5*m)*dv));
    // M' = -v M holds as a discrete difference including the end bins.
    // With upwind reconstruction of f/(N*M), the static pressure gradient
    // and the confining field cancel without a spurious equilibrium current.
    for(int j=0;j<m;++j){
        v[j]=(j+.5-.5*m)*dv;
        base[j]=(edge[j]-edge[j+1])/(dv*v[j]);
    }
    const double norm=std::accumulate(base.begin(),base.end(),0.),cut=edge[0];
    for(auto& a:base)a/=norm;
    for(auto& a:edge)a=(a-cut)/norm;
    double second=0.;
    for(int j=0;j<m;++j)second+=base[j]*sq(v[j]);
    for(int i=0;i<n;++i){
        double x=(i+.5)*dx-.5;
        N[i]=mean+g*x;
        wave[i]=drive*(get(p,"sine")?std::cos(pi*x):1.);
        for(int j=0;j<m;++j)f[i*m+j]=N[i]*base[j];
    }
    struct Sample{double input=0.,heat=0.,tail=0.,charge=0.,limit=0.;};
    auto evaluate=[&](const Vec& a,Vec& out,double phase){
        Sample sample;
        double oscillation=std::cos(phase),ef=0.;
        for(int i=0;i<n;++i){
            int start=i*m;
            double mass=0.,moment=0.,kin=0.;
            for(int j=0;j<m;++j){
                double z=a[start+j];mass+=z;moment+=v[j]*z;kin+=sq(v[j])*z;
            }
            density[i]=mass;
            double dE=dx*(N[i]-mass);
            field[i]=ef+.5*dE;ef+=dE;
            double ext=-wave[i]*oscillation;
            double kick=ext-field[i]/speed;
            sample.input+=dx*ext*moment;
            sample.heat+=.5*dx*nu*(kin-second*mass);
            sample.tail+=dx*(a[start]+a[start+1]+a[start+m-2]+a[start+m-1])/mean;
            double conf=speed*g/N[i];
            sample.limit=std::max(sample.limit,nu+(std::abs(kick)+conf*4.)/dv+2*speed*vmax/dx);
            for(int j=0;j<m;++j){
                int k=start+j;
                out[k]=nu*(mass*base[j]-a[k]);
                double c=a[k]/N[i];
                double l=i?a[k-m]/N[i-1]:a[start+m-1-j]/N[i];
                double r=i+1<n?a[k+m]/N[i+1]:a[start+m-1-j]/N[i];
                double s=.5*slope(l,c,r);
                left[k]=c-s;right[k]=c+s;
            }
            // Velocity boundary fluxes vanish. Report occupation of both
            // tails separately from particle balance, which holds by construction.
            double prev=0.;
            for(int j=0;j<m-1;++j){
                int k=start+j;
                double next=j+2<m?.5*slope(a[k],a[k+1],a[k+2]):0.;
                double flux=kick*(kick>=0.?a[k]+prev:a[k+1]-next);
                double z=a[k]/base[j];
                double sv=j?.5*slope(a[k-1]/base[j-1],z,a[k+1]/base[j+1]):0.;
                flux+=conf*edge[j+1]*(z+sv);
                out[k]-=flux/dv;out[k+1]+=flux/dv;
                prev=next;
            }
        }
        for(int i=0;i<n-1;++i){
            double scale=speed*(mean+g*((i+1)*dx-.5))/dx;
            for(int j=0;j<m;++j){
                int k=i*m+j;
                double flux=scale*v[j]*(v[j]>0.?right[k]:left[k+m]);
                out[k]-=flux;out[k+m]+=flux;
            }
        }
        // Specular reflection of the outgoing half range.
        for(int j=0;j<m/2;++j){
            double l=-speed*v[j]*(mean-.5*g)*left[j]/dx;
            double r=-speed*v[j]*(mean+.5*g)*right[n*m-1-j]/dx;
            out[j]-=l;out[m-1-j]+=l;
            out[n*m-1-j]-=r;out[(n-1)*m+j]+=r;
        }
        sample.charge=std::abs(ef)/mean;
        return sample;
    };
    Fields ret;
    Vec& Es=ret["field"];Vec& ns=ret["density"];
    Es.resize(phases*n);ns.resize(phases*n);
    int steps=0,stable=0;
    double peak_tail=0.,charge=0.;
    for(int cycle=0;cycle<cycles;++cycle){
        Vec old=f;
        double t=0.,power=0.,heat=0.;
        for(int bin=0;bin<phases;++bin){
            const double end=period*(bin+1)/phases;
            bool save=true;
            while(t<end){
                Sample first=evaluate(f,rhs,t);
                if(save){
                    std::copy(field.begin(),field.end(),Es.begin()+bin*n);
                    std::copy(density.begin(),density.end(),ns.begin()+bin*n);
                    save=false;
                }
                double dt=std::min(end-t,.62/first.limit);
                bool accepted=false;
                for(int retry=0;retry<15;++retry,dt*=.5){
                    require(steps<max_steps,"Kinetic step budget exhausted");
                    ++steps;
                    bool ok=true;
                    for(int k=0;k<n*m;++k){
                        stage[k]=f[k]+dt*rhs[k];
                        if(!(stage[k]>=0. && std::isfinite(stage[k])))ok=false;
                    }
                    if(!ok)continue;
                    Sample last=evaluate(stage,rhs2,t+dt);
                    for(int k=0;k<n*m;++k){
                        stage[k]=.5*(f[k]+stage[k]+dt*rhs2[k]);
                        if(!(stage[k]>=0. && std::isfinite(stage[k])))ok=false;
                    }
                    if(!ok)continue;
                    heat+=.5*dt*(first.heat+last.heat);
                    power+=.5*dt*(first.input+last.input);
                    peak_tail=std::max({peak_tail,first.tail,last.tail});
                    charge=std::max({charge,first.charge,last.charge});
                    f.swap(stage);
                    t+=dt;accepted=true;break;
                }
                require(accepted,"No positive kinetic step");
            }
        }
        double delta=0.;
        for(int k=0;k<n*m;++k)delta+=std::abs(f[k]-old[k]);
        delta*=dx/mean;
        stable=delta<tol?stable+1:0;
        ret["history"].push_back(delta);
        ret["input"].push_back(power/period);ret["heat"].push_back(heat/period);
        if(stable>=3)break;
    }
    ret["velocity"]=std::move(v);ret["distribution"]=std::move(f);
    ret["converged"]={double(stable>=3)};ret["steps"]={double(steps)};
    ret["charge"]={charge};ret["tail"]={peak_tail};
    return ret;
}
} // namespace ef
