#include "kinetic.hpp"
#include <Eigen/LU>
#include <exception>

namespace ef::kinetic {
namespace {
using Dense=Eigen::MatrixXd;
using Col=Eigen::VectorXd;
using RowMajor=Eigen::Matrix<double,Eigen::Dynamic,Eigen::Dynamic,Eigen::RowMajor>;
int steps(double v,int lo,int hi){
    require(std::isfinite(v) && v>=lo && v<=hi && std::trunc(v)==v,"Edge solver control outside supported range");
    return (int)v;
}
auto links(int nr,int nz){
    std::vector<std::pair<int,int>> pairs;
    for(int j=0;j<nz;++j)for(int i=0;i<nr;++i){
        int a=j*nr+i;
        if(i)pairs.emplace_back(a-1,a);
        if(j)pairs.emplace_back(a-nr,a);
    }
    return pairs;
}
void check_grid(const Vec& x){
    require(x.size()>=3 && x.size()<=1025 && x.front()==0 && x.back()<5.,"Invalid sheath coordinates");
    for(int i=1;i<(int)x.size();++i)require(x[i]>x[i-1]+1.e-10,"Sheath grid must increase");
}
// A radial finite-volume column carries integral r dr (common 2*pi omitted).
struct Stencil {
    int nr,nz,n,g,m;
    Pattern pattern;
    Sym<double> L;
    Vec area,vol,ion,bulk;
    Int fixed,pre;
    double Te,c;
    const Vec &ni,&ns;
    Stencil(const Vec &r,const Vec &z,const Fields& data,int start,int size,double Te,double cap):
      nr((int)r.size()),nz((int)z.size()),n(nr*nz),g(start),m(size),
      pattern(n,links(nr,nz)),L(pattern),area(nr),vol(n),ion(n),bulk(n),
      fixed(n,0),pre(n,0),Te(Te),c(cap/eps0),ni(data.at("ni")),ns(data.at("ns")){
        require((int)ni.size()==n && (int)ns.size()==nr,"Ion profile does not match edge grid");
        auto edge=[&](int a,int b,double w){L(a,a)+=w;L(b,b)+=w;L(a,b)-=w;};
        for(int i=0;i<nr;++i){
            double lo=i?.5*(r[i-1]+r[i]):0.,hi=i+1<nr?.5*(r[i]+r[i+1]):r.back();
            area[i]=.5*(hi*hi-lo*lo);
            fixed[i]=(i<g || i>=g+m);pre[i]=1;
            fixed[n-nr+i]=pre[n-nr+i]=1;
            require(ns[i]>=0 && ns[i]<1.e25,"Invalid electron reference density");
            for(int j=0;j<nz;++j){
                int k=j*nr+i;
                double dz=.5*(z[j+int(j+1<nz)]-z[j-int(j>0)]);
                if(i)edge(k,k-1,dz*lo/(r[i]-r[i-1]));
                if(j)edge(k,k-nr,area[i]/(z[j]-z[j-1]));
                require(ni[k]>=0 && ni[k]<1.e25,"Invalid ion density");
                vol[k]=area[i]*dz;
                ion[k]=q/eps0*vol[k]*ni[k];bulk[k]=q/eps0*vol[k]*ns[i];
            }
        }
    }
};
// Simultaneous triangular solves. Row-major blocks keep the guard columns
// contiguous and avoid repeatedly streaming the sparse factors.
void solve_many(const Sym<double>& A,RowMajor& X){
    auto& s=A.s;int n=s.n;
    RowMajor Y(n,X.cols());
    for(int i=0;i<n;++i)Y.row(i)=X.row(s.perm[i]);
    int base=s.p.back();
    for(int i=0;i<n;++i)
        for(int j=s.start[i];j<s.start[i+1];++j)Y.row(s.index[base+j])-=A.l[j]*Y.row(i);
    for(int i=0;i<n;++i)Y.row(i)/=A.d[i];
    for(int i=n-1;i>=0;--i){
        for(int j=s.start[i];j<s.start[i+1];++j)Y.row(i)-=A.l[j]*Y.row(s.index[base+j]);
        X.row(s.perm[i])=Y.row(i);
    }
}
struct State {
    Vec U,b,delta;
    Col charge,current,slope;
    RowMajor response;
    double wall=0,gauss=0;
    State(int n,int m):U(n),b(n),delta(n),charge(Col::Zero(m)),current(m),slope(m){}
    // F = L U + e/eps (ni - ne)*volume + area/eps (C*(U-Uback)+sigma).
    // Unknown is the positive voltage drop from the bulk. E = grad U.
    Vec residual(const Stencil& a,Sym<double>& J,bool initial){
        auto f=a.L.apply(U);
        J.a=a.L.a;
        gauss=0;
        for(int i=0;i<a.n;++i){
            double e=a.bulk[i]*std::exp(std::min(60.,-U[i]/a.Te));
            f[i]+=a.ion[i]-e;
            J(i,i)+=e/a.Te;
        }
        for(int l=0;l<a.m;++l){
            int i=a.g+l;
            f[i]+=a.area[i]*a.c*(U[i]-b[i]);
            if(initial)charge[l]=-eps0*f[i]/a.area[i];
            f[i]+=a.area[i]*charge[l]/eps0;
            J(i,i)+=a.area[i]*a.c;
        }
        const auto& fixed=initial?a.pre:a.fixed;
        for(int i=0;i<a.n;++i){
            if(fixed[i])f[i]=0;
            gauss=std::max(gauss,std::abs(f[i]/J(i,i)));
            f[i]=-f[i];
        }
        J.dirichlet(fixed,Vec(a.n),f);
        return f;
    }
    void init(const Stencil &a,double tol){
        Sym<double> J(a.pattern);
        for(int k=0;k<120;++k){
            auto f=residual(a,J,true);
            if(gauss<tol)return;
            J.factor();
            auto step=J.solve(f);
            double alpha=1.;
            for(int i=0;i<a.n;++i)if(step[i]<0)
                alpha=std::min(alpha,(1.8*a.Te+.85*std::max(0.,U[i]))/(-step[i]));
            for(int i=0;i<a.n;++i)U[i]+=alpha*step[i];
        }
        throw std::runtime_error("Poisson-Boltzmann initialization failed, check edge grid and densities.");
    }
    void linearize(const Stencil& a,const Vec& Ji,double thermal){
        Sym<double> J(a.pattern);
        auto f=residual(a,J,false);
        J.factor();
        response.setZero(a.n,a.m+1);
        for(int j=0;j<a.n;++j)response(j,0)=f[j];
        for(int l=0;l<a.m;++l){
            int i=a.g+l;
            response(i,1+l)=a.area[i]/eps0;
            double Je=thermal*a.ns[i]*std::exp(-std::max(0.,U[i])/a.Te);
            current[l]=Ji[i]-Je;slope[l]=U[i]>0?Je/a.Te:0.;
        }
        solve_many(J,response);
    }
};
// Periodic BDF2 wall balance: 1.5*sigma_k-2*sigma_{k-1}+0.5*sigma_{k-2}
// = dt*(Ji-Je). Eliminate each interior block before imposing periodicity.
// The return map has only 2*m rows irrespective of space or phase count.
double charge_step(const Stencil& a,std::vector<State>& phase,const Vec& Ji,double dt,double tol){
    int m=a.m,n=(int)phase.size();
    Dense map=Dense::Identity(2*m,2*m+1);
    std::vector<Dense> table;
    double largest=0,err=0;
    // A trial update can put the entire cycle into saturation or cutoff.
    // Regularize only the search direction in this case. The residual and
    // the convergence test always use the unmodified physical currents.
    for(int l=0;l<m;++l){
        double mean=0;
        for(auto& s:phase)mean+=s.slope[l]/n;
        double floor=.025*Ji[a.g+l]/a.Te;
        if(mean<floor)for(auto& s:phase)s.slope[l]+=floor-mean;
    }
    for(int k=0;k<n;++k){
        auto& s=phase[k];
        auto row=s.response.middleRows(a.g,m);
        Col res=1.5*s.charge-2*phase[(k+n-1)%n].charge+.5*phase[(k+n-2)%n].charge-dt*s.current;
        s.wall=0.;
        for(int l=0;l<m;++l)s.wall=std::max(s.wall,std::abs(res[l])/(dt*Ji[a.g+l]));
        err=std::max(err,s.wall);
        largest=std::max(largest,s.gauss);
        Dense M=1.5*Dense::Identity(m,m)+dt*s.slope.asDiagonal()*row.rightCols(m);
        Dense c(m,2*m+1);
        c.leftCols(m)=2*Dense::Identity(m,m);
        c.middleCols(m,m)=-.5*Dense::Identity(m,m);
        c.col(2*m)=dt*s.slope.asDiagonal()*row.col(0)-res;
        auto& P=table.emplace_back(M.partialPivLu().solve(c));
        Dense next=P.leftCols(2*m)*map;
        next.col(2*m)+=P.col(2*m);
        map.bottomRows(m)=map.topRows(m);
        map.topRows(m)=next;
    }
    if(err<tol && largest<tol)return 0.;
    Dense closure=Dense::Identity(2*m,2*m)-map.leftCols(2*m);
    auto lu=closure.fullPivLu();
    if(!lu.isInvertible())throw std::runtime_error("Periodic surface charge singular. Increase phase samples or check electron current.");
    Col x=lu.solve(map.col(2*m));
    std::vector<Col> dq;
    double alpha=1.;
    for(int k=0;k<n;++k){
        auto& s=phase[k];
        auto& P=table[k];
        Col delta=P.leftCols(2*m)*x+P.col(2*m);
        x.tail(m)=x.head(m);x.head(m)=delta;
        dq.push_back(delta);
        Eigen::Map<Col> du(s.delta.data(),a.n);
        du=s.response.col(0)-s.response.rightCols(m)*delta;
        if(!du.allFinite())throw std::runtime_error("Nonfinite edge step");
        for(int j=0;j<a.n;++j)if(du[j]<0)
            alpha=std::min(alpha,(1.8*a.Te+.85*std::max(0.,s.U[j]))/(-du[j]));
    }
    for(int k=0;k<n;++k){
        phase[k].charge+=alpha*dq[k];
        for(int i=0;i<a.n;++i)phase[k].U[i]+=alpha*phase[k].delta[i];
    }
    return alpha;
}
template<class Function> void phases(int n,Function f){
    std::exception_ptr ep;
    #pragma omp parallel for schedule(dynamic) if(n>=4)
    for(int k=0;k<n;++k){
        try{f(k);}catch(...){
            #pragma omp critical(efem_edge)
            {if(!ep)ep=std::current_exception();}
        }
    }
    if(ep)std::rethrow_exception(ep);
}
} // anonymous

Output edge_field(const Values& p,const Fields& data){
    const auto& r=data.at("r");const auto& z=data.at("z");
    check_grid(r);check_grid(z);
    int nr=(int)r.size(),nz=(int)z.size(),n=nr*nz;
    int g=steps(get(p,"first"),0,nr-1),m=steps(get(p,"dielectric"),0,std::min(64,nr-g));
    int nt=steps(get(p,"phases"),1,512);
    double te=get(p,"Te"),c=get(p,"capacitance"),f=get(p,"frequency");
    double tol=get(p,"tolerance",1.e-7);
    require(te>0 && te<1.e4 && c>=0 && c<.1 && f>0 && f<=1.e11 && tol>=1.e-11 && tol<.01,"Invalid edge parameters");
    require(n<=250000 && 1.*nt*n*(m+5)<=1.4e8,"Reduce grid or phase count to limit edge memory");
    const auto &back=data.at("voltage"),&Ji=data.at("Ji");
    require((int)back.size()==nt*nr && (int)Ji.size()==nr,"Invalid surface waveform");
    Stencil a(r,z,data,g,m,te,c);
    std::vector<State> phase(nt,State(n,m));
    double dt=1/(nt*f);
    double thermal=q*std::sqrt(q*te/(2*pi*me));
    for(int k=0;k<nt;++k){
        auto& s=phase[k];
        for(int i=0;i<nr;++i){
            double v=back[k*nr+i];
            require(std::abs(v)<1.e7,"Nonfinite or out-of-range sheath voltage");
            s.b[i]=s.U[i]=v;
        }
    }
    for(int l=0;l<m;++l){
        int i=g+l;
        double J0=thermal*a.ns[i];
        require(Ji[i]>0 && Ji[i]<J0,"No floating solution for guard electron and ion currents");
        double low=phase[0].b[i],high=low;
        for(auto& s:phase){low=std::min(low,s.b[i]);high=std::max(high,s.b[i]);}
        double left=-high,right=-low+te*std::log(J0/Ji[i])+te;
        for(int it=0;it<60;++it){
            double mid=.5*(left+right),je=0.;
            for(auto& s:phase)je+=J0*std::exp(-std::max(0.,s.b[i]+mid)/te);
            if(je>nt*Ji[i])left=mid;else right=mid;
        }
        for(auto& s:phase)s.U[i]=s.b[i]+.5*(left+right);
    }
    phases(nt,[&](int k){phase[k].init(a,tol*.01);});
    Output out;
    if(m){
        bool done=false;
        for(int it=0;it<60;++it){
            phases(nt,[&](int k){phase[k].linearize(a,Ji,thermal);});
            double alpha=charge_step(a,phase,Ji,dt,tol);
            double charge=0,poisson=0;
            for(auto& s:phase){charge=std::max(charge,s.wall);poisson=std::max(poisson,s.gauss);}
            out.series["kcl_history"].push_back(charge);
            out.series["poisson_history"].push_back(poisson);
            out.series["damping"].push_back(alpha);
            if(alpha==0.){done=true;break;}
        }
        require(done,"Cyclic edge charging failed, refine the mesh and increase the phase samples");
    }
    double worst=0,kcl=0;
    for(auto& s:phase){
        auto& u=out.series["drop"];u.insert(u.end(),s.U.begin(),s.U.end());
        worst=std::max(worst,s.gauss);kcl=std::max(kcl,s.wall);
        for(int j=0;j<m;++j){
            out.series["charge"].push_back(s.charge[j]);
            out.series["net_current"].push_back(s.current[j]);
        }
    }
    out.stats={{"poisson_defect_v",worst},{"periodic_charge_defect",kcl},
        {"charging_iterations",(double)out.series["damping"].size()}};
    return out;
}
} // namespace ef::kinetic


namespace ef::kinetic {
namespace {
// Piecewise trilinear E from second-order nodal derivatives on the r-z
// tensor grid. Track 3 Cartesian components so a path crossing the axis
// needs no reflection and retains angular momentum.
struct Electric{
    const Vec &r,&z;
    int nr,nz,n,nt;
    Vec er,ez;
    double peak=0;
    Electric(const Vec &r,const Vec &z,int nt,const Vec &u):
       r(r),z(z),nr((int)r.size()),nz((int)z.size()),n(nr*nz),nt(nt),er(u.size()),ez(u.size()){
        require((int)u.size()==nt*n,"Electric field volume and grid must match");
        auto diff=[&](int k,int x,const Vec& v,int d){
            int y=std::clamp(x,1,(int)v.size()-2);
            int l=k+(y-x)*d;
            double a=v[y]-v[y-1],b=v[y+1]-v[y];
            double sl=(u[l]-u[l-d])/a,sr=(u[l+d]-u[l])/b;
            return sl+(a+2*(v[x]-v[y]))*(sr-sl)/(a+b);
        };
        for(int k=0;k<n*nt;++k){
            int i=k%nr,j=(k/nr)%nz;
            require(std::abs(u[k])<1.e8,"Invalid sheath potential");
            er[k]=i==0 || i+1==nr?0:diff(k,i,r,1);
            ez[k]=diff(k,j,z,nr);
            peak=std::max(peak,std::sqrt(er[k]*er[k]+ez[k]*ez[k]));
        }
    }
    static int locate(const Vec& a,double x,int i){
        int stop=(int)a.size()-2;
        if(x<a[i]){
            do{--i;}while(i>0 && x<a[i]);
            i=std::max(i,0);
        }else if(x>a[i+1]){
            while(i<stop && x>a[i+1])++i;
        }
        return i;
    }
    V3 field(V3 p,double t,int &i,int &j)const{
        double R=std::sqrt(p.x*p.x+p.y*p.y);
        i=locate(r,R,i);j=locate(z,p.z,j);
        double w=std::clamp((R-r[i])/(r[i+1]-r[i]),0.,1.);
        double u=std::clamp((p.z-z[j])/(z[j+1]-z[j]),0.,1.);
        int k=(int)t%nt;
        double f=t-std::floor(t);
        auto sample=[&](const Vec& v){
            auto val=[&](int frame){
                auto a=v.data()+frame*n+j*nr+i;
                return (1-u)*((1-w)*a[0]+w*a[1])+u*((1-w)*a[nr]+w*a[nr+1]);
            };
            return (1-f)*val(k)+f*val(k+1==nt?0:k+1);
        };
        double a=R>0?sample(er)/R:0.;
        return {a*p.x,a*p.y,sample(ez)};
    }
};
}
Fields edge_trace(const Values& p,const Fields& data){
    const auto &r=data.at("r"),&z=data.at("z"),&launch=data.at("launch");
    check_grid(r);check_grid(z);
    int nt=steps(get(p,"phases"),1,512);
    require(1.*nt*r.size()*z.size()<=2.8e7,"Electric field too large");
    Electric E(r,z,nt,data.at("drop"));
    int species=steps(get(p,"species"),0,4);
    int max_steps=steps(get(p,"max_steps",50000),8,1000000);
    int phase_steps=steps(get(p,"phase_steps",48),8,2048);
    int count=steps((double)launch.size(),1,500000);
    int keep=steps(get(p,"tracks"),0,std::min(128,count));
    double te=get(p,"Te"),tg=get(p,"Tg"),ti=get(p,"Ti",tg);
    double f=get(p,"frequency"),pressure=get(p,"pressure");
    double fraction=get(p,"fraction_n2"),cx=get(p,"cx",5.e-19),iso=get(p,"iso",1.e-19);
    double cfl=get(p,"cell_step",.6);
    double random_seed=get(p,"seed");
    require(te>0 && te<1.e4 && tg>0 && tg<1.e6 && ti>=0 && ti<1.e6 &&
            f>0 && f<=1.e11 && pressure>=0 && pressure<=1.e6 &&
            fraction>=0 && fraction<=1 && cx>=0 && iso>=0 && cx<1.e-14 && iso<1.e-14 &&
            cfl>=.02 && cfl<=1. && random_seed>=0 && random_seed<=4294967295.,
            "Invalid trajectory parameters");
    for(double R:launch)require(R>=0 && R<=r.back(),"Launch radius outside domain");
    auto seed=(uint64_t)random_seed;
    constexpr double mass_amu[]={39.948,28.0134,14.0067,56.0268,42.0201};
    double mass=mass_amu[species]*amu;
    double qm=q/mass,thermal=std::sqrt(kb*ti/mass);
    double bohm=std::sqrt(qm*te);
    double N=pressure/(kb*tg),max_dt=1/(f*phase_steps);
    IonGas ar(N*(1-fraction),tg,39.948*amu,mass,iso,species==0?cx:0.,species==0 && get(p,"phelps")>0);
    IonGas n2(N*fraction,tg,28.0134*amu,mass,iso,species==1?cx:0.,false);
    Fields out;
    for(auto name:{"radius","energy","angle","radial_angle","azimuth_angle","phase","status","cx","scattering","time","steps"})
        out[name].resize(count);
    auto &radius=out["radius"],&energy=out["energy"],&angle=out["angle"],&signed_angle=out["radial_angle"];
    auto &az_angle=out["azimuth_angle"],&flight=out["time"],&phase=out["phase"];
    auto &cx_count=out["cx"],&iso_count=out["scattering"],&status=out["status"],&used=out["steps"];
    std::vector<Vec> paths(keep);
    #pragma omp parallel for schedule(dynamic,32) if(count>=256)
    for(int h=0;h<count;++h){
        Random rng(seed+UINT64_C(0xd1b54a32d192ed03)*(h+1));
        V3 x{launch[h],0.,z.back()},v{0.,0.,-bohm};
        if(thermal){rng.gaussian2(v.x,v.y);v.x*=thermal;v.y*=thermal;}
        double t=rng.uniform()/f,t0=t,depth=rng.exponential();
        int i=0,j=(int)z.size()-2;
        int line=keep?int((int64_t)h*keep/count):0;
        bool track=keep && h==int(((int64_t)line*count+keep-1)/keep);
        auto node=[&](){
            auto& a=paths[line];
            a.push_back(std::sqrt(x.x*x.x+x.y*x.y));a.push_back(x.z);a.push_back(t-t0);
        };
        double dlast=0,dpath=(r.back()+z.back())/2048.;
        if(track)node();
        for(int step=0;step<max_steps;++step){
            used[h]=step+1;
            V3 a0=E.field(x,t*f*nt,i,j)*qm;
            double ds=cfl*std::min(z[j+1]-z[j],r[i+1]-r[i]);
            double speed=v.norm();
            double dt=std::min(max_dt,2*ds/(speed+std::sqrt(v.norm2()+2*(a0.norm()+1.e-9)*ds)));
            double rate=0,rar=0;
            bool collision=false;
            if(N>0){
                double vmax=speed+qm*E.peak*dt;
                rar=ar.bound(vmax);rate=rar+n2.bound(vmax);
                if(depth<rate*dt){dt=depth/rate;collision=true;}
                else depth-=rate*dt;
            }
            V3 xm=x+(v+a0*(.25*dt))*(.5*dt);
            V3 a=E.field(xm,(t+.5*dt)*f*nt,i,j)*qm;
            V3 xn=x+(v+a*(.5*dt))*dt;
            if(xn.z<=0.){
                // Shorten the last step before sampling impact velocity.
                dt=2*x.z/(-v.z+std::sqrt(std::max(0.,v.z*v.z-2*a.z*x.z)));
                xn=x+(v+a*(.5*dt))*dt;xn.z=0.;
            }
            v=v+a*dt;t+=dt;
            if(track)dlast+=(xn-x).norm();
            x=xn;
            double R2=x.x*x.x+x.y*x.y;
            if(R2>r.back()*r.back()){status[h]=-2.;break;}
            if(x.z>z.back()){status[h]=-1.;break;}
            if(x.z<=0.){
                status[h]=1.;
                double R=std::sqrt(R2);
                double vr=R?(x.x*v.x+x.y*v.y)/R:v.x;
                double vp=R?(x.x*v.y-x.y*v.x)/R:v.y;
                energy[h]=.5*v.norm2()/qm;
                angle[h]=std::atan2(std::sqrt(v.x*v.x+v.y*v.y),-v.z)*(180./pi);
                signed_angle[h]=std::atan2(vr,-v.z)*(180./pi);
                az_angle[h]=std::atan2(vp,-v.z)*(180./pi);
                break;
            }
            if(collision){
                bool first=rate*rng.uniform()<rar;
                int event=(first?ar:n2).candidate(v,first?rar:rate-rar,rng);
                if(event==1)++iso_count[h];
                if(event==2)++cx_count[h];
                depth=rng.exponential();
            }
            if(track && dlast>dpath && paths[line].size()<3069){node();dlast=0.;}
        }
        if(track)node();
        radius[h]=std::sqrt(x.x*x.x+x.y*x.y);
        flight[h]=t-t0;phase[h]=360*(t*f-std::floor(t*f));
    }
    auto& path=out["tracks"];
    for(auto& a:paths){
        path.insert(path.end(),a.begin(),a.end());
        out["lengths"].push_back(a.size()/3);
    }
    return out;
}
} // namespace ef::kinetic
