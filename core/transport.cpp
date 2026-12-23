#include "transport.hpp"
#include "timing.hpp"

namespace ef {
static std::vector<std::pair<int,int>> adjacency(const Mesh&m,int blocks=1){
    int n=(int)m.node.size();
    std::vector<std::pair<int,int>> graph;
    // In an orthogonal section the two P1 gradients across a
    // rectangle's diagonal are orthogonal. Such edges have identically
    // zero scalar flux, even with variable cell conductivity. Keeping
    // them in the graph creates unnecessary fill for every species.
    for(auto &t:m.tri) if(!t.mat)for(int i=0;i<3;++i)for(int j=0;j<3;++j){
        if(blocks==1 && (i>=j || t.dr[i]*t.dr[j]+t.dz[i]*t.dz[j]==0.))continue;
        for(int u=0;u<blocks;++u)for(int v=u;v<blocks;++v)
            graph.emplace_back(m.gas[t.v[i]]+n*u,m.gas[t.v[j]]+n*v);
    }
    return graph;
}
static Pattern gas_matrix(const Mesh& m,const Values& p,int blocks,const std::vector<std::pair<int,int>>& edges){
    int n=(int)m.node.size();
    bool nd=use_nd(p,n,8000);
    Int order;
    if(nd){
        std::vector<Point> xy;
        for(int id:m.node)xy.push_back(m.x[id]);
        if(blocks==1)order=nd_order(xy,edges);
        else {
            std::vector<std::pair<int,int>> graph;
            for(auto& t:m.tri)if(!t.mat)for(int i=0;i<3;++i)
                graph.emplace_back(m.gas[t.v[i]],m.gas[t.v[(i+1)%3]]);
            for(int i:nd_order(xy,graph))for(int d=0;d<blocks;++d)order.push_back(i+n*d);
        }
    }
    return Pattern(n*blocks,edges,order,nd,get(p,"parallel_front")!=0);
}
static Pattern gas_pattern(const Mesh& m,const Values& p,StageCache* cache,bool& reused){
    auto edges=adjacency(m);
    if(cache){
        // Exact ordered comparison, including the global-to-local indexing.
        // Equal node counts or a hash alone would not establish compatibility.
        if(cache->pattern && cache->pattern->nd==use_nd(p,(int)m.node.size(),8000) &&
           cache->pattern->parallel==(get(p,"parallel_front")!=0) && cache->nodes==m.node && cache->edges==edges){
            reused=true;
            auto stored=std::move(cache->pattern);
            return std::move(*stored);
        }
        cache->factors.reset();
        cache->pattern.reset();
        cache->nodes=m.node;
        cache->edges=edges;
    }
    return gas_matrix(m,p,1,edges);
}
Gas::Gas(const Mesh& mesh,const Values&p,StageCache* cache):m(mesh),n((int)m.node.size()),pattern(gas_pattern(m,p,cache,reused_pattern)),
    vol(m.volumes),wafer(n),ground(n),window(n),inlet(n),exit(n),wall(n),ur(n),uz(n),pressure(n){
    require(n>0,"No gas cells");
    std::map<std::pair<int,int>,double> weights;
    for(auto &t:m.tri)if(!t.mat)for(int k=0;k<3;++k){
        int l=(k+1)%3,i=m.gas[t.v[k]],j=m.gas[t.v[l]];
        weights[std::minmax(i,j)]-=t.vol*(t.dr[k]*t.dr[l]+t.dz[k]*t.dz[l]);
    }
    double total=0.;
    for(auto [ij,c]:weights){
        if(c==0.)continue;
        auto [i,j]=ij;
        links.push_back({i,j,pattern.at(i,i),pattern.at(j,j),pattern.at(i,j),std::max(0.,c)});
        total+=std::abs(c);clipped+=std::max(0.,-c);
    }
    if(cache){
        std::vector<std::pair<int,int>> active;
        active.reserve(links.size());
        for(auto& link:links)active.emplace_back(link.i,link.j);
        if(reused_pattern && active!=cache->active){
            // Edge cancellation can change the gas stencil even on the
            // same triangles. Rebuild the deterministic symbolic order.
            cache->factors.reset();
            pattern=gas_matrix(m,p,1,cache->edges);
            reused_pattern=false;
        }
        cache->active=std::move(active);
    }
    clipped/=std::max(1e-30,total);
    for(auto &b:m.bd){
        if(b.tag==Axis || b.tag==Skirt || m.gas[b.a]<0 || m.gas[b.b]<0)continue;
        for(int k:{b.a,b.b}){
            int i=m.gas[k];double area=m.side(b,k);
            if(b.tag==Wafer || b.tag==PlasmaEdge)wafer[i]+=area;
            else if(b.tag==Exhaust)exit[i]+=area;
            else if(b.tag==Inlet)inlet[i]+=area;
            else if(b.tag==Interface || b.tag==Insulator || b.tag==Float)window[i]+=area;
            else ground[i]+=area;
            wall[i]+=area;
        }
    }
    wind.assign(links.size(),0);
    Stopwatch timer;
    flow(p);
    profile["seconds_flow"]=timer.lap();
}
void Gas::flow(const Values&p){
    // Stabilized P1/P1 axisymmetric creeping flow. Dirichlet, uniform normal
    // injection and natural (traction-free) annular exhaust. Static pressure
    // is the operating point; computed pressure is a perturbation.
    double Qin=get(p,"flow_sccm")*1.e-6/60*101325./get(p,"pressure")*get(p,"gas_temperature")/273.15;
    double ain=std::accumulate(inlet.begin(),inlet.end(),0.);
    double aout=std::accumulate(exit.begin(),exit.end(),0.);
    if(!Qin || !ain || !aout)return;
    double f=get(p,"fraction_n2");
    bool helium=get(p,"helium_carrier")!=0.;
    bool hydrogen=get(p,"hydrogen_carrier")!=0.;
    double mu2=hydrogen?8.96e-6:get(p,"oxygen_carrier")?2.07e-5:1.78e-5;
    double mass2=hydrogen?2.01588:get(p,"oxygen_carrier")?31.9988:28.014;
    double mu=((helium?1.9825e-5:2.23e-5)*(1-f)+mu2*f)*std::pow(get(p,"gas_temperature")/300.,.7);
    double rho=get(p,"pressure")*((helium?4.002602:39.948)*(1-f)+mass2*f)*amu/(kb*get(p,"gas_temperature"));
    max_reynolds=Qin/ain*rho*get(p,"gap")/mu;
    Stopwatch stokes;
    Pattern pattern3=gas_matrix(m,p,3,adjacency(m,3));
    for(auto& [key,value]:pattern3.info(sizeof(double)))profile["stokes_"+key]=value;
    Sym<double> A(pattern3);
    Int fixed(3*n);Vec v(3*n),rhs(3*n);
    // Orient inlet normals toward the center of their neighboring triangle.
    std::map<std::pair<int,int>,Point> inside;
    for(auto &t:m.tri)if(!t.mat)for(int i=0;i<3;++i)
        inside[std::minmax(t.v[i],t.v[(i+1)%3])]=m.x[t.v[(i+2)%3]];
    for(auto &b:m.bd){
        if(m.gas[b.a]<0 || m.gas[b.b]<0 || b.tag==Exhaust)continue;
        for(int k:{b.a,b.b}){
            int i=m.gas[k];
            fixed[i]=1;if(b.tag!=Axis)fixed[i+n]=1;
            if(b.tag==Inlet){
                auto a=m.x[b.a],z=m.x[b.b],c=inside.at(std::minmax(b.a,b.b));
                double nr=(a[1]-z[1])/b.length,nz=(z[0]-a[0])/b.length;
                double sign=nr*(c[0]-a[0])+nz*(c[1]-a[1])>0?1.:-1.;
                v[i]=nr*sign*Qin/ain;v[i+n]=nz*sign*Qin/ain;
            }
        }
    }
    for(auto &t:m.tri)if(!t.mat){
        double stab=.1*t.area/mu;
        for(int j=0;j<3;++j){
            int a=m.gas[t.v[j]];
            double integral=2*pi*t.area*(3*t.r+m.x[t.v[j]][0])/12.;
            for(int l=0;l<3;++l){
                int b=m.gas[t.v[l]];
                if(j<=l){
                    double k=t.vol*(t.dr[j]*t.dr[l]+t.dz[j]*t.dz[l]);
                    double axis=0;
                    for(auto &x:quadrature){
                        double r=0;for(int h=0;h<3;++h)r+=x[h]*m.x[t.v[h]][0];
                        axis+=2*pi*t.area*x[3]*x[j]*x[l]/r;
                    }
                    A(a,b)+=mu*(k+axis);A(a+n,b+n)+=mu*k;
                    A(a+2*n,b+2*n)-=stab*k;
                }
                A(a+2*n,b)-=integral*t.dr[l]+2*pi*t.area*(1+(l==j))/12.;
                A(a+2*n,b+n)-=integral*t.dz[l];
            }
        }
    }
    A.dirichlet(fixed,v,rhs);
    Stopwatch factor;
    A.factor();
    profile["seconds_stokes_factor"]=factor.lap();
    auto x=A.solve(rhs);
    profile["seconds_stokes"]=stokes.lap();
    for(int i=0;i<n;++i){ur[i]=x[i];uz[i]=x[n+i];pressure[i]=x[2*n+i];}
    // Project edge fluxes onto the conservative subspace using a graph
    // pressure correction. Nodal inlet and outlet integrals are prescribed.
    Sym<double> poisson(pattern);Vec divergence(n);
    for(size_t e=0;e<links.size();++e){
        auto [i,j,di,dj,k,w]=links[e];
        auto a=m.x[m.node[i]],b=m.x[m.node[j]];
        wind[e]=.5*w*((ur[i]+ur[j])*(b[0]-a[0])+(uz[i]+uz[j])*(b[1]-a[1]));
        divergence[i]-=wind[e];divergence[j]+=wind[e];
        poisson.a[di]+=w;poisson.a[dj]+=w;poisson.a[k]-=w;
    }
    for(int i=0;i<n;++i)divergence[i]+=Qin*(inlet[i]/ain-exit[i]/aout);
    poisson(0,0)+=1;poisson.factor();
    auto corr=poisson.solve(divergence);
    for(size_t e=0;e<links.size();++e){
        auto [i,j,di,dj,k,w]=links[e];double u=w*(corr[i]-corr[j]);
        wind[e]+=u;divergence[i]-=u;divergence[j]+=u;
    }
    for(auto x:divergence)flux_error+=std::abs(x)/Qin;
}
void Gas::diagnose(Output&o)const{
    o.stats.insert(profile.begin(),profile.end());
    for(auto& [key,value]:pattern.info())o.stats["gas_"+key]=value;
    o.stats["gas_real_workers"]=pattern.front_workers(sizeof(double));
    o.stats["gas_re"]=max_reynolds;o.stats["flow_mass_error"]=flux_error;
    o.stats["negative_edge_weight_fraction"]=clipped;
    if(max_reynolds>5)o.warnings.emplace_back("flow_inertia");
    if(clipped>.01)o.warnings.emplace_back("mesh_transmissibility");
    o.nodes["velocity_r"]=m.extend(ur);o.nodes["velocity_z"]=m.extend(uz);
    o.nodes["pressure_delta"]=m.extend(pressure);
}
void Operator::assemble(const Vec& D,const Vec& sink,const Vec *drift,bool flow,const Vec*extra){
    a.clear();drift_max=0;
    for(int i=0;i<g.n;++i)a(i,i)=sink[i];
    for(size_t e=0;e<g.links.size();++e){
        auto [i,j,di,dj,k,c]=g.links[e];
        double d=c*2*D[i]*D[j]/std::max(1.e-60,D[i]+D[j]);
        double f=(drift?d*((*drift)[i]-(*drift)[j]):0.)+(flow?g.wind[e]:0.)+(extra?(*extra)[e]:0.);
        double pe=f/std::max(d,1e-60);
        double h=d*bernoulli(std::abs(pe))+.5*std::abs(f);
        a.a[di]+=h;a.a[dj]+=h;a.a[k]-=h;
        adv[e]=.5*f;drift_max=std::max(drift_max,std::abs(f));
    }
}
Vec Operator::flux(const Vec &u)const {
    Vec b=a.apply(u);
    for(size_t e=0;e<g.links.size();++e){
        auto [i,j,di,dj,k,c]=g.links[e];
        double f=adv[e]*(u[i]+u[j]);b[i]+=f;b[j]-=f;
    }
    return b;
}
Vec Operator::edge_flux(const Vec& u)const{
    Vec out(g.links.size());
    for(size_t e=0;e<out.size();++e){
        auto [i,j,di,dj,k,c]=g.links[e];
        out[e]=-a.a[k]*(u[i]-u[j])+adv[e]*(u[i]+u[j]);
    }
    return out;
}
Vec Operator::solve(const Vec& b,double rel_tol){
    if(std::all_of(b.begin(),b.end(),[](double x){return x==0.;}))return Vec(g.n);
    factor();
    return solve_factored(b,rel_tol);
}
Vec Operator::solve_factored(const Vec& b,double rel_tol)const{
    require(rel_tol>0. && rel_tol<1.,"Invalid transport tolerance");
    double norm2=dot(b,b);
    if(norm2==0.)return Vec(g.n);
    auto checked=[](double value,const char* name){
        if(value==0. || !std::isfinite(value))
            throw std::runtime_error(std::string("Transport BiCGStab breakdown: ")+name);
        return value;
    };
    checked(norm2,"RHS norm");
    Vec x=a.solve(b);
    if(!drift_max)return x;
    // Right-preconditioned BiCGStab with a symmetric SG preconditioner.
    auto r=flux(x);
    for(int i=0;i<g.n;++i)r[i]=b[i]-r[i];
    double target=norm2*rel_tol;
    if(dot(r,r)<target)return x;
    Vec r0=r,v(g.n),p(g.n);
    double alpha=1.,omega=1.,rho=1.;
    for(int iter=0;iter<80;++iter){
        double next=checked(dot(r,r0),"rho");
        // rho and omega start at one and are checked on every assignment.
        double beta=(next/rho)*(alpha/omega);rho=next;
        if(!std::isfinite(beta))throw std::runtime_error("Transport BiCGStab breakdown: beta");
        for(int i=0;i<g.n;++i)p[i]=r[i]+beta*(p[i]-omega*v[i]);
        auto y=a.solve(p);v=flux(y);
        alpha=checked(rho/checked(dot(r0,v),"dot(r0,v)"),"alpha");
        for(int i=0;i<g.n;++i){r[i]-=alpha*v[i];x[i]+=alpha*y[i];}
        if(dot(r,r)<target)return x;
        auto z=a.solve(r);auto t=flux(z);
        omega=checked(dot(t,r)/checked(dot(t,t),"dot(t,t)"),"omega");
        for(int i=0;i<g.n;++i){r[i]-=omega*t[i];x[i]+=omega*z[i];}
        if(dot(r,r)<target)return x;
    }
    throw std::runtime_error("Transport iteration failed. Refine the gas mesh or reduce advection.");
}
Vec Operator::transport(const Vec& D,const Vec& source,const Vec& sink,const Vec* drift,bool use_wind,const Vec*extra,double rel_tol){
    assemble(D,sink,drift,use_wind,extra);return solve(source,rel_tol);
}
} // namespace ef
