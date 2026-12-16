#include "electron.hpp"
#include "tm_shape.hpp"
#include <unordered_map>
#include <chrono>

namespace ef::kinetic {
namespace {
using Key=uint64_t;
Key key(int a,int b){return (Key(std::min(a,b))<<32)|Key(std::max(a,b));}
struct Edge{
    int a,b,tag=-1,count=0,row=-1;
};
struct Basis{
    Point t,offset;
    double turn;
};
Basis face(const Mesh& m,const Triangle& cell,int j){
    // Orient every face counter-clockwise in the (r,z) plane regardless
    // of the original triangle ordering. The two interior traces cancel.
    int i=cell.v[j];
    double z=(m.x[cell.v[0]][1]+m.x[cell.v[1]][1]+m.x[cell.v[2]][1])/3.;
    Point d={cell.area*2.*cell.dz[j],-cell.area*2.*cell.dr[j]};
    Point a={.5*(cell.r-m.x[i][0]),.5*(z-m.x[i][1])};
    return {d,a,d[1]*a[0]-d[0]*a[1]};
}
C magnetic_average(const Mesh& m,const Triangle& t,const CVec& h,bool radial){
    RadialTM shape(t,m);
    C total=0.;
    for(const auto& b:quadrature){
        double r=0.,active=0.;
        C v=0.;
        for(int j=0;j<3;++j){
            auto i=t.v[j];double radius=m.x[i][0];
            r+=radius*b[j];if(radius>0.)active+=b[j];
            v+=(radial?shape.value(j,b):radius)*b[j]*h[i];
        }
        total+=b[3]*(radial?1.:active)/r*v;
    }
    return total;
}
C trace(const Mesh& m,const Edge& e,const CVec& h,bool radial){
    auto [a,z]=m.x[e.a];auto [b,y]=m.x[e.b];
    C mean=0.;
    double w=std::sqrt(.15);
    for(auto [s,q]:std::array<Point,3>{{{.5-w,5./18},{.5,4./9},{.5+w,5./18}}}){
        double r=a*(1.-s)+b*s;
        if(r==0.)continue;
        double l=(a>0.?1.-s:0.)+(b>0.?s:0.);
        if(radial){
            double mid=2*a*b/(a+b);
            mean+=q/r*((1.-s)*(a*(1.-s)+mid*s)*h[e.a]+s*(b*s+mid*(1.-s))*h[e.b]);
        }else mean+=q*l/r*(a*(1.-s)*h[e.a]+b*s*h[e.b]);
    }
    return mean*std::hypot(b-a,y-z);
}
} // namespace

// Local Nedelec reconstruction E = c + alpha*(-(z-zc),r-rc). The slope
// alpha is fixed by Faraday's integral law. Find the two remaining
// degrees of freedom per triangle closest in volume norm to its raw
// centroid field. The Lagrange multipliers on the interior and metal
// edges make the tangential electric trace single-valued.
Output recover_tm(const Mesh& m,const Values& p,const Fields& nodes,const Fields& cells){
    using Clock=std::chrono::steady_clock;
    auto start=Clock::now();
    const double w=2*pi*get(p,"frequency"),mu=mu0*get(p,"gas_mu",1.);
    require(w>0. && mu>0.,"TM recovery requires positive frequency and permeability");
    bool radial=get(p,"radial_basis")!=0.;
    double sigma=get(p,"wall_sigma");
    C zs=sigma>0.?C(1.,1.)*std::sqrt(w*mu0/(2*sigma)):C{};
    Output o;
    size_t nt=m.tri.size();
    std::vector<Tags> ids(nt);
    std::vector<Edge> edges;
    {
        std::unordered_map<Key,int> link;
        for(size_t k=0;k<nt;++k){
            auto& t=m.tri[k];if(t.mat)continue;
            for(int j=0;j<3;++j){
                int a=t.v[(j+1)%3],b=t.v[(j+2)%3];
                auto [entry,added]=link.emplace(key(a,b),int(link.size()));
                if(added)edges.push_back({a,b});
                auto id=entry->second;
                require(++edges[id].count<=2,"Non-manifold field reconstruction");
                ids[k][j]=id;
            }
        }
        for(auto& b:m.bd){
            auto it=link.find(key(b.a,b.b));
            if(it!=link.end())edges[it->second].tag=b.tag;
        }
    }
    int n=0;
    for(auto& e:edges){
        bool wall=e.tag==Wafer || e.tag==Ground || e.tag==Inlet || e.tag==Exhaust || e.tag==Terminal || e.tag==Float;
        if(e.count==2 || wall)e.row=n++;
    }
    require(size_t(n)<edges.size(),"A closed conducting loop leaves dependent edge constraints");
    require(n>0,"No tangential field constraints in the gas");
    std::vector<std::pair<int,int>> graph;
    graph.reserve(nt*3);
    for(size_t k=0;k<nt;++k)if(!m.tri[k].mat){
        auto& row=ids[k];
        for(auto& id:row)id=edges[id].row;
        for(int j=0;j<3;++j)if(row[j]>=0 && row[(j+1)%3]>=0)
            graph.emplace_back(row[j],row[(j+1)%3]);
    }
    Pattern pat(n,graph);
    Sym<double> A(pat);
    for(size_t k=0;k<nt;++k){
        auto& t=m.tri[k];if(t.mat)continue;
        for(int i=0;i<3;++i)if(ids[k][i]>=0)for(int j=0;j<=i;++j)if(ids[k][j]>=0){
            auto u=face(m,t,i).t,v=face(m,t,j).t;
            A(ids[k][i],ids[k][j])+=(u[0]*v[0]+u[1]*v[1])/t.vol;
        }
    }
    A.factor();
    o.stats["edge_constraints"]=n;
    for(std::string port:{"inner","outer"}){
        auto field=[&](const Fields& block,const std::string& name,size_t count){
            auto& a=block.at(name+"_"+port+"_re");
            auto& b=block.at(name+"_"+port+"_im");
            require(a.size()==count && b.size()==count,"Invalid TM phasor length");
            CVec f(count);
            for(size_t j=0;j<count;++j)f[j]={a[j],b[j]};
            return f;
        };
        auto h=field(nodes,"Hphi",m.x.size());
        auto r=field(cells,"Er",nt),z=field(cells,"Ez",nt);
        CVec alpha(nt);
        for(size_t k=0;k<nt;++k)if(!m.tri[k].mat)
            alpha[k]=.5*I*(w*mu)*magnetic_average(m,m.tri[k],h,radial);
        auto residual=[&](Vec& real,Vec& imag){
            real.assign(n,0.);imag.assign(n,0.);
            double reference=0.;
            for(size_t k=0;k<nt;++k){
                auto& t=m.tri[k];if(t.mat)continue;
                for(int j=0;j<3;++j){
                    int id=ids[k][j];if(id<0)continue;
                    auto f=face(m,t,j);
                    C e=r[k]*f.t[0]+z[k]*f.t[1]+alpha[k]*f.turn;
                    real[id]+=e.real();imag[id]+=e.imag();
                    reference+=std::norm(e);
                }
            }
            for(auto& e:edges)if(e.row>=0 && e.count==1){
                C v=zs*trace(m,e,h,radial);
                real[e.row]+=v.real();imag[e.row]+=v.imag();
            }
            return std::sqrt((dot(real,real)+dot(imag,imag))/std::max(1.e-60,reference));
        };
        Vec real,imag;
        auto& info=o.stats;
        info["edge_before_"+port]=residual(real,imag);
        auto a=A.solve(real),b=A.solve(imag);
        double correction=0.,norm=0.,curlerr=0.,faraday=0.;
        for(size_t k=0;k<nt;++k){
            auto& t=m.tri[k];if(t.mat)continue;
            C er=0.,ez=0.;
            for(int j=0;j<3;++j){
                int id=ids[k][j];if(id<0)continue;
                auto v=face(m,t,j).t;
                C lambda=C(a[id],b[id])/t.vol;
                er+=v[0]*lambda;ez+=v[1]*lambda;
            }
            correction+=t.vol*(std::norm(er)+std::norm(ez));
            norm+=t.vol*(std::norm(r[k])+std::norm(z[k]));
            r[k]-=er;z[k]-=ez;
            C sum=0.;
            for(int j=0;j<3;++j){
                auto f=face(m,t,j);
                sum+=r[k]*f.t[0]+z[k]*f.t[1]+alpha[k]*f.turn;
            }
            C source=2.*alpha[k]*t.area;
            curlerr+=std::norm(sum-source);faraday+=std::norm(source);
        }
        info["edge_correction_"+port]=std::sqrt(correction/std::max(1.e-60,norm));
        info["edge_faraday_"+port]=std::sqrt(curlerr/std::max(1.e-60,faraday));
        info["edge_after_"+port]=residual(real,imag);
        o.split(o.cells,"Er_"+port,r);o.split(o.cells,"Ez_"+port,z);
        o.split(o.cells,"turn_"+port,alpha);
    }
    o.stats["seconds_edge_recovery"]=std::chrono::duration<double>(Clock::now()-start).count();
    return o;
}
} // namespace ef::kinetic
