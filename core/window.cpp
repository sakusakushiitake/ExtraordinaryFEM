#include "window.hpp"
#include <Eigen/LU>
#include <set>
#include <chrono>

namespace ef {
namespace {
using Mat=Eigen::MatrixXcd;
using Row=Eigen::Matrix<C,Eigen::Dynamic,Eigen::Dynamic,Eigen::RowMajor>;
using Clock=std::chrono::steady_clock;
constexpr double edge_tol=1.e-10;
bool on(double a,double b){return std::abs(a-b)<edge_tol;}

Mesh section(const Mesh& src,double level,bool upper){
    Int map(src.n,-1),mat;
    std::vector<Tags> cells,edges;
    std::vector<Point> nodes;
    auto use=[&](int a){
        if(map[a]<0){map[a]=(int)nodes.size();nodes.push_back(src.x[a]);}
        return map[a];
    };
    for(auto &t:src.tri){
        double base=0;
        for(int i:t.v)base+=src.x[i][1]-level;
        if((base>0)!=upper)continue;
        auto v=t.v;
        for(int& i:v){
            require((src.x[i][1]-level)*(upper?1.:-1.)>=-edge_tol,"Window trace cuts a triangle");
            i=use(i);
        }
        cells.push_back(v);
        mat.push_back(t.mat);
        for(int k=0;k<3;++k){
            int a=v[k],b=v[(k+1)%3];
            if(on(nodes[a][1],level) && on(nodes[b][1],level))
                edges.push_back({a,b,upper?Interface:Ground});
        }
    }
    for(auto& b:src.bd){
        if(map[b.a]<0 || map[b.b]<0)continue;
        if(on(src.x[b.a][1],level) && on(src.x[b.b][1],level))continue;
        edges.push_back({map[b.a],map[b.b],b.tag});
    }
    // The lower mesh retains original node order so gas arrays remain in
    // the original kernel convention, even with several material islands.
    if(!upper){
        int k=0;
        Int perm(nodes.size());
        nodes.clear();
        for(int i=0;i<src.n;++i)if(map[i]>=0){
            perm[map[i]]=k++;nodes.push_back(src.x[i]);
        }
        for(auto& t:cells)for(int& j:t)j=perm[j];
        for(auto& b:edges){b[0]=perm[b[0]];b[1]=perm[b[1]];}
    }
    return Mesh(std::move(nodes),cells,mat,edges);
}

Int surface(const Mesh& m,double level){
    Int v;
    for(int j=0;j<m.n;++j)if(m.x[j][0]>0 && on(m.x[j][1],level))v.push_back(j);
    std::sort(v.begin(),v.end(),[&](int i,int j){return m.x[i][0]<m.x[j][0];});
    require(!v.empty() && v.size()<=1024 && m.n*v.size()<=18000000,
            "Window reduction requires 1..1024 active surface nodes and at most 18M response entries");
    for(int i=1;i<(int)v.size();++i)
        require(m.x[v[i]][0]>m.x[v[i-1]][0]+1.e-11,"Duplicate window trace nodes");
    return v;
}
Row green(const Sym<C>& a,const Int& v){
    int count=(int)v.size(),n=a.s.n;
    Row x(n,count);
    for(int j=0;j<count;++j){
        CVec rhs(n);rhs[v[j]]=1.;
        auto h=a.solve(rhs);
        for(int i=0;i<n;++i)x(i,j)=h[i];
    }
    return x;
}
struct Response {
    Mat G,absorption,inner;
    Response(const Mesh &m,const Int& trace,const Values &p,const Media& media,
             const Fields& data,double radius,double cut){
        const double omega=2*pi*get(p,"frequency");
        CVec sigma(m.node.size());
        const Vec &n=data.at("ne"),&nu=data.at("nu");
        require(n.size()==sigma.size() && nu.size()==sigma.size(),"Load mismatch in window reduction");
        for(size_t i=0;i<n.size();++i){
            require(n[i]>=0. && nu[i]>=0. && std::isfinite(n[i]+nu[i]),"Invalid frozen plasma");
            sigma[i]=n[i]*q*q/me/C(nu[i],omega);
        }
        Pattern pattern(m,false);
        Wave w(m,pattern,true,get(p,"radial_basis"));
        CVec eps,gas;
        std::array<CVec,2> rhs;
        w.assemble_tm(p,media,sigma,{0.,0.},eps,gas,rhs,true);
        w.a.factor();
        Row x=green(w.a,trace);
        G.resize(trace.size(),trace.size());
        for(int i=0;i<(int)trace.size();++i)G.row(i)=x.row(trace[i]);
        // Integrate the same azimuthal curl stiffness as the field solver.
        // Two Hermitian forms suffice for total and inner-plasma heating.
        for(int band=0;band<2;++band){
            Row y=Row::Zero(m.n,trace.size());
            for(size_t e=0;e<m.tri.size();++e){
                const auto& t=m.tri[e];
                if(t.mat || gas[e].real()==0.)continue;
                double d=.5*gas[e].real()/std::norm(omega*eps0*eps[e]);
                if(band){
                    double v=64*cut/radius-std::clamp(int(64*t.r/radius),0,63);
                    d*=std::clamp(v,0.,1.);
                    if(d==0.)continue;
                }
                for(int a=0,k=0;a<3;++a)for(int b=a;b<3;++b,++k){
                    int i=t.v[a],j=t.v[b];
                    C c=d*w.K[e][k];
                    y.row(i)+=c*x.row(j);
                    if(a!=b)y.row(j)+=c*x.row(i);
                }
            }
            auto& target=band?inner:absorption;
            target.noalias()=x.adjoint()*y;
        }
    }
};

// Trace projection H_upper = T H_lower. Interpolate r H_phi so TEM is
// transferred exactly away from the axis. Its transpose transfers the
// load on the weak form in the opposite direction, preserving power.
struct Junction {
    Int support;
    Mat T,remove;
    double max_h=0.;
    Junction(const Mesh& m,const Int& trace,const Vec& x,double level,bool radial){
        int n=(int)x.size()-1;
        std::vector<std::array<double,2>> slots;
        for(auto& edge:m.bd)if(on(m.x[edge.a][1],level)&&on(m.x[edge.b][1],level)){
            double a=m.x[edge.a][0],b=m.x[edge.b][0];
            slots.push_back({std::min(a,b),std::max(a,b)});
        }
        require(!slots.empty(),"No bottom apertures on the launcher");
        std::sort(slots.begin(),slots.end());
        std::vector<std::array<double,2>> apertures;
        for(auto v:slots){
            if(!apertures.empty() && on(apertures.back()[1],v[0]))apertures.back()[1]=v[1];
            else apertures.push_back(v);
        }
        // Remove the metal impedance over each newly opened interval.
        // A clipped surface element uses the same four-point quadrature
        // as the full TM wall form. x[0] is the constrained symmetry axis.
        struct Cut {int first;double lo,hi;};
        std::vector<Cut> cuts;
        std::set<int> used;
        for(auto [a,b]:apertures){
            require(a>=0 && b<=x.back()+edge_tol,"Aperture outside window");
            for(int j=0;j<n;++j){
                double lo=std::max(a,x[j]),hi=std::min(b,x[j+1]);
                if(hi-lo<=edge_tol)continue;
                if(j)used.insert(j-1);
                used.insert(j);
                cuts.push_back({j,lo,hi});
            }
        }
        support.assign(used.begin(),used.end());
        int count=(int)support.size();
        require(count>0,"Aperture has no support on the lower surface");
        Int pos(n+1,-1);
        for(int i=0;i<count;++i)pos[support[i]+1]=i;
        remove=Mat::Zero(count,count);
        for(const auto& [j,lo,hi]:cuts){
            double h=x[j+1]-x[j];
            max_h=std::max(h,max_h);
            for(auto [s,w]:std::array<std::array<double,2>,4>{{
                {.069431844202974,.173927422568727},{.330009478207572,.326072577431273},
                {.669990521792428,.326072577431273},{.930568155797026,.173927422568727}}}){
                double r=lo+s*(hi-lo),t=(r-x[j])/h;
                double u=j?x[j]*(1-t)/r:0.,v=j?x[j+1]*t/r:t;
                if(radial && j){u*=(x[j+1]+r)/(x[j]+x[j+1]);v*=(x[j]+r)/(x[j]+x[j+1]);}
                double c=2*pi*r*w*(hi-lo);
                int a=pos[j],b=pos[j+1];
                remove(b,b)+=c*v*v;
                if(j){
                    remove(a,a)+=c*u*u;
                    remove(a,b)+=c*u*v;remove(b,a)+=c*u*v;
                }
            }
        }
        T=Mat::Zero(trace.size(),count);
        for(int i=0;i<(int)trace.size();++i){
            double r=m.x[trace[i]][0];
            int j=std::clamp(int(std::lower_bound(x.begin(),x.end(),r)-x.begin()),1,n);
            if(on(r,x[j]) || on(r,x[j-1])){
                int k=on(r,x[j])?j:j-1;
                require(pos[k]>=0,"Inconsistent constrained trace");
                T(i,pos[k])=1.;
            }else{
                double t=(r-x[j-1])/(x[j]-x[j-1]);
                require(pos[j]>=0 && (j==1 || pos[j-1]>=0),"Missing window interpolation support");
                T(i,pos[j])=j==1?t:x[j]*t/r;
                if(j>1)T(i,pos[j-1])=x[j-1]*(1.-t)/r;
                if(radial && j>1){
                    T(i,pos[j-1])*=(x[j]+r)/(x[j]+x[j-1]);
                    T(i,pos[j])*=(x[j-1]+r)/(x[j]+x[j-1]);
                }
            }
        }
    }
    Mat restrict(const Mat& a)const{
        int k=(int)support.size();
        Mat b(k,k);
        for(int i=0;i<k;++i)for(int j=0;j<k;++j)b(i,j)=a(support[i],support[j]);
        return b;
    }
};

std::vector<Values> connect(const Mesh& m,double level,const Vec& x,const Values& p,const Media& mat,
                            const std::vector<Response>& loads){
    auto trace=surface(m,level);
    Junction junction(m,trace,x,level,get(p,"radial_basis"));
    auto& T=junction.T;
    int u=(int)T.rows(),d=(int)T.cols();
    double omega=2*pi*get(p,"frequency"),k0=omega/c0;
    const double conductivity=get(p,"wall_sigma");
    C zs=conductivity>0?C(1.,1.)*std::sqrt(.5*omega*mu0/conductivity):C(0.);
    Mat R=(I*k0*zs/eta)*junction.remove;
    Pattern pattern(m,true);
    Wave top(m,pattern,true,get(p,"radial_basis"));
    CVec eps,gas;
    std::array<CVec,2> rhs;
    top.assemble_tm(p,mat,{}, {1.,1.},eps,gas,rhs);
    top.a.factor();
    Mat source(m.n,2);
    Mat free(u,2),H(u,u);
    for(int i=0;i<2;++i){
        auto b=top.a.solve(rhs[i]);
        for(int j=0;j<m.n;++j)source(j,i)=b[j];
    }
    Row X=green(top.a,trace);
    for(int j=0;j<u;++j){
        free.row(j)=source.row(trace[j]);
        H.row(j)=X.row(trace[j]);
    }
    std::vector<Values> out;
    for(auto& load:loads){
        auto G=junction.restrict(load.G);
        // q is the forcing on the launcher side of the junction.
        // b = G (R b - T' q) is the trace on the window side.
        // free + H q = T b, preserving the weak action of both domains.
        Mat Y=(Mat::Identity(d,d)-G*R).partialPivLu().solve(G*T.transpose());
        Mat combined=H+T*Y;
        Mat current=combined.partialPivLu().solve(-free);
        Mat b=-Y*current;
        Mat incoming=R*b-T.transpose()*current;
        Mat drive=source+X*current;
        Mat absorption=incoming.adjoint()*junction.restrict(load.absorption)*incoming;
        Mat inner=incoming.adjoint()*junction.restrict(load.inner)*incoming;
        Mat total=b.adjoint()*(incoming-R*b);
        double loss=0.;
        for(const auto& wall:m.bd)if(wall.tag!=Axis && wall.tag!=Interface && wall.tag!=Inner && wall.tag!=Outer
                                       && wall.tag!=Insulator && wall.tag!=PlasmaEdge && wall.tag!=Skirt){
            auto [aa,ab,bb]=tm_edge_mass(m,wall,top.radial);
            for(int h=0;h<2;++h){
                C l=drive(wall.a,h),r=drive(wall.b,h);
                loss+=.25*zs.real()*(aa*std::norm(l)+bb*std::norm(r)+2*ab*(l*std::conj(r)).real());
            }
        }
        double returned=0.;
        C S[2][2]{};
        Values v;
        for(int i=0;i<2;++i){
            auto& port=top.guides[i];
            for(int h=0;h<2;++h)for(int mode=0;mode<(int)port.amplitude.size();++mode){
                if(port.amplitude[mode]==0.)continue;
                C val=0.;
                for(int j=0;j<(int)port.nodes.size();++j)val+=port.dual[mode][j]*drive(port.nodes[j],h);
                C reflected=-val*port.amplitude[mode]+double(i==h && mode==0);
                if(mode==0){
                    S[i][h]=reflected;
                    std::string name="s"+std::to_string(i+1)+std::to_string(h+1);
                    v[name+"_re"]=reflected.real();v[name+"_im"]=reflected.imag();
                }
                returned+=.5*std::norm(reflected);
            }
        }
        double abs=.5*absorption.trace().real();
        double lower=.25*total.trace().imag()/(omega*eps0);
        v["absorption"]=abs;
        v["reflected"]=returned;
        v["worst_absorption"]=std::min(absorption(0,0).real(),absorption(1,1).real());
        v["coupling"]=std::norm(S[0][1]);
        v["radial_fraction"]=.5*inner.trace().real()/std::max(1.e-24,abs);
        v["wall_upper"]=loss;
        v["loss_lower"]=lower-abs;
        v["em_error"]=1.-returned-lower-loss;
        v["continuity_error"]=(free+H*current-T*b).norm()/std::max(free.norm(),1.e-30);
        v["reciprocity"]=std::abs(S[0][1]-S[1][0]);
        v["window_spacing"]=junction.max_h;
        v["upper_nodes"]=m.n;v["upper_trace"]=u;v["window_trace"]=d;
        require(std::abs(v["em_error"])<1.e-6 && v["continuity_error"]<1.e-6 && abs>=-1.e-8 &&
                v["loss_lower"]>=-1.e-7,"Nonpassive or singular split launcher system");
        out.push_back(std::move(v));
    }
    return out;
}

// Mesh only the air-filled two-level feed above the window. Rectangular
// patches share a single tensor of anchor coordinates; no CAD round trip.
Mesh coax_mesh(double level,double R,const Values& v,const Vec& slots,double h){
    const double divider=get(v,"divider"),d=get(v,"separator")*.5,
           lower=get(v,"inner_cavity_height"),height=get(v,"cavity_height"),
           gap=get(v,"window_standoff"),plate=get(v,"plate"),length=get(v,"feed_length"),
           width=get(v,"slot_width"),w1=get(v,"feed_width"),w2=get(v,"outer_feed_width",0.),
           a=get(v,"inner_radius")-.5*w1,b=a+w1,c=get(v,"outer_radius")-.5*w2,e=c+w2;
    require(R>0 && 0<a && a<b && b<c && c<e && e<divider-d && divider+d<R && d>0 &&
           lower>0 && lower+2*d<height && gap>=0 && plate>0 && length>0 && width>0 &&
           slots.size()>=2 && slots.size()<=64 && slots.front()>width/2 && slots.back()<R-width/2 &&
           slots.front()<divider && slots.back()>divider && h>0 && std::isfinite(h),
           "Invalid two-level coaxial feed");
    double z1=level+gap,z2=z1+plate,z3=z2+lower,z4=z3+2*d,z5=z2+height,z6=z5+length;
    Vec radial{0.,a,b,c,e,divider-d,divider+d,R};
    for(size_t i=0;i<slots.size();++i){
        double x=slots[i];
        require((!i || x-slots[i-1]>width)&&std::abs(x-divider)>d+.5*width,"Slot overlap with divider or neighbor");
        radial.push_back(x-width/2);radial.push_back(x+width/2);
    }
    auto fill=[&](Vec anchors){
        std::sort(anchors.begin(),anchors.end());
        Vec x{anchors.front()};
        for(size_t i=1;i<anchors.size();++i){
            double last=x.back(),span=anchors[i]-last;
            if(span<1.e-10)continue;
            require(span/h<5000,"Too many launcher nodes");
            int count=std::max(1,int(std::ceil(span/h-1.e-9)));
            for(int j=1;j<=count;++j)x.push_back(last+span*j/count);
        }
        return x;
    };
    auto r=fill(radial),z=fill({level,z1,z2,z3,z4,z5,z6});
    require(r.size()*z.size()<=400000,"Launcher grid exceeds limit");
    int nr=(int)r.size()-1,nz=(int)z.size()-1;
    Int active(nr*nz,0),map((nr+1)*(nz+1),-1);
    for(int i=0;i<nr;++i){
        double x=.5*(r[i]+r[i+1]);
        bool inside=false;
        for(double s:slots)inside|=std::abs(x-s)<.5*width;
        for(int j=0;j<nz;++j){
            double y=.5*(z[j]+z[j+1]);
            bool air=y<z1 || (y<z2 && inside) || (y>=z2 &&
              ((x<divider-d && y<z3) || (x>divider+d && y<z5) ||
               (x>c && y>z4 && y<z5) || (x>a && x<b) || (y>z5 && x>c && x<e)));
            active[i*nz+j]=air;
        }
    }
    Int mat;
    std::vector<Tags> tri,edges;
    std::vector<Point> pts;
    auto id=[&](int i,int j){
        int& k=map[i*(nz+1)+j];
        if(k<0){k=(int)pts.size();pts.push_back({r[i],z[j]});}
        return k;
    };
    for(int i=0;i<nr;++i)for(int j=0;j<nz;++j){
        int k=i*nz+j;if(!active[k])continue;
        int l=id(i,j),u=id(i+1,j),v=id(i+1,j+1),w=id(i,j+1);
        tri.push_back({l,u,v});tri.push_back({l,v,w});
        if(j==0 || !active[k-1])edges.push_back({l,u,j?Ground:Interface});
        if(i==0 || !active[k-nz])edges.push_back({l,w,i?Ground:Axis});
        if(i+1==nr || !active[k+nz])edges.push_back({u,v,Ground});
        if(j+1==nz || !active[k+1])edges.push_back({w,v,j+1<nz?Ground:(r[i]<b-edge_tol?Inner:Outer)});
    }
    mat.assign(tri.size(),2);
    return Mesh(std::move(pts),tri,mat,edges);
}

} // anonymous

struct WindowMap::Impl{
    double level;
    Vec radii;
    Values p;
    Media media;
    std::vector<Response> loads;
};
WindowMap::WindowMap(const Mesh& src,double level,const Values& p,const Media& mat,
                     const std::vector<Fields>& data,double cut){
    auto tic=Clock::now();
    auto lower=section(src,level,false);
    require(get(p,"modal_port") && get(p,"frequency")>0 && get(p,"inner_mode")==0 && get(p,"outer_mode")==0,
            "Modal TEM ports required");
    require(mat.size()>=3 && mat[2].sigma==0 && mat[2].tanD==0 && mat[2].er==1 && mat[2].mur==1,
            "Use a lossless air feed for the split window");
    require(data.size()>=1 && data.size()<=12 && cut>0,"Invalid frozen loads or radial target");
    auto trace=surface(lower,level);
    auto x=std::make_shared<Impl>();
    x->p=p;x->level=level;x->media=mat;
    x->radii.push_back(0);
    for(int i:trace)x->radii.push_back(lower.x[i][0]);
    require(!src.node.empty() && lower.node.size()==src.node.size(),"The window must lie above all gas nodes");
    x->loads.reserve(data.size());
    for(auto& f:data)x->loads.emplace_back(lower,trace,p,mat,f,x->radii.back(),cut);
    stats["green_bytes"]=3.*sizeof(C)*trace.size()*trace.size()*data.size();
    stats["window_nodes"]=trace.size();stats["lower_nodes"]=lower.n;
    stats["setup_seconds"]=std::chrono::duration<double>(Clock::now()-tic).count();
    impl=x;
}

std::vector<Values> WindowMap::screen(const Mesh& src)const{
    Mesh upper=section(src,impl->level,true);
    require(upper.node.empty() && upper.nm<=3,"Launcher above window must be air");
    for(auto& t:upper.tri)require(t.mat==2,"Launcher must be homogenous air");
    return connect(upper,impl->level,impl->radii,impl->p,impl->media,impl->loads);
}
std::vector<Values> WindowMap::screen_shape(const Values &v,const Vec& slots,double size)const{
    auto m=coax_mesh(impl->level,impl->radii.back(),v,slots,size);
    return connect(m,impl->level,impl->radii,impl->p,impl->media,impl->loads);
}
} // namespace ef
