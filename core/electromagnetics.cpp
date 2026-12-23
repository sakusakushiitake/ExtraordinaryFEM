#include "fields.hpp"
#include "timing.hpp"
#include "tm_shape.hpp"
#include "reduced.hpp"
#include <optional>

namespace ef {
namespace {
// Consistent mass matrix for an edge with cylindrical Jacobian 2 pi r.
std::array<double,3> edge_mass(const Mesh& m,const Boundary& b){
    double x=m.x[b.a][0], y=m.x[b.b][0], k=2*pi*b.length/12.;
    return {k*(3*x+y),k*(x+y),k*(x+3*y)};
}
// Azimuthal TM basis N_i r_i/r, with a partition that enforces regular
// H_phi on the axis. This includes the exact TEM profile even on coarse grids.
std::array<double,3> tm_mass(const Mesh& m,const Boundary& b,bool radial){
    double a=m.x[b.a][0],z=m.x[b.b][0];
    if(a*z==0.) return edge_mass(m,b);
    std::array<double,3> out{};
    for(auto [t,w]:std::array<std::array<double,2>,4>{{
        {0.069431844202974,.173927422568727},{.330009478207572,.326072577431273},
        {.669990521792428,.326072577431273},{.930568155797026,.173927422568727}}}){
        double u=a*(1-t),v=z*t,s=2*pi*b.length*w/(u+v);
        if(radial){
            u=(1.-t)*RadialTM::weight(a,z,t);
            v=t*RadialTM::weight(z,a,1.-t);
        }
        out[0]+=s*u*u;out[1]+=s*u*v;out[2]+=s*v*v;
    }
    return out;
}
template<class T,class U> auto mass(const std::array<double,3>& a,T x,T y,U r,U s){
    return x*(a[0]*r+a[1]*s)+y*(a[1]*r+a[2]*s);
}
// Area average of 1/z for linear complex z over a simplex. The second
// divided difference of z log z integrates the cold resonance analytically.
// Reordering keeps the outer difference well conditioned at equal vertices.
C mean_inverse(C x,C y,C z){
    if(std::abs(y-x)>std::abs(z-x))std::swap(y,z);
    if(std::abs(z-y)>std::abs(z-x))std::swap(x,y);
    if(std::abs(z-x)<1e-5*std::abs(x))return 3./(x+y+z);
    auto first=[](C a,C b){
        if(std::abs(a-b)<1e-5*std::abs(a))return 1.+std::log(.5*(a+b));
        return (a*std::log(a)-b*std::log(b))/(a-b);
    };
    return 2.*(first(x,y)-first(y,z))/(x-z);
}
inline C conductivity(const Mesh& m,const Triangle &t,const CVec& f){
    return (f[m.gas[t.v[0]]]+f[m.gas[t.v[1]]]+f[m.gas[t.v[2]]])/3.;
}
template<class T> T integral(const Triangle &t,const Mesh&m,int i,T f){
    return f*(2*pi*t.area*(3*t.r+m.x[i][0])/12.);
}
// Integrated Hermitian forms of the two independent port solutions.
// Components in the file are (Q00, Q11, Re Q01, Im Q01). For coherent
// physical incident amplitudes a in sqrt(W), the power equals a^H Q a.
// A mixed source uses tr(Q Cov(a)). Accumulate after the linear solve,
// once per completed solution, never in the nonlinear iteration.
struct LossForm {
    double q0=0.,q1=0.;
    C q01=0.;
    void add(C x,C y,double weight) {
        q0+=weight*std::norm(x);
        q1+=weight*std::norm(y);
        q01+=weight*std::conj(x)*y;
    }
    void accumulate(const LossForm& q,double scale){
        q0+=scale*q.q0;
        q1+=scale*q.q1;
        q01+=scale*q.q01;
    }
    // Undo the particular tuner used in the coupled solve, Q_dev=B^H Q B.
    void append(Vec& v,const std::array<std::array<C,2>,2>& b)const{
        auto entry=[&](int i,int j){
            return std::conj(b[0][i])*(q0*b[0][j]+q01*b[1][j])
                  +std::conj(b[1][i])*(std::conj(q01)*b[0][j]+q1*b[1][j]);
        };
        C z=entry(0,1);
        v.insert(v.end(),{entry(0,0).real(),entry(1,1).real(),z.real(),z.imag()});
    }
};

struct MicrowaveResponse {
    static constexpr int bins=64;
    std::array<LossForm,bins> radial{},axial{};
    LossForm conductor,dielectric,plasma;
    std::array<LossForm,2> ports{};
    double rmax=0.,zmin=1.e30,zmax=-1.e30;
    void setup(const Mesh& mesh){
        for(int i:mesh.node){
            rmax=std::max(rmax,mesh.x[i][0]);
            zmin=std::min(zmin,mesh.x[i][1]);
            zmax=std::max(zmax,mesh.x[i][1]);
        }
    }
    void integrate(const Mesh& mesh,const Triangle& tri,const LossForm& q,double sigma){
        if(sigma==0.)return;
        plasma.accumulate(q,sigma);
        if(!(rmax>0. && zmax>zmin))return;
        // Only for spatial summaries. Exact cell-integrated powers are
        // assigned to the bin containing each triangular centroid.
        double z=0.;
        for(int j:tri.v)z+=mesh.x[j][1]/3.;
        auto index=[](double x){return std::clamp(int(bins*x),0,bins-1);};
        radial[index(tri.r/rmax)].accumulate(q,sigma);
        axial[index((z-zmin)/(zmax-zmin))].accumulate(q,sigma);
    }
    void write(Fields& series,const std::array<std::array<C,2>,2>& inverse)const{
        plasma.append(series["mw_form_absorbed"],inverse);
        conductor.append(series["mw_form_conductor"],inverse);
        dielectric.append(series["mw_form_dielectric"],inverse);
        ports[0].append(series["mw_form_inner"],inverse);
        ports[1].append(series["mw_form_outer"],inverse);
        if(!(rmax>0. && zmax>zmin))return;
        auto& r=series["mw_radial_edges"];
        auto& z=series["mw_axial_edges"];
        for(int i=0;i<=bins;++i){
            const double t=double(i)/bins;
            r.push_back(t*rmax);
            z.push_back(zmin+t*(zmax-zmin));
        }
        for(const auto &q:radial)q.append(series["mw_radial_form"],inverse);
        for(const auto &q:axial)q.append(series["mw_axial_form"],inverse);
    }
};
void check_balance(Output &o) {
    auto &v=o.stats;
    double total=v["incident"];
    double out=v["absorbed"]+v["dielectric_loss"]+v["conductor_loss"]+v["reflected"]+get(v,"transmitted");
    v["em_error"]=(total-out)/std::max(total,1e-30);
    v["efficiency"]=v["absorbed"]/std::max(total,1e-30);
    if(std::abs(v["em_error"])>.005)o.warnings.emplace_back("em_balance");
}
}
std::array<double,3> tm_edge_mass(const Mesh& m,const Boundary& edge,bool radial){return tm_mass(m,edge,radial);}

Wave::Wave(const Mesh &mesh,const Pattern& pat,bool tm_mode,bool improved):m(mesh),s(pat),a(pat),fixed(m.n),norm{},radial(tm_mode && improved) {
    for(int i=0;i<m.n;++i)if(m.x[i][0]==0.)fixed[i]=1;
    for(auto &t:m.tri) {
        std::array<double,6> stiff{},mass{};
        std::array<int,6> slot{};
        std::optional<RadialTM> f;
        if(radial)f.emplace(t,m);
        for(auto &x:quadrature){
            double r=0;for(int j=0;j<3;++j)r+=x[j]*m.x[t.v[j]][0];
            double w=2*pi*t.area*r*x[3];
            double h[3],cr[3],cz[3];
            if(radial)f->basis(t,x,h,cr,cz);
            double g=0,gr=0,gz=0;
            for(int j=0;j<3;++j) if(m.x[t.v[j]][0]>0){
                g+=x[j]; gr+=t.dr[j];gz+=t.dz[j];
            }
            for(int j=0,k=0;j<3;++j)for(int l=j;l<3;++l,++k){
                slot[k]=s.at(t.v[j],t.v[l]);
                if(fixed[t.v[j]] || fixed[t.v[l]]) continue;
                if(radial){
                    double weight=w/(r*r);
                    stiff[k]+=weight*(cr[j]*cr[l]+cz[j]*cz[l]);
                    mass[k]+=weight*h[j]*h[l];
                }else if(tm_mode){
                    double weight=w*m.x[t.v[j]][0]*m.x[t.v[l]][0]/(r*r);
                    stiff[k]+=weight*((t.dr[j]*g+x[j]*gr)*(t.dr[l]*g+x[l]*gr)
                        +(t.dz[j]*g+x[j]*gz)*(t.dz[l]*g+x[l]*gz));
                    mass[k]+=weight*g*g*x[j]*x[l];
                }else{
                    stiff[k]+=w*((t.dr[j]+x[j]/r)*(t.dr[l]+x[l]/r)+t.dz[j]*t.dz[l]);
                    mass[k]+=w*x[j]*x[l];
                }
            }
        }
        K.push_back(stiff);M.push_back(mass);pos.push_back(slot);
    }
    // Unit forward power (peak phasor) on both air-filled annular TEM ports.
    if(s.modal)return;
    for(auto &v:ports)v.resize(m.n);
    for(auto &b:m.bd)if(b.tag==Inner || b.tag==Outer){
        int k=b.tag-Inner;
        for(int j:{b.a,b.b}) {
            require(m.x[j][0]>0,"Coaxial TEM port intersects symmetry axis");
            ports[k][j]=1./m.x[j][0];
        }
        double x=ports[k][b.a],y=ports[k][b.b];
        norm[k]+=.5*eta*mass(tm_mass(m,b,radial),x,y,x,y);
    }
    for(int k=0;k<2;++k)if(norm[k]>0){
        const double scale=inward_z(m,Inner+k)/std::sqrt(norm[k]);
        for(double &v:ports[k])v*=scale;
    }
}

void Wave::assemble_tm(const Values &p,const Media &mat,const CVec &sigma,
                       const std::array<C,2>& amp,CVec& eps,CVec& gas_sigma,
                       std::array<CVec,2>& rhs,bool closed,const CVec* cell_sigma){
    const double w=2*pi*get(p,"frequency"),k0=w/c0;
    require(w>0 && mat.size()>=(size_t)m.nm &&
            (cell_sigma?cell_sigma->size()==m.tri.size():sigma.size()==m.node.size()),"Invalid TM input");
    omega=w;
    if(thermal() && !screening.empty() && get(p,"pressure_poles") && get(p,"pressure_schur")){
        poles=&kinetic_poles(int(get(p,"pressure_poles")));
        if(!reduced)reduced=std::make_shared<ReducedPressure>(m,*poles);
        reduced->reset(p);
    }
    double cond=get(p,"wall_sigma",0.);
    C zs=cond>0?C(1.,1.)*std::sqrt(w*mu0/(2*cond)):C(0.);
    if(s.modal)for(int h=0;h<2;++h){
        guides[h].setup(m,s,Inner+h,k0,(int)get(p,h?"outer_mode":"inner_mode"),radial);
        norm[h]=guides[h].impedance*2*pi*pi;
        require(norm[h]>0 || std::abs(amp[h])==0.,"Driven port absent or mode below cutoff");
    }
    require(closed || norm[0]+norm[1]>0,"No propagating launch port");
    for(int k=0;k<2;++k)require(norm[k]>0 || std::abs(amp[k])==0.,"Power assigned to absent port");
    size_t nt=m.tri.size();
    eps.resize(nt);gas_sigma.resize(nt);
    bool subcell=get(p,"subcell",1)!=0;
    a.clear();
    for(size_t e=0;e<nt;++e){
        auto &t=m.tri[e];auto &d=mat[t.mat];
        if(!t.mat)gas_sigma[e]=cell_sigma?(*cell_sigma)[e]:conductivity(m,t,sigma);
        eps[e]=d.er*C(1,-d.tanD)+(d.sigma+gas_sigma[e])/(I*(w*eps0));
        if(!t.mat && !cell_sigma && subcell && std::abs(gas_sigma[e])>0){
            C bg=d.er*C(1,-d.tanD)+d.sigma/(I*(w*eps0));
            auto local=[&](int k){return bg+sigma[m.gas[t.v[k]]]/(I*(w*eps0));};
            C x=local(0),y=local(1),z=local(2);
            if(x.imag()<0 && y.imag()<0 && z.imag()<0){
                eps[e]=1./mean_inverse(x,y,z);
                gas_sigma[e]=(eps[e]-bg)*(I*(w*eps0));
            }
        }
        require(std::abs(eps[e])>1e-13,"Cold-plasma pole: epsilon=0. Specify physical collision losses.");
        for(int j=0;j<6;++j)a.a[pos[e][j]]+=K[e][j]/eps[e]-sq(k0)*d.mur*M[e][j];
        if(!t.mat && thermal() && !screening.empty()){
            C bg=d.er*C(1,-d.tanD)+d.sigma/(I*(w*eps0));
            pressure_blocks(t,eps[e],bg);
        }
    }
    // A site wholly surrounded by vacuum has no pressure degree of freedom.
    for(int i=m.n;i<s.n;++i)if(a(i,i)==C{})a(i,i)=1.;
    for(auto &v:rhs)v.resize(s.n);
    if(s.modal)for(int h=0;h<2;++h)guides[h].assemble(a,rhs[h]);
    for(auto &b:m.bd) {
        if(b.tag==Axis || b.tag==Interface || b.tag==Insulator || b.tag==PlasmaEdge || b.tag==Skirt) continue;
        auto [u,v,l]=tm_mass(m,b,radial);
        bool port=(b.tag==Inner || b.tag==Outer);
        if(s.modal && port)continue;
        C c=I*k0*(port?C(1.):zs/eta);
        int i=b.a,j=b.b;
        if(!fixed[i])a(i,i)+=c*u;
        if(!fixed[j])a(j,j)+=c*l;
        if(!fixed[i] && !fixed[j])a(i,j)+=c*v;
        if(port){
            int h=b.tag-Inner;
            auto &f=ports[h];
            rhs[h][i]+=2.*c*(u*f[i]+v*f[j]);
            rhs[h][j]+=2.*c*(v*f[i]+l*f[j]);
        }
    }
    for(int i=0;i<m.n;++i)if(fixed[i])a(i,i)=1.;
}
Output Wave::tm(const Values &p,const Media &mat,const CVec &sigma,bool full,const Vec* heat_shape){
    // Test curl H = (sigma + i omega epsilon) E with azimuthal H.
    // The weak form has no 1/epsilon derivatives even at material jumps.
    double w=2*pi*get(p,"frequency"), power=get(p,"power",1.);
    double ratio=get(p,"inner_power_fraction",1.),phase=get(p,"phase",0.);
    require(w>0 && power>=0 && ratio>=0 && ratio<=1,"Invalid microwave settings");
    bool coherent=get(p,"coherent")!=0;
    std::array<C,2> amp={std::sqrt(power*ratio),std::polar(std::sqrt(power*(1-ratio)),phase)};
    auto combine=[&](C x,C y){return coherent?std::norm(amp[0]*x+amp[1]*y):
        std::norm(amp[0]*x)+std::norm(amp[1]*y);};
    // Complex cycle average 1/2 E H*. The two sources can have
    // uncorrelated phases even after scattering by the same structure.
    auto cross_power=[&](C a,C b,C c,C d){
        if(coherent)return .5*(amp[0]*a+amp[1]*b)*std::conj(amp[0]*c+amp[1]*d);
        return .5*(std::norm(amp[0])*a*std::conj(c)+std::norm(amp[1])*b*std::conj(d));
    };
    double cond=get(p,"wall_sigma",0.);
    C zs=cond>0?C(1.,1.)*std::sqrt(w*mu0/(2*cond)):C(0.);
    auto nt=m.tri.size();
    CVec eps,gas_sigma;
    std::array<CVec,2> rhs;
    assemble_tm(p,mat,sigma,amp,eps,gas_sigma,rhs,false);
    Stopwatch timer;
    a.factor();
    a.factor_seconds+=timer.lap();
    std::array<CVec,2> sol;
    Output o;
    auto &report=o.stats;
    if(reduced)reduced->factor();
    for(int h=0;h<2;++h){
        if(reduced){
            sol[h]=reduced->solve(a,rhs[h],report);
            continue;
        }
        sol[h]=a.solve(rhs[h]);
        if(!norm[h])continue;
        auto ax=a.apply(sol[h]);double r2=0.,b2=0.;
        for(int i=0;i<s.n;++i){r2+=std::norm(ax[i]-rhs[h][i]);b2+=std::norm(rhs[h][i]);}
        report["linear_residual"]=std::max(report["linear_residual"],std::sqrt(r2/b2));
    }
    if(report["linear_residual"]>1e-6)throw std::runtime_error("Ill-conditioned wave solve: inspect mesh and losses");
    using TwoPort=std::array<std::array<C,2>,2>;
    TwoPort S{},device{},A{};
    if(s.modal){
        for(int i=0;i<2;++i)if(norm[i])for(int h=0;h<2;++h)
            device[i][h]=-guides[i].project(guides[i].selected,sol[h]);
    }else for(auto &b:m.bd)if(b.tag==Inner || b.tag==Outer){
        auto em=tm_mass(m,b,radial);int i=b.a,j=b.b,port=b.tag-Inner;
        for(int h=0;h<2;++h)
            device[port][h]-=.5*eta*mass(em,sol[h][i],sol[h][j],ports[port][i],ports[port][j]);
    }
    // Lossless reciprocal tuner referenced at each TEM port.
    // a = diag(t) g + diag(rho) S_device a. Reflection at the
    // generators is -conj(rho) g + diag(t) S_device a.
    std::array<C,2> rho{};std::array<double,2> transmission{};
    for(int i=0;i<2;++i){
        if(norm[i])device[i][i]+=1.;
        int control=(int)get(p,"matching");
        if(control==1){
            rho[i]=std::conj(device[i][i]);
            double limit=get(p,"matching_limit",.995);
            if(std::abs(rho[i])>limit)rho[i]*=limit/std::abs(rho[i]);
        }
        if(control==2) rho[i]=i==0?C(get(p,"rho1r"),get(p,"rho1i")):C(get(p,"rho2r"),get(p,"rho2i"));
        require(std::abs(rho[i])<1,"Lossless tuner needs |rho| < 1");
        o.scalar("rho"+std::to_string(i+1),rho[i]);
        transmission[i]=std::sqrt(1.-std::norm(rho[i]));
    }
    C d0=1.-rho[0]*device[0][0],d1=1.-rho[1]*device[1][1];
    C det=d0*d1-rho[0]*rho[1]*device[0][1]*device[1][0];
    A[0][0]=d1*transmission[0]/det;A[1][1]=d0*transmission[1]/det;
    A[1][0]=rho[1]*device[1][0]*transmission[0]/det;
    A[0][1]=rho[0]*device[0][1]*transmission[1]/det;
    for(size_t i=0;i<sol[0].size();++i){
        C x=sol[0][i],y=sol[1][i];
        for(int h=0;h<2;++h)sol[h][i]=A[0][h]*x+A[1][h]*y;
    }
    report["feed_forward"]=combine(A[0][0],A[0][1])+combine(A[1][0],A[1][1]);
    for(int i=0;i<2;++i){
        std::string port=i?"outer":"inner";
        report["incident_"+port]=std::norm(amp[i]);
        report["forward_"+port]=combine(A[i][0],A[i][1]);
        report["port_impedance_"+port]=norm[i]/(2*pi*pi);
    }
    report["incident"]=power;
    report["reflected"]=0;
    report["conductor_loss"]=report["dielectric_loss"]=report["absorbed"]=0;
    MicrowaveResponse response;
    const bool forms=full || get(p,"forms_only")!=0.;
    if(forms)response.setup(m);
    for(auto &b:m.bd){
        if(b.tag==Axis || b.tag==Interface || b.tag==Insulator || b.tag==PlasmaEdge || b.tag==Skirt)continue;
        bool port=(b.tag==Inner || b.tag==Outer);
        if(port && s.modal)continue;
        auto em=tm_mass(m,b,radial);
        int i=b.a,j=b.b;
        std::array<C,2> x,y;
        for(int h=0;h<2;++h) {
            x[h]=sol[h][i];y[h]=sol[h][j];
            if(port){
                int t=b.tag-Inner;
                x[h]-=A[t][h]*ports[t][i];y[h]-=A[t][h]*ports[t][j];
                S[t][h]+=-.5*eta*mass(em,x[h],y[h],ports[t][i],ports[t][j]);
            }
        }
        // Exact quadratic edge integral, including cross terms for coherent excitation.
        double energy=(em[0]-em[1])*combine(x[0],x[1])+(em[2]-em[1])*combine(y[0],y[1])
                        +em[1]*combine(x[0]+y[0],x[1]+y[1]);
        if(forms){
            auto& form=port?response.ports[b.tag-Inner]:response.conductor;
            double alpha=.5*(port?eta:zs.real());
            form.add(x[0],x[1],alpha*(em[0]-em[1]));
            form.add(y[0],y[1],alpha*(em[2]-em[1]));
            form.add(x[0]+y[0],x[1]+y[1],alpha*em[1]);
        }
        if(port){
            double out=.5*eta*energy;
            report["reflected"]+=out;
            report[b.tag==Inner?"out_inner":"out_outer"]+=out;
        }else report["conductor_loss"]+=.5*zs.real()*energy;
    }
    if(s.modal)for(int t=0;t<2;++t){
        const auto& g=guides[t];
        if(g.nodes.empty())continue;
        std::string name=t?"outer":"inner";
        report["port_mode_"+name]=g.selected;
        report["port_tem_"+name]=g.annular && !g.selected;
        report["cutoff_"+name]=g.cutoff[g.selected];
        report["propagating_"+name]=0.;
        double power_out=0.;
        for(int mode=0;mode<(int)g.nodes.size();++mode){
            std::array<C,2> out{};
            if(g.amplitude[mode]>0.){
                ++report["propagating_"+name];
                for(int h=0;h<2;++h){
                    out[h]=-g.project(mode,sol[h]);
                    if(g.selected==mode){
                        out[h]+=A[t][h];
                        S[t][h]=out[h];
                    }
                }
            }
            if(forms)response.ports[t].add(out[0],out[1],1.);
            double mode_power=combine(out[0],out[1]);
            power_out+=mode_power;
            if(full){
                o.series[name+"_mode_power"].push_back(mode_power);
                o.series[name+"_cutoff_hz"].push_back(g.cutoff[mode]);
                o.series[name+"_beta_re"].push_back(g.beta[mode].real());
                o.series[name+"_beta_im"].push_back(g.beta[mode].imag());
            }
        }
        report["out_"+name]=power_out;
        report["reflected"]+=power_out;
    }
    report["feed_backward"]=report["reflected"];
    report["port_non_tem"]=std::max(0.,report["reflected"]-combine(S[0][0],S[0][1])-combine(S[1][0],S[1][1]));
    if(s.modal)report["mode_conversion"]=report["port_non_tem"];
    report["reflected"]=0.;
    report["transmitted"]=0.;
    for(int i=0;i<2;++i){
        double other=std::max(0.,get(report,i?"out_outer":"out_inner")-combine(S[i][0],S[i][1]));
        for(int j=0;j<2;++j){
            o.scalar("device_s"+std::to_string(i+1)+std::to_string(j+1),device[i][j]);
            S[i][j]=transmission[i]*S[i][j]-(i==j?std::conj(rho[i]):C(0.));
        }
        double out=combine(S[i][0],S[i][1]);
        report[i?"generator_return_outer":"generator_return_inner"]=out;
        // At a driven generator all returned power is combined coherently
        // (or in the mean). Only a passive termination is a through port.
        report[std::norm(amp[i])==0.?"transmitted":"reflected"]+=out+other;
    }
    for(int i=0;i<2;++i) for(int j=0;j<2;++j) {
        o.scalar("s"+std::to_string(i+1)+std::to_string(j+1),S[i][j]);
        if(i==j && norm[i] && std::abs(1.-S[i][i])>1e-14)
            o.scalar("zin_norm"+std::to_string(i+1),(1.+S[i][i])/(1.-S[i][i]));
    }
    report["s_reciprocity"]=std::abs(S[0][1]-S[1][0]);
    for(int i=0;i<2;++i){
        std::string port=i?"outer":"inner";
        if(std::abs(1.-device[i][i])>1.e-14 && norm[i]){
            C zin=report["port_impedance_"+port]*(1.+device[i][i])/(1.-device[i][i]);
            o.scalar("device_z_"+port,zin);
        }
    }
    if(report["port_non_tem"]>0.005*power)o.warnings.push_back(s.modal?"mode_conversion":"port_non_tem");
    Vec load(m.node.size()),electric(nt),modified,modified_cell;
    const bool pointwise=heat_shape && heat_shape->size()==nt*quadrature.size();
    if(heat_shape){
        require((pointwise || heat_shape->size()==size_t(nt)) && thermal() && !poles &&
                get(p,"power_reference")==2. && !get(p,"forms_only"),
                "Nonlinear heat feedback requires an absorbed-power fluid carrier");
        modified.assign(m.node.size(),0.);
        if(pointwise && full)modified_cell.assign(nt,0.);
    }
    CVec er[2],ez[2];
    for(int h=0;h<2;++h)if(full) {er[h].resize(nt);ez[h].resize(nt);}
    const bool warm=thermal() && !screening.empty();
    std::array<CVec,2> enthalpy;
    Vec work,kinetic_r,kinetic_z,current,phase_step,phase_heat;
    std::array<CVec,2> kinetic_density;
    if(warm){
        for(int h=0;h<2;++h){
            enthalpy[h].resize(m.node.size());
            for(size_t i=0;i<m.node.size();++i)enthalpy[h][i]=sol[h][m.n+i]/(w*eps0);
        }
        if(full){work.resize(nt);kinetic_r.resize(nt);kinetic_z.resize(nt);current.resize(nt);phase_step.resize(nt);}
    }
    if(poles && full){
        phase_heat.resize(nt);
        for(int h=0;h<2;++h){
            kinetic_density[h]=enthalpy[h];
            size_t off=m.n;
            for(auto pole:*poles){
                off+=m.node.size();
                for(size_t i=0;i<m.node.size();++i)
                    kinetic_density[h][i]-=pole.b*sol[h][off+i]/(w*eps0);
            }
        }
    }
    if(!poles)for(auto& h:sol)h.resize(m.n);
    auto &qcell=o.cells["q_mw"];qcell.resize(nt);
    for(size_t e=0;e<nt;++e){
        auto &t=m.tri[e];auto &d=mat[t.mat];
        auto &v=t.v;
        std::array<C,2> rz{},rr{};
        std::optional<RadialTM> shape;
        if(radial)shape.emplace(t,m);
        double gr=0,gz=0;
        for(int j=0;j<3;++j)if(m.x[v[j]][0]>0) {
            gr+=t.dr[j];gz+=t.dz[j];
            for(int h=0;h<2;++h){
                C val=sol[h][v[j]]*m.x[v[j]][0];
                rz[h]-=val*t.dz[j];rr[h]+=val*t.dr[j];
            }
        }
        C z=1./(I*(w*eps0)*eps[e]);
        double scale=.5*std::norm(z);
        double density=0;
        LossForm cell_form;
        if(warm && !t.mat){
            const C alpha=z*gas_sigma[e];
            std::array<C,2> pr{},pz{},psi{};
            for(int j=0;j<3;++j)for(int h=0;h<2;++h){
                C x=enthalpy[h][m.gas[v[j]]];
                psi[h]+=x/3.;
                pr[h]+=x*t.dr[j];pz[h]+=x*t.dz[j];
            }
            double joule=0.,work_sum=0.,resolution=0.;
            LossForm collisional;
            for(const auto& x:quadrature){
                double r=0.,g=0.;
                std::array<C,2> b{},rE,zE,rF,zF;
                for(int j=0;j<3;++j){
                    double f=x[j]*m.x[v[j]][0];r+=f;
                    if(f>0.)g+=x[j];
                    for(int h=0;h<2;++h)b[h]+=f*sol[h][v[j]];
                }
                double weight=2*pi*r*x[3]*t.area;
                std::array<C,2> cr,cz;
                if(radial)shape->curl(t,x,sol,cr,cz);
                for(int h=0;h<2;++h){
                    rE[h]=z*(radial?cr[h]:g*rz[h]-b[h]*gz)/r-alpha*pr[h];
                    zE[h]=z*(radial?cz[h]:g*rr[h]+b[h]*gr)/r-alpha*pz[h];
                    rF[h]=rE[h]+pr[h];zF[h]=zE[h]+pz[h];
                    if(full && x[3]==.225){er[h][e]=rE[h];ez[h][e]=zE[h];}
                }
                density+=.5*weight*(combine(rE[0],rE[1])+combine(zE[0],zE[1]));
                double field=.5*(combine(rF[0],rF[1])+combine(zF[0],zF[1]));
                double local=weight*gas_sigma[e].real()*field;
                joule+=local;
                for(int j=0;j<3;++j)load[m.gas[v[j]]]+=local*x[j];
                if(pointwise){
                    // Preserve the same shape-function projection for the
                    // nonlinear velocity moments as for the linear carrier.
                    size_t index=e*quadrature.size()+size_t(&x-quadrature.data());
                    const double watts=local*(*heat_shape)[index];
                    for(int j=0;j<3;++j)modified[m.gas[v[j]]]+=watts*x[j];
                    if(full)modified_cell[e]+=watts;
                }else if(heat_shape){
                    for(int j=0;j<3;++j)modified[m.gas[v[j]]]+=local*x[j]*(*heat_shape)[e];
                }
                if(forms){
                    cell_form.add(rE[0],rE[1],.5*weight);
                    cell_form.add(zE[0],zE[1],.5*weight);
                    collisional.add(rF[0],rF[1],.5*weight);
                    collisional.add(zF[0],zF[1],.5*weight);
                }
                if(full){
                    C power=cross_power(rF[0],rF[1],rE[0],rE[1])+cross_power(zF[0],zF[1],zE[0],zE[1]);
                    work_sum+=weight*std::real(gas_sigma[e]*power);
                    current[e]+=weight*std::norm(gas_sigma[e])*field;
                    if(x[3]==.225){
                        kinetic_r[e]=-cross_power(psi[0],psi[1],gas_sigma[e]*rF[0],gas_sigma[e]*rF[1]).real();
                        kinetic_z[e]=-cross_power(psi[0],psi[1],gas_sigma[e]*zF[0],gas_sigma[e]*zF[1]).real();
                    }
                }
            }
            if(poles){
                // The pole basis is complex orthogonal, not unitary.
                // In the real-moment basis Im(T)=l l^T. The single
                // dissipative amplitude is l^T grad(z), with pointwise
                // nonnegative heating even for coherent interference.
                double measure=integrated_weight(t);
                double ar[3];
                std::array<C,2> mixr{},mixz{};
                std::array<std::array<C,2>,10> mean{},gradR{},gradZ{};
                for(int j=0;j<3;++j)ar[j]=thermal_weight[m.gas[v[j]]]/(w*w);
                for(size_t k=0;k<poles->size();++k){
                    auto pole=(*poles)[k];
                    for(int j=0;j<3;++j)for(int h=0;h<2;++h){
                        C x=sol[h][m.n+(k+1)*m.node.size()+m.gas[v[j]]]/(w*eps0);
                        mean[k][h]+=x/3.;
                        gradR[k][h]+=x*t.dr[j];gradZ[k][h]+=x*t.dz[j];
                    }
                    for(int h=0;h<2;++h){
                        mixr[h]+=pole.d*gradR[k][h];mixz[h]+=pole.d*gradZ[k][h];
                    }
                }
                double rate=.5*w*eps0*(combine(mixr[0],mixr[1])+combine(mixz[0],mixz[1]));
                double dissipated=measure*rate;
                report["collisional_mw_W"]+=joule;
                report["phase_mixing_W"]+=dissipated;
                joule+=dissipated;
                // Integrate N_i r A(r,z) exactly (cubic polynomial).
                for(const auto& x:quadrature){
                    double r=0.,a=0.;
                    for(int j=0;j<3;++j){r+=x[j]*m.x[v[j]][0];a+=x[j]*ar[j];}
                    double local=2*pi*t.area*x[3]*r*a*rate;
                    for(int j=0;j<3;++j)load[m.gas[v[j]]]+=x[j]*local;
                }
                if(forms){
                    LossForm flux;
                    flux.add(mixr[0],mixr[1],.5*w*eps0*measure);
                    flux.add(mixz[0],mixz[1],.5*w*eps0*measure);
                    response.integrate(m,t,flux,1.);
                }
                if(full){
                    phase_heat[e]=dissipated/t.vol;
                    // U* U follows from TU=U diag(t), Im(T)=l l^T.
                    double factor=w*eps0*measure/t.vol;
                    for(size_t i=0;i<poles->size();++i)
                        for(size_t j=0;j<poles->size();++j){
                            Pole u=(*poles)[i],v=(*poles)[j];
                            C entry=2.*I*std::conj(u.d)*v.d*v.t/(v.t-std::conj(u.t));
                            auto energy=[&](const std::array<C,2>& derivative){
                                return factor*std::imag(entry*cross_power(derivative[0],derivative[1],
                                                          mean[i][0],mean[i][1]));
                            };
                            kinetic_r[e]-=energy(gradR[j]);
                            kinetic_z[e]-=energy(gradZ[j]);
                        }
                }
            }
            if(forms){
                response.integrate(m,t,collisional,gas_sigma[e].real());
                response.dielectric.accumulate(cell_form,w*eps0*d.er*d.tanD);
                response.conductor.accumulate(cell_form,d.sigma);
            }
            report["absorbed"]+=joule;
            report["dielectric_loss"]+=density*(w*eps0*d.er*d.tanD);
            report["conductor_loss"]+=density*d.sigma;
            electric[e]=std::sqrt(density/t.vol);
            qcell[e]=joule/t.vol;
            if(full){
                work[e]=work_sum/t.vol;
                current[e]=std::sqrt(current[e]/t.vol);
                // Under-resolved volume for propagating longitudinal waves.
                C bg=eps[e]*(1.-alpha);
                if(std::abs(bg*alpha)>1.e-15){
                    for(int j:v)resolution+=screening[m.gas[j]]/3.;
                    C k=std::sqrt(-resolution/(bg*alpha));
                    if(std::abs(k.real())>std::abs(k.imag())){
                        double h=0.;
                        for(int j=0;j<3;++j){
                            auto x=m.x[v[j]],y=m.x[v[(j+1)%3]];
                            h=std::max(h,std::hypot(x[0]-y[0],x[1]-y[1]));
                        }
                        report["pressure_propagating_W"]+=joule;
                        phase_step[e]=h*std::abs(k.real());
                        if(phase_step[e]>2*pi/10.)report["pressure_coarse_W"]+=joule;
                    }
                }
                report["pressure_work_W"]+=work_sum;
                report["pressure_redistribution_W"]+=std::abs(work_sum-joule)*.5;
            }
            continue;
        }
        for(auto &x:quadrature){
            double r=0.,g=0.;std::array<C,2> b{};
            for(int j=0;j<3;++j){
                double t=x[j]*m.x[v[j]][0]; r+=t;if(t>0)g+=x[j];
                for(int h=0;h<2;++h)b[h]+=t*sol[h][v[j]];
            }
            std::array<C,2> cr,cz;
            if(radial)shape->curl(t,x,sol,cr,cz);
            else for(int h=0;h<2;++h){
                cr[h]=g*rz[h]-b[h]*gz;
                cz[h]=g*rr[h]+b[h]*gr;
            }
            double e2=scale*(combine(cr[0],cr[1])+combine(cz[0],cz[1]))/(r*r);
            if(full && x[3]==.225) for(int h=0;h<2;++h){
                er[h][e]=z*cr[h]/r;ez[h][e]=z*cz[h]/r;
            }
            if(forms){
                double a=scale*2*pi*x[3]*t.area/r;
                cell_form.add(cr[0],cr[1],a);
                cell_form.add(cz[0],cz[1],a);
            }
            double dw=e2*(2*pi*r*x[3]*t.area);
            density+=dw;
            if(!t.mat)for(int j=0;j<3;++j)load[m.gas[v[j]]]+=gas_sigma[e].real()*dw*x[j];
        }
        if(forms){
            response.integrate(m,t,cell_form,gas_sigma[e].real());
            response.dielectric.accumulate(cell_form,w*eps0*d.er*d.tanD);
            response.conductor.accumulate(cell_form,d.sigma);
        }
        report["absorbed"]+=density*gas_sigma[e].real();
        report["dielectric_loss"]+=density*(w*eps0*d.er*d.tanD);
        report["conductor_loss"]+=density*d.sigma;
        electric[e]=std::sqrt(density/t.vol);
        qcell[e]=gas_sigma[e].real()*density/t.vol;
    }
    // With a specified net or electron-coupled power we use the same
    // linear solution and rescale both generators by one real amplitude.
    // S, port impedance and per-sqrt-watt basis fields are invariant.
    // This is repeated for every plasma update, including changes of load.
    int reference=int(get(p,"power_reference"));
    require(reference>=0 && reference<=2,"Unknown microwave power reference");
    report["power_setpoint"]=power;
    if(reference && power>0.){
        double measured=reference==1?power-report["reflected"]-report["transmitted"]:report["absorbed"];
        require(measured>1.e-9*power,"Requested microwave load power is unavailable: check losses, plasma and matching");
        const double ratio_w=power/measured, ratio_a=std::sqrt(ratio_w);
        for(auto &a:amp)a*=ratio_a;
        for(auto &q:load)q*=ratio_w;
        for(auto &q:qcell)q*=ratio_w;
        for(auto &e:electric)e*=ratio_a;
        for(auto* data:{&work,&kinetic_r,&kinetic_z,&phase_heat})for(auto& e:*data)e*=ratio_w;
        for(auto& e:current)e*=ratio_a;
        for(auto key:{"incident","incident_inner","incident_outer","feed_forward",
                "forward_inner","forward_outer","reflected","transmitted",
                "feed_backward","out_inner","out_outer","port_non_tem","mode_conversion",
                "generator_return_inner","generator_return_outer","pressure_work_W","pressure_redistribution_W",
                "pressure_coarse_W","pressure_propagating_W","phase_mixing_W","collisional_mw_W","conductor_loss",
                "dielectric_loss","absorbed"})
            if(report.contains(key))report[key]*=ratio_w;
        for(auto key:{"inner_mode_power","outer_mode_power"})
            if(o.series.contains(key))for(auto &q:o.series[key])q*=ratio_w;
        if(ratio_w>10.)o.warnings.push_back("high_incident_power");
    }
    report["net_power"]=report["incident"]-report["reflected"]-report["transmitted"];
    if(forms){
        o.series["wave_power_W"]={report["incident"]};
        TwoPort inverse{};
        for(int i=0;i<2;++i)for(int j=0;j<2;++j)
            inverse[i][j]=((i==j?1.:0.)-rho[i]*device[i][j])/transmission[i];
        response.write(o.series,inverse);
    }
    if(!full && forms){
        o.cells.clear();
        check_balance(o);
        return o;
    }
    if(heat_shape){
        // Only the spatial heating profile is fed back at prescribed
        // absorbed power. The two-port response remains the TM carrier's.
        const double original=std::accumulate(load.begin(),load.end(),0.);
        const double updated=std::accumulate(modified.begin(),modified.end(),0.);
        require(original>0. && updated>0. && std::isfinite(updated),"Invalid corrected heating integral");
        const double factor=original/updated;
        for(size_t i=0;i<load.size();++i){
            // modified is assembled before the absorbed-power rescaling.
            load[i]=modified[i]*factor;
        }
        if(full){
            o.cells["q_tm_carrier"]=qcell;
            double integral=0.;
            for(size_t e=0;e<qcell.size();++e){
                if(pointwise)qcell[e]=modified_cell[e]/m.tri[e].vol;
                else qcell[e]*=(*heat_shape)[e];
                integral+=qcell[e]*m.tri[e].vol;
            }
            require(integral>0. && std::isfinite(integral),"No nonlinear heating on the gas mesh");
            for(double& a:qcell)a*=original/integral;
        }
    }
    for(size_t i=0;i<load.size();++i)load[i]/=m.volumes[i];
    o.nodes["q_mw"]=m.extend(load);
    if(full){
        if(warm){
            o.cells["longitudinal_step"]=std::move(phase_step);
            o.cells["J_mw_rms"]=std::move(current);
            o.cells["q_em_work"]=std::move(work);
            o.cells["pressure_flux_r"]=std::move(kinetic_r);o.cells["pressure_flux_z"]=std::move(kinetic_z);
            double den=std::max(1.e-20,report["absorbed"]);
            report["pressure_global_error"]=std::abs(report["absorbed"]-report["pressure_work_W"])/den;
            report["pressure_coarse_fraction"]=report["pressure_coarse_W"]/den;
            if(report["pressure_coarse_fraction"]>.01)o.warnings.push_back("longitudinal_resolution");
            o.warnings.push_back("wave_pressure");
            Vec amplitude(m.n);
            for(int h=0;h<2;++h){
                CVec physical(m.n);
                for(size_t i=0;i<m.node.size();++i)physical[m.node[i]]=enthalpy[h][i];
                o.split(o.nodes,h?"chi_outer":"chi_inner",physical);
            }
            for(size_t i=0;i<m.node.size();++i)
                amplitude[m.node[i]]=std::sqrt(.5*combine(enthalpy[0][i],enthalpy[1][i]));
            o.nodes["chi_rms"]=std::move(amplitude);
            if(poles){
                o.cells["q_phase_mixing"]=std::move(phase_heat);
                auto& potential=o.nodes["density_potential_rms"];potential.assign(m.n,0.);
                for(size_t i=0;i<m.node.size();++i)
                    potential[m.node[i]]=std::sqrt(.5*combine(kinetic_density[0][i],kinetic_density[1][i]));
                report["pressure_poles"]=poles->size();
                report["phase_mixing_fraction"]=report["phase_mixing_W"]/den;
                o.warnings.push_back("kinetic_pressure");
            }
        }
        if(poles)for(auto& h:sol)h.resize(m.n);
        Vec sr(nt),sz(nt),reac_r(nt),reac_z(nt),kr(nt),kz(nt),smag(nt);
        CVec er_live,ez_live;
        bool single=coherent || ratio==0. || ratio==1.;
        if(single){er_live.resize(nt);ez_live.resize(nt);}
        for(size_t e=0;e<nt;++e){
            const auto& t=m.tri[e];
            C h[2]{};
            double active=0;
            for(int j:t.v)if(m.x[j][0]>0){
                active+=1./3.;
                for(int k=0;k<2;++k)h[k]+=sol[k][j]*m.x[j][0]/(3*t.r);
            }
            h[0]*=active;h[1]*=active;
            if(radial){
                RadialTM shape(t,m);
                for(int k=0;k<2;++k){
                    h[k]=0.;
                    for(int j=0;j<3;++j)h[k]+=shape.value(j,quadrature[0])*sol[k][t.v[j]]/(3*t.r);
                }
            }
            C r=-cross_power(ez[0][e],ez[1][e],h[0],h[1]);
            C z=cross_power(er[0][e],er[1][e],h[0],h[1]);
            sr[e]=r.real();sz[e]=z.real();smag[e]=std::hypot(sr[e],sz[e]);
            reac_r[e]=r.imag();reac_z[e]=z.imag();
            // -Im(dH/dr H*)/|H|^2 and -Im(dH/dz H*)/|H|^2.
            // The real H/r connection cancels. curl H=i omega eps E.
            double h2=.5*combine(h[0],h[1]);
            if(h2>1.e-28){
                if(warm && !t.mat){
                    std::array<C,2> ur{},uz{};
                    for(int j=0;j<3;++j)for(int k=0;k<2;++k){
                        C x=enthalpy[k][m.gas[t.v[j]]];
                        ur[k]+=x*t.dr[j];uz[k]+=x*t.dz[j];
                    }
                    C factor=gas_sigma[e]/(I*(w*eps0)*eps[e]);
                    r-=factor*cross_power(uz[0],uz[1],h[0],h[1]);
                    z+=factor*cross_power(ur[0],ur[1],h[0],h[1]);
                }
                kr[e]=std::real(w*eps0*eps[e]*r)/h2;
                kz[e]=std::real(w*eps0*eps[e]*z)/h2;
            }
            if(single){
                er_live[e]=amp[0]*er[0][e]+amp[1]*er[1][e];
                ez_live[e]=amp[0]*ez[0][e]+amp[1]*ez[1][e];
            }
        }
        o.cells["Poynting_r"]=std::move(sr);o.cells["Poynting_z"]=std::move(sz);
        o.cells["Poynting"]=std::move(smag);
        o.cells["reactive_r"]=std::move(reac_r);o.cells["reactive_z"]=std::move(reac_z);
        o.cells["phase_k_r"]=std::move(kr);o.cells["phase_k_z"]=std::move(kz);
        if(single){
            o.split(o.cells,"Er",er_live);o.split(o.cells,"Ez",ez_live);
            CVec h(m.n);
            for(int j=0;j<m.n;++j)h[j]=amp[0]*sol[0][j]+amp[1]*sol[1][j];
            o.split(o.nodes,"Hphi",h);
        }
        o.cells["E_rms"]=std::move(electric);
        o.split(o.cells,"eps_r",eps);
        Vec hr(m.n);
        for(int i=0;i<m.n;++i)hr[i]=std::sqrt(.5*combine(sol[0][i],sol[1][i]));
        o.nodes["H_rms"]=std::move(hr);
        for(int h=0;h<2;++h){
            std::string id=h?"_outer":"_inner";
            o.split(o.nodes,"Hphi"+id,sol[h]);o.split(o.cells,"Er"+id,er[h]);o.split(o.cells,"Ez"+id,ez[h]);
        }
    }
    check_balance(o);
    return o;
}

Output Wave::te(const Values &p,const Media &mat,const CVec &sigma,bool full){
    // E_phi = -i omega A_phi. Truncated magnetic flux domain: A_phi=0
    // on the axis and on the outer enclosure unless marked natural.
    double w=2*pi*get(p,"frequency");
    require(w>=0,"Negative frequency");
    Int locked=fixed;
    bool icp=w>0. && get(p,"discharge")==2;
    double wall=icp?get(p,"wall_sigma"):0.;
    auto metal=[](const Boundary& b){
        return b.tag!=Axis && b.tag!=Interface && b.tag!=Insulator && b.tag!=PlasmaEdge && b.tag!=Skirt;
    };
    if(!wall)for(auto &b:m.bd)if(metal(b))locked[b.a]=locked[b.b]=1;
    size_t nt=m.tri.size();
    CVec cond(nt),rhs(m.n),gas_sigma(nt);
    Output o;
    a.clear();
    for(size_t e=0;e<nt;++e){
        auto &t=m.tri[e];auto &d=mat[t.mat];
        if(!t.mat)gas_sigma[e]=conductivity(m,t,sigma);
        cond[e]=gas_sigma[e]+d.sigma+I*(w*eps0*d.er)*C(1,-d.tanD);
        for(int j=0;j<6;++j)a.a[pos[e][j]]+=K[e][j]/d.mur+I*(w*mu0)*cond[e]*M[e][j];
        for(int i:t.v)rhs[i]+=integral(t,m,i,mu0*d.source);
    }
    // Leontovich boundary, e^(+i wt), E_phi=-iw A_phi. The same
    // cylindrical P1 edge mass is used below for the dissipated work.
    C admittance{};
    if(wall){
        admittance=1./(C(1.,1.)*std::sqrt(w*mu0/(2*wall)));
        C robin=I*w*mu0*admittance;
        for(auto& b:m.bd)if(metal(b)){
            auto [aa,ab,bb]=edge_mass(m,b);
            a(b.a,b.a)+=robin*aa;
            a(b.a,b.b)+=robin*ab;
            a(b.b,b.b)+=robin*bb;
        }
    }
    a.dirichlet(locked,CVec(m.n),rhs);
    {Stopwatch ft;a.factor();a.factor_seconds+=ft.lap();}
    auto u=a.solve(rhs);
    auto &r=o.stats;
    double drive=0;
    for(int i=0;i<m.n;++i)drive-=.5*std::real(I*(-w)*u[i]*std::conj(rhs[i]))/mu0;
    // Peak impressed J is common to all series turns. The matching
    // resistance is an equivalent loss at this same coil current.
    double current2=icp && mat.size()>3?.5*sq(mat[3].source*get(p,"coil_area")):0.;
    double coil=current2*get(p,"coil_resistance"),network=current2*get(p,"matching_resistance");
    double scale=icp?0.:1.;
    if(icp && !get(p,"power"))std::fill(u.begin(),u.end(),C{});
    if(w>0 && get(p,"power")>0){
        double reference=drive+coil+network;
        if(icp && get(p,"icp_plane")==1)reference=drive+coil;
        if(icp && get(p,"icp_plane")==2){
            reference=0.;
            for(size_t e=0;e<nt;++e)if(!m.tri[e].mat){
                const auto& t=m.tri[e];
                for(auto& x:quadrature){
                    C ax{};double radius=0.;
                    for(int j=0;j<3;++j){ax+=u[t.v[j]]*x[j];radius+=m.x[t.v[j]][0]*x[j];}
                    reference+=.5*w*w*std::norm(ax)*(2*pi*radius*x[3]*t.area)*gas_sigma[e].real();
                }
            }
        }
        require(reference>1e-18,"Power control requires a nonzero coil and dissipative load");
        scale=std::sqrt(get(p,"power")/reference);for(auto &a:u)a*=scale;
    }
    r["coil_scale"]=scale;r["incident"]=(drive+coil+network)*scale*scale;
    r["absorbed"]=r["dielectric_loss"]=r["conductor_loss"]=r["reflected"]=0;
    CVec br(nt),bz(nt);Vec field(nt),mag(nt),load(m.node.size());
    auto &qc=o.cells["q_mw"];qc.resize(nt);
    for(size_t e=0;e<nt;++e){
        auto &t=m.tri[e];auto &d=mat[t.mat];
        for(int j=0;j<3;++j){br[e]-=u[t.v[j]]*t.dz[j];bz[e]+=u[t.v[j]]*(t.dr[j]+1./(3*t.r));}
        mag[e]=std::sqrt(std::norm(br[e])+std::norm(bz[e]));
        double total=0;
        for(auto &x:quadrature){
            C ax{};double radius=0;
            for(int j=0;j<3;++j){ax+=u[t.v[j]]*x[j];radius+=m.x[t.v[j]][0]*x[j];}
            double part=.5*w*w*std::norm(ax)*(2*pi*radius*x[3]*t.area);
            total+=part;
            if(!t.mat)for(int j=0;j<3;++j)load[m.gas[t.v[j]]]+=part*gas_sigma[e].real()*x[j];
        }
        field[e]=std::sqrt(total/t.vol);qc[e]=total*gas_sigma[e].real()/t.vol;
        r["absorbed"]+=total*gas_sigma[e].real();r["conductor_loss"]+=total*d.sigma;
        r["dielectric_loss"]+=total*w*eps0*d.er*d.tanD;
        r["magnetic_energy"]+=(w>0?.25:.5)*mag[e]*mag[e]*t.vol/(mu0*d.mur);
    }
    for(size_t i=0;i<load.size();++i)load[i]/=m.volumes[i];
    o.nodes["q_mw"]=m.extend(load);
    if(full){
        if(w>0.){
            Vec sr(nt),sz(nt),qr(nt),qz(nt),smag(nt);
            CVec ephi(m.n);
            for(int i=0;i<m.n;++i)ephi[i]=-I*w*u[i];
            for(size_t e=0;e<nt;++e){
                auto& t=m.tri[e];
                C e0{};
                for(int j:t.v)e0+=ephi[j]/3.;
                double k=.5/(mu0*mat[t.mat].mur);
                C r=k*e0*std::conj(bz[e]),z=-k*e0*std::conj(br[e]);
                sr[e]=r.real();sz[e]=z.real();smag[e]=std::hypot(sr[e],sz[e]);
                qr[e]=r.imag();qz[e]=z.imag();
            }
            o.cells["Poynting_r"]=std::move(sr);o.cells["Poynting_z"]=std::move(sz);
            o.cells["Poynting"]=std::move(smag);
            o.cells["reactive_r"]=std::move(qr);o.cells["reactive_z"]=std::move(qz);
            o.split(o.nodes,"Ephi",ephi);
        }
        o.cells["B"]=std::move(mag);o.cells["E_rms"]=std::move(field);
        o.split(o.nodes,"Aphi",u);o.split(o.cells,"Br",br);o.split(o.cells,"Bz",bz);
    }
    if(icp){
        double skin=0.;
        if(wall)for(auto& b:m.bd)if(metal(b)){
            C x=u[b.a],y=u[b.b];
            skin+=.5*w*w*admittance.real()*std::real(mass(edge_mass(m,b),x,y,std::conj(x),std::conj(y)));
        }
        r["coil_current_rms"]=std::sqrt(current2)*scale;
        r["coil_loss"]=coil*scale*scale;r["matching_loss"]=network*scale*scale;
        r["wall_loss"]=skin;r["volume_conductor_loss"]=r["conductor_loss"];
        r["conductor_loss"]+=skin+r["coil_loss"]+r["matching_loss"];
        r["generator_net_power"]=r["incident"];
        r["coil_terminal_power"]=(drive+coil)*scale*scale;
        r["field_drive_power"]=drive*scale*scale;
    }
    if(w>0)check_balance(o);
    return o;
}

Output scalar_field(const Mesh&m,const Pattern&s,const Values&p,const Media&mat,const Fields&data){
    bool dc=get(p,"dc")!=0;
    double voltage=get(p,"voltage",1.),contact=get(p,"contact_resistivity");
    Sym<double> a(s);
    Vec b(m.n),v(m.n),coef,robin(m.n);
    Int fixed(m.n);
    auto it=data.find("charge");
    if(it!=data.end())require(it->second.size()==m.tri.size(),"Charge must be cellwise");
    for(auto &t:m.tri){
        auto &d=mat[t.mat];
        double c=dc?d.sigma:eps0*d.er;coef.push_back(c);
        require(c>0,"DC conduction requires positive conductivities");
        double rho=(it!=data.end()?it->second[coef.size()-1]:d.source);
        for(int j=0;j<3;++j){
            b[t.v[j]]+=integral(t,m,t.v[j],rho);
            for(int k=j;k<3;++k)a(t.v[j],t.v[k])+=c*t.vol*(t.dr[j]*t.dr[k]+t.dz[j]*t.dz[k]);
        }
    }
    Int floating(m.n);
    for(auto &e:m.bd){
        bool driven=(e.tag==Wafer || e.tag==Terminal);
        if(e.tag==Float)floating[e.a]=floating[e.b]=1;
        if(!driven && e.tag!=Ground)continue;
        if(dc && driven && contact>0){
            auto [h,k,l]=edge_mass(m,e);a(e.a,e.a)+=h/contact;a(e.b,e.b)+=l/contact;a(e.a,e.b)+=k/contact;
            for(int i:{e.a,e.b}){robin[i]+=m.side(e,i)/contact;b[i]+=voltage*m.side(e,i)/contact;}
        }else for(int i:{e.a,e.b}){
            double u=driven?voltage:get(p,"ground");
            require(!fixed[i] || v[i]==u,"Touching Dirichlet electrodes: insert an insulating gap");
            fixed[i]=1;v[i]=u;
        }
    }
    require(std::accumulate(fixed.begin(),fixed.end(),0)>0,"Missing reference electrode");
    auto original=a.a;auto load=b;
    int nf=std::accumulate(floating.begin(),floating.end(),0);
    for(int i=0;i<m.n;++i)if(floating[i]){
        require(!fixed[i],"Floating and fixed electrodes touch");fixed[i]=1;
    }
    a.dirichlet(fixed,v,b);
    Output o;
    Vec u;
    if(get(p,"amg") && !nf)u=amg_solve(a,b,get(p,"tol",1e-12),o.stats);
    else {a.factor();u=a.solve(b);}
    if(nf) {
        // Unit-voltage influence function and a scalar Schur complement enforce
        // the specified total free charge (zero net current for DC).
        Vec f(floating.begin(),floating.end()),right(m.n);
        a.a=original;a.dirichlet(fixed,f,right);
        auto w=a.solve(right);a.a=original;
        auto r0=a.apply(u),r1=a.apply(w);double h=0,y=get(p,"float_charge");
        for(int i=0;i<m.n;++i)if(floating[i]){h+=r1[i];y-=r0[i]-load[i];}
        require(h>0,"Unconnected floating electrode");
        o.stats["float_voltage"]=y/h;
        for(int i=0;i<m.n;++i)u[i]+=w[i]*y/h;
    }
    a.a=original;auto residual=a.apply(u);
    for(int i=0;i<m.n;++i)residual[i]-=load[i];
    Vec er,ez,e,joule;
    double work=0;
    for(auto &t:m.tri){
        double x=0,y=0;
        for(int j=0;j<3;++j){x-=t.dr[j]*u[t.v[j]];y-=t.dz[j]*u[t.v[j]];}
        er.push_back(x);ez.push_back(y);e.push_back(std::hypot(x,y));
        joule.push_back(coef[e.size()-1]*(x*x+y*y));work+=joule.back()*t.vol;
    }
    if(dc){
        o.cells["joule"]=std::move(joule);o.stats["bulk_loss"]=work;
        if(contact>0){double current=0;
            for(int i=0;i<m.n;++i)current+=robin[i]*(voltage-u[i]);
            o.stats["current"]=current;
        }else o.stats["current"]=dot(residual,v)/(voltage-get(p,"ground")!=0?voltage-get(p,"ground"):1.);
    }else o.stats["electric_energy"]=work/2;
    o.nodes["potential"]=std::move(u);o.nodes["reaction"]=std::move(residual);
    o.cells["Er"]=std::move(er);o.cells["Ez"]=std::move(ez);o.cells["E"]=std::move(e);
    return o;
}
} // namespace ef
