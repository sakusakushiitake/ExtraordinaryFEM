#include "fields.hpp"
#include <random>

namespace ef {
// Real shift-invert solve for a lossless PEC cavity. TE refers to E_phi,
// TM to H_phi. The electric and magnetic energy forms use the same metric
// and basis as the driven frequency-domain kernels.
Output Wave::cavity(const Values &p,const Media&mat,bool tm_mode){
    double target=get(p,"frequency");
    require(target>0,"Specify a positive eigenfrequency guess");
    Int fixed_nodes=fixed;
    if(!tm_mode){
        for(auto &b:m.bd)if(b.tag!=Interface)fixed_nodes[b.a]=fixed_nodes[b.b]=1;
    }
    bool surface=get(p,"surface_eigen")!=0;
    double k2=sq(2*pi*target/c0),shift=k2;
    double nc=eps0*me*sq(2*pi*target/q);
    if(surface){
        require(tm_mode && get(p,"ne_initial")>nc*mat[0].er,"Use an overdense plasma seed in the surface eigenproblem");
        shift=1./(mat[0].er-get(p,"ne_initial")/nc);
    }
    Sym<double> stiffness(s),mass(s),matrix(s);
    Output o;
    bool lossless=true;
    for(size_t e=0;e<m.tri.size();++e){
        auto &d=mat[m.tri[e].mat];
        lossless=lossless && !d.sigma && !d.tanD;
        for(int j=0;j<6;++j){
            if(surface){
                // At fixed omega the cold, collisionless two-layer TM equation
                // is linear in the inverse plasma permittivity. Solve for its
                // pole without scanning a broadened power response.
                bool plasma=m.tri[e].mat==0;
                stiffness.a[pos[e][j]]+=k2*d.mur*M[e][j]-(plasma?0.:K[e][j]/d.er);
                if(plasma)mass.a[pos[e][j]]+=K[e][j];
            }else{
                stiffness.a[pos[e][j]]+=K[e][j]/(tm_mode?d.er:d.mur);
                mass.a[pos[e][j]]+=M[e][j]*(tm_mode?d.mur:d.er);
            }
        }
    }
    if(!lossless)o.warnings.push_back("lossless_cavity");
    Vec zero(m.n),v(m.n),start(m.n);
    std::mt19937 gen(1379);
    for(int i=0;i<m.n;++i)if(!fixed_nodes[i])start[i]=std::generate_canonical<double,32>(gen)-.5;
    stiffness.dirichlet(fixed_nodes,zero,v);mass.dirichlet(fixed_nodes,zero,v);
    for(int i=0;i<m.n;++i)if(fixed_nodes[i])mass(i,i)=0.;
    for(size_t j=0;j<matrix.a.size();++j)matrix.a[j]=stiffness.a[j]-shift*mass.a[j];
    matrix.factor();
    Vec x=start;
    auto b=mass.apply(x);
    double lambda=0,rel=1.;
    int it=0;
    for(;it<200;++it){
        x=matrix.solve(b);b=mass.apply(x);
        double mnorm=std::sqrt(dot(x,b));
        require(mnorm>0,"Cavity has no free modes");
        for(int j=0;j<m.n;++j){x[j]/=mnorm;b[j]/=mnorm;}
        auto k=stiffness.apply(x);lambda=dot(x,k);
        double n2=dot(k,k);
        for(int i=0;i<m.n;++i)k[i]-=lambda*b[i];
        rel=std::sqrt(dot(k,k)/std::max(n2,1e-40));
        o.series["history_residual"].push_back(rel);
        if(rel<1e-9){++it;break;}
    }
    if(surface)require(lambda< -1.e-12,"No surface branch near density guess");
    else require(lambda>1e-9,"Near-zero cavity mode. Increase the frequency shift.");
    double peak=*std::max_element(x.begin(),x.end(),[](double a,double b){return std::abs(a)<std::abs(b);});
    for(auto &v:x)v/=peak;
    if(surface){
        o.stats["surface_density"]=nc*(mat[0].er-1/lambda);
        o.stats["epsilon_plasma"]=1/lambda;
        o.stats["critical_density"]=nc;
    }else o.stats["resonance_hz"]=c0*std::sqrt(lambda)/(2*pi);
    o.stats["iterations"]=it;o.stats["residual"]=rel;o.stats["converged"]=rel<1e-9;
    if(rel>=1e-9)o.warnings.emplace_back("eigen_convergence");
    o.nodes[tm_mode?"mode_Hphi":"mode_Ephi"]=std::move(x);
    return o;
}
} // namespace ef
