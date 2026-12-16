#include "fields.hpp"
#include <Eigen/Eigenvalues>

namespace ef {
// Positive incident voltage points along +r. Therefore incident H_phi
// changes sign at opposite ends of a through line. Mesh edge order is
// not meaningful for meshes imported from CAD.
double inward_z(const Mesh& m,int tag){
    for(const auto& edge:m.bd)if(edge.tag==tag){
        double z=m.x[edge.a][1];
        require(std::abs(z-m.x[edge.b][1])<1.e-10,"TEM plane must be normal to z");
        for(const auto& t:m.tri)for(int j=0;j<3;++j)if(t.v[j]==edge.a){
            int k=t.v[(j+1)%3],l=t.v[(j+2)%3];
            if(k==edge.b || l==edge.b)return m.x[k==edge.b?l:k][1]>z?1.:-1.;
        }
        throw std::invalid_argument("Port edge has no adjacent element");
    }
    return 1.;
}

// Discrete Dirichlet-to-Neumann map of a semi-infinite air-filled PEC
// coaxial or circular guide. The aperture must be a full cross section at
// z = constant. H_phi uses exactly the radial trace of the volume space.
void Guide::setup(const Mesh& mesh,const Pattern &s,int tag,double wave_number,int index,bool radial){
    if(k0==wave_number && index==selected)return;
    *this=Guide{};
    k0=wave_number;
    selected=index;
    int edges=0;
    for(const auto& b:mesh.bd)if(b.tag==tag){
        nodes.push_back(b.a);nodes.push_back(b.b);++edges;
    }
    if(nodes.empty())return;
    const auto& x=mesh.x;
    std::sort(nodes.begin(),nodes.end(),[&](int i,int j){
        return std::pair{x[i][0],i}<std::pair{x[j][0],j};
    });
    nodes.erase(std::unique(nodes.begin(),nodes.end()),nodes.end());
    for(int v:nodes)require(std::abs(x[v][1]-x[nodes.front()][1])<1.e-10,
        "A modal port must be on a constant-z plane");
    require(int(nodes.size())==edges+1,"A modal port must be a connected radial interval");
    for(const auto& b:mesh.bd)if(b.tag==tag){
        auto a=std::find(nodes.begin(),nodes.end(),b.a);
        auto c=std::find(nodes.begin(),nodes.end(),b.b);
        require(std::abs(c-a)==1,"Overlapping or disjoint port edges");
    }
    const double inner=x[nodes.front()][0],outer=x[nodes.back()][0];
    annular=inner>0.;
    int offset=annular?0:1,n=(int)nodes.size()-offset;
    require(index>=0 && index<n,"Port mode number outside the discrete spectrum");
    Eigen::MatrixXd K=Eigen::MatrixXd::Zero(n,n),M=K;
    for(int e=0;e<edges;++e){
        double a=x[nodes[e]][0],b=x[nodes[e+1]][0],h=b-a;
        require(h>0.,"Zero-length radial port edge");
        double rj[]={a,b};
        for(auto [t,wt]:std::array<std::array<double,2>,4>{{
            {.069431844202974,.173927422568727},{.330009478207572,.326072577431273},
            {.669990521792428,.326072577431273},{.930568155797026,.173927422568727}}}){
            double r=a+h*t,w=2*pi*h*wt/r;
            double N[]={1-t,t},d[]={-1/h,1/h};
            double g=a>0?1.:t,dg=a>0?0.:1/h;
            for(int i=0;i<2;++i)for(int j=0;j<2;++j){
                int u=e+i-offset,v=e+j-offset;
                if(u<0 || v<0)continue;
                double factor=w*rj[i]*rj[j];
                if(radial){
                    double x[2]={(b+r)/(a+b),(a+r)/(a+b)};
                    M(u,v)+=factor*x[i]*x[j]*N[i]*N[j];
                    K(u,v)+=factor*sq(2*r/(a+b))*d[i]*d[j];
                }else{
                    M(u,v)+=factor*g*g*N[i]*N[j];
                    K(u,v)+=factor*(g*d[i]+dg*N[i])*(g*d[j]+dg*N[j]);
                }
            }
        }
    }
    nodes.erase(nodes.begin(),nodes.begin()+offset);
    Eigen::GeneralizedSelfAdjointEigenSolver<Eigen::MatrixXd> solver(K,M);
    require(solver.info()==Eigen::Success,"Port transverse eigenproblem failed");
    const double sign=inward_z(mesh,tag);
    Eigen::MatrixXd proj=M*solver.eigenvectors();
    Eigen::MatrixXcd B=Eigen::MatrixXcd::Zero(n,n);
    for(int l=0;l<n;++l){
        // TEM has exactly zero radial curl. A tiny spurious eigenvalue
        // would otherwise dominate at low microwave frequencies.
        double kc2=annular && !l ? 0. : solver.eigenvalues()(l);
        require(kc2>=0,"Invalid transverse wave number");
        cutoff.push_back(std::sqrt(kc2)*c0/(2*pi));
        double d=k0*k0-kc2;
        C k=d>0?C(std::sqrt(d),0.):C(0.,-std::sqrt(-d));
        beta.push_back(k);
        amplitude.push_back(std::sqrt(.5*eta*k.real()/k0));
        if(sign*solver.eigenvectors()(0,l)<0)proj.col(l)*=-1;
        dual.emplace_back(proj.col(l).data(),proj.col(l).data()+n);
        // e^(+i wt) convention. The DtN coefficient i beta is positive
        // real below cutoff, with no fictitious evanescent power loss.
        for(int i=0;i<n;++i)for(int j=0;j<=i;++j)
            B(i,j)+=I*k*proj(i,l)*proj(j,l);
    }
    for(int i=0;i<n;++i)for(int j=0;j<=i;++j){
        addresses.push_back(s.at(nodes[i],nodes[j]));
        operator_values.push_back(B(i,j));
    }
    if(annular && selected==0)impedance=eta/(2*pi)*std::log(outer/inner);
    else impedance=eta*beta[selected].real()/k0;
}

void Guide::assemble(Sym<C>& a,CVec& rhs)const{
    for(size_t i=0;i<addresses.size();++i)a.a[addresses[i]]+=operator_values[i];
    if(impedance>0.)for(size_t i=0;i<nodes.size();++i)
        rhs[nodes[i]]+=2.*I*beta[selected]*dual[selected][i]/amplitude[selected];
}
C Guide::project(int mode,const CVec& solution)const{
    C h=0;
    for(size_t i=0;i<nodes.size();++i)h+=dual[mode][i]*solution[nodes[i]];
    return h*amplitude[mode];
}
} // namespace ef
