// Compare the existing TE spaces on an arbitrary *fixed* ICP conductivity.
// Print integrated P1 test-function loads even for a quadratic field. The
// Python driver applies the transpose of geometric prolongation to each level.
#include "validation/em_p2.hpp"
#include <iomanip>
#include <iostream>

using namespace ef::em_p2;

int main() try {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    std::cin.exceptions(std::ios::badbit | std::ios::failbit);
    int n,nt,nb,nmat;
    double omega,power;
    std::cin >> n >> nt >> nb >> nmat >> omega >> power;
    if(n<=0 || nt<=0 || nb<=0 || nmat<1 || omega<=0. || power<=0.)
        throw std::invalid_argument("Invalid mesh, power or frequency");
    Mesh2D mesh;
    mesh.nodes.resize(n);
    mesh.tris.resize(nt);
    mesh.edges.resize(nb);
    std::vector<RegionMaterial> materials(nmat);
    for(auto& a:materials){
        double source;
        std::cin >> a.er >> a.tan_d >> a.sigma_cond >> a.mu_r >> source;
        a.J_const=source;
    }
    auto read_node=[&](int& i){
        std::cin >> i;
        if(i<0 || i>=n)throw std::invalid_argument("Invalid node");
    };
    for(auto& p:mesh.nodes)std::cin >> p.r >> p.z;
    for(auto& t:mesh.tris){
        for(auto& i:t.v)read_node(i);
        std::cin >> t.region;
        if(t.region<0 || t.region>=nmat)throw std::invalid_argument("Invalid material");
    }
    for(auto& e:mesh.edges){
        int kind;
        read_node(e.a);read_node(e.b);
        std::cin >> kind;
        if(kind<0 || kind>2)throw std::invalid_argument("Unsupported boundary");
        e.kind=static_cast<BcKind>(kind);
    }
    std::vector<C> sigma(nt);
    for(auto& s:sigma){
        double re,im;
        std::cin >> re >> im;
        s={re,im};
    }
    SolveOptions options;
    options.plasma_sigma=[&](int region,int i,double,double){return region?C{}:sigma.at(i);};
    std::cout << std::setprecision(17);
    for(auto order:{Order::P1,Order::P2}){
        auto space=DofSpace::build(mesh,order);
        auto s=solve_te(mesh,space,omega,materials,options);
        if(!(s.P_in>0.) || !std::isfinite(s.P_in))throw std::runtime_error("Invalid coil input");
        double factor=power/s.P_in;
        std::vector<double> loads(n);
        for(int e=0;e<nt;++e){
            auto& t=mesh.tris[e];
            if(t.region)continue;
            auto g=compute_tri_geom(mesh,t);
            for(auto& q:kDunavant12){
                std::array<double,3> lam{q[0],q[1],q[2]};
                auto sh=eval_shape(order,lam,g);
                C electric{};
                int width=order==Order::P1?3:6;
                for(int j=0;j<width;++j)electric+=sh.N[j]*s.E_phi[space.tri_dofs[e][j]];
                double r=0.;
                for(int j=0;j<3;++j)r+=q[j]*g.r[j];
                double loss=pi*r*g.area*q[3]*std::norm(electric)*sigma[e].real()*factor;
                for(int j=0;j<3;++j)loads[t.v[j]]+=loss*q[j];
            }
        }
        std::cout << s.total_dofs << ' ' << s.nnz << ' ' << s.total_ms << ' ' << s.factor_ms
                  << ' ' << s.linear_rel_residual << ' ' << s.power_balance_rel_err
                  << ' ' << std::sqrt(factor) << ' ' << s.P_plasma*factor;
        for(double w:loads)std::cout << ' ' << w;
        std::cout << '\n';
    }
    return 0;
} catch(const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
