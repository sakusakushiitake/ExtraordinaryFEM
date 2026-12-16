#include "numerics.hpp"
#include <amgcl/backend/builtin.hpp>
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/amg.hpp>
#include <amgcl/coarsening/smoothed_aggregation.hpp>
#include <amgcl/relaxation/spai0.hpp>
#include <amgcl/solver/cg.hpp>
#include <amgcl/make_solver.hpp>

namespace ef {
Vec amg_solve(const Sym<double>& a,const Vec &b,double tol, Values &report){
    using Backend=amgcl::backend::builtin<double>;
    using Solve=amgcl::make_solver<amgcl::amg<Backend,amgcl::coarsening::smoothed_aggregation,
        amgcl::relaxation::spai0>,amgcl::solver::cg<Backend>>;
    int n=a.s.n;
    std::vector<std::vector<std::pair<int,double>>> rows(n);
    for(int j=0,k=0;j<n;++j)for(int e=a.s.addr[j];e<a.s.addr[j+1];++e,++k){
        if(a.a[k]==0.)continue;
        int i=a.s.addr[e];rows[i].push_back({j,a.a[k]});if(i!=j)rows[j].push_back({i,a.a[k]});
    }
    Int ptr(n+1),col;Vec val,sol(n);
    for(int i=0;i<n;++i){
        std::sort(rows[i].begin(),rows[i].end());
        for(auto [j,u]:rows[i]){col.push_back(j);val.push_back(u);}
        ptr[i+1]=(int)val.size();
    }
    Solve::params prm;prm.solver.tol=tol;prm.solver.maxiter=800;
    Solve S(std::tie(n,ptr,col,val),prm);
    auto [niter,err]=S(b,sol);
    report["linear_iterations"]=niter;report["linear_residual"]=err;
    if(!(err<=10*tol))throw std::runtime_error("AMG iteration failed");
    return sol;
}
} // namespace ef
