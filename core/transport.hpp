#pragma once
#include "fields.hpp"
#include <mutex>
namespace ef {
struct Link {int i,j,diag_i,diag_j,slot;double weight;};
// Private to a single free-boundary solve. No mesh or solver references
// survive a stage. The symbolic and numeric buffers move together.
struct ChargeFactors;
struct StageCache {
    std::mutex mutex;
    Int nodes;
    std::vector<std::pair<int,int>> edges,active;
    std::unique_ptr<Pattern> pattern;
    std::shared_ptr<ChargeFactors> factors;
    Vec wafer,ground,spectrum;
};
struct Gas {
    const Mesh& m;
    int n;
    std::vector<Link> links;
    bool reused_pattern=false;
    Pattern pattern;
    Values profile;
    const Vec &vol;
    Vec wafer,ground,window,inlet,exit,wall;
    Vec ur,uz,pressure,wind;
    double clipped=0,max_reynolds=0,flux_error=0;
    Gas(const Mesh&,const Values&,StageCache* cache=nullptr);
    void flow(const Values&);
    void diagnose(Output&) const;
};
struct Operator {
    const Gas& g;
    Sym<double> a;
    Vec adv;
    double drift_max=0;
    explicit Operator(const Gas& gas):g(gas),a(gas.pattern),adv(gas.links.size()){}
    // Scharfetter-Gummel edge flux = k*(u_i-u_j)+f/2*(u_i+u_j).
    // The symmetric part (including the SG correction) is factored once
    // and used as a preconditioner for the nonsymmetric wind correction.
    void assemble(const Vec& diff,const Vec& sink,const Vec *log_pressure=nullptr,
                  bool use_wind=false,const Vec*extra=nullptr);
    size_t factorizations=0;
    void factor(){a.factor();++factorizations;}
    // Valid only until the next matrix change.
    // rel_tol is the squared relative residual threshold.
    Vec solve_factored(const Vec& source,double rel_tol=1.e-19)const;
    Vec solve(const Vec& source,double rel_tol=1.e-19);
    Vec transport(const Vec& diff,const Vec& source,const Vec& sink,const Vec* log_pressure=nullptr,
                  bool use_wind=false,const Vec*extra=nullptr,double rel_tol=1.e-19);
    Vec flux(const Vec& u)const;
    Vec edge_flux(const Vec& u)const;
};
using Progress=std::function<void(int,const Values&,const Fields*)>;
Output rf_fluid(const Values&,const Fields&,const Fields&,const Progress&);
Output glow(const Mesh&,const Values&,const Fields&,const Fields&,Progress);
namespace moment { struct Provider; }
Output discharge(const Mesh&,const Values&,const Media&,const Fields&,const Fields&,Progress,StageCache* cache=nullptr,moment::Provider* provider=nullptr);
std::pair<Fields,Values> argon_iteration(const Mesh&,Values,const Media&,const Fields&,const Fields&);
} // namespace ef
