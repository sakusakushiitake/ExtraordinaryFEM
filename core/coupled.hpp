#pragma once
#include "electronegative.hpp"
#include "block.hpp"
#include "mixture.hpp"
#include "timing.hpp"
#include "reacting_domain.hpp"

namespace ef::coupled {
struct Cell {
    Vec n,point;
    moment::Position pos;
    double mu,D,dmu,dD,N,tm,Tg,elastic,att,cost,dcost;
    Vec mobility;
    chem::Rates rates{0,0};
    C sigma;
};

// K counts potential and all charged species. Only K+1 <= 8 is instantiated.
template<int K> struct Charge {
    using Matrix=Blocks<K+1>;
    using State=typename Matrix::Vector;
    const Gas& g;
    Matrix J;
    std::unique_ptr<Blocks<K>> A;
    int age=0;
    bool mixed;
    Charge(const Gas& gas,bool reduced):g(gas),J(g.pattern),mixed(reduced){J.plan_solve();}
    State linear(Sym<double>& H,Values& report);
};

struct ReactingGas {
    const Gas& g;
    const Values& p;
    const chem::Network& net;
    const chem::DomainGeometry grid;
    const chem::SpeciesLayout layout;
    std::vector<Vec> Y,faces;
    Vec Tg,rho,total_rho,wind,volume_flow,exhaust,pressure,ur,uz;
    Vec feed,temperature,loss,wall_mass,wall_heat,inlet,heat;
    std::vector<Vec> flux,absorption;
    Fields surface;
    Pattern momentum;
    Sym<double> S;
    Vec previous_rho;
    double flow;
    int n;
    ReactingGas(const Gas&,const Values&,const chem::Network&,const Fields&);
    void freeze(std::vector<Cell>&);
    void reset_wall();
    void surface_point(const chem::SurfacePoint&,const Vec&,const Vec&,double,double,double,double,Values&);
    void stokes(Values&);
    std::vector<Vec> advance(const std::vector<Cell>&,const Vec&,const Vec&,Values&);
    void finish(Output&)const;
};
Output discharge(const Mesh&,const Values&,const Media&,const chem::Network&,
                 const Fields&,moment::Provider&,Progress);
}
