#pragma once
#include "electronegative.hpp"
#include "block.hpp"
#include "mixture.hpp"
#include "timing.hpp"
#include <omp.h>
#include <span>
#include "transport_properties.hpp"
#include "reacting_domain.hpp"

namespace ef::coupled {
struct Cell {
    Vec n,point,moments,sensitivity;
    moment::Position pos;
    double mu,D,dmu,dD,N,tm,Tg,elastic,att,cost,dcost;
    Vec mobility;
    chem::Rates rates{0,0};
    C sigma;
};

// K counts potential and all charged species. Only K+1 <= 9 is instantiated.
template<int K> struct Charge {
    using Matrix=Blocks<K+1>;
    using State=typename Matrix::Vector;
    const Gas& g;
    Matrix J;
    std::unique_ptr<Blocks<K>> A;
    int age=0;
    std::vector<typename Blocks<K>::M> reference;
    double contraction=0.,linear_tol=1.e-5;
    int iterations=0,stage=0;
    double target=1.e-5;
    bool adaptive=true;
    bool mixed;
    Charge(const Gas& gas,bool reduced):g(gas),J(g.pattern),mixed(reduced){J.plan_solve();}
    State linear(Sym<double>& H,Values& report);
};

struct SurfacePointState {
    chem::SiteResponse result;
    double drop,alpha,pos,energy;
    Eigen::Matrix<double,9,1> f;
    double h2_energy=0.;
    Eigen::Matrix<double,9,9> jac;
};
struct SurfaceBatch {
    std::vector<SurfacePointState> state;
    Int order,begin,points,ends;
    Vec site_events;
    std::vector<std::exception_ptr> failure;
};
struct ReactingGas {
    SurfaceBatch batch;
    const Gas& g;
    const Values& p;
    const chem::Network& net;
    const chem::DomainGeometry grid;
    const chem::SpeciesLayout layout;
    std::vector<Vec> Y,faces,port;
    bool fixed_feed=false,wafer_only=false;
    Vec Tg,rho,total_rho,wind,volume_flow,exhaust,pressure,ur,uz;
    Vec feed,temperature,loss,wall_mass,wall_heat,inlet,heat;
    std::vector<Vec> flux,absorption;
    Fields surface;
    Pattern momentum;
    Sym<double> S;
    std::unique_ptr<properties::Mixture> properties;
    Vec previous_rho,mu_field,conductivity,mean_mass,h_in,wall_reaction;
    std::vector<Vec> rhoD,specific,h_field;
    Vec previous_kinematic,formation;
    int silicon_film=-1,hydrogen_film=-1;
    std::vector<std::unique_ptr<Operator>> operators;
    double flow;
    int n;
    ReactingGas(const Gas&,const Values&,const chem::Network&,const Fields&);
    void freeze(std::vector<Cell>&,int threads=0);
    void reset_wall();
    void scatter_surface();
    void stokes(Values&);
    std::vector<Vec> advance(const std::vector<Cell>&,const Vec&,const Vec&,Values&,
                             bool solve_update=true,bool run_stokes=true);
    void audit(const std::vector<Cell>&,std::span<const Vec>,Values&,Output* output=nullptr)const;
    void finish(Output&,const Vec&)const;
};
Output discharge(const Mesh&,const Values&,const Media&,const chem::Network&,
                 const Fields&,moment::Provider&,Progress);
}
