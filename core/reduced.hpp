#pragma once
#include "fields.hpp"

namespace ef {
// Exact elimination of auxiliary Helmholtz fields. A common graph and
// a separate numeric factor per pole. The H and enthalpy block uses an
// approximate inverse compressibility for preconditioning only.
struct ReducedPressure{
    const std::vector<Pole>& poles;
    Pattern gas;
    Vec mass,gradient;
    std::vector<Sym<C>> factors;
    int offset;
    C reference;
    CVec shift;
    double admittance=0.,fraction=0.,loss=0.;
    C correction_coefficient(double material);
    ReducedPressure(const Mesh& m,const std::vector<Pole>& poles);
    void reset(const Values& cfg);
    void add(int i,int j,double M,double K,C delta);
    void factor();
    CVec multiply(const CVec& v)const;
    CVec correction(const CVec& v,std::vector<CVec>* solution=nullptr)const;
    CVec solve(const Sym<C>& reduced,const CVec& rhs,Values& report)const;
};
} // namespace ef
