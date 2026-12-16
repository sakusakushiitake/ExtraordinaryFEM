#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <functional>
#include <map>
#include <numbers>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace ef {
using Vec = std::vector<double>;
using Int = std::vector<int>;
using C = std::complex<double>;
using CVec = std::vector<C>;
using Fields = std::map<std::string, Vec>;
using Values = std::map<std::string, double>;
using Tags = std::array<int,3>;
using Point = std::array<double,2>;
constexpr double pi = std::numbers::pi;
constexpr double q = 1.602176634e-19, me = 9.1093837139e-31;
constexpr double kb = 1.380649e-23, amu = 1.66053906660e-27;
constexpr double c0 = 299792458., mu0 = 1.25663706127e-6, eps0 = 1/(mu0*c0*c0), eta = mu0*c0;
constexpr C I(0.,1.);
enum Tag {Axis=1,Wafer,Ground,Inlet,Exhaust,Interface,Inner,Outer,Insulator,Terminal,Float,PlasmaEdge,Skirt};
inline void require(bool condition, const std::string &message){
    if(!condition) throw std::invalid_argument(message);
}
inline double get(const Values &p, const std::string &k, double d=0) {
    auto it=p.find(k); return it==p.end()?d:it->second;
}
inline double dot(const Vec& a, const Vec& b) {
    return std::inner_product(a.begin(),a.end(),b.begin(),0.);
}
inline double sq(double x){ return x*x; }
inline double bernoulli(double x){
    if(std::abs(x)<1e-4) return 1-x*0.5+sq(x)*(1./12.-sq(x)/720.);
    if(x>80) return x*std::exp(-x);
    return x/std::expm1(x);
}
struct Triangle {
    Tags v;
    int mat;
    double area,r,vol;
    std::array<double,3> dr,dz;
};
struct Boundary {
    int a,b,tag;
    double length,area; // area of surface of revolution
};
struct Mesh {
    int n;
    std::vector<Point> x;
    std::vector<Triangle> tri;
    std::vector<Boundary> bd;
    Int gas; // global to gas-local mapping
    Int node; // gas-local to global mapping
    Vec volumes;
    int nm=1;
    Mesh(std::vector<Point> pts,const std::vector<Tags>& cells,const Int& material,const std::vector<Tags>& boundary)
        :n((int)pts.size()),x(std::move(pts)),gas(n,-1){
        require(n>=3 && !cells.empty() && cells.size()==material.size(),"Invalid mesh size");
        for(auto [r,z]:x) require(r>=0 && std::isfinite(r) && std::isfinite(z),"Invalid coordinate");
        for(size_t j=0;j<cells.size();++j){
            Triangle t{};
            t.v=cells[j]; t.mat=material[j];
            require(t.mat>=0 && t.mat<4096,"Invalid material");
            nm=std::max(nm,t.mat+1);
            for(int i:t.v) require(i>=0 && i<n,"Invalid connectivity");
            auto a=x[t.v[0]], b=x[t.v[1]], c=x[t.v[2]];
            double det=(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]);
            require(std::abs(det)>1.e-24,"Degenerate triangle");
            t.area=std::abs(det)*.5;
            t.r=(a[0]+b[0]+c[0])/3;
            t.vol=2*pi*t.area*t.r;
            for(int k=0;k<3;++k){
                auto u=x[t.v[(k+1)%3]], v=x[t.v[(k+2)%3]];
                t.dr[k]=(u[1]-v[1])/det;
                t.dz[k]=(v[0]-u[0])/det;
                if(t.mat==0) gas[t.v[k]]=0;
            }
            tri.push_back(t);
        }
        for(int j=0;j<n;++j) if(gas[j]==0){gas[j]=(int)node.size(); node.push_back(j);}
        volumes.assign(node.size(),0.);
        for(auto &t:tri) if(!t.mat) for(int i:t.v)
            volumes[gas[i]]+=2*pi*t.area*(3*t.r+x[i][0])/12.;
        for(auto [a,b,k]:boundary){
            require(a>=0 && b>=0 && a<n && b<n && a!=b,"Invalid boundary");
            double l=std::hypot(x[a][0]-x[b][0],x[a][1]-x[b][1]);
            bd.push_back({a,b,k,l,l*pi*(x[a][0]+x[b][0])});
        }
    }
    // Integrate N_a r ds on a straight line, exact also at r=0.
    double side(const Boundary &b, int a) const {
        return 2*pi*b.length*(x[b.a][0]+x[b.b][0]+x[a][0])/6.;
    }
    template<class T> T mean(const Triangle&t,const std::vector<T>& f) const{
        return (f[t.v[0]]+f[t.v[1]]+f[t.v[2]])/3.;
    }
    Vec localize(const Vec &u) const{
        Vec y; y.reserve(node.size());for(int i:node)y.push_back(u[i]);return y;
    }
    Vec extend(const Vec &u, double missing=0) const{
        require(u.size()==node.size(),"Bad gas field");
        Vec y(n,missing);
        for(size_t i=0;i<node.size();++i)y[node[i]]=u[i];
        return y;
    }
};
// Positive weights, degree five on triangles. Essential near the axis.
constexpr std::array<std::array<double,4>,7> quadrature = {{
    {1./3.,1./3.,1./3.,0.225},
    {0.059715871789770,0.470142064105115,0.470142064105115,0.132394152788506},
    {0.470142064105115,0.059715871789770,0.470142064105115,0.132394152788506},
    {0.470142064105115,0.470142064105115,0.059715871789770,0.132394152788506},
    {0.797426985353087,0.101286507323456,0.101286507323456,0.125939180544827},
    {0.101286507323456,0.797426985353087,0.101286507323456,0.125939180544827},
    {0.101286507323456,0.101286507323456,0.797426985353087,0.125939180544827}
}};
} // namespace ef
