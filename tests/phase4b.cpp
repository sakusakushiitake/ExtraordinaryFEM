// Isolated native probe: never interpose on Python or a production solver.
#include "electronegative.hpp"
#include <cstdlib>
#include <new>
#include <iostream>
#include <iomanip>
#include <Eigen/Core>

static thread_local bool measuring=false;
static thread_local size_t allocations=0;
void* operator new(std::size_t n){
    if(measuring)++allocations;
    if(void* p=std::malloc(n?n:1))return p;
    throw std::bad_alloc();
}
void* operator new[](std::size_t n){return ::operator new(n);}
void operator delete(void* p) noexcept{std::free(p);}
void operator delete(void* p,std::size_t) noexcept{std::free(p);}
void operator delete[](void* p) noexcept{std::free(p);}
void operator delete[](void* p,std::size_t) noexcept{std::free(p);}

using namespace ef;
int main(){
    chem::Network net;
    net.gas=4;net.surf=0;net.nel=1;net.mass={me,amu-me,amu+me,amu};
    net.cv=net.formation=Vec(4);net.invariants={{0,1,1,1},{-1,1,-1,0}};net.validate();
    net.add({1,0,0,1},{2,1,0,0},{1,0,0,1},Vec(4),{2.,.3,1.,.4,0.,0.,0.,0.},{0,1,-1,0},"k");
    net.add({0,1,1,0},{0,0,0,2},{0,1,1,0},Vec(4),{1.,0.,1.,0.,0.,0.,0.,0.},{0,0,-1,0});
    chem::VolumePlan plan(net.events,3);
    chem::Rates y(4,2);y.jac.resize(9);
    chem::VolumeWorkspace ws(3);
    Int slots={0,-1};
    Vec c={1.,2.,0.,5.},values(1),deriv(1);
    chem::MomentSlots packed{slots,values,deriv};
    moment::Curve curve({1.,4.},1,{.5,1.5});
    moment::Position pos={{&curve,1.}};
    moment::Sample s;s.cells.reserve(pos.size());
    measuring=true;
    for(int i=0;i<1024;++i){
        s.reset(pos,2.);values[0]=s.get(0);deriv[0]=s.get(0,true);
        plan.apply(net.events,c,300.,2.,packed,y,ws);
    }
    measuring=false;
    auto ref=net.evaluate(c,300.,2.,false,nullptr,&packed);
    double error=0.;
    for(int i=0;i<3;++i){
        error=std::max(error,std::abs(ref.source[i]-y.source[i]));
        for(int j=0;j<3;++j)error=std::max(error,std::abs(ref.jac[i*4+j]-y.jac[i*3+j]));
    }
    using R=Eigen::Matrix<double,8,1>;using J=Eigen::Matrix<double,8,8>;
    R x;x<<12.,1.,.6,.3,.2,.1,.2,3.;
    Vec masses={me,40*amu,31*amu,30*amu,3*amu,31*amu};
    double jac=0.;
    for(auto kind:{charged::BoundaryKind::grounded,charged::BoundaryKind::dielectric}){
        J d;double z;
        charged::matched_flux(x,.05,kind,masses,.02,z,&d);
        for(int j=0;j<8;++j){
            double h=1.e-5*x[j];R a=x,b=x;a[j]+=h;b[j]-=h;
            R u=charged::matched_flux<R,J>(a,.05,kind,masses,.02,z,nullptr);
            R v=charged::matched_flux<R,J>(b,.05,kind,masses,.02,z,nullptr);
            auto fd=((u-v)/(2*h)).eval();
            jac=std::max(jac,(fd-d.col(j)).norm()/std::max(1.,d.col(j).norm()));
        }
    }
    std::cout<<std::setprecision(16)<<allocations<<" "<<error<<" "<<jac<<"\n";
    return allocations || error>=1.e-12 || jac>=1.e-6;
}
