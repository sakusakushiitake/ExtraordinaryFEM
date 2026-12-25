#pragma once
#include "charged_transport.hpp"
#include "block.hpp"
#include <array>
#include <span>

namespace ef::charged {
// A view of the coefficients at one endpoint. The ion mobilities may be
// stored in either a fixed array or the reacting mechanism's vector.
struct FaceTransport {
    double mu,D,dmu,dD,tm,Tg;
    std::span<const double> mobility;

    explicit FaceTransport(const auto& c)
        :mu(c.mu),D(c.D),dmu(c.dmu),dD(c.dD),tm(c.tm),Tg(c.Tg),mobility(c.mobility){}
};

struct FaceWork {
    double& electron;
    double& ion;
    Vec& heating;
    std::span<double> charged_flux{};
};

// N includes potential, electron density, ion densities and temperature.
// The caller visits links serially in graph order. Both work sums and
// the two endpoint rows are updated in place.
template<int N,bool WithConvection>
inline void assemble_face(const Layout& layout,const Link& link,size_t edge,
                          const typename Blocks<N>::Vector& state,Blocks<N>& J,
                          const FaceTransport& a,const FaceTransport& b,
                          std::array<Vec,N-3>& ions,FaceWork work,double scale,
                          std::span<const double> mass={},double volume_flow=0.){
    using Row=typename Blocks<N>::V;
    using Mat=typename Blocks<N>::M;
    constexpr int temp=N-1,nc=N-2,nions=N-3;
    auto [i,jj,di,dj,slot,w]=link;
    const auto& l=state[i];const auto& r=state[jj];
    auto& diag=J.diagonal;auto& rhs=J.b;
    Row flux=Row::Zero();
    Mat A=Mat::Zero(),B=Mat::Zero();
    double dv=l[0]-r[0];
    flux[0]=dv*w;
    A(0,0)=1.*w;B(0,0)=-1.*w;
    double relative_mass=0.,ion_current=0.,charged_density=0.;
    for(int j=0;j<nc;++j){
        double mobility_j=j?.5*(a.mobility[j-1]+b.mobility[j-1]):.5*(a.mu+b.mu);
        double theta=j==nc-1?a.tm:kb*a.Tg/q;
        double tl=j?theta:a.D/a.mu,tr=j?(j==nc-1?b.tm:kb*b.Tg/q):b.D/b.mu;
        auto f=layout.face(j,l[j+1],r[j+1],1.*w,dv,tl,tr,mobility_j);
        flux[j+1]=f.value(l[j+1],r[j+1]);
        if constexpr(WithConvection){
            relative_mass+=mass[j]*scale*flux[j+1];
            double v=volume_flow;
            charged_density+=mass[j]*scale*.5*(l[j+1]+r[j+1]);
            flux[j+1]+=.5*v*(l[j+1]+r[j+1]);
            f.to+=.5*v;f.from-=.5*v;
        }
        A(j+1,0)=f.derivative;B(j+1,0)=-f.derivative;
        A(j+1,j+1)=f.to;B(j+1,j+1)=-f.from;
        if(j){
            ions[j-1][edge]=scale*flux[j+1];
            work.ion+=dv*layout.charge[j]*flux[j+1];
            if constexpr(WithConvection)ion_current+=layout.charge[j]*flux[j+1];
        }else{
            double t=.5*(tl+tr),x=std::log(tr/tl)+dv/t;
            auto deriv=[&](double dtl,double dtr,double dm){
                double dt=.5*(dtl+dtr);
                double dPe=dtr/tr-dtl/tl-dv*dt/sq(t);
                // Differentiate the relative electron flux after adding convection.
                if constexpr(WithConvection){
                    return (flux[1]-.5*volume_flow*(l[1]+r[1]))*(dt/t+dm/mobility_j)+mobility_j*t*w*dPe*
                        (l[1]*bernoulli_derivative(x,bernoulli(x))+r[1]*bernoulli_derivative(-x,bernoulli(-x)));
                }else{
                    return flux[1]*(dt/t+dm/mobility_j)+mobility_j*t*w*dPe*
                        (l[1]*bernoulli_derivative(x,bernoulli(x))+r[1]*bernoulli_derivative(-x,bernoulli(-x)));
                }
            };
            A(1,temp)=deriv((a.dD-tl*a.dmu)/a.mu,0.,.5*a.dmu);
            B(1,temp)=deriv(0.,(b.dD-tr*b.dmu)/b.mu,.5*b.dmu);
        }
    }
    double meanT=.5*(l[temp]+r[temp]),diffT=(l[temp]-r[temp])*w;
    double k=.5*(l[1]*a.D+r[1]*b.D);
    flux[temp]=2.5*(meanT*flux[1]+k*diffT);
    {
        A.row(temp)=2.5*meanT*A.row(1);B.row(temp)=2.5*meanT*B.row(1);
        A(temp,1)+=1.25*a.D*diffT;B(temp,1)+=1.25*b.D*diffT;
        A(temp,temp)+=2.5*(.5*flux[1]+k*w+.5*l[1]*a.dD*diffT);
        B(temp,temp)+=2.5*(.5*flux[1]-k*w+.5*r[1]*b.dD*diffT);
        diag[i]+=A;J.above[slot]+=B;J.below[slot]-=A;diag[jj]-=B;
        auto add=[&](Mat& M,const Mat& d,double sign){
            M.row(temp)+=.5*dv*d.row(1);
            M(temp,0)+=sign*.5*flux[1];
        };
        add(diag[i],A,1.);add(J.above[slot],B,-1.);
        add(J.below[slot],A,1.);add(diag[jj],B,-1.);
    }
    rhs[i]+=flux;rhs[jj]-=flux;
    rhs[i][temp]+=.5*dv*flux[1];rhs[jj][temp]+=.5*dv*flux[1];
    work.electron-=dv*flux[1];

    // Preserve the two current normalizations and their rounding order.
    double heat;
    if constexpr(WithConvection){
        work.charged_flux[edge]=relative_mass+charged_density*volume_flow;
        heat=.5*q*scale*dv*ion_current;
    }else{
        double current=0.;
        for(int j=0;j<nions;++j)current+=layout.charge[j+1]*ions[j][edge];
        heat=.5*q*dv*current;
    }
    work.heating[i]+=heat;work.heating[jj]+=heat;
}
} // namespace ef::charged
