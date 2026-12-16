#pragma once
#include "mesh.hpp"
#include <tuple>

namespace ef {
// Match the pairwise reduction tree of the contiguous float64 reference
// (128 real scalars per leaf). No thread-dependent reductions or FMA.
template<class T,int lanes> T pair_sum(const T* a,int n){
    if(n>16*lanes){
        int left=(n/(2*lanes))*lanes;
        return pair_sum<T,lanes>(a,left)+pair_sum<T,lanes>(a+left,n-left);
    }
    T total{};
    int i=0;
    if(n>=lanes){
        T partial[lanes];
        std::copy_n(a,lanes,partial);
        for(i=lanes;i+lanes<=n;i+=lanes)
            for(int j=0;j<lanes;++j)partial[j]+=a[i+j];
        for(int step=1;step<lanes;step*=2)
            for(int j=0;j<lanes;j+=2*step)partial[j]+=partial[j+step];
        total=partial[0];
    }
    for(;i<n;++i)total+=a[i];
    return total;
}

// Physical collision frequency or consistently reduced coefficients.
inline C angular_response(double a,double omega){
    if(!std::isfinite(a) || !std::isfinite(omega) || (a==0. && omega==0.))
        throw std::domain_error("closure_invalid: singular angular response");
    return 1./C(a,omega);
}

inline C real_over_complex(double a,double b,double c){
    if(std::abs(b)>=std::abs(c)){
        double r=c/b,inv=1./(b+c*r);
        return {a*inv,(-a*r)*inv};
    }
    double r=b/c,inv=1./(c+b*r);
    return {(a*r)*inv,-a*inv};
}

// Evaluate each distribution while its energy row is hot. Only the real
// DC coefficients and complex AC mobility enter the local closure.
inline void moments(const double* f,int n,const double* weights,int channels,
                    const double* energy,const double* face,const double* mt,
                    const std::vector<std::tuple<double,int,int>>& growth,const double* ei,double omega,double gamma,
                    double du,double* rates,double* transport,int rows,
                    const std::vector<std::pair<double,int>>& attachment={}){
    Vec tmp(n),invroot(n),invface(n);
    CVec ac(n);
    for(int j=0;j<n;++j){
        invroot[j]=1./std::sqrt(energy[j]);
        if(j<n-1)invface[j]=1./std::sqrt(face[j]);
    }
    for(int i=0;i<rows;++i){
        auto y=f+i*n;
        for(int k=0;k<channels;++k){
            auto w=weights+k*n;
            for(int j=0;j<n;++j)tmp[j]=y[j]*w[j];
            rates[k]=pair_sum<double,8>(tmp.data(),n)*(gamma*du);
        }
        double rate=0.;
        for(auto [fraction,ion,di]:growth)rate+=fraction*(rates[ion]+(di<0?0.:rates[di]));
        double removed=0.;
        for(auto [fraction,index]:attachment){
            require(index>=0 && index<channels,"Invalid attachment index");
            removed+=fraction*rates[index];
        }
        double real=(rate-removed)*(1./gamma),imag=omega*(1./gamma);
        for(int j=0;j<n;++j){
            double u=energy[j];
            double sc=mt[j]+real*invroot[j]+ei[i]/(u*u);
            if(!attachment.empty() && !(sc>0.))throw std::domain_error("closure_invalid: DC transport");
            tmp[j]=y[j]*u*(1./sc);
        }
        transport[1]=gamma/3*pair_sum<double,4>(tmp.data(),n)*du;
        for(int j=0;j<n-1;++j){
            double u=face[j];
            double sf=.5*(mt[j]+mt[j+1])+real*invface[j]+ei[i]/(u*u);
            // Interpolate removal frequency, as in Swarm::face_mt.
            for(auto [fraction,index]:attachment){
                auto w=weights+index*n;
                sf+=.5*fraction*((w[j]*invroot[j]+w[j+1]*invroot[j+1])*invface[j]
                    -w[j]/energy[j]-w[j+1]/energy[j+1]);
            }
            if(!attachment.empty() && !(sf>0.))throw std::domain_error("closure_invalid: DC mobility");
            double a=(y[j+1]-y[j])*u;
            tmp[j]=a*(1./sf);
            ac[j]=attachment.empty()?real_over_complex(a,sf,imag*invface[j]):a*angular_response(sf,imag*invface[j]);
        }
        transport[0]=-gamma/3*pair_sum<double,4>(tmp.data(),n-1);
        C mu=(-gamma/3)*pair_sum<C,4>(ac.data(),n-1);
        transport[2]=mu.real();transport[3]=mu.imag();
        rates+=channels;transport+=4;
    }
}
}
