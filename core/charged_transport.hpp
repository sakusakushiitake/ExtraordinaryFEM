#pragma once
#include "spacecharge.hpp"
#include "reaction_network.hpp"

namespace ef::charged {
// mu is positive and per elementary charge. theta = D/mu in V.
// Shared face integral and its analytic derivatives. Never multiply mu by z.
struct Layout {
    Int charge;
    explicit Layout(Int z):charge(std::move(z)){
        require(!charge.empty() && charge[0]==-1,"First charged component must be the electron");
        for(int v:charge)require(v!=0,"Neutral species in charged layout");
    }
    EdgeTransport face(int s,double a,double b,double geometry,double dv,
                       double theta_i,double theta_j,double mu)const{
        require(theta_i>0 && theta_j>0 && mu>0,"Invalid transport");
        return sg(a,b,geometry,charge.at(s),dv,theta_i,theta_j,mu,0.);
    }
    // Integrated species rows, including pseudo time. Separate electron
    // equation remains available to independent steady certification.
    struct Local { Vec residual,jac; double charge,accumulation; };
    Local local(const chem::Rates& rates,const Vec& n,const Vec& old,int stride,
                double volume,double inverse_dt)const{
        int m=int(charge.size());
        Local v{Vec(m),Vec(m*m),0.,0.};
        for(int i=0;i<m;++i){
            double storage=volume*inverse_dt*(n[i]-old[i]);
            v.residual[i]=storage-volume*rates.source[i];
            v.charge+=charge[i]*n[i];v.accumulation+=charge[i]*storage;
            for(int j=0;j<m;++j)
                v.jac[i*m+j]=volume*((i==j?inverse_dt:0.)-rates.jac[i*stride+j]);
        }
        return v;
    }
    // Transform both residual and block rows by the same elementary row
    // replacement. The potential column and energy derivatives participate.
    template<class Matrix> void current_row(Matrix& block)const{
        auto sum=(charge[0]*block.row(1)).eval();
        for(size_t j=1;j<charge.size();++j)sum+=charge[j]*block.row(1+j);
        block.row(1)=sum;
    }
    static double poisson(double charge_density,double volume,double permittivity=eps0){
        return -q*charge_density*volume/permittivity;
    }
    static double positive_step(double n,double dn,double step){
        if(dn<0.)return std::min(step,.995*n/(-dn));
        return step;
    }
};
} // namespace ef::charged
