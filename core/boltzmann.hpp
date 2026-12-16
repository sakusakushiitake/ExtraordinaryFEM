#pragma once
#include "mesh.hpp"

namespace ef {
// Two-term, spatially uniform Boltzmann equation. Energy is in eV.
// F is normalized by integral sqrt(u) F du = 1. Constant cell widths,
// number-conserving remap of secondaries, equal energy sharing on ionization.
struct Swarm {
    int n,last_up=0;
    double du, temperature, omega_n;
    Vec momentum,elastic,ion,loss;
    std::vector<std::vector<std::pair<int,double>>> gain;
    template<class Rows>
    Swarm(double du,double tg,double omega_n,const Vec &mt,const Vec &recoil,
          const Vec &thresholds,const Int &multiplicity,const Rows& cross)
        :n((int)mt.size()),du(du),temperature(tg*kb/q),omega_n(omega_n),momentum(mt),elastic(recoil),
         ion(n),loss(n),gain(n){
        require(n>=16 && n<=12000 && du>0 && tg>0 && omega_n>=0 && (int)recoil.size()==n,"Invalid energy grid");
        require(thresholds.size()==cross.size() && multiplicity.size()==cross.size(),"Invalid collision set");
        for(size_t j=0;j<cross.size();++j){
            require((int)cross[j].size()==n && std::isfinite(thresholds[j]) && (multiplicity[j]==1 || (multiplicity[j]==2 && thresholds[j]>=0)),"Invalid reaction");
        }
        std::vector<std::pair<int,double>> row;
        row.reserve(2*cross.size());
        for(int i=0;i<n;++i){
            row.clear();
            double e=(i+.5)*du;
            for(size_t j=0;j<cross.size();++j){
                if(e<thresholds[j] || cross[j][i]==0.)continue;
                double v=e*cross[j][i];
                if(!(v>=0))throw std::invalid_argument("Negative cross section");
                if(multiplicity[j]==2)ion[i]+=v;
                loss[i]+=v;
                double x=std::clamp((e-thresholds[j])/(du*multiplicity[j])-.5,0.,double(n-1));
                if(std::abs(x-std::round(x))<1.e-10)x=std::round(x);
                if(x>i)last_up=std::max(last_up,int(std::ceil(x)));
                int k=(int)std::floor(x);
                row.emplace_back(k,v*multiplicity[j]*(1-(x-k)));
                if(x>k)row.emplace_back(k+1,v*multiplicity[j]*(x-k));
            }
            // Keep only the compressed entries, not the capacity of the
            // unmerged scratch row, in the hot inverse-sweep working set.
            std::sort(row.begin(),row.end());
            size_t nused=0;
            for(auto [dest,v]:row){
                if(nused && dest==row[nused-1].first)row[nused-1].second+=v;
                else row[nused++]={dest,v};
            }
            gain[i].assign(row.begin(),row.begin()+nused);
        }
        require(last_up<=3500,"Reversible part of energy grid exceeds memory budget");
    }
    Vec reversible_solve(double td) const;
    Vec solve(double townsend) const {
        require(townsend>0,"E/N (RMS Td) must be positive");
        if(last_up)return reversible_solve(townsend);
        const double gamma=std::sqrt(2*q/me);
        Vec left(n),right(n),F(n),incoming(n),root(n);
        double lambda=0,lower=0,upper=0;
        for(int i=0;i<n;++i){
            root[i]=std::sqrt((i+.5)*du);
            upper=std::max(upper,ion[i]/root[i]);
        }
        double f_lower=0, f_upper=0;
        for(int iter=0;iter<100;++iter){
            // Temporal growth also relaxes the anisotropic part, so that
            // sigma_tilde = sigma_m + (nu_ion/N)/(gamma sqrt(energy)).
            for(int i=1;i<n;++i){
                double e=i*du, mt=.5*(momentum[i]+momentum[i-1])+lambda/std::sqrt(e);
                double drift=e*e*(elastic[i-1]+elastic[i]);
                double ac=1./(1+sq(omega_n/(gamma*std::sqrt(e)*mt)));
                double diff=drift*temperature+sq(townsend*1e-21)*e*ac/(3*mt);
                left[i]=diff/du*bernoulli(du*drift/diff);
                right[i]=left[i]+drift;
                if(!(left[i]>0 && std::isfinite(right[i])))throw std::runtime_error("Undefined Boltzmann diffusion coefficient");
            }
            std::fill(incoming.begin(),incoming.end(),0.);
            F.back()=1.e-50;
            double flux=0;
            for(int i=n-1;i>0;--i){
                if(F[i]>1e80){
                    for(int j=i;j<n;++j)F[j]*=1e-130;
                    for(int j=0;j<=i;++j)incoming[j]*=1e-130;
                    flux*=1e-130;
                }
                for(auto [idx,value]:gain[i])incoming[idx]+=F[i]*value;
                flux+=du*((loss[i]+lambda*root[i])*F[i]-incoming[i]);
                F[i-1]=(right[i]*F[i]+flux)/left[i];
                if(F[i-1]<0) {
                    // On the first eigenvalue iteration the low-energy flux can
                    // have the wrong sign. The next pass includes the growth rate.
                    F[i-1]=0.;
                }
            }
            double norm=dot(root,F)*du;
            require(norm>0 && std::isfinite(norm),"Boltzmann normalization failed");
            for(double &f:F)f/=norm;
            double v=dot(F,ion)*du;
            if(std::abs(v-lambda)<1e-9*std::max(v,1e-29)){
                require(F[0]>0 && F.back()*std::sqrt(n*du)*du<1e-5,"Boltzmann energy interval insufficient");
                return F;
            }
            if(v>lambda){lower=lambda;f_lower=v-lambda;}else{upper=lambda;f_upper=v-lambda;}
            double trial=(f_upper<0)?lower+(upper-lower)*f_lower/(f_lower-f_upper):v;
            lambda=(trial>lower && trial<upper && iter%8!=7)?trial:.5*(lower+upper);
        }
        throw std::runtime_error("Boltzmann growth iteration not converged");
    }
    std::vector<Vec> table(const Vec &td)const{
        std::vector<Vec> out(td.size());
        std::string error;
        #pragma omp parallel for schedule(dynamic) if(td.size()>2)
        for(int i=0;i<(int)td.size();++i){
            try{out[i]=solve(td[i]);}
            catch(std::exception &e){
                #pragma omp critical
                error=e.what();
            }
        }
        if(!error.empty())throw std::runtime_error(error);
        return out;
    }
};
} // namespace ef
#include "reversible.hpp"
