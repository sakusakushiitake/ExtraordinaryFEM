#pragma once
#include "mesh.hpp"
#include <exception>

namespace ef {
// Two-term, spatially uniform Boltzmann equation. Energy is in eV.
// F is normalized by integral sqrt(u) F du = 1. Cell-integrated balances,
// number-conserving remap of secondaries, equal energy sharing on ionization.
struct GrowthMoments {
    double ionization_N,attachment_N,net_N,lambda,attachment_energy_N;
};
struct MomentRecord {
    Values stats;
    Vec rates,costs,F;
    std::string status="ok";
};
struct Swarm {
    int n,last_up=0;
    double du, temperature, omega_n;
    Vec momentum,elastic,ion,loss,attachment,physical_cost;
    // Use du as a common reference width in the C++ recurrences. Integrate
    // each source row (including its off-diagonal gains) once with w_i/du.
    // Face terms use the actual centre distance, not this reference width.
    Vec centers,edges,rot_left,rot_drift;
    bool signed_growth=false;
    double energy(int i)const{return centers.empty()?(i+.5)*du:centers[i];}
    double face(int i)const{return edges.empty()?i*du:edges[i];}
    double span(int i)const{return centers.empty()?du:centers[i]-centers[i-1];}
    double volume(int i)const{return edges.empty()?1.:(edges[i+1]-edges[i])/du;}
    double root_weight(int i)const{return std::sqrt(energy(i))*volume(i);}
    double location(double e)const{
        if(centers.empty())return std::clamp(e/du-.5,0.,double(n-1));
        auto it=std::lower_bound(centers.begin(),centers.end(),e);
        if(it==centers.end())return n-1;
        if(it==centers.begin())return 0.;
        int i=int(it-centers.begin());
        return i-1+(e-centers[i-1])/span(i);
    }
    double rotational_work(const Vec& f)const{
        require((int)f.size()==n,"Rotational moment size mismatch");
        double work=0.;
        for(int i=1;i<n;++i)
            work+=span(i)*(rot_drift[i]*f[i]+rot_left[i]*(f[i]-f[i-1]));
        return std::sqrt(2*q/me)*work;
    }
    int subgrid_transitions=0;
    // Interpolate the electron-removal *frequency* at faces. A uniform
    // attachment hazard must cancel its temporal growth shift exactly.
    double face_mt(int i)const{
        double mt=.5*(momentum[i-1]+momentum[i]);
        if(!signed_growth)return mt;
        double l=energy(i-1),r=energy(i);
        return mt-.5*(attachment[i-1]/volume(i-1)/l+attachment[i]/volume(i)/r)
            +.5*(attachment[i-1]/volume(i-1)/std::sqrt(l)+attachment[i]/volume(i)/std::sqrt(r))/std::sqrt(face(i));
    }
    GrowthMoments growth(const Vec& f)const{
        double gamma=std::sqrt(2*q/me);
        double pos=du*dot(f,ion),neg=du*dot(f,attachment),energy=0.;
        for(int i=0;i<n;++i)energy+=f[i]*attachment[i]*this->energy(i);
        return {gamma*pos,gamma*neg,gamma*(pos-neg),pos-neg,gamma*du*energy};
    }
    MomentRecord direct(double td,double density,double ne,double nz2,bool retain,
                        const std::vector<Vec>& cross={},const Vec& thresholds={},const Int& mult={},
                        bool coupled=false)const;
    MomentRecord continued(double td,double density,double ne,double nz2,const Vec& seed)const;
    std::vector<MomentRecord> direct_batch(const Vec& tds,double density,double ne,double nz2,bool retain,
                        const std::vector<Vec>& cross={},const Vec& thresholds={},const Int& mult={},
                        bool coupled=false)const;
    Vec signed_solution(double td)const;
    std::vector<std::vector<std::pair<int,double>>> gain;
    using Pairs=std::vector<std::tuple<int,int,double,double>>;
    template<class Rows>
    Swarm(double du,double tg,double omega_n,const Vec &mt,const Vec &recoil,
          const Vec &thresholds,const Int &multiplicity,const Rows& cross,
          const Vec& boundaries={},const Vec& rotation={},const Pairs& pairs={})
        :n((int)mt.size()),du(du),temperature(tg*kb/q),omega_n(omega_n),momentum(mt),elastic(recoil),
         ion(n),loss(n),attachment(n),physical_cost(n),gain(n){
        require(n>=16 && n<=(boundaries.empty()?12000:12400) && du>0 && tg>0 && omega_n>=0 && std::isfinite(du+tg+omega_n) && (int)recoil.size()==n,"Invalid energy grid");
        if(!boundaries.empty()){
            require((int)boundaries.size()==n+1 && boundaries.front()==0.,"Invalid energy boundaries");
            edges=boundaries;centers.resize(n);
            for(int i=0;i<n;++i){
                require(edges[i+1]>edges[i] && std::isfinite(edges[i+1]),"Unordered energy grid");
                centers[i]=.5*(edges[i]+edges[i+1]);
            }
        }
        rot_left.resize(n);rot_drift.resize(n);
        if(!rotation.empty()){
            require((int)rotation.size()==n-1,"Invalid rotational work grid");
            for(int i=1;i<n;++i){
                require(rotation[i-1]>=0. && std::isfinite(rotation[i-1]),"Invalid rotational weight");
                rot_drift[i]=rotation[i-1]/span(i);
                rot_left[i]=rot_drift[i]/std::expm1(span(i)/temperature);
            }
        }
        for(int i=0;i<n;++i)require(mt[i]>=0 && recoil[i]>=0 && std::isfinite(mt[i]+recoil[i]),"Invalid momentum data");
        require(thresholds.size()==cross.size() && multiplicity.size()==cross.size(),"Invalid collision set");
        for(size_t j=0;j<cross.size();++j){
            require((int)cross[j].size()==n && std::isfinite(thresholds[j]) && (multiplicity[j]==1 || ((multiplicity[j]==2 || multiplicity[j]==0) && thresholds[j]>=0)),"Invalid reaction");
        }
        for(size_t j=0;j<cross.size();++j){
            if(!multiplicity[j])signed_growth=true;
            if(multiplicity[j]==1 && thresholds[j]!=0 && std::abs(thresholds[j])<du)++subgrid_transitions;
        }
        std::vector<std::pair<int,double>> row;
        row.reserve(2*cross.size());
        for(int i=0;i<n;++i){
            row.clear();
            double e=energy(i);
            for(size_t j=0;j<cross.size();++j){
                if(e<thresholds[j] || cross[j][i]==0.)continue;
                double v=e*cross[j][i]*volume(i);
                if(!(v>=0 && std::isfinite(v)))throw std::invalid_argument("Negative cross section");
                if(multiplicity[j]==2)ion[i]+=v;
                loss[i]+=v;
                if(multiplicity[j]==0){
                    attachment[i]+=v;
                    physical_cost[i]+=e*v;
                    continue;
                }
                physical_cost[i]+=thresholds[j]*v;
                double x=location((e-thresholds[j])/multiplicity[j]);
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
        // Sparse vibrational pairs use the very same integrated row units.
        for(auto [high,low,down,up]:pairs){
            require(low>=0 && high>low && high<n && down>=0 && up>=0 &&
                    std::isfinite(down+up),"Invalid reversible pair");
            auto add=[&](int src,int dest,double xs){
                if(!xs)return;
                double v=energy(src)*volume(src)*xs;
                loss[src]+=v;physical_cost[src]+=(energy(src)-energy(dest))*v;
                gain[src].emplace_back(dest,v);
                if(dest>src)last_up=std::max(last_up,dest);
            };
            add(high,low,down);add(low,high,up);
        }
        require(last_up<=3500,"Reversible part of energy grid exceeds memory budget");
    }
    Vec reversible_solve(double td) const;
    Vec solve(double townsend) const {
        require(townsend>0,"E/N (RMS Td) must be positive");
        if(signed_growth)return signed_solution(townsend);
        if(last_up)return reversible_solve(townsend);
        const double gamma=std::sqrt(2*q/me);
        Vec left(n),right(n),F(n),incoming(n),root(n);
        double lambda=0,lower=0,upper=0;
        for(int i=0;i<n;++i){
            root[i]=root_weight(i);
            upper=std::max(upper,ion[i]/root[i]);
        }
        double f_lower=0, f_upper=0;
        for(int iter=0;iter<100;++iter){
            // Temporal growth also relaxes the anisotropic part, so that
            // sigma_tilde = sigma_m + (nu_ion/N)/(gamma sqrt(energy)).
            for(int i=1;i<n;++i){
                double e=face(i), mt=.5*(momentum[i]+momentum[i-1])+lambda/std::sqrt(e);
                double drift=e*e*(elastic[i-1]+elastic[i]);
                double ac=1./(1+sq(omega_n/(gamma*std::sqrt(e)*mt)));
                double diff=drift*temperature+sq(townsend*1e-21)*e*ac/(3*mt);
                left[i]=diff/span(i)*bernoulli(span(i)*drift/diff)+rot_left[i];
                right[i]=left[i]+drift+rot_drift[i];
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
                require(F[0]>0 && F.back()*std::sqrt(face(n))*du<1e-5,"Boltzmann energy interval insufficient");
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
        std::vector<std::exception_ptr> errors(td.size());
        #pragma omp parallel for schedule(dynamic) if(td.size()>2)
        for(int i=0;i<(int)td.size();++i){
            try{out[i]=solve(td[i]);}
            catch(...){errors[i]=std::current_exception();}
        }
        for(auto& error:errors)if(error)std::rethrow_exception(error);
        return out;
    }
};
} // namespace ef
#include "reversible.hpp"
