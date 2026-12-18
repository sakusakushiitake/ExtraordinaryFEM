#pragma once
#include "reacting_domain.hpp"

namespace ef::properties {
// Low-density Chapman-Enskog, LJ 12-6. M in g/mol, sigma in Angstrom,
// eps/k in K. Neufeld reduced diffusion and viscosity collision integrals.
constexpr double R=8.31446261815324;
constexpr double reference=298.15;
struct Species {
    double M,sigma,epsilon,low,high;
    std::array<double,6> c; // A+B*t+C*t^2+D*t^3+E/t^2+F*t^4, t=T/1000
    std::pair<double,double> heat(double T)const{
        if(!(T>=low && T<=high))throw std::domain_error("Outside heat capacity range");
        auto [a,b,u,d,e,f]=c;
        auto integral=[&](double t){return 1000.*(t*(a+t*(b/2+t*(u/3+t*(d/4+t*f/5))))-e/t);};
        double t=T/1000.,cp=a+t*(b+t*(u+t*(d+t*f)))+e/(t*t);
        if(!(cp>R))throw std::domain_error("Invalid gas heat capacity");
        return {cp,integral(t)-integral(reference/1000.)};
    }
    double viscosity(double T)const{
        double t=T/epsilon,omega=1.16145*std::pow(t,-.14874)+.52487*std::exp(-.7732*t)+
            2.16178*std::exp(-2.43787*t);
        return 2.6693e-6*std::sqrt(M*T)/(sigma*sigma*omega);
    }
};
inline double binary(const Species& a,const Species& b,double T,double p){
    double t=T/std::sqrt(a.epsilon*b.epsilon);
    double omega=1.06036*std::pow(t,-.15610)+.193*std::exp(-.47635*t)
                +1.03587*std::exp(-1.52996*t)+1.76474*std::exp(-3.89411*t);
    return 1.858e-7*(101325./p)*T*std::sqrt(T*(1/a.M+1/b.M))/(sq(.5*(a.sigma+b.sigma))*omega);
}
struct Mixture {
    std::vector<Species> species;
    struct Pair {
        double eps,sigma2,inv_mass,wilke,sqrt_ratio;
    };
    std::vector<Pair> pairs;
    struct Scratch {
        Vec viscosity,D;
        explicit Scratch(size_t n):viscosity(n),D(n*n){}
    };
    explicit Mixture(const Vec& table){
        require(!table.empty() && table.size()%11==0,"Invalid transport data");
        for(size_t i=0;i<table.size();i+=11){
            Species a{table[i],table[i+1],table[i+2],table[i+3],table[i+4],{}};
            require(a.M>0 && a.sigma>0 && a.epsilon>0 && a.low<=reference && a.high>=reference,"Invalid LJ/heat data");
            std::copy_n(table.begin()+i+5,6,a.c.begin());
            species.push_back(a);
        }
        for(auto& a:species)for(auto& b:species)
            pairs.push_back({std::sqrt(a.epsilon*b.epsilon),sq(.5*(a.sigma+b.sigma)),
                1/a.M+1/b.M,std::pow(b.M/a.M,.25),std::sqrt(8.*(1.+a.M/b.M))});
    }
    // Same expressions and summation order as evaluate(). Reuse only
    // symmetric binary coefficients and identical pure-species values.
    void evaluate_cached(double T,double p,const Vec& X,Vec& D,Vec& cp,Vec& h,
                         double& mu,double& lambda,Scratch& work)const{
        const int n=int(species.size());
        if(!(T>0 && p>0 && std::isfinite(T+p)))throw std::invalid_argument("Invalid gas state");
        auto& v=work.viscosity;auto& table=work.D;
        double M=0.;
        for(int i=0;i<n;++i){
            const auto& a=species[i];
            M+=X[i]*a.M;
            v[i]=a.viscosity(T);
            auto [C,H]=a.heat(T);
            cp[i]=C*1.e3/a.M;h[i]=H*1.e3/a.M;
            for(int j=0;j<i;++j){
                const auto& b=pairs[n*i+j];
                double t=T/b.eps;
                double omega=1.06036*std::pow(t,-.15610)+.193*std::exp(-.47635*t)+
                    1.03587*std::exp(-1.52996*t)+1.76474*std::exp(-3.89411*t);
                table[n*i+j]=table[n*j+i]=1.858e-7*(101325./p)*T*std::sqrt(T*b.inv_mass)/(b.sigma2*omega);
            }
        }
        mu=lambda=0.;
        for(int i=0;i<n;++i){
            double d=0.,others=0.,den=0.;
            for(int j=0;j<n;++j)if(X[j]>0){
                if(i!=j){d+=X[j]/table[n*i+j];others+=X[j]*species[j].M;}
                const auto& b=pairs[n*i+j];
                den+=X[j]*sq(1.+std::sqrt(v[i]/v[j])*b.wilke)/b.sqrt_ratio;
            }
            D[i]=d>0.?others/(M*d):binary(species[i],species[i],T,p);
            if(X[i]>0.){
                double share=X[i]*v[i]/den;
                mu+=share;
                lambda+=share*(cp[i]+1.25*R*1000/species[i].M);
            }
        }
    }
    // X and Y are normalized only over neutrals. Cp [J/kg/K], h [J/kg].
    void evaluate(double T,double p,const Vec& X,Vec& D,Vec& cp,Vec& h,double& mu,double& lambda)const{
        const int n=int(species.size());
        if(!(T>0 && p>0 && std::isfinite(T+p)))throw std::invalid_argument("Invalid gas state");
        double M=0.;
        for(int i=0;i<n;++i)M+=X[i]*species[i].M;
        mu=lambda=0.;
        for(int i=0;i<n;++i){
            const auto& a=species[i];
            double d=0.,others=0.;
            for(int j=0;j<n;++j)if(j!=i && X[j]>0){
                d+=X[j]/binary(a,species[j],T,p);others+=X[j]*species[j].M;
            }
            D[i]=d>0.?others/(M*d):binary(a,a,T,p);
            auto [C,H]=a.heat(T);
            cp[i]=C*1.e3/a.M;h[i]=H*1.e3/a.M;
        }
        // Wassiljewa-Mason-Saxena with Wilke mixing function.
        for(int i=0;i<n;++i)if(X[i]>0){
            const auto& a=species[i];
            double v=a.viscosity(T),den=0.;
            for(int j=0;j<n;++j)if(X[j]>0){
                auto& b=species[j];
                den+=X[j]*sq(1.+std::sqrt(v/b.viscosity(T))*std::pow(b.M/a.M,.25))/
                     std::sqrt(8.*(1.+a.M/b.M));
            }
            double share=X[i]*v/den;
            mu+=share;
            lambda+=share*(cp[i]+1.25*R*1000/a.M); // Eucken estimate
        }
    }
};

// Isobaric Maxwell-Stefan fluxes on an oriented face. Unknowns are
// molar flows, never velocities divided by mole fractions. Replace the
// most abundant species' redundant row by the zero diffusive mass sum.
// M kg/mol, D m²/s, weight A/d, c mol/m³, imposed flows kg/s.
// Directional derivative is with respect to both trace compositions
// and net mass flow, holding c and the binary coefficients fixed.
struct MaxwellStefan {
    static constexpr int capacity=9;
    using Row=std::array<double,capacity>;
    using Square=std::array<Row,capacity>;
    int n;
    Row mass{},total{},jvp{},diff{};
    Square inv{};
    explicit MaxwellStefan(int count):n(count){
        if(n<2 || n>capacity)throw std::invalid_argument("Expected 2..9 species");
    }
    void configure(const Mixture& gas,double T,double pressure){
        for(int i=0;i<n;++i){
            mass[i]=gas.species[i].M*.001;
            for(int j=0;j<i;++j)
                inv[i][j]=inv[j][i]=1./binary(gas.species[i],gas.species[j],T,pressure);
        }
    }
    void apply(const Vec& l,const Vec& r,double c_weight,double flow,double charged,
               const Vec* dl=nullptr,const Vec* dr=nullptr,double dflow=0.){
        Row x{},dx{},rhs{},tangent{};
        Square A{},dA{};
        int pivot=0;
        double M=0.,dm=0.;
        for(int i=0;i<n;++i){
            x[i]=.5*(l[i]+r[i]);M+=mass[i]*x[i];
            rhs[i]=c_weight*(l[i]-r[i]);
            if(x[i]>x[pivot])pivot=i;
            if(dl){
                dx[i]=.5*((*dl)[i]+(*dr)[i]);
                dm+=mass[i]*dx[i];tangent[i]=c_weight*((*dl)[i]-(*dr)[i]);
            }
        }
        auto build=[&](Square& B,const Row& y){
            for(int i=0;i<n;++i)if(i!=pivot)
                for(int j=0;j<n;++j)if(j!=i){
                    B[i][i]+=y[j]*inv[i][j];
                    B[i][j]=-y[i]*inv[i][j];
                }
        };
        build(A,x);
        if(dl)build(dA,dx);
        rhs[pivot]=tangent[pivot]=0.;
        for(int j=0;j<n;++j)A[pivot][j]=mass[j]/M;
        std::array<int,capacity> swaps;
        for(int k=0;k<n;++k){
            int p=k;
            for(int i=k+1;i<n;++i)if(std::abs(A[i][k])>std::abs(A[p][k]))p=i;
            swaps[k]=p;
            if(p!=k)std::swap(A[p],A[k]);
            if(!(std::abs(A[k][k])>0.))throw std::domain_error("Singular Maxwell-Stefan face");
            for(int i=k+1;i<n;++i){
                A[i][k]/=A[k][k];
                for(int j=k+1;j<n;++j)A[i][j]-=A[i][k]*A[k][j];
            }
        }
        auto solve=[&](Row& b){
            for(int k=0;k<n;++k)if(swaps[k]!=k)std::swap(b[k],b[swaps[k]]);
            for(int i=0;i<n;++i)for(int j=0;j<i;++j)b[i]-=A[i][j]*b[j];
            for(int i=n-1;i>=0;--i){
                for(int j=i+1;j<n;++j)b[i]-=A[i][j]*b[j];
                b[i]/=A[i][i];
            }
        };
        solve(rhs);
        if(dl){
            for(int i=0;i<n;++i)for(int j=0;j<n;++j)tangent[i]-=dA[i][j]*rhs[j];
            solve(tangent);
        }
        double sum=0.,ds=0.;
        for(int i=0;i<n;++i){
            double Y=mass[i]*x[i]/M;
            diff[i]=mass[i]*rhs[i]-charged*Y;
            total[i]=mass[i]*rhs[i]+(flow-charged)*Y;
            if(!std::isfinite(total[i]))throw std::domain_error("Nonfinite MS flow");
            sum+=total[i];
            if(dl){
                jvp[i]=mass[i]*tangent[i]+dflow*Y+(flow-charged)*(mass[i]*dx[i]-Y*dm)/M;
                ds+=jvp[i];
            }
        }
        total[pivot]+=flow-charged-sum;
        if(dl)jvp[pivot]+=dflow-ds;
    }
};

struct Face {
    Vec raw,total,adv,h,mid,diff;
    double imbalance=0;
    explicit Face(int n):raw(n),total(n),adv(n),h(n),mid(n),diff(n){}
    // a_i = rho*D'_i*A/dx. X_i=Y_i*Mbar/M_i, hence the logarithmic
    // mean-mass drift. Freeze species mobilities at a nonlinear boundary.
    void apply(const Vec& l,const Vec& r,const Vec& a,double wind,double charged,double log_mass){
        double drift=wind-charged;
        imbalance=0.;
        for(size_t k=0;k<a.size();++k){
            adv[k]=drift+a[k]*log_mass;
            h[k]=a[k]*bernoulli(std::abs(adv[k])/a[k])+.5*std::abs(adv[k]);
            mid[k]=.5*(l[k]+r[k]);
            raw[k]=h[k]*(l[k]-r[k])+a[k]*log_mass*mid[k];
        }
        // Separate the barycentric part algebraically before summation.
        // log_mass=0 recovers the original mass-gradient SG projection.
        imbalance=chem::project_mass(mid,raw,wind,charged,diff,total)-charged;
    }
    // Rank-one mass projection; dlog is the directional variation of
    // log(Mbar_L/Mbar_R), da includes harmonic coefficient variation.
    Vec jvp(const Vec& l,const Vec& r,const Vec& a,const Vec& dl,const Vec& dr,
            const Vec& da,double log_mass,double dlog,double dflow)const{
        Vec df(a.size());
        double sum=-dflow;
        for(size_t k=0;k<a.size();++k){
            double x=adv[k]/a[k],z=std::abs(x),b=bernoulli(z);
            double slope=z<1.e-3?-.5+z*(1./6.-z*z/180.):b*((1.-b)/z-1.);
            double dv=dflow+da[k]*log_mass+a[k]*dlog;
            double dh=h[k]/a[k]*da[k]+(x<0?-1.:1.)*(slope+.5)*(dv-x*da[k]);
            df[k]=h[k]*(dl[k]-dr[k])+dh*(l[k]-r[k])+.5*(dv*(l[k]+r[k])+adv[k]*(dl[k]+dr[k]));
            sum+=df[k];
        }
        for(size_t k=0;k<a.size();++k)df[k]-=.5*((l[k]+r[k])*sum+(dl[k]+dr[k])*imbalance);
        return df;
    }
};
} // namespace ef::properties
