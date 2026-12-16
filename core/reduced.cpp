#include "reduced.hpp"
#include <exception>

namespace ef {
namespace {
std::vector<std::pair<int,int>> adjacency(const Mesh& m){
    std::vector<std::pair<int,int>> edges;
    for(auto& t:m.tri)if(!t.mat){
        for(int j=0;j<3;++j)edges.emplace_back(m.gas[t.v[j]],m.gas[t.v[(j+1)%3]]);
    }
    return edges;
}

C dotc(const CVec& a,const CVec& b){
    C s{};
    for(size_t i=0;i<a.size();++i)s+=std::conj(a[i])*b[i];
    return s;
}
double norm2(const CVec& a){
    double x=0.;
    for(C v:a)x+=std::norm(v);
    return x;
}
void axpy(CVec& a,C k,const CVec& b){
    for(size_t i=0;i<a.size();++i)a[i]+=k*b[i];
}
} // namespace

ReducedPressure::ReducedPressure(const Mesh& m,const std::vector<Pole>& p)
    :poles(p),gas(int(m.node.size()),adjacency(m)),
     mass(gas.addr.size()-gas.n-1),gradient(mass.size()),offset(m.n),
     reference(1./3.,-.01){
    factors.reserve(poles.size());
    for(size_t j=0;j<poles.size();++j)factors.emplace_back(gas);
}

void ReducedPressure::reset(const Values& cfg){
    reference=C(get(cfg,"shift_mass",1./3.),-get(cfg,"shift_loss",.006));
    admittance=get(cfg,"shift_strength",.8);
    fraction=get(cfg,"shift_frequency",.30);
    loss=get(cfg,"shift_diffusion",0.);
    if(admittance || loss)shift.assign(mass.size(),C{});else shift.clear();
    std::fill(mass.begin(),mass.end(),0.);
    std::fill(gradient.begin(),gradient.end(),0.);
}

C ReducedPressure::correction_coefficient(double material){
    C delta(0.,-loss);
    if(admittance && material>0.){
        double y=fraction*std::clamp(material,1.e-3,1.);
        // Secant of the inverse pressure response at a propagating
        // longitudinal wave number. This never enters the physical load.
        for(auto p:poles)delta-=admittance*p.b*p.b*p.t/(1.-p.t*y);
    }
    return delta;
}

void ReducedPressure::add(int i,int j,double M,double K,C delta){
    int k=gas.at(i-offset,j-offset);
    mass[k]+=M;gradient[k]+=K;
    if(!shift.empty())shift[k]+=delta*K;
}

void ReducedPressure::factor(){
    // A diagonal constraint is needed only where the effective gas
    // density vanishes over the entire support of a basis function.
    Int zero;
    for(int j=0;j<gas.n;++j){
        int position=gas.addr[j+1]-gas.n-2;
        if(mass[position]==0.)zero.push_back(position);
    }
    int count=int(poles.size());
    std::vector<std::exception_ptr> errors(count);
    #pragma omp parallel for if(gas.n>4096)
    for(int k=0;k<count;++k){
        try{
            auto& matrix=factors[k];
            for(size_t i=0;i<mass.size();++i)
                matrix.a[i]=mass[i]-poles[k].t*gradient[i];
            for(int j:zero)matrix.a[j]=1.;
            matrix.factor();
        }catch(...){errors[k]=std::current_exception();}
    }
    for(const auto& error:errors)if(error)std::rethrow_exception(error);
}

CVec ReducedPressure::multiply(const CVec& u)const{
    const int n=gas.n;
    CVec y(n);
    for(int j=0,k=0;j<n;++j)for(int e=gas.addr[j];e<gas.addr[j+1];++e,++k){
        int i=gas.addr[e];
        y[i]+=mass[k]*u[j];
        if(i!=j)y[j]+=mass[k]*u[i];
    }
    return y;
}

CVec ReducedPressure::correction(const CVec& v,std::vector<CVec>* solution)const{
    CVec x(v.begin()+offset,v.begin()+offset+gas.n);
    auto mx=multiply(x);
    for(auto& c:x)c*=1.-reference;
    int count=int(poles.size());
    std::vector<CVec> terms(count);
    std::vector<std::exception_ptr> errors(count);
    #pragma omp parallel for if(gas.n>4096)
    for(int j=0;j<count;++j){
        try{
            terms[j]=factors[j].solve(mx);
            for(auto& c:terms[j])c*=poles[j].b;
        }catch(...){errors[j]=std::current_exception();}
    }
    for(const auto& error:errors)if(error)std::rethrow_exception(error);
    for(int k=0;k<count;++k)axpy(x,-poles[k].b,terms[k]);
    if(solution)solution->swap(terms);
    auto y=multiply(x);
    if(!shift.empty())for(int j=0,k=0;j<gas.n;++j)for(int e=gas.addr[j];e<gas.addr[j+1];++e,++k){
        int i=gas.addr[e];
        y[i]-=shift[k]*v[j+offset];if(i!=j)y[j]-=shift[k]*v[i+offset];
    }
    return y;
}

// (A + P^T C P)x = b, where C is a gas-only correction to the
// enthalpy mass. Solve (I + C P A^-1 P^T)y = C P A^-1 b, then recover
// x = A^-1(b - P^T y). Test the true equation after each restart.
CVec ReducedPressure::solve(const Sym<C>& A,const CVec& b,Values& report)const{
    double source=norm2(b);
    if(source==0.)return CVec(b.size()+gas.n*poles.size());
    auto recover=[&](const CVec& y){
        CVec rhs=b;
        for(int i=0;i<gas.n;++i)rhs[offset+i]-=y[i];
        return A.solve(rhs);
    };
    auto image=[&](const CVec& y){
        CVec rhs(b.size());
        std::copy(y.begin(),y.end(),rhs.begin()+offset);
        auto v=correction(A.solve(rhs));
        axpy(v,1.,y);
        return v;
    };
    const int restart=28;
    std::vector<CVec> basis,work;
    CVec y(gas.n),r=correction(A.solve(b));
    const double tol2=std::max(1.e-30*source,std::min(1.e-22*source,1.e-20*norm2(r)));
    for(int it=0;it<=240;){
        double rr=norm2(r);
        if(rr<=tol2 || basis.size()>=restart || it==240){
            auto x=recover(y);
            std::vector<CVec> terms;
            r=correction(x,&terms);
            auto ax=A.apply(x);
            for(int i=0;i<gas.n;++i)ax[i+offset]+=r[i];
            axpy(ax,-1.,b);
            axpy(r,-1.,y);
            double relative=std::sqrt(norm2(ax)/source);
            if(norm2(r)<=4.*tol2 && relative<1.e-7){
                report["linear_residual"]=std::max(report["linear_residual"],relative);
                report["pressure_residual"]=std::max(report["pressure_residual"],relative);
                report["pressure_iterations"]+=it;
                x.reserve(b.size()+gas.n*poles.size());
                for(auto& v:terms)x.insert(x.end(),v.begin(),v.end());
                return x;
            }
            if(it==240 || norm2(r)<=tol2)
                throw std::runtime_error("Pressure Schur solve stalled. Use pressure_solver=direct, or inspect grid and damping.");
            basis.clear();work.clear();
            report["pressure_restart"]+=1.;
        }
        CVec direction=r,element=image(r);
        double before=norm2(element);
        for(int pass=0;pass<2;++pass){
            for(size_t j=0;j<basis.size();++j){
                C c=-dotc(basis[j],element);
                axpy(element,c,basis[j]);axpy(direction,c,work[j]);
            }
            if(pass==0 && norm2(element)>.25*before)break;
        }
        double scale=std::sqrt(norm2(element));
        require(scale>1e-30,"Singular kinetic pressure system");
        for(auto& x:direction)x/=scale;
        for(auto& x:element)x/=scale;
        C c=dotc(element,r);
        axpy(y,c,direction);
        axpy(r,-c,element);
        basis.push_back(std::move(element));work.push_back(std::move(direction));
        ++it;
    }
    throw std::runtime_error("Unconverged pressure correction");
}
} // namespace ef
