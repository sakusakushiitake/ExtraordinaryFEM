#pragma once
#include "numerics.hpp"
#include "timing.hpp"

namespace ef {
// AMGCL is isolated in amg.cpp. Rows of the supplied matrix are sorted CSR.
struct PotentialAMG {
    virtual ~PotentialAMG()=default;
    virtual void apply(const Vec&,Vec&)const=0;
};
std::shared_ptr<PotentialAMG> potential_amg(int n,const Int&,const Int&,const Vec&,Values&);

// Right flexible GMRES. Each basis vector and its actual preconditioned
// image are retained separately. Stop only on the original FP64 equations.
template<class Vector,class Apply,class Precondition,class Dot,class Check>
bool flexible_gmres(const Vector& rhs,Vector& x,Apply apply,Precondition precondition,
                    Dot dot,Check check,int restart,int cycles,Values& stats){
    Vector r=rhs;
    x.assign(rhs.size(),Vector::value_type::Zero());
    const int m=restart;
    for(int cycle=0;cycle<cycles;++cycle){
        double beta=std::sqrt(dot(r,r));
        if(!(beta>0 && std::isfinite(beta)))return false;
        std::vector<Vector> v,z;
        v.reserve(m+1);z.reserve(m);
        v.push_back(r);
        for(auto& a:v.back())a/=beta;
        Vec H((m+1)*m),c(m),s(m),g(m+1);
        g[0]=beta;
        for(int j=0;j<m;++j){
            ++stats["schur_iterations"];
            z.push_back(precondition(v[j]));
            auto w=apply(z.back());
            for(int i=0;i<=j;++i){
                double a=dot(w,v[i]);
                H[i*m+j]=a;
                for(size_t k=0;k<w.size();++k)w[k]-=a*v[i][k];
            }
            double h=std::sqrt(dot(w,w));
            H[(j+1)*m+j]=h;
            for(int i=0;i<j;++i){
                auto& a=H[i*m+j];auto& b=H[(i+1)*m+j];
                double t=c[i]*a+s[i]*b;
                b=c[i]*b-s[i]*a;a=t;
            }
            double d=std::hypot(H[j*m+j],h);
            if(!(d>0 && std::isfinite(d)))return false;
            c[j]=H[j*m+j]/d;s[j]=h/d;H[j*m+j]=d;
            g[j+1]=-s[j]*g[j];g[j]*=c[j];
            if(j==m-1 || h==0. || j%4==3 || std::abs(g[j+1])<.001*beta){
                Vec y=g;
                for(int i=j;i>=0;--i){
                    for(int k=i+1;k<=j;++k)y[i]-=H[i*m+k]*y[k];
                    y[i]/=H[i*m+i];
                }
                auto trial=x;
                for(int i=0;i<=j;++i)
                    for(size_t k=0;k<x.size();++k)trial[k]+=y[i]*z[i][k];
                r=apply(trial);
                for(size_t k=0;k<x.size();++k)r[k]=rhs[k]-r[k];
                if(check(r)){x.swap(trial);return true;}
                if(h==0.)return false;
                if(j==m-1){x.swap(trial);break;}
            }
            for(auto& a:w)a/=h;
            v.push_back(std::move(w));
        }
    }
    return false;
}

// The adapter supplies [potential, electron, heavy species...] and equations
// [Gauss, current, heavy balances...]. All transport signs and reaction
// couplings come from the assembled Jacobian, including signed species fluxes.
template<class System> struct ChargeSchur {
    using V=typename System::V;
    using M=typename System::M;
    using Vector=typename System::Vector;
    // Remaining columns are all densities, with charge signs already in
    // the Gauss and current rows. No assumptions about the number of ions.
    static constexpr int field=0,current=1;
    const System& A;
    const int n;
    std::shared_ptr<PotentialAMG> hierarchy;
    std::vector<M> local;
    std::vector<V> restrict_row;
    explicit ChargeSchur(const System& a):A(a),n(a.s.n){}

    template<class F> void neighbors(int i,F visit)const{
        for(int e=A.s.addr[i];e<A.s.addr[i+1];++e){
            int j=A.s.addr[e];
            if(j!=i)visit(j,A.below[e-A.s.n-1]);
        }
        for(int e=A.upper_begin[i];e<A.upper_begin[i+1];++e){
            auto [j,k]=A.upper[e];visit(j,A.above[k]);
        }
    }
    void setup(Values& stats){
        // Lump the density response into a positive edge conductivity.
        // diag(S) ~ K_ii - L_ii H_ii^{-1} B_ii. Retain the original
        // constant-potential nullspace and its one gauge penalty.
        Vec scale(n);
        for(int i=0;i<n;++i){
            double k=A.diagonal[i](current,field);
            double s=restrict_row[i].dot(A.diagonal[i].col(field));
            if(!(k>0. && s>0. && std::isfinite(s)))throw std::runtime_error("Nonpositive Schur diagonal");
            scale[i]=s/k;
        }
        Int ptr(n+1),col;Vec val;
        for(int i=0;i<n;++i){
            int diagonal=-1;
            double a=A.diagonal[i](current,field);
            auto diag=[&]{diagonal=int(col.size());col.push_back(i);val.push_back(0.);};
            neighbors(i,[&](int j,const M& block){
                if(diagonal<0 && j>i)diag();
                double e=block(current,field);
                if(e!=0.){
                    double entry=e*(2.*scale[i]*scale[j]/(scale[i]+scale[j]));
                    a+=e-entry;
                    col.push_back(j);val.push_back(entry);
                }
            });
            if(diagonal<0)diag();
            val[diagonal]=a;
            ptr[i+1]=(int)col.size();
        }
        hierarchy=potential_amg(n,ptr,col,val,stats);
    }
    void update_local(){
        local.resize(n);restrict_row.resize(n);
        for(int i=0;i<n;++i){
            // Eliminate density increments at fixed potential from the
            // current residual. Replace only the current equation by dphi=0.
            M fixed=A.diagonal[i];
            fixed.row(current).setZero();fixed(current,field)=1.;
            auto inv=fixed.partialPivLu().inverse().eval();
            restrict_row[i]=V::Unit(current)-inv.transpose()*A.diagonal[i].row(current).transpose();
            restrict_row[i][current]=1.;
            local[i]=A.diagonal[i].partialPivLu().inverse();
            if(!local[i].allFinite() || !restrict_row[i].allFinite())
                throw std::runtime_error("Singular local transport block");
        }
    }
    Vector apply(const Vector& b)const{
        // Pre/post block Gauss-Seidel damps short waves and local chemistry.
        Vector x(n,V::Zero());
        auto smooth=[&](int i){
            V r=b[i];
            neighbors(i,[&](int j,const M& block){r.noalias()-=block*x[j];});
            x[i].noalias()=local[i]*r;
        };
        for(int i=0;i<n;++i)smooth(i);
        auto ax=A.apply(x);
        Vec rhs(n),potential(n);
        for(int i=0;i<n;++i)rhs[i]=restrict_row[i].dot(b[i]-ax[i]);
        hierarchy->apply(rhs,potential);
        for(int i=0;i<n;++i)x[i][field]+=potential[i];
        for(int i=n-1;i>=0;--i)smooth(i);
        // Density smoothing perturbs the electron current. Project that
        // defect again through the same gauged conductivity hierarchy.
        ax=A.apply(x);
        for(int i=0;i<n;++i)rhs[i]=b[i][current]-ax[i][current];
        hierarchy->apply(rhs,potential);
        for(int i=0;i<n;++i)x[i][field]+=potential[i];
        return x;
    }
};
}
