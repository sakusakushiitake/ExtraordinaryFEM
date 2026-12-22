#pragma once
#include "mesh.hpp"
#include <memory>

namespace ef {
// Compressed lower triangle. Off diagonal contributions can be entered in
// either order. LDL^T below deliberately does NOT conjugate complex entries.
struct FrontPlan;
Int nd_order(const std::vector<Point>&,const std::vector<std::pair<int,int>>&);
inline bool use_nd(const Values& opts,int sites,int threshold=12000){
    return get(opts,"ordering_nd")>0 || (get(opts,"ordering_auto") && sites>=threshold);
}
template<class T> class Sym;
void frontal_factor(Sym<C>&);
void frontal_factor(Sym<double>&);
struct Pattern {
    std::shared_ptr<const FrontPlan> front;
    bool nd=false,parallel=false,arena_fallback=false;
    size_t arena_required=0,extra_budget=256u<<20,reserved_bytes=0;
    int front_workers(size_t bytes)const;
    double updates=0.;
    int max_front=0;
    void plan_front(bool grouped);
    Values info(size_t bytes=sizeof(C))const;
    int n;
    Int p, row, perm, inv, parent, start, index;
    // Per pivot, store the earlier columns that touch this pivot and
    // the location of its entry in the corresponding factor column.
    struct Reach { int column,slot; };
    struct Dependencies {
        Int begin;
        std::vector<Reach> reach;
        explicit Dependencies(const Pattern&);
    };
    std::shared_ptr<const Dependencies> deps;
    std::shared_ptr<const Dependencies> dependencies()const{
        return deps?deps:std::make_shared<const Dependencies>(*this);
    }
    Int addr; // indices of upper triangular entries (original node order)
    explicit Pattern(int n,const std::vector<std::pair<int,int>> &edges,const Int& order={},bool nd=false,bool parallel=false);
    bool modal=false;
    explicit Pattern(const Mesh &m,bool modal=false,int pressure_fields=0,const Values& options={});
    int at(int i,int j) const {
        if(i>j)std::swap(i,j);
        const auto a=addr.begin()+addr[j], b=addr.begin()+addr[j+1];
        auto it=std::lower_bound(a,b,i);
        if(it==b || *it!=i) throw std::logic_error("Invalid matrix pattern");
        return (int)(it-addr.begin())-(n+1);
    }
};
template<class T> class Sym {
public:
    const Pattern &s;
    std::vector<T> a, d, l;
    double factor_seconds=0.;
    Sym(const Pattern& p):s(p),a(p.addr.size()-p.n-1),d(p.n),l(p.start.back()){}
    T& operator()(int i,int j) {return a[s.at(i,j)];}
    void clear(){std::fill(a.begin(),a.end(),T{});}
    void factor(){
        if(s.front){frontal_factor(*this);return;}
        auto &p=s.p; auto &start=s.start;
        int n=s.n;
        std::vector<T> y(n);
        for(int k=0;k<n;++k) {
            for(int j=p[k];j<p[k+1];++j)y[s.row[j]]+=a[s.index[j]];
            T pivot=y[k];y[k]=T{};
            for(int f=s.deps->begin[k];f<s.deps->begin[k+1];++f){
                const auto [i,end]=s.deps->reach[f];
                T yi=y[i]; y[i]=T{};
                for(int j=start[i];j<end;++j) y[s.index[p.back()+j]]-=l[j]*yi;
                l[end]=yi/d[i];
                pivot-=l[end]*yi;
            }
            if(!(std::abs(pivot)>1e-100) || !std::isfinite(std::abs(pivot)))
                throw std::runtime_error("Singular FEM system: check constraints, disconnected regions and excitation.");
            d[k]=pivot;
        }
    }
    std::vector<T> solve(const std::vector<T>& b) const {
        int n=s.n; std::vector<T> x(n),u(n);
        int base=s.p.back();
        for(int i=0;i<n;++i)x[i]=b[s.perm[i]];
        for(int i=0;i<n;++i)
            for(int j=s.start[i];j<s.start[i+1];++j)x[s.index[base+j]]-=l[j]*x[i];
        for(int i=0;i<n;++i)x[i]/=d[i];
        for(int i=n-1;i>=0;--i){
            for(int j=s.start[i];j<s.start[i+1];++j)x[i]-=l[j]*x[s.index[base+j]];
            u[s.perm[i]]=x[i];
        }
        return u;
    }
    std::vector<T> apply(const std::vector<T>& u)const {
        int n=s.n;std::vector<T> r(n);
        for(int j=0,k=0;j<n;++j)for(int e=s.addr[j];e<s.addr[j+1];++e,++k){
            int i=s.addr[e];
            r[i]+=a[k]*u[j];if(i!=j)r[j]+=a[k]*u[i];
        }
        return r;
    }
    void dirichlet(const Int &fixed, const std::vector<T> &u, std::vector<T> &rhs) {
        for(int j=0,k=0;j<s.n;++j)for(int e=s.addr[j];e<s.addr[j+1];++e,++k){
            int i=s.addr[e];if(!fixed[i] && !fixed[j])continue;
            if(i!=j){
                if(!fixed[i])rhs[i]-=a[k]*u[j];
                if(!fixed[j])rhs[j]-=a[k]*u[i];
                a[k]=0;
            }else{a[k]=1;rhs[i]=u[i];}
        }
    }
};
Vec amg_solve(const Sym<double> &a,const Vec& b, double tol, Values& report);
} // namespace ef
