#pragma once
#include "numerics.hpp"
#include <Eigen/Core>
#include <Eigen/LU>
#include <atomic>
#include <exception>
#include <omp.h>

namespace ef {
// Nonsymmetric block LDU on the undirected gas-node graph. Entries in a
// diagonal block can pivot against each other. Across nodes the AMD order
// and symbolic fill are reused by all Newton steps.
template<int N> struct Blocks {
    using M=Eigen::Matrix<double,N,N>;
    using V=Eigen::Matrix<double,N,1>;
    using Vector=std::vector<V>;
    const Pattern& s;
    std::shared_ptr<const Pattern::Dependencies> tree;
    // The pattern includes a diagonal slot per node, but the diagonal is
    // already stored separately. Compress those holes in both edge arrays.
    struct EdgeBlocks {
        const Int& slots;
        std::vector<M> entries;
        EdgeBlocks(const Int& map,int count):slots(map),entries(count){}
        M& operator[](int k){return entries[slots[k]];}
        const M& operator[](int k)const{return entries[slots[k]];}
    };
    template<class T> struct Factors {
        std::vector<Eigen::Matrix<T,N,N>> L,U;
        void release(){Factors().exchange(*this);}
        void exchange(Factors& other){L.swap(other.L);U.swap(other.U);}
        size_t bytes()const{return (L.size()+U.size())*N*N*sizeof(T);}
    };
    Int slots;
    // The transpose adjacency lets each thread gather one complete row.
    // Keep column order identical to the original triangular scatter.
    struct Upper {int col,slot;};
    Int upper_begin;
    std::vector<Upper> upper;
    std::vector<M> diagonal,inverse;
    std::vector<std::vector<M>> scratch_x,scratch_y;
    EdgeBlocks below,above;
    Factors<double> full;
    Factors<float> reduced;
    size_t bytes()const{return full.bytes()+reduced.bytes()+inverse.size()*sizeof(M);}
    Vector b;
    // Split the elimination forest at large subtrees. Each leaf group writes
    // only its own descendants; edges into the separator are deferred and
    // replayed in source-column order. parent indices increase monotonically.
    Int separator,cut,updates;
    std::vector<Int> leaves;
    bool split=false;
    Int dag_child_count,dag_leaves;
    bool dag_planned=false;
    void plan_dag(){
        if(dag_planned)return;
        dag_planned=true;
        dag_child_count.assign(s.n,0);
        for(int i=0;i<s.n;++i)if(s.parent[i]>=0)++dag_child_count[s.parent[i]];
        Vec work(s.n,1.);
        if(tree){
            for(int k=0;k<s.n;++k){
                double w=1.;
                for(int f=tree->begin[k];f<tree->begin[k+1];++f){
                    const auto [i,end]=tree->reach[f];
                    w+=2.*(end-s.start[i])+3.;
                }
                work[k]=w;
            }
        }
        Vec chain=work;
        for(int k=s.n-1;k>=0;--k)if(s.parent[k]>=0)chain[k]+=chain[s.parent[k]];
        dag_leaves.clear();
        for(int k=0;k<s.n;++k)if(dag_child_count[k]==0)dag_leaves.push_back(k);
        std::sort(dag_leaves.begin(),dag_leaves.end(),
                  [&](int a,int b){return chain[a]!=chain[b]?chain[a]>chain[b]:a<b;});
    }
    void plan_solve(){
        if(split || s.n<1024)return;
        split=true;
        Int size(s.n,1),group(s.n,-1);
        for(int i=0;i<s.n;++i)if(s.parent[i]>=0)size[s.parent[i]]+=size[i];
        int cap=std::max(1,s.n/std::max(6,std::min(24,2*omp_get_max_threads())));
        for(int i=s.n-1;i>=0;--i){
            int parent=s.parent[i];
            if(size[i]>cap){separator.push_back(i);continue;}
            if(parent<0 || group[parent]<0){
                group[i]=(int)leaves.size();
                leaves.emplace_back();
            }else group[i]=group[parent];
            leaves[group[i]].push_back(i);
        }
        // Many AMD roots are singleton leaves. Pack them into coarse jobs
        // so scheduling costs do not dominate the two triangular sweeps.
        std::vector<Int> jobs;
        for(auto& leaf:leaves){
            if(jobs.empty() || jobs.back().size()+leaf.size()>size_t(cap))jobs.emplace_back();
            jobs.back().insert(jobs.back().end(),leaf.begin(),leaf.end());
        }
        leaves.swap(jobs);
        cut.resize(s.n);
        for(int i=0;i<s.n;++i){
            int j=s.start[i];
            while(j<s.start[i+1] && group[s.index[s.p.back()+j]]>=0)++j;
            cut[i]=j;
            if(j<s.start[i+1])updates.push_back(i);
        }
    }
    Blocks(const Pattern&p):s(p),slots(p.addr.size()-p.n-1),diagonal(s.n),
        below(slots,int(slots.size())-s.n),above(slots,int(slots.size())-s.n),b(s.n){
        for(int j=0,k=0;j<s.n;++j)
            for(int e=s.addr[j];e<s.addr[j+1];++e,++k)
                slots[k]=s.addr[e]==j?-1:k-j;
        {
            upper_begin.resize(s.n+1);
            for(int j=0;j<s.n;++j)
                for(int e=s.addr[j];e<s.addr[j+1];++e)
                    if(s.addr[e]!=j)++upper_begin[s.addr[e]+1];
            std::partial_sum(upper_begin.begin(),upper_begin.end(),upper_begin.begin());
            upper.resize(upper_begin.back());
            Int next=upper_begin;
            for(int j=0;j<s.n;++j)
                for(int e=s.addr[j];e<s.addr[j+1];++e)
                    if(s.addr[e]!=j)upper[next[s.addr[e]]++]={j,e-s.n-1};
        }
    }
    void clear(){
        for(auto &v:diagonal)v.setZero();
        for(auto &v:above.entries)v.setZero();
        for(auto &v:below.entries)v.setZero();
        for(auto &v:b)v.setZero();
    }
    // Only off-node factors are eligible for reduced storage. Pivots,
    // Schur updates, matrix assembly, triangular substitution and the
    // residual of the unmodified Newton system use double throughout.
    bool precision_fallback=false;
    void factor(bool mixed=false){
        precision_fallback=false;
        if(!tree)tree=s.dependencies();
        if constexpr(N>=5 && N<=9)if(!split && s.n>=1024 && !omp_in_parallel() && omp_get_max_threads()>1)plan_solve();
        inverse.resize(s.n);
        if constexpr(N>=5 && N<=9){
            if(mixed){
                full.release();
                if constexpr(N==5){
                    factor_impl(reduced);
                    return;
                }else{
                    try{factor_impl(reduced);return;}
                    catch(const std::runtime_error&){precision_fallback=true;}
                }
            }
        }
        reduced.release();
        factor_impl(full);
    }
    template<class T> void factor_impl(Factors<T>& store){
        auto& [L,U]=store;
        L.resize(s.start.back());U.resize(s.start.back());
        auto factor_col=[&](int k,std::vector<M>& x,std::vector<M>& y){
            for(int e=s.p[k];e<s.p[k+1];++e){
                int i=s.row[e];
                if(i==k)continue;
                int slot=s.index[e];
                bool reversed=s.perm[i]>s.perm[k];
                x[i]=reversed?below[slot]:above[slot];
                y[i]=reversed?above[slot]:below[slot];
            }
            M d=diagonal[s.perm[k]];
            for(int f=tree->begin[k];f<tree->begin[k+1];++f){
                const auto [i,end]=tree->reach[f];
                for(int e=s.start[i];e<end;++e){
                    int j=s.index[s.p.back()+e];
                    x[j].noalias()-=L[e].template cast<double>()*x[i];
                    y[j].noalias()-=y[i]*U[e].template cast<double>();
                }
                M lower=y[i]*inverse[i];
                L[end]=(lower).template cast<T>();
                U[end]=(inverse[i]*x[i]).template cast<T>();
                if constexpr(N>5 && std::is_same_v<T,float>){
                    if(!L[end].allFinite() || !U[end].allFinite())
                        throw std::runtime_error("Nonfinite reduced LDU factor");
                }
                d.noalias()-=lower*x[i];
                x[i].setZero();y[i].setZero();
            }
            inverse[k]=d.partialPivLu().inverse();
            if(!inverse[k].allFinite())throw std::runtime_error("Singular block in the transport Jacobian");
        };
        if constexpr(N>=5 && N<=9){
            if(s.n>=512 && !omp_in_parallel() && omp_get_max_threads()>1){
                plan_dag();
                if(dag_leaves.size()>1){
                    // Deterministic elimination-tree DAG factorization: every
                    // column runs as soon as all its tree children finish, so
                    // intermediate separators execute in parallel with exact
                    // bit-for-bit column dependency order.
                    const size_t scratch_bytes=2*size_t(s.n)*sizeof(M);
                    const int mem_cap=std::max(1,int((512ull<<20)/std::max<size_t>(1,scratch_bytes)));
                    const int nt=std::min({omp_get_max_threads(),(int)dag_leaves.size(),mem_cap});
                    if(nt>1){
                        if((int)scratch_x.size()<nt){
                            scratch_x.resize(nt);scratch_y.resize(nt);
                        }
                        for(int t=0;t<nt;++t){
                            if((int)scratch_x[t].size()!=s.n){
                                scratch_x[t].assign(s.n,M::Zero());
                                scratch_y[t].assign(s.n,M::Zero());
                            }
                        }
                        auto deps=std::make_unique<std::atomic<int>[]>(s.n);
                        for(int i=0;i<s.n;++i)deps[i].store(dag_child_count[i],std::memory_order_relaxed);
                        std::atomic<int> next_leaf{0};
                        std::atomic<bool> failed{false};
                        std::vector<std::exception_ptr> errs(nt);
                        const int nleaves=(int)dag_leaves.size();
                        #pragma omp parallel num_threads(nt)
                        {
                            const int tid=omp_get_thread_num();
                            auto& x=scratch_x[tid];
                            auto& y=scratch_y[tid];
                            try{
                                while(!failed.load(std::memory_order_relaxed)){
                                    int idx=next_leaf.fetch_add(1,std::memory_order_relaxed);
                                    if(idx>=nleaves)break;
                                    int k=dag_leaves[idx];
                                    while(true){
                                        factor_col(k,x,y);
                                        if(failed.load(std::memory_order_relaxed))break;
                                        int p=s.parent[k];
                                        if(p<0 || deps[p].fetch_sub(1,std::memory_order_acq_rel)!=1)break;
                                        k=p;
                                    }
                                }
                            }catch(...){
                                failed.store(true,std::memory_order_relaxed);
                                std::fill(x.begin(),x.end(),M::Zero());
                                std::fill(y.begin(),y.end(),M::Zero());
                                errs[tid]=std::current_exception();
                            }
                        }
                        for(auto& e:errs)if(e)std::rethrow_exception(e);
                        return;
                    }
                }
            }
        }
        if(scratch_x.empty()){scratch_x.resize(1);scratch_y.resize(1);}
        if((int)scratch_x[0].size()!=s.n){
            scratch_x[0].assign(s.n,M::Zero());
            scratch_y[0].assign(s.n,M::Zero());
        }
        auto& x=scratch_x[0];
        auto& y=scratch_y[0];
        try{
            for(int k=0;k<s.n;++k)factor_col(k,x,y);
        }catch(...){
            std::fill(x.begin(),x.end(),M::Zero());
            std::fill(y.begin(),y.end(),M::Zero());
            throw;
        }
    }
    // The original operator and all correction vectors remain FP64.
    Vector checked_solve(const Vector& rhs,bool mixed,double tol,double& defect){
        factor(mixed);
        auto x=solve(rhs);
        for(int step=0;;++step){
            auto r=apply(x);
            double scale=0.,error=0.;
            for(int i=0;i<s.n;++i){
                r[i]=rhs[i]-r[i];
                if(!r[i].allFinite())error=INFINITY;
                error=std::max(error,r[i].cwiseAbs().maxCoeff());
                scale=std::max(scale,rhs[i].cwiseAbs().maxCoeff());
            }
            defect=error/std::max(1.e-100,scale);
            if(defect<=tol)return x;
            if(reduced.L.empty())throw std::runtime_error("FP64 true block residual failed");
            if(step>=3 || !std::isfinite(defect)){
                factor(false);precision_fallback=true;x=solve(rhs);
            }else{
                auto dx=solve(r);
                for(int i=0;i<s.n;++i)x[i]+=dx[i];
            }
        }
    }
    Vector solve(const Vector&rhs)const {
        if constexpr(N>=5 && N<=9)if(!reduced.L.empty())return solve_impl(rhs,reduced);
        return solve_impl(rhs,full);
    }
    template<class T> Vector split_solve(const Vector& rhs,const Factors<T>& store)const{
        Vector y(s.n),out(s.n);
        int base=s.p.back();
        auto forward=[&](int i,int first,int end){
            for(int e=first;e<end;++e)
                y[s.index[base+e]].noalias()-=store.L[e].template cast<double>()*y[i];
        };
        auto backward=[&](int i){
            for(int e=s.start[i];e<s.start[i+1];++e)
                y[i].noalias()-=store.U[e].template cast<double>()*y[s.index[base+e]];
            out[s.perm[i]]=y[i];
        };
        for(int i=0;i<s.n;++i)y[i]=rhs[s.perm[i]];
        #pragma omp parallel
        {
            #pragma omp for schedule(dynamic)
            for(int j=0;j<(int)leaves.size();++j){
                const auto& group=leaves[j];
                for(auto it=group.rbegin();it!=group.rend();++it)
                    forward(*it,s.start[*it],cut[*it]);
            }
            #pragma omp single
            {
                for(int i:updates)forward(i,cut[i],s.start[i+1]);
                for(int i:separator){
                    y[i]=(inverse[i]*y[i]).eval();
                    backward(i);
                }
            }
            #pragma omp for schedule(dynamic)
            for(int j=0;j<(int)leaves.size();++j)
                for(int i:leaves[j]){
                    y[i]=(inverse[i]*y[i]).eval();
                    backward(i);
                }
        }
        return out;
    }
    template<class T> Vector solve_impl(const Vector&rhs,const Factors<T>& store)const {
        if constexpr(N>=5 && N<=9)if(split)return split_solve(rhs,store);
        auto& [L,U]=store;
        Vector y(s.n),out(s.n);
        for(int i=0;i<s.n;++i)y[i]=rhs[s.perm[i]];
        int base=s.p.back();
        for(int i=0;i<s.n;++i){
            for(int e=s.start[i];e<s.start[i+1];++e)y[s.index[base+e]].noalias()-=L[e].template cast<double>()*y[i];
            y[i]=(inverse[i]*y[i]).eval();
        }
        for(int i=s.n-1;i>=0;--i){
            for(int e=s.start[i];e<s.start[i+1];++e)y[i].noalias()-=U[e].template cast<double>()*y[s.index[base+e]];
            out[s.perm[i]]=y[i];
        }
        return out;
    }
    Vector apply(const Vector&x)const {
        Vector f(s.n);
        if constexpr(N>=5 && N<=9){
            #pragma omp parallel for schedule(static) if(s.n>=1024)
            for(int i=0;i<s.n;++i){
                V v=diagonal[i]*x[i];
                for(int e=s.addr[i];e<s.addr[i+1];++e)
                    if(s.addr[e]!=i)v.noalias()+=below[e-s.n-1]*x[s.addr[e]];
                for(int e=upper_begin[i];e<upper_begin[i+1];++e){
                    auto [j,k]=upper[e];
                    v.noalias()+=above[k]*x[j];
                }
                f[i]=v;
            }
            return f;
        }
        for(int i=0;i<s.n;++i)f[i].noalias()=diagonal[i]*x[i];
        for(int j=0,k=0;j<s.n;++j){
            for(int e=s.addr[j];e<s.addr[j+1];++e,++k){
                int i=s.addr[e];
                if(i==j)continue;
                f[i].noalias()+=above[k]*x[j];
                f[j].noalias()+=below[k]*x[i];
            }
        }
        return f;
    }
};
} // namespace ef
