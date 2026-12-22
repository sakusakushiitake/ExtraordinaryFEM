#include "numerics.hpp"
#include <Eigen/Core>
#include <cstdlib>
#include <cstring>
#include <omp.h>

namespace ef {
// The numeric factor is still in the original compressed-column layout.
// Fundamental supernodes are adjacent columns with identical trailing
// structures. Assemble only their active frontal matrices. Pending Schur
// updates live in one pre-sized arena and are discarded after their parent
// reads them. For complex TM matrices all products use transpose, never
// conjugate transpose.
struct FrontPlan {
    struct Panel{
        int start,count,height,entries=0,children=0,inject=0;
        size_t read=0,write=0;
    };
    struct Scatter{int src,dst;};
    std::vector<Panel> panel;
    std::vector<Scatter> scatter;
    Int child,inject,order;
    struct Job {int first,last;size_t origin,offset,length;};
    std::vector<Job> jobs;
    size_t arena=0,stride=0,storage=0;
    int maximum=0;
    double work=0,average=0;
    explicit FrontPlan(const Pattern& p){
        const int n=p.n,base=p.p.back();
        Int id(n);
        for(int i=0;i<n;){
            int j=i+1,h=p.start[j]-p.start[i]+1;
            while(j<n && p.parent[j-1]==j && p.start[j+1]-p.start[j]==h-(j-i)-1)++j;
            maximum=std::max(maximum,h);
            if(h>8192)throw std::length_error("Frontal work array too large");
            std::fill(id.begin()+i,id.begin()+j,(int)panel.size());
            panel.push_back({i,j-i,h});
            i=j;
        }
        int blocks=(int)panel.size();
        average=double(n)/blocks;
        panel.push_back({n,0,0});
        Int parent(blocks,-1);
        for(int j=0;j<n;++j){
            for(int z=p.p[j];z<p.p[j+1];++z)++panel[id[p.row[z]]+1].entries;
            double a=p.start[j+1]-p.start[j];
            work+=a*(a+1)/2;
        }
        for(int k=0;k<blocks;++k){
            auto& b=panel[k];
            int last=b.start+b.count-1,u=p.parent[last];
            if(u>=0){
                parent[k]=id[u];
                ++panel[id[u]+1].children;
            }
            panel[k+1].inject=panel[k].inject+b.height-b.count;
            panel[k+1].entries+=b.entries;
        }
        for(int k=0;k<blocks;++k)panel[k+1].children+=panel[k].children;
        Int next(blocks);
        for(int k=0;k<blocks;++k)next[k]=panel[k].children;
        child.resize(panel.back().children);
        for(int k=0;k<blocks;++k){
            if(parent[k]>=0)child[next[parent[k]]++]=k;
            else order.push_back(k);
        }
        // Depth first, children before parent. All children's packed lower
        // triangles will be adjacent at the top of the arena stack.
        Int stack=std::move(order);
        order.reserve(blocks);
        while(stack.size()){
            int k=stack.back();stack.pop_back();order.push_back(k);
            for(int v=panel[k].children;v<panel[k+1].children;++v)stack.push_back(child[v]);
        }
        std::reverse(order.begin(),order.end());
        auto local=[&](int k,int j){
            auto& b=panel[k];
            if(j<b.start+b.count)return j-b.start;
            auto first=p.index.begin()+base+p.start[b.start+b.count-1];
            auto last=first+b.height-b.count;
            auto it=std::lower_bound(first,last,j);
            if(it==last || *it!=j)throw std::logic_error("Invalid elimination tree reach");
            return b.count+int(it-first);
        };
        size_t live=0;
        inject.resize(panel.back().inject);
        for(int k:order){
            auto& b=panel[k];
            b.read=live;
            arena=std::max(arena,live+size_t(b.height)*b.height);
            for(int e=b.children;e<panel[k+1].children;++e){
                int id=child[e];
                auto& c=panel[id];
                int tail=c.height-c.count;
                live-=size_t(tail)*(tail+1)/2;
                for(int i=0;i<tail;++i){
                    int idx=p.index[base+p.start[c.start+c.count-1]+i];
                    inject[c.inject+i]=local(k,idx);
                }
            }
            b.write=live;
            int tail=b.height-b.count;
            live+=size_t(tail)*(tail+1)/2;
        }
        require(live==0 && order.size()==size_t(blocks),"Invalid frontal execution plan");
        if(p.parallel){
            // A DFS subtree is contiguous in order. Give each worker a
            // private stack with the same alignment modulo 64 bytes as the
            // serial stack. Save just the root update until the serial join.
            Vec cost(blocks);
            Int count(blocks,1);
            for(int k:order){
                auto& b=panel[k];
                cost[k]+=double(b.count)*b.height*b.height;
                if(parent[k]>=0){
                    cost[parent[k]]+=cost[k];
                    count[parent[k]]+=count[k];
                }
            }
            double target=std::max(1.e5,work/16.);
            for(int end=0;end<blocks;++end){
                int k=order[end];
                if(cost[k]<1.e4 || cost[k]>target || (parent[k]>=0 && cost[parent[k]]<=target))continue;
                int first=end-count[k]+1;
                size_t origin=panel[order[first]].read & ~size_t(7);
                for(int i=first;i<=end;++i){
                    auto& item=panel[order[i]];
                    stride=std::max(stride,item.read+size_t(item.height)*item.height-origin);
                }
                int tail=panel[k].height-panel[k].count;
                size_t length=size_t(tail)*(tail+1)/2;
                jobs.push_back({first,end,origin,storage,length});
                storage+=length;
            }
            stride=(stride+7)&~size_t(7);
            storage=(storage+7)&~size_t(7);
        }
        scatter.resize(base);
        for(int k=0;k<blocks;++k)next[k]=panel[k].entries;
        for(int j=0;j<n;++j)for(int z=p.p[j];z<p.p[j+1];++z){
            int i=p.row[z],k=id[i];auto& b=panel[k];
            scatter[next[k]++]={p.index[z],local(k,j)+b.height*(i-b.start)};
        }
    }
};

// Shared symbolic plan: budget conservatively for complex FP64 even
// when a particular transport operator is real.
constexpr size_t front_budget=1024u<<20;
void Pattern::plan_front(bool grouped){
    for(int j=0;j<n;++j){
        int m=start[j+1]-start[j];
        updates+=double(m)*(m+1)/2.;
        max_front=std::max(max_front,m+1);
    }
    const char* opt=std::getenv("EFEM_FACTOR");
    const std::string mode=opt?opt:"auto";
    if(mode!="front"){
        if(mode!="auto" || n<(grouped?2200:(nd?3072:12000)))return;
        if(updates<(nd?4.e6:1.2e7))return;
    }
    try{
        auto trial=std::make_shared<FrontPlan>(*this);
        arena_required=trial->arena;
        if(arena_required<=front_budget/sizeof(C))front=std::move(trial);
        else arena_fallback=true;
    }catch(const std::length_error&){arena_fallback=true;}
}
int Pattern::front_workers(size_t bytes)const{
    if(!front || !parallel || omp_in_parallel() || front->jobs.size()<2 || !front->stride)return 1;
    size_t base=front->arena*bytes+reserved_bytes;
    if(base>=front_budget)return 1;
    size_t budget=std::min(extra_budget,front_budget-base)/bytes;
    if(front->storage>=budget)return 1;
    return std::max(1,std::min({32,omp_get_max_threads(),int(front->jobs.size()),
                                 int((budget-front->storage)/front->stride)}));
}
Values Pattern::info(size_t bytes)const{
    Values v{{"n",double(n)},{"nonzeros",double(p.back())},{"factor_entries",double(start.back()+n)},
             {"nd",double(nd)},{"rank1_updates",updates},{"largest_front",double(max_front)},
             {"arena",double(arena_required)},{"arena_fallback",double(arena_fallback)},
             {"frontal",double(bool(front))},{"front_workers",double(front_workers(bytes))}};
    if(front){
        v["panels"]=front->panel.size()-1;
        v["average_panel"]=front->average;
        v["front_jobs"]=front->jobs.size();
        int workers=front_workers(bytes);
        v["parallel_bytes"]=workers>1?bytes*(front->storage+workers*front->stride):0;
    }
    return v;
}

namespace {
template<class T> void factor_front(Sym<T>& sys){
    using Matrix=Eigen::Matrix<T,Eigen::Dynamic,Eigen::Dynamic>;
    using Vector=Eigen::Matrix<T,Eigen::Dynamic,1>;
    const FrontPlan& plan=*sys.s.front;
    const auto& nodes=plan.panel;
    // All needed elements are overwritten before read.
    // Eigen peels unaligned entries before its vector updates. Fix the
    // arena alignment so allocation order cannot move the scalar/AVX split.
    constexpr size_t alignment=64;
    int workers=sys.s.front_workers(sizeof(T));
    size_t serial=(plan.arena+7)&~size_t(7);
    size_t total=serial+(workers>1?plan.storage+workers*plan.stride:0);
    const size_t need=total+alignment/sizeof(T);
    if(need>sys.front_cap){
        sys.front_storage.reset();sys.front_cap=0;
        sys.front_storage=std::make_unique_for_overwrite<T[]>(need);
        sys.front_cap=need;
    }
    void* base=sys.front_storage.get();
    size_t bytes=total*sizeof(T)+alignment;
    auto* scratch=static_cast<T*>(std::align(alignment,total*sizeof(T),base,bytes));
    constexpr int block=32;
    auto factor_panel=[&](int b,T* stack,size_t origin,bool tile_omp){
        const auto& node=nodes[b];
        int n=node.height,w=node.count;
        auto* data=stack+(node.read-origin);
        Eigen::Map<Matrix> A(data,n,n);
        A.setZero();
        for(int i=node.entries;i<nodes[b+1].entries;++i){
            auto [src,dst]=plan.scatter[i];
            data[dst]=sys.a[src];
        }
        for(int j=node.children;j<nodes[b+1].children;++j){
            const auto& child=nodes[plan.child[j]];
            int m=child.height-child.count;
            auto* source=stack+(child.write-origin);
            auto* idx=plan.inject.data()+child.inject;
            for(int y=0;y<m;++y){
                auto* col=data+idx[y]*n;
                for(int x=y;x<m;++x)col[idx[x]]+=*source++;
            }
        }
        // Factor consecutive pivots, performing the trailing update one
        // tile at a time to keep the small rectangular product in cache.
        for(int begin=0;begin<w;begin+=block){
            int end=std::min(w,begin+block),width=end-begin;
            const bool packed=width>=6 && n-end>=16;
            for(int j=begin;j<end;++j){
                int k=node.start+j;
                T pivot=A(j,j);
                double mag=std::abs(pivot);
                if(!(mag>1.e-100) || !std::isfinite(mag))
                    throw std::runtime_error("Singular frontal pivot, check constraints and connectivity");
                sys.d[k]=pivot;
                if(j+1==n)continue;
                T* col=data+j*n;
                auto count=n-j-1;
                Eigen::Map<Vector> v(col+j+1,count);
                v*=T(1.)/pivot;
                std::copy_n(col+j+1,count,sys.l.data()+sys.s.start[k]);
                for(int x=j+1;x<(packed?end:n);++x){
                    Eigen::Map<Vector> dest(data+x*n+x,n-x);
                    Eigen::Map<const Vector> src(col+x,n-x);
                    dest-=(pivot*col[x])*src;
                }
            }
            if(!packed)continue;
            // C = A22 - L21 D11 L21^T. Only lower block columns are read.
            // Extra products above each block diagonal stay in scratch.
            // On upper-tree separator panels (tile_omp=true), independent
            // destination column tiles update in parallel with exact arithmetic.
            Eigen::Map<const Vector> D(sys.d.data()+node.start+begin,width);
            const int ntiles=(n-end+block-1)/block;
            #pragma omp parallel for schedule(dynamic,1) if(tile_omp && ntiles>=3 && width>=12 && !omp_in_parallel() && omp_get_max_threads()>1)
            for(int tile=0;tile<ntiles;++tile){
                int j=end+tile*block;
                int cols=std::min(n-j,block);
                Matrix scaled=D.asDiagonal()*A.block(j,begin,cols,width).transpose();
                A.block(j,j,n-j,cols).noalias()-=A.block(j,begin,n-j,width)*scaled;
            }
        }
        T* out=stack+(node.write-origin);
        for(int j=w;j<n;++j){
            std::memmove(out,data+j*n+j,(n-j)*sizeof(T));
            out+=n-j;
        }
    };
    if(workers==1){
        for(int b:plan.order)factor_panel(b,scratch,0,sys.s.parallel);
        return;
    }
    T* saved=scratch+serial;
    std::vector<std::exception_ptr> errors(plan.jobs.size());
    #pragma omp parallel for schedule(dynamic) num_threads(workers)
    for(int j=0;j<(int)plan.jobs.size();++j){
        try{
            const auto& job=plan.jobs[j];
            T* stack=saved+plan.storage+omp_get_thread_num()*plan.stride;
            for(int k=job.first;k<=job.last;++k)factor_panel(plan.order[k],stack,job.origin,false);
            size_t from=nodes[plan.order[job.last]].write-job.origin;
            std::copy_n(stack+from,job.length,saved+job.offset);
        }catch(...){errors[j]=std::current_exception();}
    }
    for(auto& e:errors)if(e)std::rethrow_exception(e);
    int k=0;
    for(auto& job:plan.jobs){
        while(k<job.first)factor_panel(plan.order[k++],scratch,0,true);
        auto& root=nodes[plan.order[job.last]];
        std::copy_n(saved+job.offset,job.length,scratch+root.write);
        k=job.last+1;
    }
    while(k<(int)plan.order.size())factor_panel(plan.order[k++],scratch,0,true);
}
}

void frontal_factor(Sym<C>& a){factor_front(a);}
void frontal_factor(Sym<double>& a){factor_front(a);}
} // namespace ef
