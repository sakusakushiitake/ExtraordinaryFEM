#include "numerics.hpp"
#include <Eigen/Core>
#include <cstdlib>
#include <cstring>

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
    size_t arena=0;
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
        scatter.resize(base);
        for(int k=0;k<blocks;++k)next[k]=panel[k].entries;
        for(int j=0;j<n;++j)for(int z=p.p[j];z<p.p[j+1];++z){
            int i=p.row[z],k=id[i];auto& b=panel[k];
            scatter[next[k]++]={p.index[z],local(k,j)+b.height*(i-b.start)};
        }
    }
};

void Pattern::plan_front(bool grouped){
    const char* opt=std::getenv("EFEM_FACTOR");
    const std::string mode=opt?opt:"auto";
    if(mode!="front"){
        if(mode!="auto" || n<(grouped?2200:20000))return;
        double work=0.;
        for(int j=0;j<n;++j){double m=start[j+1]-start[j];work+=m*(m+1)/2.;}
        if(work<2.e7)return;
    }
    try{
        auto trial=std::make_shared<FrontPlan>(*this);
        if(trial->arena<=24000000)front=std::move(trial);
    }catch(const std::length_error&){/* Safe scalar path for very wide fronts. */}
}
Values Pattern::info()const{
    Values v{{"n",double(n)},{"nonzeros",double(p.back())},{"factor_entries",double(start.back()+n)}};
    if(front){
        v["panels"]=front->panel.size()-1;
        v["arena"]=front->arena;
        v["largest_front"]=front->maximum;
        v["average_panel"]=front->average;
        v["rank1_updates"]=front->work;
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
    auto storage=std::make_unique_for_overwrite<T[]>(plan.arena+alignment/sizeof(T));
    void* base=storage.get();
    size_t bytes=plan.arena*sizeof(T)+alignment;
    auto* scratch=static_cast<T*>(std::align(alignment,plan.arena*sizeof(T),base,bytes));
    constexpr int block=32;
    for(int b:plan.order){
        const auto& node=nodes[b];
        int n=node.height,w=node.count;
        auto* data=scratch+node.read;
        Eigen::Map<Matrix> A(data,n,n);
        A.setZero();
        for(int i=node.entries;i<nodes[b+1].entries;++i){
            auto [src,dst]=plan.scatter[i];
            data[dst]=sys.a[src];
        }
        for(int j=node.children;j<nodes[b+1].children;++j){
            const auto& child=nodes[plan.child[j]];
            int m=child.height-child.count;
            auto* source=scratch+child.write;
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
            Eigen::Map<const Vector> D(sys.d.data()+node.start+begin,width);
            for(int j=end;j<n;j+=block){
                int cols=std::min(n-j,block);
                Matrix scaled=D.asDiagonal()*A.block(j,begin,cols,width).transpose();
                A.block(j,j,n-j,cols).noalias()-=A.block(j,begin,n-j,width)*scaled;
            }
        }
        T* out=scratch+node.write;
        for(int j=w;j<n;++j){
            std::memmove(out,data+j*n+j,(n-j)*sizeof(T));
            out+=n-j;
        }
    }
}
}

void frontal_factor(Sym<C>& a){factor_front(a);}
void frontal_factor(Sym<double>& a){factor_front(a);}
} // namespace ef
