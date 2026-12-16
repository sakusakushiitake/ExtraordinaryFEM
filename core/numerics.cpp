#include "numerics.hpp"
#include <Eigen/OrderingMethods>
#include <Eigen/SparseCore>
#include <cstdlib>

namespace ef {
static std::vector<std::pair<int,int>> connectivity(const Mesh&m,bool modal,int thermal){
    require(thermal>=0 && thermal<=13,"Bad number of pressure fields");
    std::vector<std::pair<int,int>> edges;
    for(auto &t:m.tri) for(int k=0;k<3;++k)edges.push_back({t.v[k],t.v[(k+1)%3]});
    if(thermal)for(const auto& t:m.tri)if(!t.mat){
        for(int i=0;i<3;++i){
            int p=m.n+m.gas[t.v[i]];
            for(int j=0;j<3;++j){
                if(m.x[t.v[j]][0]>0.)edges.emplace_back(p,t.v[j]);
                int q=m.n+m.gas[t.v[j]];
                if(j>i)edges.emplace_back(p,q);
                // Arrow coupling between enthalpy and independent Helmholtz
                // fields in the pole basis. No direct pole-to-pole entries.
                for(int k=1;k<thermal;++k){
                    int offset=k*int(m.node.size());
                    edges.emplace_back(p,q+offset);
                    if(j>i)edges.emplace_back(p+offset,q+offset);
                }
            }
        }
    }
    if(modal)for(int tag:{Inner,Outer}){
        Int ids;
        for(auto& b:m.bd)if(b.tag==tag)
            for(int v:{b.a,b.b})if(m.x[v][0]>0.)ids.push_back(v);
        std::sort(ids.begin(),ids.end());
        ids.erase(std::unique(ids.begin(),ids.end()),ids.end());
        require(ids.size()<=512,"Modal port exceeds 512 radial degrees of freedom");
        for(int i:ids)for(int j:ids)if(i<j)edges.emplace_back(i,j);
    }
    return edges;
}
// A cut is between coordinate lines. Remove the vertices on the left
// incident to a crossing edge (also handles long edges and port cliques).
// All ties use the original site id. Recursion is on sites, never on DOFs.
Int nd_order(const std::vector<Point>& xy,const std::vector<std::pair<int,int>>& edges){
    int n=(int)xy.size();
    std::vector<Int> graph(n);
    for(auto [i,j]:edges)if(i!=j){
        graph[i].push_back(j);
        graph[j].push_back(i);
    }
    for(auto& row:graph){
        std::sort(row.begin(),row.end());
        row.erase(std::unique(row.begin(),row.end()),row.end());
    }
    Int order,local(n,-1),sites(n);
    order.reserve(n);
    std::iota(sites.begin(),sites.end(),0);
    auto leaf=[&](const Int& part){
        int m=(int)part.size();
        for(int k=0;k<m;++k)local[part[k]]=k;
        // AMD on just the induced subgraph treats boundary sites as
        // low-degree corners. Include the adjacent live separators as
        // a dense border, then discard those auxiliary positions.
        Int border;
        for(int i:part)for(int j:graph[i])if(local[j]<0){
            local[j]=m+(int)border.size();
            border.push_back(j);
        }
        int total=m+(int)border.size();
        std::vector<Eigen::Triplet<double>> entries;
        for(int k=0;k<m;++k){
            entries.emplace_back(k,k,1.);
            for(int j:graph[part[k]]){
                entries.emplace_back(k,local[j],1.);
                if(local[j]>=m)entries.emplace_back(local[j],k,1.);
            }
        }
        if(border.size()<=512){
            for(int i=m;i<total;++i)for(int j=m;j<total;++j)entries.emplace_back(i,j,1.);
        }else for(int i=m;i<total;++i)entries.emplace_back(i,i,1.);
        Eigen::SparseMatrix<double> sub(total,total);
        sub.setFromTriplets(entries.begin(),entries.end());
        Eigen::PermutationMatrix<Eigen::Dynamic,Eigen::Dynamic,int> p;
        Eigen::AMDOrdering<int> amd;amd(sub.selfadjointView<Eigen::Lower>(),p);
        for(int k=0;k<total;++k)if(p.indices()[k]<m)order.push_back(part[p.indices()[k]]);
        for(int i:border)local[i]=-1;
        for(int i:part)local[i]=-1;
    };
    auto visit=[&](auto&& self,Int part)->void{
        int m=(int)part.size();
        if(m<=144){leaf(part);return;}
        int axis=-1;
        double line=0,score=1.e100;
        for(int a:{0,1}){
            std::sort(part.begin(),part.end(),[&](int i,int j){
                return xy[i][a]!=xy[j][a]?xy[i][a]<xy[j][a]:i<j;
            });
            for(int k=0;k<m;++k)local[part[k]]=k;
            Int events(m);
            for(int k=0;k<m;++k){
                int end=k;
                for(int j:graph[part[k]])end=std::max(end,local[j]);
                ++events[k];--events[end];
            }
            int border=0;
            for(int k=0;k<m-1;++k){
                border+=events[k];
                if(xy[part[k]][a]==xy[part[k+1]][a])continue;
                int balance=std::min(k+1-border,m-k-1);
                if(balance<m/3)continue;
                double cost=(1.+border)*(1.+sq(1.-2.*balance/m)*3.);
                if(cost<score){axis=a;line=xy[part[k]][a];score=cost;}
            }
            for(int i:part)local[i]=-1;
        }
        if(axis<0){leaf(part);return;}
        Int low,high,cut;
        for(int i:part)if(xy[i][axis]>line)local[i]=1;
        for(int i:part){
            if(local[i]==1)high.push_back(i);
            else if(std::any_of(graph[i].begin(),graph[i].end(),[&](int j){return local[j]==1;}))cut.push_back(i);
            else low.push_back(i);
        }
        for(int i:high)local[i]=-1;
        self(self,std::move(low));
        self(self,std::move(high));
        order.insert(order.end(),cut.begin(),cut.end());
    };
    visit(visit,std::move(sites));
    return order;
}
// Computing AMD on the full star graph can eliminate many auxiliary
// variables throughout the chamber before the common pressure field.
// Keep all wave unknowns at a vertex together. The scalar graph has
// exactly the spatial adjacency needed for this block ordering.
static Int site_order(const Mesh& m,bool modal,int thermal,bool nd){
    const auto* option=std::getenv("EFEM_WAVE_ORDER");
    if(!nd && (thermal<2 || (option && std::string(option)=="scalar")))return {};
    Int base=nd?nd_order(m.x,connectivity(m,modal,0)):Pattern(m,modal).perm;
    if(!thermal)return base;
    Int order;
    order.reserve(m.n+thermal*m.node.size());
    for(int i:base){
        order.push_back(i);
        if(m.gas[i]<0)continue;
        for(int j=thermal-1;j>=0;--j)order.push_back(m.n+m.gas[i]+j*int(m.node.size()));
    }
    return order;
}
Pattern::Pattern(const Mesh&m,bool mode,int thermal,const Values& opts)
    :Pattern(m.n+thermal*int(m.node.size()),connectivity(m,mode,thermal),
        site_order(m,mode,thermal,use_nd(opts,m.n)),use_nd(opts,m.n),get(opts,"parallel_front")!=0){modal=mode;}
Pattern::Pattern(int n,const std::vector<std::pair<int,int>>&edges,const Int& order,bool useND,bool par)
    :nd(useND),parallel(par),n(n),p(n+1),perm(n),inv(n),parent(n,-1),start(n+1),addr(n+1){
    std::vector<Eigen::Triplet<double>> coo;
    for(int i=0;i<n;++i)coo.emplace_back(i,i,1.);
    for(auto [i,j]:edges){coo.emplace_back(i,j,1.);coo.emplace_back(j,i,1.);}
    Eigen::SparseMatrix<double> g(n,n);g.setFromTriplets(coo.begin(),coo.end());
    coo.clear();coo.shrink_to_fit();
    Eigen::PermutationMatrix<Eigen::Dynamic,Eigen::Dynamic,int> P;
    if(order.empty()){
        Eigen::AMDOrdering<int> amd;amd(g.selfadjointView<Eigen::Lower>(),P);
        for(int j=0;j<n;++j)perm[j]=P.indices()[j];
    }else{
        require(order.size()==perm.size(),"Invalid block permutation");
        perm=order;
    }
    for(int j=0;j<n;++j)inv[perm[j]]=j;
    std::vector<std::vector<std::pair<int,int>>> upper(n);
    for(int j=0;j<n;++j) {
        addr[j]=(int)addr.size();
        for(Eigen::SparseMatrix<double>::InnerIterator it(g,j);it;++it){
            int i=it.row();
            if(i>j)break;
            int u=inv[i],v=inv[j]; if(u>v)std::swap(u,v);
            upper[v].push_back({u,(int)addr.size()-n-1});
            addr.push_back(i);
        }
    }
    addr[n]=(int)addr.size();
    g.resize(0,0);g.data().squeeze();
    Int mark(n,-1);
    std::vector<Int> fill(n);
    for(int k=0;k<n;++k){
        mark[k]=k;
        for(auto [i,slot]:upper[k]){
            row.push_back(i);index.push_back(slot);
            while(mark[i]!=k){
                if(parent[i]<0)parent[i]=k;
                fill[i].push_back(k);
                mark[i]=k;i=parent[i];
            }
        }
        p[k+1]=(int)row.size();
    }
    upper.clear();upper.shrink_to_fit();
    for(int k=0;k<n;++k)start[k+1]=start[k]+(int)fill[k].size();
    index.reserve(size_t(p.back())+start.back());
    for(auto& a:fill)index.insert(index.end(),a.begin(),a.end());
    fill.clear();fill.shrink_to_fit();
    plan_front(!order.empty() && !nd);
    if(!front)deps=dependencies();
}
Pattern::Dependencies::Dependencies(const Pattern& pat):begin(pat.n+1),reach(pat.start.back()){
    const int base=pat.p.back();
    for(int e=0;e<pat.start.back();++e)++begin[pat.index[base+e]+1];
    for(int i=0;i<pat.n;++i)begin[i+1]+=begin[i];
    Int pos=begin;
    for(int i=0;i<pat.n;++i)
        for(int e=pat.start[i];e<pat.start[i+1];++e)reach[pos[pat.index[base+e]]++]={i,e};
}
} // namespace ef
