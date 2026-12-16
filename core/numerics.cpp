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
// Computing AMD on the full star graph can eliminate many auxiliary
// variables throughout the chamber before the common pressure field.
// Keep all wave unknowns at a vertex together. The scalar graph has
// exactly the spatial adjacency needed for this block ordering.
static Int site_order(const Mesh& m,bool modal,int thermal){
    const auto* option=std::getenv("EFEM_WAVE_ORDER");
    if(thermal<2 || (option && std::string(option)=="scalar"))return {};
    Pattern base(m,modal);
    Int order;
    order.reserve(m.n+thermal*m.node.size());
    for(int i:base.perm){
        order.push_back(i);
        if(m.gas[i]<0)continue;
        for(int j=thermal-1;j>=0;--j)order.push_back(m.n+m.gas[i]+j*int(m.node.size()));
    }
    return order;
}
Pattern::Pattern(const Mesh&m,bool mode,int thermal)
    :Pattern(m.n+thermal*int(m.node.size()),connectivity(m,mode,thermal),site_order(m,mode,thermal)){modal=mode;}
Pattern::Pattern(int n,const std::vector<std::pair<int,int>>&edges,const Int& order):n(n),p(n+1),perm(n),inv(n),parent(n,-1),start(n+1),addr(n+1){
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
    plan_front(!order.empty());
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
