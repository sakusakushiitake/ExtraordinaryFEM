#include "submesh.hpp"
#include <cstdint>
#include <unordered_map>

namespace ef {
namespace {
using Key=std::uint64_t;
Key key(int a,int b){return (Key(std::min(a,b))<<32)|Key(std::max(a,b));}
struct Edges{
    // For each face, splitting its longest edge avoids an arbitrarily
    // thin sliver. Propagate to the neighbour across that edge.
    std::unordered_map<Key,int> ids;
    std::vector<std::array<int,2>> touching;
    std::vector<std::array<int,2>> verts;
    std::vector<Tags> rings;
    Int longest;
    explicit Edges(const Mesh& m){
        ids.reserve(m.tri.size()*2);
        for(const auto& t:m.tri){
            Tags row;
            int mark=-1;double l=-1.;
            for(int i=0;i<3;++i){
                int a=t.v[i],b=t.v[(i+1)%3];
                auto [it,first]=ids.emplace(key(a,b),int(ids.size()));
                if(first){
                    verts.push_back({a,b});
                    touching.push_back({int(rings.size()),-1});
                }else{
                    auto& u=touching[it->second];
                    require(u[1]<0,"Non-manifold wave mesh");
                    u[1]=int(rings.size());
                }
                row[i]=it->second;
                double d=sq(m.x[b][0]-m.x[a][0])+sq(m.x[b][1]-m.x[a][1]);
                if(d>l){mark=row[i];l=d;}
            }
            rings.push_back(row);longest.push_back(mark);
        }
    }
};
}

bool WaveGrid::refine(Int selected,int limit){
    const auto& m=mesh();
    require(limit>=m.n && limit<=500000,"Exceeded wave mesh node limit");
    Edges edges(m);
    Int todo,mid(edges.verts.size(),-1);
    auto split=[&](int edge){
        if(mid[edge]<0){
            mid[edge]=m.n+int(todo.size());todo.push_back(edge);
        }
    };
    size_t remaining=size_t(limit-m.n),accepted=0;
    for(int e:selected){
        require(e>=0 && size_t(e)<m.tri.size(),"Invalid wave cell");
        size_t begin=todo.size();
        for(int edge:edges.rings[e])split(edge);
        for(size_t i=begin;i<todo.size();++i){
            for(int f:edges.touching[todo[i]])if(f>=0)split(edges.longest[f]);
        }
        if(todo.size()>remaining){
            limited=true;
            for(size_t i=begin;i<todo.size();++i)mid[todo[i]]=-1;
            todo.resize(begin);
            break;
        }
        ++accepted;
    }
    if(todo.empty())return false;
    marks.push_back(double(accepted));
    marks.insert(marks.end(),selected.begin(),selected.begin()+accepted);
    auto x=m.x;
    x.reserve(x.size()+todo.size());
    for(int edge:todo){
        auto [a,b]=edges.verts[edge];
        x.push_back({.5*(x[a][0]+x[b][0]),.5*(x[a][1]+x[b][1])});
        parents.push_back({a,b});
    }
    std::vector<Tags> tri,bd;
    Int regions,ancestry;
    tri.reserve(m.tri.size()+2*todo.size());
    for(size_t e=0;e<m.tri.size();++e){
        auto add=[&](int a,int b,int c){
            tri.push_back({a,b,c});
            regions.push_back(m.tri[e].mat);
            ancestry.push_back(finer?owner[e]:int(e));
        };
        auto& ids=edges.rings[e];
        auto& v=m.tri[e].v;
        int i=0;
        while(ids[i]!=edges.longest[e])++i;
        int j=(i+1)%3,k=(i+2)%3;
        int a=v[i],b=v[j],c=v[k],ab=mid[ids[i]],bc=mid[ids[j]],ca=mid[ids[k]];
        if(ab<0)add(a,b,c);
        else if(bc>=0 && ca>=0){
            add(a,ab,ca); add(b,bc,ab); add(c,ca,bc); add(ab,bc,ca);
        }else{
            if(bc>=0){add(ab,b,bc);add(ab,bc,c);}
            else add(ab,b,c);
            if(ca>=0){add(c,ca,ab);add(ca,a,ab);}
            else add(c,a,ab);
        }
    }
    for(const auto& b:m.bd){
        int i=mid.at(edges.ids.at(key(b.a,b.b)));
        if(i<0)bd.push_back({b.a,b.b,b.tag});
        else{bd.push_back({b.a,i,b.tag});bd.push_back({i,b.b,b.tag});}
    }
    finer=std::make_unique<Mesh>(std::move(x),tri,regions,bd);
    owner.swap(ancestry);++level;
    return true;
}

void WaveGrid::replay(const Vec& data,int limit){
    auto integer=[](double x){
        require(std::isfinite(x) && x>=0 && x<2000000 && x==std::floor(x),"Invalid wave refinement history");
        return int(x);
    };
    for(size_t i=0;i<data.size();){
        int count=integer(data[i++]);
        require(level<8 && count>0 && i+count<=data.size() && size_t(count)<=mesh().tri.size(),
                "Truncated wave refinement history");
        Int selected;
        for(int j=0;j<count;++j)selected.push_back(integer(data[i++]));
        require(refine(selected,limit) && !limited,"Wave refinement cannot be reconstructed");
    }
}

Vec WaveGrid::interpolate(const Vec& u)const{
    if(u.empty())return {};
    if(!finer)return u;
    auto y=base.extend(u);
    y.reserve(finer->n);
    for(auto [a,b]:parents)y.push_back(.5*(y[a]+y[b]));
    return finer->localize(y);
}

// Apply P^T to the integrated load, not to a power density.
// Constant test functions and linear moments are reproduced exactly.
void WaveGrid::restrict_density(Vec& y)const{
    if(!finer)return;
    require(y.size()==size_t(finer->n),"Expected a nodal density on the fine grid");
    for(size_t j=0;j<finer->node.size();++j)y[finer->node[j]]*=finer->volumes[j];
    for(int i=finer->n-1;i>=base.n;--i){
        auto [a,b]=parents[i-base.n];
        y[a]+=.5*y[i];y[b]+=.5*y[i];
    }
    y.resize(base.n);
    for(size_t j=0;j<base.node.size();++j)y[base.node[j]]/=base.volumes[j];
}
void WaveGrid::restrict_tracks(Fields& nodes,Fields& cells)const{
    if(!finer || !nodes.contains("mc_ne"))return;
    // A conditional mean must be transferred with its residence
    // density. Energy and thermal reaction rates are per electron.
    const auto weight=nodes.at("mc_ne");
    require(weight.size()==size_t(finer->n),"Invalid electron track normalization");
    for(auto& [name,x]:nodes){
        require(x.size()==weight.size(),"Invalid fine-grid track data");
        if(name!="mc_ne" && !name.starts_with("mc_q_"))
            for(auto i:finer->node)x[i]*=weight[i];
        restrict_density(x);
    }
    const auto& ne=nodes.at("mc_ne");
    for(auto& [name,x]:nodes)if(name!="mc_ne" && !name.starts_with("mc_q_")){
        for(auto i:base.node)x[i]=ne[i]>0.?x[i]/ne[i]:0.;
    }
    for(auto& [name,x]:cells){
        require(name=="mc_dwell" && x.size()==owner.size(),"Expected integrated residence times");
        Vec y(base.tri.size());
        for(size_t e=0;e<x.size();++e)y[owner[e]]+=x[e];
        x.swap(y);
    }
}
void WaveGrid::project(Output& o)const{
    if(!finer)return;
    for(auto& [key,y]:o.nodes){
        require(y.size()==size_t(finer->n),"Bad wave field length");
        if(key=="q_mw"){
            restrict_density(y);
            double total=0.;
            for(size_t j=0;j<base.node.size();++j)total+=y[base.node[j]]*base.volumes[j];
            double absorbed=get(o.stats,"absorbed");
            o.stats["wave_transfer_error"]=std::abs(total-absorbed)/std::max(1.e-30,std::abs(absorbed));
        }
        y.resize(base.n);
    }
    for(auto& [key,y]:o.cells){
        require(y.size()==owner.size(),"Bad wave element field");
        Vec vals(base.tri.size());
        if(key=="longitudinal_step"){
            for(size_t i=0;i<y.size();++i)vals[owner[i]]=std::max(vals[owner[i]],y[i]);
        }else{
            bool rms=key.ends_with("_rms");
            for(size_t i=0;i<y.size();++i)vals[owner[i]]+=finer->tri[i].vol*(rms?sq(y[i]):y[i]);
            for(size_t i=0;i<vals.size();++i){
                vals[i]/=base.tri[i].vol;
                if(rms)vals[i]=std::sqrt(vals[i]);
            }
        }
        y.swap(vals);
    }
}

namespace {
// Rank cells by unresolved watts per estimated extra element. In 2D
// reducing h by a factor s costs O(s^2) children. Use actual watts (not
// the ranking score) for the stopping fraction. The ordinary estimator
// remains necessary to test the heat profile and dielectric interfaces.
Int pressure_targets(const Mesh& mesh,const Output& o){
    if(!o.cells.contains("longitudinal_step") || get(o.stats,"pressure_coarse_fraction")<=.01)return {};
    const auto& step=o.cells.at("longitudinal_step");
    const auto& heat=o.cells.at("q_mw");
    Int cells;
    Vec score(step.size());
    double total=0.;
    for(size_t i=0;i<step.size();++i){
        if(step[i]<=.2*pi || heat[i]<=0.)continue;
        double watts=heat[i]*mesh.tri[i].vol;
        total+=watts;
        score[i]=watts/sq(step[i]/(.2*pi));
        cells.push_back(int(i));
    }
    std::sort(cells.begin(),cells.end(),[&](int a,int b){
        return score[a]==score[b]?a<b:score[a]>score[b];
    });
    double marked=0.;
    size_t end=0;
    while(end<cells.size() && marked<.9*total){
        int e=cells[end++];
        marked+=heat[e]*mesh.tri[e].vol;
    }
    cells.resize(end);
    return cells;
}

// Mark by dissipated power, preferentially where a triangle spans a
// rapid change of the dielectric function, or where a propagating
// pressure mode has fewer than ten elements per wavelength. Keep an
// electric-energy term so that vacuum resonances can also be refined.
Int estimate(const Mesh& mesh,const Output& o,const Media& mat,const CVec& sigma,double w,double fraction){
    const auto& e=o.cells.at("E_rms");
    const auto& heat=o.cells.at("q_mw");
    const Vec* step=o.cells.contains("longitudinal_step")?&o.cells.at("longitudinal_step"):nullptr;
    Vec score(e.size()),field(e.size());
    double total=0.,energy=0.;
    for(size_t i=0;i<e.size();++i){
        auto& t=mesh.tri[i];
        double scale=1.;
        if(!t.mat){
            C local[3],mean=0.;
            auto& gas=mat[0];
            for(int j=0;j<3;++j){
                local[j]=C(gas.er,-gas.er*gas.tanD)+(sigma[mesh.gas[t.v[j]]]+gas.sigma)/(I*(w*eps0));
                mean+=local[j]/3.;
            }
            double variation=0.;
            for(auto z:local)variation+=std::norm(z-mean);
            scale+=std::min(100.,variation/std::max(1.e-20,std::norm(mean)));
            if(step && (*step)[i]>.2*pi)
                scale+=std::min(100.,sq((*step)[i]/(.2*pi)));
        }
        double h2=0.;
        for(int j=0;j<3;++j){
            auto a=mesh.x[t.v[j]],b=mesh.x[t.v[(j+1)%3]];
            h2=std::max(h2,sq(a[0]-b[0])+sq(a[1]-b[1]));
        }
        energy+=(field[i]=sq(e[i])*t.vol*h2*mat[t.mat].er);
        total+=(score[i]=std::max(0.,heat[i])*t.vol*scale);
    }
    if(!total && !energy){
        for(size_t i=0;i<e.size();++i)total+=(score[i]=mesh.tri[i].vol);
    }else if(energy){
        double strength=(total>0.?total*.1:1.)/energy;
        for(size_t i=0;i<e.size();++i)score[i]+=strength*field[i];
        total+=strength*energy;
    }
    Int cells(e.size());
    std::iota(cells.begin(),cells.end(),0);
    std::sort(cells.begin(),cells.end(),[&](int a,int b){
        return score[a]==score[b]?a<b:score[a]>score[b];
    });
    double amount=0.;
    size_t k=0;
    while(k<e.size() && amount<total*fraction)amount+=score[cells[k++]];
    cells.resize(k);
    return cells;
}
}

NestedTM::NestedTM(const Mesh& m,const Values& p,const Media& d,bool drude,const Fields& start)
    :grid(m),settings(p),mat(d),plasma(drude),levels(int(get(p,"wave_refinements"))){
    int limit=int(get(p,"wave_max_nodes",120000));
    require(levels>0 && levels<=8 && limit>=m.n && limit<=500000,
            "Invalid number of electromagnetic refinements or node budget");
    double focused=get(p,"wave_pressure_levels");
    require(focused>=0. && focused<=levels && std::floor(focused)==focused &&
            (!focused || get(p,"wave_pressure")>0.),"Invalid pressure-focused refinement levels");
    if(start.contains("wave_marks")){
        grid.replay(start.at("wave_marks"),limit);
        require(grid.level<=levels,"More refinements than requested");
        grid.limited=start.contains("wave_limited");
        for(auto& [name,v]:start)if(name.starts_with("wave_level_"))history[name]=v;
    }
    build();
}

void NestedTM::build(){
    wave.reset();
    pattern.reset();
    const auto& m=grid.mesh();
    pattern=std::make_unique<Pattern>(m,get(settings,"modal_port")!=0,
                              plasma?pressure_fields(settings):0,settings);
    wave=std::make_unique<Wave>(m,*pattern,true,get(settings,"radial_basis"));
}

void NestedTM::save(Fields& state)const{
    if(grid.level || grid.limited){
        state["wave_marks"]=grid.marks;
        if(grid.limited)state["wave_limited"]={1.};
        for(auto& [name,v]:history)state[name]=v;
    }
}

Output NestedTM::solve(const Vec& ne,const Vec& nu,const Vec& temp,bool full,bool advance,const Vec* physical_temp){
    auto density=grid.interpolate(ne),collision=grid.interpolate(nu);
    const auto& m=grid.mesh();
    if(!density.empty())require(density.size()==m.node.size() && collision.size()==m.node.size(),"Incorrect wave load");
    double w=2*pi*get(settings,"frequency");
    CVec sigma(m.node.size());
    for(size_t i=0;i<density.size();++i){
        require(density[i]>=0. && collision[i]>=0.,"Invalid effective Drude fields");
        sigma[i]=density[i]*q*q/me/C(collision[i],w);
    }
    auto gamma=get(settings,"wave_pressure");
    Vec Te;
    if(wave->thermal()){
        Te=grid.interpolate(temp);
        wave->pressure(density,Te,gamma);
    }
    Output o=wave->tm(settings,mat,sigma,full || advance);
    if(full || advance){
        if(wave->thermal()){
            auto& chi=o.nodes.at(wave->poles?"density_potential_rms":"chi_rms");
            if(wave->poles)gamma=1.;
            if(physical_temp){
                require(physical_temp->size()==ne.size(),"Invalid physical temperature");
                Te=grid.interpolate(*physical_temp);
                for(double t:Te)require(t>0.,"Invalid true electron temperature");
            }
            auto& mod=o.nodes["wave_modulation"];mod.assign(m.n,0.);
            for(size_t i=0;i<m.node.size();++i)mod[m.node[i]]=chi[m.node[i]]/(gamma*Te[i]);
            auto peak=*std::max_element(mod.begin(),mod.end());
            o.stats["wave_modulation_max"]=peak;
            if(peak>.2)o.warnings.push_back("wave_nonlinear");
        }
        o.stats["wave_levels"]=grid.level;
        o.stats["wave_nodes"]=m.n;
        o.stats["wave_elements"]=double(m.tri.size());
        o.stats["wave_limited"]=grid.limited;
        if(grid.limited)o.warnings.emplace_back("wave_budget");
        Fields track=history;
        track["wave_level_nodes"].push_back(m.n);
        for(auto name:{"absorbed","reflected","linear_residual","pressure_coarse_fraction",
                       "pressure_redistribution_W","wave_modulation_max","phase_mixing_W"})
            if(o.stats.contains(name))track[std::string("wave_level_")+name].push_back(o.stats.at(name));
        int focused=int(get(settings,"wave_pressure_levels"));
        if(focused)track["wave_level_pressure_focus"].push_back(0.);
        if(advance){
            require(!complete(),"Refinement already complete");
            double fraction=get(settings,"wave_fraction",.70);
            require(fraction>0. && fraction<=1.,"Bad wave marking fraction");
            Int targets;
            if(focused && grid.level>=levels-focused)targets=pressure_targets(m,o);
            if(targets.empty())targets=estimate(m,o,mat,sigma,w,fraction);
            else track["wave_level_pressure_focus"].back()=1.;
            o=Output{};
            wave.reset();pattern.reset();
            if(grid.refine(std::move(targets),int(get(settings,"wave_max_nodes",120000))))history.swap(track);
            build();
            return o;
        }
        if(grid.level)o.series["wave_marks"]=grid.marks;
        o.series.merge(track);
    }
    grid.project(o);
    return o;
}
} // namespace ef
