#pragma once
#include "mesh.hpp"
#include <memory>
#include <span>

namespace ef::moment {
// Curves own only packed scalar records and their logarithms. A published
// view holds shared immutable curves. No solver, EEPF or work vector survives.
constexpr size_t MiB=1024*1024;
struct Curve {
    int width;
    Vec T,logT,values,logs;
    Curve(Vec temperature,int columns,Vec data):width(columns),T(std::move(temperature)),values(std::move(data)){
        require(width>0 && T.size()>=2 && values.size()==T.size()*size_t(width),"Invalid moment curve");
        logT.reserve(T.size());logs.reserve(values.size());
        double previous=0.;
        for(double t:T){
            require(t>previous && std::isfinite(t),"Invalid temperature knots");
            previous=t;logT.push_back(std::log(t));
        }
        for(double x:values){
            require(std::isfinite(x),"Nonfinite moment");
            logs.push_back(x==0.?0.:std::log(std::abs(x)));
        }
    }
    size_t bytes()const{return sizeof(*this)+sizeof(double)*(T.capacity()+logT.capacity()+values.capacity()+logs.capacity());}
};
using Curves=std::map<Vec,std::shared_ptr<Curve>>;
using Axes=std::vector<Vec>;

inline void validate_axes(const Axes& axes){
    for(auto& axis:axes){
        require(!axis.empty(),"Empty rate axis");
        for(size_t j=0;j<axis.size();++j)
            require(std::isfinite(axis[j]) && (!j || axis[j]>axis[j-1]),"Invalid rate axis");
    }
}
// Kuhn simplex in a tensor cell. On cumulative composition axes equal
// fractions advance the larger index first, keeping every vertex ordered.
template<class Emit>
void simplex(const Axes& axes,std::span<const double> point,Emit emit){
    require(point.size()==axes.size(),"Invalid state dimension");
    Vec key(point.size());
    std::vector<std::pair<double,size_t>> order;
    for(size_t i=0;i<point.size();++i){
        const Vec& axis=axes[i];
        double x=point[i];
        require(x>=axis.front() && x<=axis.back(),"needs_refinement: coordinate");
        auto hi=std::lower_bound(axis.begin(),axis.end(),x);
        if(*hi==x)key[i]=x;
        else{
            key[i]=hi[-1];
            order.emplace_back((x-key[i])/(*hi-key[i]),i);
        }
    }
    std::sort(order.rbegin(),order.rend());
    double previous=1.;
    for(auto [fraction,i]:order){
        if(previous>fraction)emit(key,previous-fraction);
        key[i]=*std::upper_bound(axes[i].begin(),axes[i].end(),key[i]);
        previous=fraction;
    }
    if(previous>0.)emit(key,previous);
}

struct Vertex { const Curve* curve; double weight; };
using Position=std::vector<Vertex>;
struct Segment {
    const Curve* curve;
    size_t index;
    double weight,t,slope;
};
// The physical temperature axis is logarithmic. Use the same segment for
// values and analytic derivatives, including one-sided endpoint derivatives.
struct Sample {
    std::vector<Segment> cells;
    double temperature;
    Sample()=default;
    Sample(const Position& position,double T){reset(position,T);}
    void reset(const Position& position,double T){
        temperature=T;
        double z=std::log(T);
        cells.clear();
        cells.reserve(position.size());
        for(auto [p,w]:position){
            if(!(T>=p->T.front() && T<=p->T.back()))throw std::invalid_argument("needs_refinement: temperature");
            size_t j=std::lower_bound(p->T.begin()+1,p->T.end(),T)-p->T.begin();
            double d=p->logT[j]-p->logT[j-1];
            cells.push_back({p,(j-1)*p->width,w,(z-p->logT[j-1])/d,1./(T*d)});
        }
    }
    double get(int column,bool derivative=false,bool logarithmic=true)const{
        double v=0.,dv=0.;
        int sign=0;
        if(logarithmic)for(auto& c:cells){
            auto a=c.curve->values.data()+c.index+column;
            int s=(a[0]>0)-(a[0]<0);
            if(!s || (sign && s!=sign) || s*a[c.curve->width]<=0.){logarithmic=false;break;}
            sign=s;
        }
        for(auto& c:cells){
            const auto& a=logarithmic?c.curve->logs:c.curve->values;
            size_t i=c.index+column;
            double delta=a[i+c.curve->width]-a[i];
            v+=c.weight*(a[i]+c.t*delta);
            if(derivative)dv+=c.weight*delta*c.slope;
        }
        if(logarithmic)return sign*std::exp(v)*(derivative?dv:1.);
        return derivative?dv:v;
    }
};

struct LocalMoments {
    Vec value,derivative;
    LocalMoments(const Position& pos,double T,const Int& selection,const Int& linear){
        Sample sample(pos,T);
        value.reserve(selection.size());derivative.reserve(selection.size());
        for(int column:selection){
            bool logarithmic=!linear.at(column);
            value.push_back(sample.get(column,false,logarithmic));
            derivative.push_back(sample.get(column,true,logarithmic));
        }
    }
};

struct FrozenRateView {
    Axes axes;
    Curves curves;
    std::map<std::string,int> columns;
    Int linear;
    int branch;
    size_t bytes=0;
    FrozenRateView(Axes a,Curves data,const std::vector<std::string>& keys,const Int& affine,int id)
        :axes(std::move(a)),curves(std::move(data)),linear(keys.size()),branch(id){
        validate_axes(axes);
        require(!curves.empty(),"No rate curves");
        for(size_t i=0;i<keys.size();++i)require(columns.emplace(keys[i],int(i)).second,"Repeated channel");
        for(int k:affine)linear.at(k)=1;
        for(auto& [key,ptr]:curves){
            require(key.size()==axes.size() && ptr && ptr->width==int(keys.size()),"Invalid rate layout");
            bytes+=ptr->bytes();
        }
        require(bytes<=96*MiB,"Moment budget exceeded");
    }
    Position locate(std::span<const double> x)const{
        Position pos;
        simplex(axes,x,[&](const Vec& key,double w){
            auto it=curves.find(key);
            require(it!=curves.end(),"needs_refinement: missing vertex");
            pos.push_back({it->second.get(),w});
        });
        return pos;
    }
    std::vector<Vec> expand(const std::vector<Vec>& points,const Vec& T,const Int& selection,int id)const{
        require(id==branch && T.size()==points.size(),"Mismatched branch or query length");
        std::vector<Vec> rows;
        rows.reserve(T.size());
        for(size_t i=0;i<T.size();++i){
            LocalMoments m(locate(points[i]),T[i],selection,linear);
            m.value.insert(m.value.end(),m.derivative.begin(),m.derivative.end());
            rows.push_back(std::move(m.value));
        }
        return rows;
    }
    Values evaluate(const Vec& point,double T,int id,bool derivative)const{
        require(id==branch,"needs_refinement: branch conflict");
        Sample sample(locate(point),T);
        Values out;
        for(auto& [name,i]:columns)out[name]=sample.get(i,derivative,!linear[i]);
        out["mean_energy"]=1.5*(derivative?1.:T);
        if(out.contains("ionization_N") && out.contains("attachment_N"))
            out["net_N"]=out["ionization_N"]-out["attachment_N"];
        return out;
    }
};
using View=std::shared_ptr<FrozenRateView>;
struct Provider {
    std::function<View(const std::vector<Vec>&)> prepare;
    Axes axes;
};

// Stream cell requests without retaining the mesh-sized Python request list.
struct Requests {
    std::map<Vec,std::pair<double,double>> bounds;
    void add(const Axes& axes,const Vec& point,double te){
        simplex(axes,point,[&](const Vec& vertex,double){
            auto& range=bounds.try_emplace(vertex,te,te).first->second;
            range.first=std::min(range.first,te);
            range.second=std::max(range.second,te);
        });
        if(bounds.size()>32*MiB/1024)throw std::runtime_error("ICP vertex scratch budget exceeded");
    }
    std::vector<Vec> rows()const{
        std::vector<Vec> out;
        out.reserve(bounds.size());
        for(const auto& [vertex,span]:bounds){
            auto& row=out.emplace_back(vertex);
            row.push_back(span.first);row.push_back(span.second);
        }
        return out;
    }
};
} // namespace ef::moment
