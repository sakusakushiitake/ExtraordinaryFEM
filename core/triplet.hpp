#pragma once
#include "block.hpp"
#include "mechanism.hpp"

namespace ef {
// Frozen external species, implicit N2(A,B,C) mass action. The normal
// Mechanism still evaluates every event for heat, other species and reports.
struct TripletRates {
    static constexpr int id[3]={Mechanism::N2A,Mechanism::Count,Mechanism::Count+1};
    static int slot(int species){
        for(int a=0;a<3;++a)if(id[a]==species)return a;
        return -1;
    }
    struct Link {
        int event,from,order;
        Int external;
    };
    struct Cell {
        double source[3]{},sink[3]{},pool[3]{},gain[3][3]{};
    };
    std::vector<Link> links;
    std::vector<Cell> cells;
    bool configure(const Mechanism& rx,int n){
        if(rx.tracers.size()<2 || rx.tracers[0].name!="N2_B" || rx.tracers[1].name!="N2_C")return false;
        bool coupled=false;
        for(int j=0;j<int(rx.events.size());++j){
            const auto& r=rx.events[j];
            if(!r.prefactor)continue;
            bool touches=false;
            for(auto [s,nu]:r.changes)if(slot(s)>=0)touches=true;
            if(!touches)continue;
            Link l{j,-1,0,{}};
            for(int s:r.input){
                int a=slot(s);
                if(a<0){l.external.push_back(s);continue;}
                if(l.order && (a!=0 || l.from!=0))return false;
                l.from=a;++l.order;
            }
            if(l.order>2 || (l.order==2 && !l.external.empty()))return false;
            if(l.order==2){
                bool pooling=false;
                for(auto [s,nu]:r.changes)if(s==id[0] && nu<0)pooling=true;
                if(!pooling)return false;
            }
            for(auto [s,nu]:r.changes)if(l.order && slot(s)>=0 && nu>0)coupled=true;
            links.push_back(std::move(l));
        }
        if(coupled)cells.resize(n);
        return coupled;
    }
    template<class State>
    void update(const Mechanism& rx,const State& u,const Vec& ne,const Vec& ar,const Vec& n2){
        std::vector<const Vec*> x={&ne,&ar,&n2,&u.N,&u.ni[0],&u.ni[1],&u.ni[2],&u.ArM,&u.N2A};
        for(const auto& aux:u.aux)x.push_back(&aux);
        std::fill(cells.begin(),cells.end(),Cell{});
        for(const auto& l:links){
            const auto& r=rx.events[l.event];
            for(size_t i=0;i<cells.size();++i){
                double k=r.rate(u.Te[i],u.Tg[i]);
                for(int s:l.external)k*=(*x[s])[i];
                auto& c=cells[i];
                for(auto [s,nu]:r.changes){
                    int a=slot(s);
                    if(a<0)continue;
                    if(l.order==2)c.pool[a]+=nu*k;
                    else if(!l.order)c.source[a]+=nu*k;
                    else if(nu<0)c.sink[a]-=nu*k;
                    else c.gain[a][l.from]+=nu*k;
                }
            }
        }
    }
};
} // namespace ef
