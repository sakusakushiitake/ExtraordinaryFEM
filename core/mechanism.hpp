#pragma once
#include "transport.hpp"

namespace ef {

// The fixed ABI through N2_A matches network.FIXED. Extra neutral states
// follow in the same order as the validated, project-local tracer table.
struct Mechanism {
    enum Id{Electron,Ar,Nitrogen2,Atom,ArIon,N2Ion,NIon,ArMeta,N2A,Count};
    struct Tracer {
        std::string name;
        double ar,nitrogen,diffusion,exponent;
        std::array<double,3> wall;
        double mass()const{return amu*(39.948*ar+14.0067*nitrogen);}
    };
    struct Event {
        std::string name;
        double prefactor,exponent,t0,activation,loss_ev,heat_ev,light_ev;
        bool electron;
        Int input;
        std::vector<std::pair<int,int>> changes;
        double vib_ev=0.,integrated=0.;
        Vec local;
        double rate(double Te,double Tg)const{
            double t=electron?Te:Tg;
            return prefactor*(exponent?std::pow(t/t0,exponent):1.)*
                (activation?std::exp(-activation/(electron?t:kb*t/q)):1.);
        }
    };
    std::vector<Tracer> tracers;
    std::vector<Event> events;
    std::vector<Vec> production,destruction;
    Vec energy,heat,light,vib;
    bool track,two_stream;
    struct Wall {
        double T,accommodation,diatomic,atomic;
        std::array<double,3> loss;
    };
    std::array<Wall,3> walls;
    Mechanism(int n,const Fields& data,const Values& p):
        energy(n),heat(n),light(n),vib(n),track(get(p,"rx_track")>0),two_stream(get(p,"rx_two_stream")>0){
        for(int i=0;i<3;++i){
            std::string base="rx_"+std::to_string(i)+"_";
            auto& w=walls[i];
            w.T=get(p,base+"T",get(p,"wall_temperature"));
            w.accommodation=get(p,base+"a",.8);
            w.diatomic=get(p,base+"N2ion");
            w.atomic=get(p,base+"Nion",1.);
            for(int s=0;s<3;++s)w.loss[s]=get(p,base+"s"+std::to_string(s),s==2?get(p,"wall_n_recombination"):1.);
        }
        for(const auto& [key,a]:data)if(key.starts_with("rx_tracer_")){
            require(a.size()==8 && a[0]>=0 && a[0]<32 && a[1]+a[2]>0 && a[3]>0,"Invalid tracer definition");
            size_t i=(size_t)a[0];
            if(i>=tracers.size())tracers.resize(i+1);
            tracers[i]={key.substr(10),a[1],a[2],a[3],a[4],{a[5],a[6],a[7]}};
        }
        for(const auto& t:tracers)require(!t.name.empty(),"Incomplete tracer table");
        size_t count=tracers.size()+Count;
        for(const auto& [key,a]:data)if(key.starts_with("rx_event_")){
            // 9-float header with vib_ev; the legacy 8-float header implies vib_ev=0.
            size_t head=a.size()==9+count*2?9:8;
            require(a.size()==head+count*2 && a[0]>=0 && a[2]>0,"Invalid mass-action reaction");
            Event r{};
            r.name=key.substr(9);r.prefactor=a[0];r.exponent=a[1];r.t0=a[2];
            r.activation=a[3];r.electron=(a[4]!=0);r.loss_ev=a[5];r.heat_ev=a[6];r.light_ev=a[7];
            if(head==9)r.vib_ev=a[8];
            for(int s=0;s<(int)count;++s){
                double x=a[head+2*s],y=a[head+1+2*s];
                require(x>=0 && x<=3 && y>=0 && y<=8,"Bad reaction stoichiometry");
                int in=(int)x,out=(int)y;
                for(int k=0;k<in;++k)r.input.push_back(s);
                if(out!=in)r.changes.emplace_back(s,out-in);
            }
            require(!r.input.empty() && r.input.size()<=3,"Only first- through third-order reactions are supported");
            if(track)r.local.resize(n);
            events.push_back(std::move(r));
        }
        production.assign(count,Vec(n));destruction.assign(count,Vec(n));
    }
    double probability(int j,int side)const{
        return j<3?walls[side].loss[j]:tracers[j-3].wall[side];
    }
    double arrival(int j,int side)const{
        return two_stream?1./(1.-.5*probability(j,side)):1.;
    }
    template<class State> void evaluate(const State& u,const Vec& atoms,const Vec& molecules,
               const Vec& electrons,const Vec& volume){
        std::vector<const Vec*> density={&electrons,&atoms,&molecules,&u.N,&u.ni[0],&u.ni[1],&u.ni[2],&u.ArM,&u.N2A};
        for(const auto& x:u.aux)density.push_back(&x);
        for(auto* list:{&production,&destruction})for(auto& v:*list)std::fill(v.begin(),v.end(),0.);
        for(auto* v:{&energy,&heat,&light,&vib})std::fill(v->begin(),v->end(),0.);
        // Positivity-preserving semi-implicit chemical sinks. The product
        // excluding one reactant is defined even at zero initial density.
        for(auto& r:events){
            r.integrated=0;
            if(r.prefactor==0)continue;
            for(size_t i=0;i<volume.size();++i){
                double k=r.rate(u.Te[i],u.Tg[i]),rate=k;
                for(int a:r.input)rate*=(*density[a])[i];
                if(!std::isfinite(rate))throw std::runtime_error("Nonfinite reaction rate for "+r.name);
                for(auto [s,nu]:r.changes){
                    if(nu>0)production[s][i]+=nu*rate;
                    else {
                        bool skipped=false;
                        double frequency=-nu*k;
                        for(int a:r.input){
                            if(a==s&&!skipped){skipped=true;continue;}
                            frequency*=(*density[a])[i];
                        }
                        destruction[s][i]+=frequency;
                    }
                }
                r.integrated+=volume[i]*rate;
                energy[i]+=rate*r.loss_ev;heat[i]+=rate*r.heat_ev;light[i]+=rate*r.light_ev;
                vib[i]+=rate*r.vib_ev;
                if(track)r.local[i]=rate;
            }
        }
    }
    void diagnostics(Output& out,const Gas& g)const{
        for(const auto& r:events){
            out.stats["event_"+r.name+"_s"]=r.integrated;
            if(track)out.nodes["rate_"+r.name]=g.m.extend(r.local);
        }
        out.stats["reaction_radiation_W"]=q*dot(light,g.vol);
        out.stats["reaction_heat_W"]=q*dot(heat,g.vol);
        out.stats["reaction_electron_loss_W"]=q*dot(energy,g.vol);
        out.stats["reaction_vib_W"]=q*dot(vib,g.vol);
        if(track){
            Vec p=light;
            for(double& w:p)w*=q;
            out.nodes["q_radiation"]=g.m.extend(p);
        }
    }
};
} // namespace ef
