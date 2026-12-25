#pragma once
#include "transport.hpp"

namespace ef {
// Close the low-Mach reacting gas at fixed pressure using the two conserved
// feed equivalents A = number of Ar nuclei and B = number of N nuclei / 2.
// W = A+B is reconstructed from p/(k_B Tg) and the current species counts.
// At a recycling wall the net flux of both elements is zero. A neutral's
// diffusive driving force is the gradient of its fraction per W, so a
// temperature gradient alone does not create fictitious elemental mixing.
struct Mixture {
    const Gas &g;
    bool active;
    double feed,diffusion,pressure,Nin;
    Vec W,bound_molecular_equivalents,convection,ground_flux,tracer_flux,local,ground_molecule_flux;
    Mixture(const Gas& gas,const Values& p):g(gas),active(get(p,"reactive_mixture")!=0),
        feed(get(p,"fraction_n2")),diffusion(get(p,"binary_diffusion",2.e-5)),pressure(get(p,"pressure")),
        Nin(pressure/(kb*get(p,"gas_temperature"))){
        if(!active)return;
        W.resize(g.n);
        bound_molecular_equivalents.resize(g.n);
        convection=g.wind;
        for(double &f:convection)f*=Nin;
        tracer_flux.resize(convection.size());
    }
    void reset(){
        if(!active)return;
        ground_flux=convection;
        std::fill(tracer_flux.begin(),tracer_flux.end(),0.);
    }
    void add(const Vec& flux,double a,double b){
        if(!active)return;
        for(size_t e=0;e<flux.size();++e){
            ground_flux[e]-=(a+b)*flux[e];
            tracer_flux[e]+=b*flux[e];
        }
    }
    // Given each trace molecule and individual ion flux, the remaining
    // feed-equivalent flux must be carried by ground-state Ar and N2.
    // Solve one SG equation for y=N2/(Ar+N2); the other balance then
    // follows from the graph projection of the conserved carrier flux.
    Vec solve(Operator& op,const Vec& ar,const Vec& n2,const Vec& Tg,
              double flow,Values& v,bool diagnostics=false){
        if(!active)return {};
        double ain=std::accumulate(g.inlet.begin(),g.inlet.end(),0.);
        double aout=std::accumulate(g.exit.begin(),g.exit.end(),0.);
        double feed_rate=Nin*flow;
        Vec d(g.n),R(g.n),y(g.n),sink(g.n),source(g.n),discharge(g.n);
        double output=0.;
        int anchor=0;
        for(int i=0;i<g.n;++i){
            R[i]=ar[i]+n2[i];
            require(W[i]>0 && R[i]>.001*W[i],"Ground-state gas depleted beyond the binary mixture model");
            y[i]=n2[i]/R[i];
            double D=diffusion*std::pow(Tg[i]/300.,1.75)*101325./pressure;
            d[i]=R[i]*D;
            double out=flow?feed_rate*g.exit[i]/aout:0.;
            double in=flow?feed_rate*g.inlet[i]/ain:0.;
            double tracer=bound_molecular_equivalents[i]/W[i];
            sink[i]=out*R[i]/W[i];
            source[i]=in*feed-out*tracer;
            double total=(n2[i]+bound_molecular_equivalents[i])/W[i];
            output+=out*total;
            discharge[i]=out*total-in*feed;
            if(g.vol[i]>g.vol[anchor])anchor=i;
        }
        for(size_t e=0;e<g.links.size();++e){
            auto [i,j,di,dj,k,w]=g.links[e];
            source[i]-=tracer_flux[e];source[j]+=tracer_flux[e];
        }
        op.assemble(d,sink,nullptr,false,&ground_flux);
        auto binary=op.edge_flux(y);
        double scale=feed_rate*std::min(feed,1-feed);
        for(size_t e=0;e<g.links.size();++e){
            auto [i,j,di,dj,k,w]=g.links[e];
            double total=binary[e]+tracer_flux[e];
            discharge[i]+=total;discharge[j]-=total;
            scale+=std::abs(binary[e])+std::abs(tracer_flux[e]);
        }

        double residual=0.;
        local.resize(g.n);
        for(int i=0;i<g.n;++i){
            residual+=std::abs(discharge[i]);
            local[i]=2*discharge[i]/g.vol[i];
        }
        v["element_local_error"]=residual/std::max(scale,1.);
        v["Ar_inlet_s"]=feed_rate*(1-feed);
        v["Ar_outlet_s"]=feed_rate-output;
        v["N_atoms_inlet_s"]=2*feed_rate*feed;
        v["N_atoms_outlet_s"]=2*output;
        double drift=flow?output/feed_rate-feed:0.;
        if(!flow){
            double n=0.;
            for(int i=0;i<g.n;++i)n+=g.vol[i]*(n2[i]+bound_molecular_equivalents[i]);
            drift=n/dot(g.vol,W)-feed;
        }
        v["N_element_error"]=feed>0?drift/feed:drift;
        v["Ar_element_error"]=feed<1?-drift/(1.-feed):-drift;
        v["element_error"]=std::max(std::abs(v["Ar_element_error"]),std::abs(v["N_element_error"]));
        ground_molecule_flux=std::move(binary);
        if(diagnostics)return {};
        if(feed==0. || feed==1.)return Vec(g.n,feed);
        Vec trial;
        if(flow)trial=op.solve(source);
        else {
            // No boundary source fixes the inventory in a sealed vessel.
            // Select the null component from the volume-integrated feed.
            double pin=op.a(anchor,anchor);
            op.a(anchor,anchor)+=pin;
            op.factor();
            trial=op.solve_factored(source);
            Vec unit(g.n);unit[anchor]=pin;
            auto null=op.solve_factored(unit);
            double need=0.,derivative=0.;
            for(int i=0;i<g.n;++i){
                need+=g.vol[i]*(feed*W[i]-bound_molecular_equivalents[i]-R[i]*trial[i]);
                derivative+=g.vol[i]*R[i]*null[i];
            }
            require(derivative>0,"Cannot fix the closed-vessel inventory");
            for(int i=0;i<g.n;++i)trial[i]+=need/derivative*null[i];
        }
        for(int i=0;i<g.n;++i){
            if(trial[i]<-1.e-8 || trial[i]>1.+1.e-8)v["mixture_limited"]=1.;
            trial[i]=(R[i]*std::clamp(trial[i],0.,1.)+bound_molecular_equivalents[i])/W[i];
        }
        return trial;
    }
};
} // namespace ef
