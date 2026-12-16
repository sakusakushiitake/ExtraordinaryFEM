#pragma once
#include "fields.hpp"

namespace ef {
// Ion response in charge coordinates, following the step formulation
// of Elgendy et al. (arXiv:1306.1664, eqs. 64-68). y is integrated
// positive ion charge starting at the electrode, divided by e n_s lambda_D.
// Speed is inward in units of the entering Bohm speed. Fields are in
// Te/lambda_D. Spatial ionization inside the sheath is neglected.
struct IonProfile {
    Vec speed,x,dv,V;
    double dy=0,ld=0,qref=0;
    bool active()const{return !V.empty();}
    void build(const Vec& sorted_charge,int cells,double temperature,double n,double A,double mfp){
        ld=std::sqrt(eps0*temperature/(n*q));
        qref=n*q*A*ld;
        if(sorted_charge.empty())return;
        dy=sorted_charge.back()/cells;
        require(cells>=16 && cells<=1024 && dy>0 && mfp>0,"Invalid sheath profile grid");
        speed.resize(cells+1);x.resize(cells+1);dv.resize(cells+1);V.resize(cells+1);
        double drag=ld/mfp;
        int k=(int)sorted_charge.size(),N=k;
        double sum=0.;
        speed[cells]=1.;
        for(int i=cells;i>0;--i){
            // Mean of the positive part of (Q(t)-y). One sorted sweep.
            double y=(i-.5)*dy;
            while(k>0 && sorted_charge[k-1]>y)sum+=sorted_charge[--k];
            double field=std::max(0.,(sum-(N-k)*y)/N);
            // Exact update for du/d(-y) = field - drag*u^2
            // at constant midpoint force. Includes collisionless limit.
            double alpha=std::sqrt(field*drag);
            double step=alpha*dy<1.e-7?dy:std::tanh(alpha*dy)/alpha;
            speed[i-1]=(speed[i]+step*field)/(1.+step*drag*speed[i]);
        }
        // dV/dQ is proportional to thickness. Use one Debye length
        // as the limiting differential capacitance at collapse.
        x[0]=0.;V[0]=0.;dv[0]=1.;
        for(int i=1;i<=cells;++i){
            x[i]=x[i-1]+dy*.5*(speed[i]+speed[i-1]);
            dv[i]=std::hypot(x[i],1.);
            V[i]=V[i-1]+dy*.5*(dv[i]+dv[i-1]);
        }
    }
    double charge(double voltage)const{
        if(voltage<=0.)return qref*voltage;
        int i=(int)(std::upper_bound(V.begin(),V.end(),voltage)-V.begin())-1;
        double m=i+1==(int)V.size()?1.:(dv[i+1]-dv[i])/dy;
        double delta=voltage-V[i];
        return qref*(dy*i+2*delta/(dv[i]+std::sqrt(sq(dv[i])+2*m*delta)));
    }
    double interpolate(const Vec& data,double y)const{
        if(y<=0.)return data[0];
        int n=(int)data.size()-1;
        if(y>=dy*n)return data.back()+y-dy*n;
        int i=std::min(n-1,int(y/dy));
        return data[i]+(y/dy-i)*(data[i+1]-data[i]);
    }
    double width(double voltage)const{return ld*interpolate(x,charge(voltage)/qref);}
    double capacitance(double Q,double temperature)const{
        return qref/(temperature*interpolate(dv,Q/qref));
    }
    void record(Output& out,const std::string& electrode,double vB,double ns,double area)const{
        if(!active())return;
        std::string name="sheath_"+electrode;
        auto& pos=out.series[name+"_x"];
        auto& v=out.series[name+"_speed"];auto& n=out.series[name+"_ni"];
        auto& y=out.series[name+"_charge_area"];
        for(size_t i=0;i<x.size();++i){
            pos.push_back(ld*x[i]);v.push_back(vB*speed[i]);n.push_back(ns/speed[i]);y.push_back(i*dy*qref/area);
        }
        out.stats[name+"_wall_speed"]=v[0];
        out.stats[name+"_extent"]=pos.back();
        out.stats[name+"_debye"]=ld;
        out.stats[name+"_transit"]=y.back()/(q*ns*vB);
    }
};
// The ion response depends on the distribution of charge over a period,
// not its phase origin. Relax sorted values across nonlinear outer iterates.
inline double relax_profile(Vec &old,Vec next,double weight){
    for(double& v:next)v=std::max(0.,v);
    std::sort(next.begin(),next.end());
    require(!next.empty() && next.back()>0.,"No positive ion sheath excursion");
    if(old.size()!=next.size()){old=std::move(next);return 1.;}
    double error=0.;
    for(size_t i=0;i<old.size();++i){
        double d=next[i]-old[i];
        error=std::max(error,std::abs(d));
        old[i]+=weight*d;
    }
    return error/next.back();
}
} // namespace ef
