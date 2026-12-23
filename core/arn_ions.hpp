#pragma once
#include "spacecharge.hpp"

namespace ef {
// Conditional ion kinetics. The uncertain channels must be chosen explicitly.
// The electron and neutral equations use the same event frequencies as the
// implicit positive-ion block. Slots 5,6,7 are ArN+, ArN2+, Ar2+.
struct ArNIonKinetics {
    double association,breakup,split,attach,ct,cross,dr1,dr2,dimer;
    Vec ar2,hot,transfer,form,reverse,convert,capture,capture_N,alpha_prefactor;

    ArNIonKinetics(int n,const Values& p)
        :association(get(p,"arn2_assoc_m6_s")),breakup(get(p,"arn2_break_m3_s")),
         split(get(p,"arn2_to_arn_s")),attach(get(p,"arn_to_arn2_m6_s")),
         ct(get(p,"arn_plus_ct_m3_s")),cross(get(p,"arn_plus_cross_section_m2")),
         dr1(get(p,"arn_plus_dr_m3_s")),dr2(get(p,"arn2_plus_dr_m3_s")),
         dimer(get(p,"ar2_assoc_scale",1.)),ar2(n),hot(n),transfer(n),form(n),reverse(n),
         convert(n,split),capture(n),capture_N(n),alpha_prefactor(n){
        for(double k:{association,breakup,split,attach,ct,cross,dr1,dr2,dimer})
            require(std::isfinite(k) && k>=0.,"Invalid Ar-N reaction coefficient");
    }
    void update(int i,double Tg,double Ar,double N2,double N){
        double M=Ar+N2;
        ar2[i]=dimer*2.5e-43*(300./Tg)*Ar*Ar;
        alpha_prefactor[i]=8.5e-13*std::pow(q/(300.*kb),-.67)*std::pow(Tg/300.,-.58);
        transfer[i]=ct*Ar;
        form[i]=association*Ar*M;
        reverse[i]=breakup*M;
        capture_N[i]=attach*M;
        capture[i]=capture_N[i]*N;
        if(cross>0.){
            // Constant cross section only within the observed energy
            // window. This is not a thermal charge-transfer coefficient.
            double mu=masses[0]*masses[1]/(masses[0]+masses[1]);
            double a=8.2*q/(kb*Tg),b=41.2*q/(kb*Tg);
            double weight=(1.+a)*std::exp(-a)-(1.+b)*std::exp(-b);
            hot[i]=N2*cross*std::sqrt(8.*kb*Tg/(pi*mu))*weight;
        }
    }
    double alpha(int i,double Te)const{return alpha_prefactor[i]*std::pow(Te,-.67);}
    double removal(int i,double Te,const IonVecs& ion)const{
        return dr1*ion[5][i]+dr2*ion[6][i]+alpha(i,Te)*ion[7][i];
    }
    void add(Continuity& c,const Vec& ne)const{
        for(size_t i=0;i<ne.size();++i){
            c.loss[5][i]=dr1*ne[i];
            c.loss[6][i]=dr2*ne[i];
            c.loss[7][i]=alpha(int(i),c.temperature[i])*ne[i];
        }
        auto edge=[&](int a,int b,const Vec& rates){
            if(std::any_of(rates.begin(),rates.end(),[](double k){return k>0.;}))
                c.transfers.push_back({a,b,rates});
        };
        edge(0,7,ar2);edge(0,5,hot);edge(1,5,transfer);edge(1,6,form);
        edge(6,1,reverse);edge(6,5,convert);edge(5,6,capture);
    }
    void neutral(int i,int j,double Te,double ne,const IonVecs& ion,double& f,double& s)const{
        // Ar2+ + e -> Ar* + Ar. The second atom and all ground-state
        // molecules are returned through the elemental inventories.
        if(j==0)f+=alpha(i,Te)*ne*ion[7][i];
        if(j==2){
            // N is released by both routes to ArN+, by loss of one N
            // from ArN2+ and by DR. The inverse capture consumes one N.
            f+=hot[i]*ion[0][i]+transfer[i]*ion[1][i]+split*ion[6][i]+dr1*ne*ion[5][i];
            s+=capture_N[i]*ion[5][i];
        }
    }
    // Integrate a second, species-by-species inventory check on the final
    // state. It includes physical storage, not the iterations within a step.
    void audit(const IonVecs& ion,const Vec& Te,const Vec& ne,const Gas& g,const IonVecs& surface,
               const IonVecs* previous,double inv_step,Values& out)const{
        auto rate=[&](int a,const Vec& freq){
            double total=0.;
            for(int i=0;i<g.n;++i)total+=ion[a][i]*freq[i]*g.vol[i];
            return total;
        };
        double bombard=rate(0,hot),exchange=rate(1,transfer),assoc=rate(1,form),
               lost=rate(6,reverse),fragment=rate(6,convert),trapped=rate(5,capture),
               argon=rate(0,ar2);
        out["arn_hot_s"]=bombard;
        out["arn_ct_s"]=exchange;
        out["arn2_assoc_s"]=assoc;
        out["arn2_break_s"]=lost;
        out["arn2_to_arn_s"]=fragment;
        out["arn_to_arn2_s"]=trapped;
        out["ar2_assoc_s"]=argon;
        double worst=0.;
        for(int k=5;k<=7;++k){
            double from=k==5?bombard+exchange+fragment:(k==6?assoc+trapped:argon);
            double to=k==5?trapped:(k==6?lost+fragment:0.);
            double dr=0.,wall=0.,change=0.;
            for(int i=0;i<g.n;++i){
                double a=k==5?dr1:(k==6?dr2:alpha(i,Te[i]));
                dr+=a*ne[i]*ion[k][i]*g.vol[i];
                wall+=surface[k][i]*g.wall[i];
                if(previous)change+=(ion[k][i]-(*previous)[k][i])*inv_step*g.vol[i];
            }
            std::string name=ion_names[k];
            out[name+"_recomb_s"]=dr;
            out[name+"_source_s"]=from;
            out[name+"_transfer_out_s"]=to;
            if(previous)out[name+"_storage_s"]=change;
            double error=(from-to-dr-wall-change)/std::max({from,to+dr+wall,std::abs(change),1.});
            out[name+"_balance_error"]=error;
            worst=std::max(worst,std::abs(error));
        }
        out["arn_balance_error"]=worst;
    }
};
} // namespace ef
