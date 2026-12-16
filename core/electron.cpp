#include "electron.hpp"

namespace ef::kinetic {
ETable::ETable(double step,const Int& gases,const Int& types,const Vec& thresholds,const std::vector<Vec>& xs,bool anisotropic):
    forward(anisotropic),de(step),n(xs.empty()?0:static_cast<int>(xs[0].size())),partial(n){
    require(de>0 && n>=16 && n<=50000 && gases.size()==xs.size() && types.size()==xs.size() &&
            thresholds.size()==xs.size() && xs.size()<=1024,"Invalid collision data");
    std::array<Int,3> channels;
    for(size_t i=0;i<xs.size();++i){
        require(gases[i]>=0 && gases[i]<3 && types[i]>=Momentum && types[i]<=DissociativeIonization
            && thresholds[i]>=0 && (int)xs[i].size()==n,"Invalid electron reaction");
        channels[gases[i]].push_back((int)i);
    }
    start.reserve(3*n+1);
    for(int j=0;j<n;++j){
        double vmax=std::sqrt(2*q*de*(j+1)/me);
        for(int gas=0;gas<3;++gas){
            start.push_back((int)choices.size());
            ELevel& b=partial[j][gas];
            for(int i:channels[gas]){
                double s=xs[i][j],h=thresholds[i];int kind=types[i];
                require(s>=0 && std::isfinite(s),"Invalid electron cross section");
                if(!s || (j+.5)*de<h)continue;
                // Input elastic cross sections are momentum-transfer data.
                // Convert BEFORE computing the null-collision majorant.
                if(forward && kind==Momentum)s/=vs_transfer((j+.5)*de);
                b.total+=s;b.loss+=s*h;
                if(kind==Ionization)b.ion+=s;
                if(kind==DissociativeIonization)b.di+=s;
                if(kind==Dissociation)b.diss+=s;
                if(kind==Metastable)b.meta+=s;
                choices.push_back({b.total,ElectronEvent{gas,kind,h}});
            }
            nu_max[gas]=std::max(nu_max[gas],b.total*vmax);
        }
    }
    start.push_back((int)choices.size());
}

bool ETable::collide(const Densities& N,double tg,double upper,V3& v,V3& daughter,
                     Random& rng,ElectronEvent& ev,bool opb)const{
    double speed=v.norm(),energy=.5*me/q*speed*speed;
    if(!(speed>0.) || energy>=n*de)return false;
    int j=bin(energy);
    double x=upper*rng.uniform()/speed;
    for(int gas=0;gas<3;++gas){
        double s=partial[j][gas].total*N[gas];
        if(x>=s){x-=s;continue;}
        double target=x/N[gas];
        auto first=choices.begin()+start[3*j+gas],last=choices.begin()+start[3*j+gas+1];
        auto it=std::lower_bound(first,last,target,[](const Choice& c,double a){return c.sigma<a;});
        if(it==last || it->event.loss>energy)return false;
        ev=it->event;
        if(ev.type==Momentum){
            auto M=gas_mass[gas];
            V3 b=thermal_velocity(rng,std::sqrt(kb*tg/M));
            v=forward?forward_elastic(v,b,M,(j+.5)*de,rng):elastic(v,b,me,M,rng);
        }else if(ev.creates_ion()){
            double available=energy-ev.loss;
            if(opb && gas<2){
                double secondary=opb_secondary(available,gas==0?10.:13.,rng.uniform());
                v=random_unit(rng)*std::sqrt(2*(available-secondary)*q/me);
                daughter=random_unit(rng)*std::sqrt(2*secondary*q/me);
            }else{
                double u=std::sqrt(available*q/me);
                v=random_unit(rng)*u;
                daughter=random_unit(rng)*u;
            }
        }else v=random_unit(rng)*std::sqrt(2*(energy-ev.loss)*q/me);
        return true;
    }
    return false;
}
} // namespace ef::kinetic
