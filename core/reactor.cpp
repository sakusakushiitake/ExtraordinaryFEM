#include "reaction_network.hpp"

namespace ef::chem {
// Well-mixed backward Euler. The pressure controller solves for the actual
// exhaust volume rate at vessel conditions (not standard cubic centimetres).
Fields reactor(const Network& net,const Values& p,const Fields& input){
    int n=net.gas;
    auto c=input.at("density"),coverage=input.at("coverage"),feed=input.at("feed");
    nonnegative(c,n);nonnegative(feed,n);nonnegative(coverage,net.surf);
    double V=p.at("volume"),A=p.at("area"),dt=p.at("dt"),T=p.at("Tg"),Te=p.at("Te");
    double pressure=get(p,"pressure"),Tin=get(p,"inlet_temperature",T);
    require(pressure>=0 && std::isfinite(pressure+V+A+dt+T+Te+Tin),"Nonfinite reactor settings");
    bool open=pressure>0.,thermal=get(p,"adiabatic")!=0;
    const bool trace=get(p,"trace_convergence")!=0.;
    require(dt>0 && V>0 && A>=0 && T>0 && Tin>0 && Te>0 && p.at("steps")>=1 &&
            p.at("steps")<=100000 && !(thermal && open),"Invalid reactor settings");
    int size=n+int(open || thermal);
    double h=get(p,"surface_transient")?dt:0.;
    Vec solid(net.n-n-net.surf),outlet(n),storage(net.surf),energy(5),interface_energy(5),transfer(n);
    double max_error=0.,heat_in=0.,heat_out=0.,outflow=0.,time=0.;
    int iterations=0;
    auto internal=[&](const Vec& state,double temp,bool stream=false){
        double U=0.;
        for(int i=0;i<n;++i)
            U+=state[i]*(q*net.formation[i]+kb*temp*(net.cv[i]+double(stream)));
        return U;
    };
    double U0=V*internal(c,T);
    Fields wall;
    Rates rates(net.n,0);
    for(int step=0;step<int(p.at("steps"));++step){
        // The last component is dt*Qout/V or T/Told.
        double scale=std::max(1.,norm_inf(c));
        if(open)scale=std::max(scale,pressure/(kb*T));
        Vec x(size),J(size*size),r(size),trial(n);
        for(int i=0;i<n;++i)x[i]=c[i]/scale;
        if(thermal)x[n]=1.;
        auto residual=[&](const Vec& y,bool jac){
            for(int i=0;i<n;++i)trial[i]=y[i]*scale;
            double temp=thermal?T*y[n]:T;
            rates=net.evaluate(trial,temp,Te);
            wall=net.wall(trial,coverage,h,temp,Te);
            auto& flux=wall.at("net_gas_flux");
            double flow=open?y[n]:0.;
            for(int i=0;i<n;++i){
                r[i]=(1.+flow)*y[i]-c[i]/scale-dt/scale*(rates.source[i]+(feed[i]-A*flux[i])/V);
                if(jac){
                    for(int k=0;k<n;++k)
                        J[i*size+k]=(i==k?1.+flow:0.)-dt*(rates.jac[i*net.n+k]-A/V*wall.at("jacobian")[i*n+k]);
                    if(open)J[i*size+n]=y[i];
                }
            }
            if(open){
                r[n]=-pressure/(kb*T*scale);
                for(int i=0;i<n;++i){
                    double a=i==get(p,"electron",-1.)?0.:1.;
                    r[n]+=a*y[i];
                    if(jac)J[n*size+i]=a;
                }
            }
            if(thermal){
                // Total energy includes formation, adsorbate and solid inventory.
                // Internal gas heating must not be added a second time.
                double E=V*(internal(trial,temp)-internal(c,T));
                auto& w=wall.at("energy_ev");
                E+=dt*q*(V*(rates.energy[2]+rates.energy[3])+A*(w[2]+w[3]));
                for(int j=n;j<net.n;++j)
                    E+=q*A*net.formation[j]*dt*(j<n+net.surf?wall.at("surface_storage")[j-n]:wall.at("solid")[j-n-net.surf]);
                r[n]=E/(V*scale*kb*T);
            }
            double worst=norm_inf(r);
            // Do not drop a small, newly produced species when the bath
            // dominates the total density. Scale only the merit function,
            // preserving the exact physical residual and Jacobian.
            if(trace)for(int i=0;i<n;++i)
                worst=std::max(worst,std::abs(r[i])/std::max({1.e-12,c[i]/scale,y[i]}));
            return worst;
        };
        for(int it=0;;++it){
            double error=residual(x,true);
            if(error<2.e-13){max_error=std::max(max_error,error);break;}
            require(it<60,"0D Newton failed");
            ++iterations;
            Vec rhs=r;
            if(thermal){
                // Only the energy row and temperature column require additional
                // evaluations, including T-dependent surface kinetics.
                for(int j=0;j<size;++j){
                    Vec y=x;
                    double delta=1.e-7*std::max(1.,y[j]);
                    y[j]+=delta;
                    residual(y,false);
                    J[n*size+j]=(r[n]-rhs[n])/delta;
                    if(j==n)for(int i=0;i<n;++i)J[i*size+j]=(r[i]-rhs[i])/delta;
                }
            }
            auto d=LocalLU(J,size).solve(rhs);
            double a=1.;
            for(int i=0;i<n;++i)if(d[i]>x[i])a=std::min(a,.995*x[i]/d[i]);
            if(thermal && d[n]>0)a=std::min(a,.8*x[n]/d[n]);
            bool accepted=false;
            for(int j=0;j<32 && a>0.;++j,a*=.5){
                Vec y=x;
                for(int i=0;i<size;++i)y[i]-=a*d[i];
                if(residual(y,false)<error){x=std::move(y);accepted=true;break;}
            }
            require(accepted,"No positive 0D Newton step");
        }
        if(thermal)T*=x[n];
        if(open){
            require(x[n]>=0.,"Pressure control would require backflow");
            outflow=x[n]*V/dt;
        }
        c=trial;
        coverage=wall.at("coverage");
        for(int i=0;i<n;++i){
            outlet[i]+=dt*outflow*c[i];
            transfer[i]+=dt*A*wall.at("net_gas_flux")[i];
        }
        for(int i=0;i<net.surf;++i)storage[i]+=dt*A*wall.at("surface_storage")[i];
        for(size_t i=0;i<solid.size();++i)solid[i]+=dt*A*wall.at("solid")[i];
        for(int i=0;i<5;++i){
            energy[i]+=q*dt*V*rates.energy[i];
            interface_energy[i]+=q*dt*A*wall.at("energy_ev")[i];
        }
        heat_in+=dt*internal(feed,Tin,true);
        heat_out+=dt*outflow*internal(c,T,true);
        time+=dt;
    }
    double U=V*internal(c,T),inventory=0.,total=0.;
    for(int i=0;i<net.surf;++i)inventory+=storage[i]*net.formation[n+i]*q;
    for(size_t i=0;i<solid.size();++i)inventory+=solid[i]*net.formation[n+net.surf+i]*q;
    for(int i=0;i<n;++i)if(i!=get(p,"electron",-1.))total+=c[i];
    double lost=energy[2]+energy[3]+interface_energy[2]+interface_energy[3];
    return {{"density",c},{"coverage",coverage},{"solid_count",solid},{"surface_change",storage},
            {"exhaust_count",outlet},{"to_wall",transfer},{"volume_J",energy},{"wall_J",interface_energy},
            {"thermal_J",{U0,U,inventory,heat_in,heat_out,lost,U-U0+inventory-heat_in+heat_out+lost}},
            {"state",{time,T,total*kb*T,outflow,max_error,double(iterations)}}};
}
} // namespace ef::chem
