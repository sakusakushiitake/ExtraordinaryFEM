#include "reaction_network.hpp"

namespace ef::chem {
// Mass flux across an oriented face, in kg/s. Both adjacent volumes use
// this same array. X are mole fractions; the correction uses mass fractions.
Vec face_flux(const Vec& left,const Vec& right,const Vec& mass,const Vec& D,
              double number,double area_dx,double mdot,Vec& diff){
    size_t n=D.size();
    Vec y(n);
    double mean=0.,sum=0.;
    for(size_t k=0;k<n;++k){
        y[k]=.5*mass[k]*(left[k]+right[k]);
        mean+=y[k];
        diff[k]=-mass[k]*number*area_dx*D[k]*(right[k]-left[k]);
        sum+=diff[k];
    }
    for(size_t k=0;k<n;++k){
        y[k]/=mean;
        diff[k]-=y[k]*sum;
    }
    auto carrier=std::max_element(y.begin(),y.end())-y.begin();
    diff[carrier]-=std::accumulate(diff.begin(),diff.end(),0.);
    for(size_t k=0;k<n;++k)y[k]=mdot*y[k]+diff[k];
    return y;
}

// Steady low-Mach ideal neutral mixture. A normal grid has an explicit
// wall node and a prescribed reservoir at x=0. Axial cells are centred,
// with prescribed total feed and zero diffusive flux at the exhaust.
Fields reacting_flow(const Network& net,const Values& p,const Fields& data){
    int n=net.gas;
    bool axial=get(p,"axial")!=0;
    auto& area=data.at("area");
    auto& perimeter=data.at("perimeter");
    auto& temperature=data.at("temperature");
    auto& inlet=data.at("inlet");
    auto& D=data.at("D");
    auto& seed=data.at("coverage");
    int cells=int(area.size());
    require(cells>=2 && cells<=512 && cells*(n-1)<=512,"1D reference solver dimension limit");
    nonnegative(area,cells);nonnegative(perimeter,cells);nonnegative(temperature,cells);
    nonnegative(D,n);nonnegative(inlet,n);nonnegative(seed,net.surf);
    require(std::abs(std::accumulate(inlet.begin(),inlet.end(),0.)-1.)<1.e-12,"Invalid inlet fractions");
    double dx=p.at("length")/cells,P=p.at("pressure"),mu=p.at("viscosity"),gap=p.at("gap");
    double sigma=p.at("cross_section"),mdot=p.at("inlet_mass_flow"),Te=p.at("Te");
    require(dx>0 && P>0 && mu>0 && sigma>0 && gap>0 && (!axial || mdot>0),"Invalid flow boundary");
    for(int k=0;k<n;++k)require(D[k]>0 && !net.invariants[net.nel][k],"Only neutral gas transport in C1");
    int carrier=int(std::max_element(inlet.begin(),inlet.end())-inlet.begin());
    double avg=0.;
    for(int i=0;i<n;++i)avg+=inlet[i]*net.mass[i];
    Vec Y(n);
    for(int i=0;i<n;++i)Y[i]=net.mass[i]*inlet[i]/avg;
    int dim=(n-1)*cells;
    Vec unknown(dim),number(cells),wall_area(cells),volume(cells),coord(cells);
    std::vector<Vec> X(cells,Vec(n)),bulk(cells,Vec(n)),wall_flux(cells,Vec(n));
    Vec mface(cells+1),rho(cells),net_wall(cells),deposit(cells),ads(cells),pi_cell(cells);
    Vec solid(cells*(net.n-n-net.surf)),theta(cells*net.surf);
    Vec face((cells+1)*n),diff(face.size()),balance(n);
    double scale=axial?mdot:0.;
    for(int i=0;i<cells;++i){
        require(temperature[i]>0 && area[i]>0,"Nonpositive area or temperature");
        number[i]=P/(kb*temperature[i]);
        coord[i]=dx*(i+(axial?.5:1.));
        volume[i]=area[i]*dx*(!axial && i==cells-1?.5:1.);
        wall_area[i]=axial?dx*perimeter[i]:(i==cells-1?area[i]:0.);
        scale=std::max(scale,number[i]*avg*area[i]*norm_inf(D)/(dx*cells));
        for(int k=0,l=i*(n-1);k<n;++k)if(k!=carrier)unknown[l++]=inlet[k];
    }
    bool prescribed=std::none_of(net.events.begin(),net.events.end(),[](const Event& e){
        return e.wall && (!e.orders.empty() || !e.third.empty());
    });
    auto residual=[&](const Vec& y,Vec& r){
        Vec density(n);
        for(int i=0;i<cells;++i){
            double rest=1.;
            for(int k=0,l=i*(n-1);k<n;++k)if(k!=carrier){
                X[i][k]=y[l++];rest-=X[i][k];
                if(X[i][k]<0.)return false;
            }
            if(rest<0.)return false;
            X[i][carrier]=rest;
            rho[i]=0.;
            for(int k=0;k<n;++k){
                density[k]=number[i]*X[i][k];
                rho[i]+=density[k]*net.mass[k];
            }
            auto rates=net.evaluate(density,temperature[i],Te);
            for(int k=0;k<n;++k)bulk[i][k]=net.mass[k]*rates.source[k]*volume[i];
            if(wall_area[i]>0.){
                auto w=net.wall(density,seed,get(p,"surface_dt"),temperature[i],Te);
                auto& m=w.at("mass");
                net_wall[i]=m[0];ads[i]=m[1];deposit[i]=m[2];
                for(int k=0;k<n;++k)wall_flux[i][k]=net.mass[k]*w.at("net_gas_flux")[k]*wall_area[i];
                for(int k=0;k<net.surf;++k)theta[i*net.surf+k]=w.at("coverage")[k];
                for(size_t k=0;k<w.at("solid").size();++k)solid[i*w.at("solid").size()+k]=w.at("solid")[k];
            }
        }
        mface[0]=axial?mdot:net_wall.back()*area.back();
        for(int i=0;i<cells;++i){
            mface[i+1]=mface[i]-wall_area[i]*net_wall[i];
            if(axial && i==0){
                for(int k=0;k<n;++k)face[k]=mdot*Y[k];
            }else{
                double af=i?.5*(area[i]+area[i-1]):area[0];
                double count=i?.5*(number[i]+number[i-1]):number[0];
                Vec j(n);
                auto flux=face_flux(i?X[i-1]:inlet,X[i],net.mass,D,count,af/dx,mface[i],j);
                for(int k=0;k<n;++k){face[i*n+k]=flux[k];diff[i*n+k]=j[k];}
            }
        }
        if(axial && prescribed)require(mface.back()>=0,"Insufficient feed or exhaust backflow");
        for(int k=0;k<n;++k)face[cells*n+k]=mface.back()*net.mass[k]*X.back()[k]*number.back()/rho.back();
        std::fill(balance.begin(),balance.end(),0.);
        for(int i=0;i<cells;++i)for(int k=0,l=i*(n-1);k<n;++k){
            double b=species_residual(face[(i+1)*n+k],face[i*n+k],wall_flux[i][k],bulk[i][k]);
            balance[k]+=b;
            if(k!=carrier)r[l++]=b/scale;
        }
        return true;
    };
    // Small verification grids only. Difference the complete discrete face
    // residual, including nonlocal mass-flow and site feedback.
    Vec r(dim);
    int it=0;
    for(;;++it){
        require(residual(unknown,r),"Invalid mole fraction");
        double error=norm_inf(r);
        if(error<1.e-12)break;
        require(it<40,"1D Newton iteration failed");
        Vec J(dim*dim),shifted(dim);
        for(int j=0;j<dim;++j){
            Vec x=unknown;
            double h=1.e-7;
            x[j]+=h;
            if(!residual(x,shifted)){
                x[j]-=2*h;h=-h;
                require(residual(x,shifted),"No feasible 1D difference step");
            }
            for(int i=0;i<dim;++i)J[i*dim+j]=(shifted[i]-r[i])/h;
        }
        auto delta=LocalLU(std::move(J),dim).solve(r);
        double step=1.;
        for(;;step*=.5){
            require(step>1.e-10,"1D positivity line search failed");
            Vec x=unknown;
            for(int j=0;j<dim;++j)x[j]-=step*delta[j];
            if(residual(x,shifted) && norm_inf(shifted)<error){unknown=std::move(x);break;}
        }
    }
    require(!axial || mface.back()>=0,"Insufficient feed or exhaust backflow");
    Vec fractions,mean_path(cells),kn_rho(cells),kn_T(cells),kn_gap(cells),speed(cells),stefan(cells);
    double drop=0.;
    for(int i=cells-1;i>=0;--i){
        speed[i]=(axial?.5*(mface[i]+mface[i+1]):mface[i])/(rho[i]*area[i]);
        stefan[i]=net_wall[i]/rho[i];
        // Fully developed circular-tube closure, fixed exhaust pressure.
        double dp=axial?8*pi*mu*speed[i]*dx/area[i]:0.;
        pi_cell[i]=drop+.5*dp;drop+=dp;
        mean_path[i]=1./(std::sqrt(2.)*sigma*number[i]);
        int a=std::max(0,i-1),b=std::min(cells-1,i+1);
        auto kn=[&](const Vec& f){return mean_path[i]*std::abs(f[b]-f[a])/((b-a)*dx*f[i]);};
        kn_rho[i]=kn(rho);kn_T[i]=kn(temperature);kn_gap[i]=mean_path[i]/gap;
    }
    for(auto& x:X)fractions.insert(fractions.end(),x.begin(),x.end());
    return {{"x",coord},{"fractions",fractions},{"mass_flow",mface},{"mass_fluxes",face},{"diffusion",diff},
            {"balance",balance},{"pressure_delta",pi_cell},{"velocity",speed},{"density",rho},
            {"stefan_velocity",stefan},{"wall_area",wall_area},{"net",net_wall},{"ads_storage",ads},
            {"solid_mass",deposit},{"solid",solid},{"coverage",theta},{"mean_free_path",mean_path},
            {"Kn_gap",kn_gap},{"Kn_rho",kn_rho},{"Kn_T",kn_T},
            {"stats",{double(it),norm_inf(r),drop,P,scale}}};
}
} // namespace ef::chem
