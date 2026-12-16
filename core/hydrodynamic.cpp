#include "fields.hpp"
#include "tm_shape.hpp"
#include "reduced.hpp"

namespace ef {
#include "pole_table.inc"
// exp(+i wt). Linear barotropic closure about a fixed, nonuniform
// equilibrium. Unknowns H_phi and x = w eps0 chi with
//     J = sigma (E + grad chi),   i w eps0 k_s^2 chi = div J.
// Electron pressure is confined to the gas, with J.n = 0 (hard wall).
// There is no electron inertia correction at the chamber wall.
void Wave::pressure(const Vec& n,const Vec& T,double gamma){
    require(thermal() && gamma>0. && gamma<=3. && n.size()==m.node.size() && T.size()==n.size(),
            "Invalid longitudinal plasma response");
    require(!n.empty(),"Missing pressure domain");
    size_t count=(s.n-m.n)/n.size()-1;
    poles=count?&kinetic_poles(int(count)):nullptr;
    screening.resize(n.size());
    thermal_weight.resize(n.size());
    for(size_t j=0;j<n.size();++j){
        require(n[j]>=0. && std::isfinite(n[j]) && T[j]>0. && std::isfinite(T[j]),
                "Invalid density or temperature for the pressure response");
        screening[j]=q*n[j]/(eps0*gamma*T[j]);
        thermal_weight[j]=sq(q)*n[j]/(me*eps0);
    }
}
void Wave::zero_pressure(){screening.clear();poles=nullptr;reduced.reset();}

// Integral of the spectral stiffness coefficient D v_t^2 / w^2.
// Here D is the square of the inverse isothermal Debye length.
// The coefficient has a P1 interpolant; include the r Jacobian exactly.
double Wave::integrated_weight(const Triangle& t)const{
    double y=0.;
    for(int i:t.v)y+=thermal_weight[m.gas[i]]*(3*t.r+m.x[i][0]);
    return 2.*pi*t.area*y/(12.*sq(omega));
}

// After eliminating E and J, the two H1 trial fields give a complex
// symmetric form. In homogeneous vacuum background the longitudinal
// dispersion is k^2=(w^2-i w nu-w_p^2)/beta^2, beta^2=gamma q Te/me.
void Wave::pressure_blocks(const Triangle& t,C relative,C background){
    const C alpha=1.-background/relative;
    int v[3];
    double radius[3],G=0.,Gr=0.,Gz=0.;
    for(int i=0;i<3;++i){
        v[i]=m.n+m.gas[t.v[i]];
        radius[i]=m.x[t.v[i]][0];
        if(radius[i]>0.){G+=1./3.;Gr+=t.dr[i];Gz+=t.dz[i];}
    }
    // The 1/r in curl(H_phi) cancels against the cylindrical measure.
    // Linear integrands on either side of an axis-adjacent element.
    double h[3],cr[3],cz[3];
    if(radial)RadialTM(t,m).basis(t,quadrature[0],h,cr,cz);
    for(int i=0;i<3;++i)if(radius[i]>0.){
        double r=-t.dz[i]*G-Gz/3.,z=t.dr[i]*G+Gr/3.;
        for(int j=0;j<3;++j)
            a(t.v[i],v[j])-=I*alpha*2.*pi*t.area*
                (radial?(cr[i]*t.dr[j]+cz[i]*t.dz[j]):radius[i]*(r*t.dr[j]+z*t.dz[j]));
    }
    // Positive degree-five quadrature for the consistently interpolated
    // screening mass, whose integrand has polynomial degree four.
    double M[3][3]{};
    for(const auto& l:quadrature){
        double r=0.,k=0.;
        for(int i=0;i<3;++i){
            r+=l[i]*radius[i];
            k+=l[i]*screening[v[i]-m.n];
        }
        double scalar=2*pi*t.area*l[3]*r*k;
        for(int i=0;i<3;++i)for(int j=i;j<3;++j)M[i][j]+=scalar*l[i]*l[j];
    }
    const double diffusion=poles?integrated_weight(t):0.;
    C delta;
    if(reduced && std::abs(alpha*background)>1.e-20)
        delta=reduced->correction_coefficient((-diffusion/(t.vol*alpha*background)).real());
    for(int i=0;i<3;++i)for(int j=i;j<3;++j){
        double K=t.dr[i]*t.dr[j]+t.dz[i]*t.dz[j];
        double mass=(poles?3.:1.)*M[i][j];
        a(v[i],v[j])+=(reduced?reduced->reference:C(1.))*mass+alpha*background*t.vol*K;
        if(reduced){
            reduced->add(v[i],v[j],mass,diffusion*K,delta);
            a(v[i],v[j])+=delta*(diffusion*K);
            continue;
        }
        if(!poles)continue;
        int off=0;
        for(const auto& [lambda,b,d]:*poles){
            off+=int(m.node.size());
            a(v[i]+off,v[j]+off)+=mass-lambda*diffusion*K;
            a(v[i],v[j]+off)-=b*mass;
            if(i!=j)a(v[j],v[i]+off)-=b*mass;
        }
    }
}
} // namespace ef


namespace ef {
// Closed-domain TM problem with prescribed complex magnetic traces and
// an impressed azimuthal magnetic current in V/m^2. Useful for checks
// independent of the antenna and matching network.
Output driven_tm(const Mesh& m,const Values& p,const Media& mat,const Fields& fields,
                 const CVec& magnetic,const Int& indices,const CVec& trace){
    double w=2*pi*get(p,"frequency"),gamma=get(p,"wave_pressure");
    require(w>0 && magnetic.size()==size_t(m.n) && indices.size()==trace.size(),"Invalid TM excitation");
    for(auto& b:m.bd)require(b.tag!=Inner && b.tag!=Outer,"Use closed-domain boundaries for prescribed TM traces");
    Pattern s(m,false,pressure_fields(p),p);
    Wave wave(m,s,true,get(p,"radial_basis"));
    CVec sigma(m.node.size());
    for(const auto& [name,f]:fields)require(f.size()==sigma.size(),"Incorrect gas array size");
    if(fields.contains("ne")){
        require(fields.contains("nu"),"Missing collision frequency");
        if(gamma>0.)wave.pressure(fields.at("ne"),fields.at("Te"),gamma);
        for(size_t i=0;i<sigma.size();++i){
            double density=fields.at("ne")[i],nu=fields.at("nu")[i];
            require(density>=0. && nu>=0.,"Invalid plasma properties");
            sigma[i]=q*q*density/me/C(nu,w);
        }
    }
    std::array<CVec,2> b;
    CVec eps,gas;
    wave.assemble_tm(p,mat,sigma,{},eps,gas,b,true);
    auto& rhs=b[0];
    for(size_t e=0;e<m.tri.size();++e){
        auto& v=m.tri[e].v;
        for(int i=0,k=0;i<3;++i)for(int j=i;j<3;++j,++k){
            C a=-I*(w*eps0*wave.M[e][k]);
            rhs[v[i]]+=a*magnetic[v[j]];
            if(i!=j)rhs[v[j]]+=a*magnetic[v[i]];
        }
    }
    Int fixed(s.n);
    CVec value(s.n);
    for(size_t i=0;i<indices.size();++i){
        int j=indices[i];
        require(j>=0 && j<m.n && (!wave.fixed[j] || trace[i]==C{}),"Invalid trace at TM node");
        fixed[j]=1;
        value[j]=trace[i];
    }
    wave.a.dirichlet(fixed,value,rhs);
    wave.a.factor();
    Output out;
    CVec x;
    if(wave.reduced){
        wave.reduced->factor();
        x=wave.reduced->solve(wave.a,rhs,out.stats);
    }else{
        x=wave.a.solve(rhs);auto f=wave.a.apply(x);
        double error=0.,scale=0.;
        for(int i=0;i<s.n;++i){error+=std::norm(f[i]-rhs[i]);scale+=std::norm(rhs[i]);}
        out.stats["linear_residual"]=std::sqrt(error/std::max(scale,1.e-60));
    }
    if(s.n>m.n){
        CVec y(m.n);
        for(size_t i=0;i<m.node.size();++i)y[m.node[i]]=x[m.n+i]/(w*eps0);
        out.split(out.nodes,"chi",y);
        if(wave.poles){
            for(size_t i=0;i<m.node.size();++i){
                size_t ix=m.n+i;
                for(auto pole:*wave.poles){
                    ix+=m.node.size();
                    y[m.node[i]]-=pole.b*x[ix]/(w*eps0);
                }
            }
            out.split(out.nodes,"density_potential",y);
        }
    }
    x.resize(m.n);
    out.split(out.nodes,"Hphi",x);
    return out;
}
} // namespace ef
