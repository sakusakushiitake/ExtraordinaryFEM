#include "harmonic_tm.hpp"
#include "tm_shape.hpp"
#include "window.hpp"

namespace ef {
HarmonicTM::HarmonicTM(const Mesh& m,Values p,Media mat,const Fields& load,int count)
    :mesh(m),media(std::move(mat)),pattern(mesh,true,1,p),wall(get(p,"wall_sigma")){
    const auto& n=load.at("ne"),&nu=load.at("nu"),&te=load.at("Te");
    const double gamma=get(p,"wave_pressure"),ratio=get(p,"inner_power_fraction"),f=get(p,"frequency");
    require(f>0. && count>=1 && count<=7 && !get(p,"pressure_poles") && (gamma==1. || gamma==3.)
            && get(p,"modal_port") && get(p,"radial_basis") && !get(p,"matching")
            && ratio>=0. && ratio<=1. && (get(p,"coherent") || ratio==0. || ratio==1.),
            "Expected a coherent modal TM problem with radial basis and fluid pressure");
    require(!media.empty() && media[0].er>0. && media[0].tanD==0. && media[0].sigma==0.,
            "Harmonic plasma requires a real background permittivity");
    require(n.size()==mesh.node.size() && n.size()==nu.size() && n.size()==te.size(),"Wrong TM load size");
    drive={std::sqrt(ratio),std::polar(std::sqrt(1.-ratio),get(p,"phase"))};
    CVec sigma(n.size());
    const double w=2*pi*f;
    for(size_t i=0;i<n.size();++i){
        require(n[i]>0. && nu[i]>0. && std::isfinite(nu[i]) && te[i]>0.,"Invalid harmonic plasma");
        sigma[i]=sq(q)*n[i]/me/C(nu[i],w);
    }
    for(size_t i=0;i<m.tri.size();++i)if(!m.tri[i].mat)gas.push_back(int(i));
    CVec projected(m.tri.size());
    for(int k=1;k<=count;++k){
        p["frequency"]=k*f;
        auto& b=*blocks.emplace_back(std::make_unique<Block>(mesh,pattern));
        b.wave.pressure(n,te,gamma);
        if(k>1)for(size_t i=0;i<gas.size();++i)
            projected[gas[i]]=sq(q)*density[i]/me/C(collision[i],k*w);
        b.wave.assemble_tm(p,media,sigma,drive,b.eps,b.sigma,b.ports,false,k==1?nullptr:&projected);
        // Fit one passive Drude response per element at the fundamental,
        // including any existing inverse-permittivity subcell integration.
        // Use the same n and nu in the continuity products at every order.
        if(k==1)for(int e:gas){
            const C s=b.sigma[e];
            require(s.real()>0. && s.imag()<0.,"Non-passive TM response");
            collision.push_back(-w*s.real()/s.imag());
            density.push_back(-me*w*std::norm(s)/(sq(q)*s.imag()));
        }
        b.wave.a.factor();
    }
}

Output HarmonicTM::solve(int order,double incident,const C* force,size_t size,bool recover)const{
    require(order>=1 && order<=int(blocks.size()) && incident>=0. && std::isfinite(incident)
            && (order==1 || incident==0.) && size==2*samples(),"Invalid TM harmonic source");
    const auto& b=*blocks[order-1];
    const auto& wave=b.wave;
    const double w=wave.omega,scale=w*eps0;
    const auto n=samples();
    const C a0=std::sqrt(incident)*drive[0],a1=std::sqrt(incident)*drive[1];
    CVec rhs(pattern.n);
    if(incident>0.)for(int i=0;i<pattern.n;++i)rhs[i]=a0*b.ports[0][i]+a1*b.ports[1][i];
    const double bg=media[0].er;
    size_t slot=0;
    // J = sigma (E + grad chi + F). The same impressed nonlinear force F
    // enters both Faraday and continuity after eliminating E. The pressure
    // unknown is omega*epsilon0*chi, as in Wave::pressure_blocks.
    for(int e:gas){
        auto& t=mesh.tri[e];
        const C alpha=1.-bg/b.eps[e];
        RadialTM shape(t,mesh);
        for(auto& l:quadrature){
            double r=0.,h[3],cr[3],cz[3];
            shape.basis(t,l,h,cr,cz);
            for(int i=0;i<3;++i)r+=l[i]*mesh.x[t.v[i]][0];
            const C source=2*pi*t.area*l[3]*scale*alpha;
            const C fr=force[slot],fz=force[n+slot];
            require(std::isfinite(std::abs(fr)) && std::isfinite(std::abs(fz)),"Non-finite harmonic force");
            for(int i=0;i<3;++i){
                int j=t.v[i];
                if(!wave.fixed[j])rhs[j]+=I*source*(fr*cr[i]+fz*cz[i]);
                rhs[mesh.n+mesh.gas[j]]-=source*bg*r*(fr*t.dr[i]+fz*t.dz[i]);
            }
            ++slot;
        }
    }
    auto solution=wave.a.solve(rhs);
    auto ax=wave.a.apply(solution);
    double r2=0.,b2=0.;
    for(int j=0;j<pattern.n;++j){
        r2+=std::norm(ax[j]-rhs[j]);b2+=std::norm(rhs[j]);
    }
    Output out;
    auto& s=out.stats;
    s["linear_residual"]=std::sqrt(r2/std::max(b2,1.e-100));
    require(s.at("linear_residual")<=1.e-6,"Ill-conditioned driven Maxwell block");
    s["incident"]=incident;
    s["outgoing"]=0.;
    for(int i=0;i<2;++i){
        auto& g=wave.guides[i];
        std::string key=i?"outer":"inner";
        double watts=0.;
        for(size_t k=0;k<g.nodes.size();++k){
            C value{};
            if(g.amplitude[k]>0.){
                value=-g.project(int(k),solution);
                if(g.selected==int(k)){
                    value+=i?a1:a0;
                    out.scalar(key+"_out",value);
                }
            }
            out.series[key+"_mode_W"].push_back(std::norm(value));
            watts+=std::norm(value);
        }
        s[key+"_W"]=watts;
        s["outgoing"]+=watts;
    }
    double loss=0.,dielectric=0.,conductor=0.,work=0.;
    if(wall>0.){
        const double rs=std::sqrt(w*mu0/(2.*wall));
        for(auto& edge:mesh.bd){
            if(edge.tag==Axis || edge.tag==Interface || edge.tag==Insulator || edge.tag==PlasmaEdge ||
               edge.tag==Skirt || edge.tag==Inner || edge.tag==Outer)continue;
            auto [aa,ab,bb]=tm_edge_mass(mesh,edge,true);
            C u=solution[edge.a],v=solution[edge.b];
            loss+=.5*rs*(aa*std::norm(u)+bb*std::norm(v)+2.*ab*(u*std::conj(v)).real());
        }
    }
    const size_t nt=recover?mesh.tri.size():0;
    CVec electric(2*n),chi(mesh.node.size()),rc(nt),zc(nt),pr(nt),pz(nt);
    Vec heat(nt),e2(nt),j2(nt);
    for(size_t i=0;i<chi.size();++i)chi[i]=solution[mesh.n+i]/scale;
    slot=0;
    for(size_t e=0;e<mesh.tri.size();++e){
        auto& t=mesh.tri[e];
        auto& d=media[t.mat];
        RadialTM shape(t,mesh);
        C gr{},gz{};
        if(!t.mat)for(int i=0;i<3;++i){
            C v=chi[mesh.gas[t.v[i]]];
            gr+=t.dr[i]*v;gz+=t.dz[i]*v;
        }
        const C z=1./(I*scale*b.eps[e]);
        for(auto& l:quadrature){
            double r=0.,h[3],cr[3],cz[3];
            shape.basis(t,l,h,cr,cz);
            C hr{},hz{},magnetic{};
            for(int i=0;i<3;++i){
                r+=l[i]*mesh.x[t.v[i]][0];
                hr+=solution[t.v[i]]*cr[i];hz+=solution[t.v[i]]*cz[i];
                if(recover)magnetic+=solution[t.v[i]]*h[i];
            }
            const double weight=pi*r*t.area*l[3];
            C er=z*hr/r,ez=z*hz/r;
            if(!t.mat){
                const C sr=gr+force[slot],sz=gz+force[n+slot];
                er-=z*b.sigma[e]*sr;ez-=z*b.sigma[e]*sz;
                electric[slot]=er;electric[n+slot]=ez;
                double watts=weight*std::real(b.sigma[e]*((er+sr)*std::conj(er)+(ez+sz)*std::conj(ez)));
                work+=watts;
                if(recover){
                    heat[e]+=watts/t.vol;
                    j2[e]+=weight*std::norm(b.sigma[e])*(std::norm(er+sr)+std::norm(ez+sz))/t.vol;
                }
                ++slot;
            }
            const double energy=weight*(std::norm(er)+std::norm(ez));
            if(recover){
                e2[e]+=energy/t.vol;
                pr[e]-=weight*ez*std::conj(magnetic)/(r*t.vol);
                pz[e]+=weight*er*std::conj(magnetic)/(r*t.vol);
                if(&l==quadrature.data()){rc[e]=er;zc[e]=ez;}
            }
            dielectric+=energy*scale*d.er*d.tanD;
            conductor+=energy*d.sigma;
        }
    }
    s["plasma_work"]=work;
    s["dielectric_loss"]=dielectric;
    s["conductor_loss"]=conductor+loss;
    s["balance_W"]=incident-s["outgoing"]-work-dielectric-conductor-loss;
    out.split(out.nodes,"chi",chi);
    if(recover){
        solution.resize(mesh.n);
        out.split(out.nodes,"H",solution);
        out.split(out.cells,"Er",rc);out.split(out.cells,"Ez",zc);
        out.split(out.cells,"Sr",pr);out.split(out.cells,"Sz",pz);
        out.cells["E2"]=std::move(e2);out.cells["J2"]=std::move(j2);
        out.cells["work"]=std::move(heat);
    }
    out.split(out.cells,"E",electric);
    return out;
}
} // namespace ef
