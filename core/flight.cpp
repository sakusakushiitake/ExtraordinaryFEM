#include "electron.hpp"
#include "spacecharge.hpp"
#include "bias.hpp"
#include <chrono>

namespace ef::kinetic {
namespace {
constexpr double ev_factor=me/(2*q);
struct Phasor {
    C r{},theta{},z{};
};
struct Zone {
    Densities N{};
    double Te=0,Tg=0,ne=0,barrier=0;
    V3 a{};
    Phasor bias{};
    std::array<Phasor,2> electric{},magnetic{};
    Tags adjacent{{-Ground,-Ground,-Ground}};
    std::array<Point,3> normals{};
};
struct Sample {
    double dwell=0,energy=0,rf=0,dc=0,bias=0;
    double ar=0,n2=0,n=0,di=0,diss=0,arMeta=0,n2A=0,loss=0;
    void collect(double dt,double e,const ETable& xs,const Zone& cell){
        dwell+=dt;energy+=dt*e;
        const auto& c=xs.partial[xs.bin(e)];
        double w=dt*std::sqrt(e/ev_factor);
        ar+=w*c[0].ion;
        n2+=w*c[1].ion;
        n+=w*c[2].ion;
        di+=w*c[1].di;
        diss+=w*c[1].diss;
        arMeta+=w*c[0].meta;
        n2A+=w*c[1].meta;
        loss+=w*(cell.N[0]*c[0].loss+cell.N[1]*c[1].loss+cell.N[2]*c[2].loss);
    }
    void add(const Sample& b){
        dwell+=b.dwell;energy+=b.energy;rf+=b.rf;dc+=b.dc;bias+=b.bias;
        ar+=b.ar;n2+=b.n2;n+=b.n;di+=b.di;diss+=b.diss;
        arMeta+=b.arMeta;n2A+=b.n2A;loss+=b.loss;
    }
};
struct Tallies {
    Vec distribution;
    std::vector<Sample> local;
    double wall=0,initial=0,final=0,collisional=0,work_rf=0,work_dc=0,work_bias=0,escaped=0,diverged=0;
    double collisions=0,candidates=0,ions=0,births=0,left=0,reflections=0,tail=0,failed=0,overflows=0;
    double path=0,dc_line=0;
    Tallies(int nt,int bins):distribution(bins),local(nt){}
};
struct Particle {
    int cell;
    double r,z;
    V3 v;
    int start;
    // Straight flight in the lab frame followed by rotation of the basis to
    // the new azimuth. Both speed and r*v_theta are conserved at the axis.
    void propagate(double dt){
        double a=r+dt*v.x,b=dt*v.y;
        z+=dt*v.z;
        double nr=std::sqrt(a*a+b*b);
        if(nr>1.e-30){
            v={ (a*v.x+b*v.y)/nr, r*v.y/nr, v.z };
        }else{v.x=-v.x;v.y=-v.y;}
        r=nr;
    }
};
V3 cross(V3 x,V3 y){return {x.y*y.z-x.z*y.y,x.z*y.x-x.x*y.z,x.x*y.y-x.y*y.x};}
struct Flight {
    const Mesh& m;
    const Values& p;
    const ETable& xs;
    const Vec& Tgrid;
    Vec X={0.},G,T,D,V;
    const Vec& egrid;
    const std::vector<Vec>& cdf;
    std::vector<Zone> zones;
    std::vector<std::array<C,2>> bias_high;
    int n_high=0;
    Vec particles;
    double nu_max=0,dt,omega,bias_dt,monitor,tend,reference_N;
    int count,steps,skip,max_branch,stride;
    int active=0;
    uint64_t seed;
    double phase;
    bool coherent,with_bias,interpolate,edge_field;
    std::vector<std::array<C,2>> turns;
    Vec center_z;
    std::vector<std::array<Phasor,2>> smooth;
    const Vec& wafer;
    const Vec& ground;
    const Vec& density;
    double microwave_incident=0.;
    const Fields& reference;
    C rotate,bias_rotate;
    Flight(const Mesh& mesh,const Values& cfg,const Fields& node,const Fields& cell,const Fields& series,
            const ETable& table,const Vec& te,const Vec& energy,const std::vector<Vec>& cdf):
      m(mesh),p(cfg),xs(table),Tgrid(te),egrid(energy),cdf(cdf),zones(mesh.tri.size()),
      particles(mesh.tri.size()),wafer(series.at("wafer_drop")),ground(series.at("ground_drop")),density(node.at("ne")),reference(node){
        require(!wafer.empty() && ground.size()==wafer.size(),"Missing periodic sheath profile");
        for(auto& [k,d]:node)require(d.size()==m.x.size(),"Inconsistent nodal field");
        for(auto& [k,d]:cell)require(d.size()==m.tri.size(),"Inconsistent cell field");
        if(series.contains("ionization_grid"))X=series.at("ionization_grid");
        require(!X.empty() && X.front()==0 && std::is_sorted(X.begin(),X.end()),"Invalid ionization grid");
        size_t rows=Tgrid.size()*X.size();
        if(series.contains("tg_grid")){
            G=series.at("tg_grid");T=series.at("fraction_grid");D=series.at("dissociation_grid");
            for(auto axis:{&G,&T,&D}){
                require(!axis->empty() && std::is_sorted(axis->begin(),axis->end()),"Invalid MCC rate grid");
                rows*=axis->size();
            }
        }
        if(series.contains("vibration_energy_grid")){
            V=series.at("vibration_energy_grid");
            require(!V.empty() && std::is_sorted(V.begin(),V.end()) && node.contains("vibration_energy"),"Invalid MCC vibration grid");
            rows*=V.size();
        }
        require(rows==cdf.size() && Tgrid.size()>1 && egrid.size()>=16,"Missing EEDF for injection");
        for(const auto& row:cdf)require(row.size()==egrid.size() && std::is_sorted(row.begin(),row.end()) &&
                          row.back()>.99999,"Invalid EEDF cumulative probability");
        int kind=(int)get(p,"discharge");
        bool tm=kind==1,inductive=kind==2;
        count=(int)get(p,"electron_samples");seed=static_cast<uint64_t>(get(p,"random_seed"));
        require(count>0 && count<=2'000'000 && kind>0 && kind<4,"Invalid electron Monte Carlo configuration");
        phase=get(p,"phase");
        coherent=get(p,"coherent")>0;
        omega=(tm||inductive)?2*pi*get(p,"frequency"):0.;
        double branch=get(p,"inner_power_fraction"),w=get(p,"power");
        if(tm && series.contains("wave_power_W") && series.at("wave_power_W").size()==1)w=series.at("wave_power_W")[0];
        if(tm)microwave_incident=w;
        double amplitude[2]={std::sqrt(w*branch),std::sqrt(w*(1.-branch))};
        double scale=get(p,"mc_field_scale",1.);
        double time=get(p,"electron_time",2.e-7);
        double resolution=get(p,"electron_steps_per_cycle",24.);
        require(resolution>=8 && resolution<=512 && time>0 && time<.01,"Check electron frequency and time");
        steps=std::max(2,(int)std::min(1.e8,std::ceil(time*std::max(omega/(2*pi)*resolution,1/get(p,"electron_max_dt",2e-10)))));
        require(steps<=200000,"Too many electron steps. Reduce duration or temporal resolution.");
        dt=time/steps;tend=time;
        skip=(int)(steps*get(p,"electron_burn_fraction",.2));
        require(skip>=0 && skip<steps,"Invalid electron burn fraction");
        stride=std::max(1,(int)get(p,"mc_stride",4));
        monitor=(steps-skip)*dt;
        max_branch=(int)get(p,"electron_branch_limit",32);
        require(max_branch>=1 && max_branch<=512,"Invalid branching limit");
        bias_dt=get(p,"bias_frequency")*wafer.size()*dt;
        rotate=std::polar(1.,omega*dt);
        bias_rotate=std::polar(1.,2*pi*bias_dt/wafer.size());
        with_bias=cell.contains("bias_Er_re");
        // Reconstruct optional harmonics only while tracking. No large array
        // of per-cell phasors is required in the saved project.
        if(with_bias && series.contains("rf_cos") && series.at("rf_cos").size()>1){
            Values local_p=p;local_p["flow_sccm"]=0;
            Gas gas(m,local_p);
            BiasField response(gas);
            Vec n=m.localize(node.at("ne")),nu=m.localize(node.at("nu_m"));
            auto& a=series.at("rf_cos");auto& b=series.at("rf_sin");
            require(b.size()==a.size() && a.size()<=32,"Inconsistent bias harmonics");
            n_high=(int)a.size()-1;
            bias_high.resize(zones.size()*n_high);
            for(int h=1;h<=n_high;++h){
                response.solve(n,nu,2*pi*(h+1)*get(p,"bias_frequency"));
                C current(a[h],-b[h]);
                for(size_t j=0;j<m.tri.size();++j)if(!m.tri[j].mat){
                    auto [r,z]=response.E(m.tri[j]);
                    bias_high[j*n_high+h-1]={r*current,z*current};
                }
            }
        }
        interpolate=get(p,"continuous_e")!=0;
        edge_field=get(p,"edge_e")!=0 && tm;
        if(edge_field){turns.resize(m.tri.size());center_z.resize(m.tri.size());}
        if(interpolate)smooth.resize(m.x.size());
        double sinc=omega?std::sin(.5*omega*dt)/(.5*omega*dt):1.;
        const auto& ar_ion=node.at("Ar_plus");
        const auto& n2_ion=node.at("N2_plus");
        const auto& n_ion=node.at("N_plus");
        double emission=get(p,"secondary_emission");
        double total=0;
        using Edge=std::pair<int,int>;
        std::map<Edge,std::pair<int,int>> faces;
        for(size_t i=0;i<m.tri.size();++i){
            const auto& t=m.tri[i];
            if(!t.mat){
                ++active;
                auto& f=zones[i];
                for(int j=0;j<3;++j){
                    int a=t.v[j];
                    total+=2*pi*t.area*(3*t.r+m.x[a][0])*density[a]/12.;
                    f.a.x+=t.dr[j]*node.at("potential")[a]*q/me;
                    f.a.z+=t.dz[j]*node.at("potential")[a]*q/me;
                    auto edge=std::minmax(t.v[(j+1)%3],t.v[(j+2)%3]);
                    auto [it,added]=faces.emplace(edge,std::pair{(int)i,j});
                    if(!added){
                        auto [l,k]=it->second;
                        f.adjacent[j]=l;zones[l].adjacent[k]=(int)i;
                        faces.erase(it);
                    }
                    double norm=std::hypot(t.dr[j],t.dz[j]);
                    f.normals[j]={-t.dr[j]/norm,-t.dz[j]/norm};
                }
                f.Te=m.mean(t,node.at("Te"));f.Tg=m.mean(t,node.at("Tg"));f.ne=m.mean(t,density);
                f.N={m.mean(t,node.at("Ar")),m.mean(t,node.at("N2")),m.mean(t,node.at("N"))};
                double bohm=m.mean(t,ar_ion)*std::sqrt(q*f.Te/masses[0])
                           +m.mean(t,n2_ion)*std::sqrt(q*f.Te/masses[1])
                           +m.mean(t,n_ion)*std::sqrt(q*f.Te/masses[2]);
                require(bohm>0.,"Missing ion flux at MCC sheath");
                f.barrier=f.Te*floating_ratio(f.Te,f.ne,bohm,emission);
                nu_max=std::max(nu_max,xs.bound(f.N));
                if(tm)for(int h=0;h<2;++h){
                    const std::string port=h?"_outer":"_inner";
                    auto ph=[&](const std::string& name){return C(cell.at(name+port+"_re")[i],cell.at(name+port+"_im")[i]);};
                    double a=amplitude[h]*sinc*scale;
                    f.electric[h].r=ph("Er")*a;f.electric[h].z=ph("Ez")*a;
                    if(edge_field){
                        turns[i][h]=ph("turn")*a;
                        center_z[i]=(m.x[t.v[0]][1]+m.x[t.v[1]][1]+m.x[t.v[2]][1])/3.;
                    }
                    f.magnetic[h].theta=C(m.mean(t,node.at("Hphi"+port+"_re")),
                                            m.mean(t,node.at("Hphi"+port+"_im")))*a*mu0;
                }
                if(with_bias){
                    f.bias.r=C(cell.at("bias_Er_re")[i],cell.at("bias_Er_im")[i]);
                    f.bias.z=C(cell.at("bias_Ez_re")[i],cell.at("bias_Ez_im")[i]);
                }
                if(inductive){
                    f.electric[0].theta=-I*omega*scale*sinc*C(m.mean(t,node.at("Aphi_re")),m.mean(t,node.at("Aphi_im")));
                    f.magnetic[0].r=C(cell.at("Br_re")[i],cell.at("Br_im")[i])*scale*sinc;
                    f.magnetic[0].z=C(cell.at("Bz_re")[i],cell.at("Bz_im")[i])*scale*sinc;
                }
                if(interpolate)for(int v:t.v){
                    double x=2*pi*t.area*(3*t.r+m.x[v][0])/(12*m.volumes[m.gas[v]]);
                    for(int h=0;h<2;++h){
                        smooth[v][h].r+=x*f.electric[h].r;
                        smooth[v][h].theta+=x*f.electric[h].theta;
                        smooth[v][h].z+=x*f.electric[h].z;
                    }
                }
            }
            particles[i]=total;
        }
        if(interpolate)for(int v:m.node)if(m.x[v][0]==0.)for(auto& field:smooth[v]){
            field.r=0.;field.theta=0.;
        }
        require(total>0 && nu_max>0,"No electrons or collision partners");
        reference_N=total;
        for(const auto& edge:m.bd){
            auto i=faces.find(std::minmax(edge.a,edge.b));
            if(i!=faces.end())zones[i->second.first].adjacent[i->second.second]=-edge.tag;
        }
    }
    Particle start(Random& rng)const{
        double target=rng.uniform()*reference_N;
        int index=std::min((int)m.tri.size()-1,(int)(std::upper_bound(particles.begin(),particles.end(),target)-particles.begin()));
        const auto& t=m.tri[index];
        int a=t.v[0],b=t.v[1],c=t.v[2];
        double r=0.,z=0.,ceiling=std::max({m.x[a][0],m.x[b][0],m.x[c][0]})*
                                std::max({density[a],density[b],density[c]});
        // Rejection sample the actual 2 pi r n_e dA weight, including axis cells.
        for(int attempt=0;attempt<256;++attempt){
            double u=rng.uniform(),v=rng.uniform();
            if(u+v>1.){u=1.-u;v=1.-v;}
            r=m.x[a][0]*u+m.x[b][0]*v+m.x[c][0]*(1.-u-v);
            z=m.x[a][1]*u+m.x[b][1]*v+m.x[c][1]*(1.-u-v);
            if(rng.uniform()*ceiling<=r*(u*density[a]+v*density[b]+(1-u-v)*density[c]))break;
        }
        double te=zones[index].Te;
        int j=std::clamp((int)(std::lower_bound(Tgrid.begin(),Tgrid.end(),te)-Tgrid.begin()),1,(int)Tgrid.size()-1);
        double blend=(te-Tgrid[j-1])/(Tgrid[j]-Tgrid[j-1]);
        size_t ix=0;
        auto choose=[&](const Vec& axis,double x){
            if(axis.size()<2)return;
            size_t k=std::clamp<size_t>(std::upper_bound(axis.begin(),axis.end(),x)-axis.begin(),1,axis.size()-1);
            ix=ix*axis.size()+(rng.uniform()<(x-axis[k-1])/(axis[k]-axis[k-1])?k:k-1);
        };
        const auto& zone=zones[index];
        double nit=zone.N[1]+.5*zone.N[2];
        choose(G,zone.Tg);choose(T,nit/std::max(1.,zone.N[0]+nit));choose(D,.5*zone.N[2]/std::max(1.,nit));
        if(!V.empty())choose(V,m.mean(t,reference.at("vibration_energy")));
        choose(X,zone.ne*kb*zone.Tg/get(p,"pressure"));
        auto& row=cdf[ix*Tgrid.size()+(rng.uniform()<blend?j:j-1)];
        size_t bin=std::min((size_t)(std::lower_bound(row.begin(),row.end(),rng.uniform())-row.begin()),row.size()-1);
        return {index,r,z,random_unit(rng)*std::sqrt(egrid[bin]/ev_factor),0};
    }
    static double drop(const Vec& signal,double t){
        int idx=static_cast<int>(t);
        double f=t-idx;
        idx%=(int)signal.size();
        return signal[idx]*(1-f)+signal[(idx+1)%signal.size()]*f;
    }
    // Follow a field-free drift across actual mesh faces. Curved r(t) is
    // retained even on the axis. Sheaths are kinetic energy barriers.
    bool move(Particle& x,double h,double bias_phase,Tallies& out)const{
        for(int crossings=0;crossings<40;++crossings){
            const auto& t=m.tri[x.cell];
            const auto& f=zones[x.cell];
            auto ptmp=x;ptmp.propagate(h);
            int k=-1;
            double first=1.;
            for(int j=0;j<3;++j){
                auto a=m.x[t.v[(j+1)%3]];
                double dr=t.dr[j],dz=t.dz[j];
                double end=(ptmp.r-a[0])*dr+(ptmp.z-a[1])*dz;
                if(end>=-5.e-10)continue;
                double b=std::max(0.,(x.r-a[0])*dr+(x.z-a[1])*dz);
                double q=b/(b-end);
                // Safeguarded Newton iteration for the curved trajectory.
                if(dr!=0.){
                    double lo=0,hi=1;
                    for(int l=0;l<16;++l){
                        auto u=x;u.propagate(h*q);
                        double d=(u.r-a[0])*dr+(u.z-a[1])*dz;
                        if(std::abs(d)<1.e-11)break;
                        if(d>0.)lo=q;else hi=q;
                        double nxt=q-d/(h*(dr*u.v.x+dz*u.v.z));
                        q=nxt>lo && nxt<hi?nxt:.5*(lo+hi);
                    }
                }
                if(q<first){k=j;first=q;}
            }
            // A separate line integral of grad(phi) over every physical
            // segment checks the DC impulse on piecewise-affine potentials.
            if(k>=0){ptmp=x;ptmp.propagate(h*first);}
            out.dc_line+=(me/q)*(f.a.x*(ptmp.r-x.r)+f.a.z*(ptmp.z-x.z));
            x=ptmp;
            if(k<0)return true;
            h*=1-first;
            int next=f.adjacent[k];
            if(next>=0){x.cell=next;continue;}
            int tag=-next;
            auto [nr,nz]=f.normals[k];
            double vn=x.v.x*nr+x.v.z*nz;
            double barrier=(tag==Wafer || tag==PlasmaEdge)?drop(wafer,bias_phase):tag==Ground?drop(ground,bias_phase):f.barrier;
            if(tag!=Axis && tag!=Skirt && vn>0 && (vn*vn*ev_factor>=barrier || tag==Exhaust)){
                out.wall+=ev_factor*x.v.norm2();
                ++out.escaped;
                return false;
            }
            x.v.x-=2*vn*nr;x.v.z-=2*vn*nz;
            if(tag!=Axis)++out.reflections;
        }
        ++out.failed;out.diverged+=ev_factor*x.v.norm2();return false;
    }
    // DC + time harmonic Lorentz kick with an energy preserving Boris rotation.
    // Each independent source receives a uniform random phase per history.
    void advance(int id,Tallies& out)const{
        Random rng(seed+UINT64_C(0x589965cc75374cc3)*(id+1));
        double ac=2*pi*rng.uniform()+.5*omega*dt,dc=rng.uniform()*wafer.size();
        C delta=std::polar(1.,coherent?phase:2*pi*rng.uniform());
        Particle first=start(rng);
        out.initial+=ev_factor*first.v.norm2();
        std::vector<Particle> pending{first};
        int created=1;
        const double wait_scale=1./(nu_max*dt);
        while(!pending.empty()){
            Particle x=pending.back();pending.pop_back();
            C wave=std::polar(1.,ac+x.start*omega*dt);
            C bias_wave=std::polar(1.,2*pi*(dc+(x.start+.5)*bias_dt)/wafer.size());
            double when=x.start+rng.exponential()*wait_scale;
            bool alive=true;
            for(int i=x.start;i<steps;++i,wave*=rotate,bias_wave*=bias_rotate){
                double phase=dc+i*bias_dt;
                if(!move(x,.5*dt,phase,out)){alive=false;break;}
                const auto& z=zones[x.cell];
                auto field=[&](const std::array<Phasor,2>& a){
                    auto real=[&](C b,C c){return ((b+delta*c)*wave).real();};
                    return V3{real(a[0].r,a[1].r),real(a[0].theta,a[1].theta),real(a[0].z,a[1].z)};
                };
                V3 va=x.v;
                V3 E{};
                if(interpolate){
                    const auto& tri=m.tri[x.cell];
                    for(int j=0;j<3;++j){
                        auto a=m.x[tri.v[(j+1)%3]];
                        double weight=tri.dr[j]*(x.r-a[0])+tri.dz[j]*(x.z-a[1]);
                        E=E+field(smooth[tri.v[j]])*weight;
                    }
                }else{
                    E=field(z.electric);
                    if(edge_field){
                        auto& slope=turns[x.cell];
                        double turn=std::real(wave*(slope[0]+delta*slope[1]));
                        E.x-=turn*(x.z-center_z[x.cell]);
                        E.z+=turn*(x.r-m.tri[x.cell].r);
                    }
                }
                V3 acc=E*(-q/me);
                V3 bias_a=with_bias?V3{(bias_wave*z.bias.r).real(),0.,(bias_wave*z.bias.z).real()}*(-q/me):V3{};
                if(n_high){
                    C rot=bias_wave;
                    for(int h=0;h<n_high;++h){
                        rot*=bias_wave;
                        auto& a=bias_high[x.cell*n_high+h];
                        bias_a.x-=q/me*(a[0]*rot).real();
                        bias_a.z-=q/me*(a[1]*rot).real();
                    }
                }
                V3 t=field(z.magnetic)*(-.5*dt*q/me),s=t*(2./(1+t.norm2()));
                V3 dv=(acc+z.a+bias_a)*(.5*dt);
                V3 minus=va+dv;
                V3 plus=minus+cross(minus+cross(minus,t),s);
                x.v=plus+dv;
                V3 mean=(va+x.v)*(.5*dt*me/q);
                double dc_work=z.a.x*mean.x+z.a.z*mean.z;
                double rf_work=acc.x*mean.x+acc.y*mean.y+acc.z*mean.z;
                double bias_work=bias_a.x*mean.x+bias_a.z*mean.z;
                out.work_dc+=dc_work;out.work_rf+=rf_work;out.work_bias+=bias_work;
                double en=ev_factor*x.v.norm2();
                if(!std::isfinite(en) || en>=xs.n*xs.de){
                    out.diverged+=std::isfinite(en)?en:0.;++out.tail;alive=false;break;
                }
                if(i>=skip){
                    auto& loc=out.local[x.cell];
                    loc.rf+=rf_work;loc.dc+=dc_work;loc.bias+=bias_work;
                    if((i-skip)%stride==0){
                        double wt=dt*std::min(stride,steps-i);
                        loc.collect(wt,en,xs,z);out.distribution[xs.bin(en)]+=wt;
                        out.path+=wt*std::sqrt(en/ev_factor);
                    }
                }
                while(when<i+1){
                    when+=rng.exponential()*wait_scale;
                    ++out.candidates;
                    ElectronEvent event;
                    V3 child;
                    double before=ev_factor*x.v.norm2();
                    if(xs.collide(z.N,z.Tg,nu_max,x.v,child,rng,event)){
                        ++out.collisions;
                        out.collisional+=before-ev_factor*(x.v.norm2()+child.norm2());
                        if(event.creates_ion()){
                            ++out.ions;
                            if(created<max_branch){
                                pending.push_back({x.cell,x.r,x.z,child,i+1});
                                ++created;++out.births;
                            }else{
                                out.diverged+=ev_factor*child.norm2();
                                ++out.overflows;
                            }
                        }
                    }
                }
                if(!move(x,.5*dt,phase+.5*bias_dt,out)){alive=false;break;}
            }
            if(alive){++out.left;out.final+=ev_factor*x.v.norm2();}
        }
    }
    Output solve()const{
        int nt=(int)m.tri.size();
        int batches=std::min({count,16,std::max(1,(int)(96000000/(nt*sizeof(Sample))))});
        std::vector<Tallies> batch;
        for(int k=0;k<batches;++k)batch.emplace_back(nt,xs.n);
        #pragma omp parallel for schedule(dynamic,1) if(batches>1)
        for(int k=0;k<batches;++k){
            for(int i=k;i<count;i+=batches)advance(i,batch[k]);
        }
        Output result;
        auto& stats=result.stats;
        auto& series=result.series;
        auto& nodes=result.nodes;
        auto& c=result.cells;
        auto& hist=series["mc_eedf"];hist.assign(xs.n,0.);
        auto& axis=series["mc_energy_ev"];axis.resize(xs.n);
        double e_start=0.,e_end=0.,e_wall=0.,e_out=0.,e_loss=0.,e_rf=0.,e_dc=0.,e_bias=0.,path=0.,visits=0.;
        Vec sample_temps,powers,work,ion_samples;
        double line=0.,window_rf=0.,window_dc=0.,window_bias=0.;
        for(auto& block:batch){
            e_start+=block.initial;e_end+=block.final;e_wall+=block.wall;e_out+=block.diverged;
            e_loss+=block.collisional;e_rf+=block.work_rf;e_dc+=block.work_dc;e_bias+=block.work_bias;
            stats["mc_elost"]+=block.escaped;stats["mc_reflections"]+=block.reflections;
            stats["mc_unlocated"]+=block.failed;stats["mc_outside_energy"]+=block.tail;
            stats["mc_branch_limit"]+=block.overflows;
            stats["mc_collisions"]+=block.collisions;stats["mc_candidates"]+=block.candidates;
            stats["mc_ionization_events"]+=block.ions;stats["mc_secondary_tracked"]+=block.births;
            stats["mc_survivors"]+=block.left;
            const int batch_id=int(&block-batch.data());
            const int launches=(count-1-batch_id)/batches+1;
            double dwell=0,energy=0,rf=0,ion=0;
            line+=block.dc_line;
            work.push_back(block.work_rf*reference_N*q/(launches*tend));
            for(int j=0;j<xs.n;++j){
                hist[j]+=block.distribution[j];
                dwell+=block.distribution[j];
                energy+=block.distribution[j]*(j+.5)*xs.de;
            }
            for(int e=0;e<nt;++e){
                const auto& tallied=block.local[e];
                rf+=tallied.rf;
                window_dc+=tallied.dc;window_bias+=tallied.bias;
                const auto& d=zones[e].N;
                ion+=d[0]*tallied.ar+d[1]*(tallied.n2+tallied.di)+d[2]*tallied.n;
                if(&block!=&batch.front())batch.front().local[e].add(block.local[e]);
            }
            if(dwell>0){
                sample_temps.push_back(energy/dwell/1.5);
                ion_samples.push_back(ion/dwell*reference_N);
            }
            powers.push_back(rf/(launches*monitor)*reference_N*q);
            window_rf+=rf;
            path+=block.path;visits+=dwell;
        }
        auto uncertainty=[](const Vec& x){
            if(x.size()<2)return 0.;
            double mean=std::accumulate(x.begin(),x.end(),0.)/x.size(),var=0;
            for(auto v:x)var+=sq(v-mean);
            return std::sqrt(var/(x.size()*(x.size()-1)));
        };
        stats["mc_grid_nodes"]=m.n;
        stats["mc_grid_elements"]=nt;
        if(int(get(p,"discharge"))==1)stats["mc_incident_W"]=microwave_incident;
        stats["mc_Te_se"]=uncertainty(sample_temps);
        stats["mc_power_se"]=uncertainty(work);
        stats["mc_ionizations_se"]=uncertainty(ion_samples);
        stats["mc_window_se"]=uncertainty(powers);
        stats["mc_reference_count"]=reference_N;
        stats["mc_measurement_s"]=monitor;
        double factor=reference_N*q/(monitor*count);
        stats["mc_window_mw_W"]=window_rf*factor;
        stats["mc_window_dc_W"]=window_dc*factor;
        stats["mc_window_bias_W"]=window_bias*factor;
        stats["mc_batches"]=batches;stats["mc_steps"]=steps;stats["mc_samples"]=count;
        stats["mc_duration_s"]=tend;stats["mc_dt_s"]=dt;
        stats["mc_max_nu_dt"]=nu_max*dt;
        stats["mc_energy_error"]=(e_start+e_rf+e_dc+e_bias-e_end-e_wall-e_out-e_loss)/
            std::max(1.e-30,e_start+std::abs(e_rf)+std::abs(e_dc)+std::abs(e_bias)+std::abs(e_loss));
        stats["mc_particle_error"]=(count+stats["mc_secondary_tracked"]-stats["mc_survivors"]-
            stats["mc_elost"]-stats["mc_unlocated"]-stats["mc_outside_energy"])/count;
        stats["mc_path_m"]=path/count;
        stats["mc_survival_fraction"]=stats["mc_survivors"]/count;
        stats["mc_residence_fraction"]=visits/(monitor*count);
        double power_scale=reference_N*q/(tend*count);
        stats["mc_bias_harmonics"]=n_high+int(with_bias);
        stats["mc_bias_work_W"]=e_bias*power_scale;
        stats["mc_rf_work_W"]=e_rf*power_scale;stats["mc_dc_work_W"]=e_dc*power_scale;
        stats["mc_dc_line_W"]=line*power_scale;
        stats["mc_dc_error_W"]=(e_dc-line)*power_scale;
        stats["mc_initial_J"]=e_start*reference_N*q/count;
        stats["mc_final_J"]=e_end*reference_N*q/count;
        stats["mc_wall_W"]=e_wall*power_scale;stats["mc_collision_W"]=e_loss*power_scale;
        stats["mc_untracked_W"]=e_out*power_scale;
        if(visits<=0.0){result.warnings.emplace_back("mcc_empty");return result;}
        for(int j=0;j<xs.n;++j){
            axis[j]=(j+.5)*xs.de;
            hist[j]/=visits*xs.de;
        }
        double mean=0.,observed=0,ion_total=0;
        auto& local=batch.front().local;
        Vec dwell(nt);
        for(int e=0;e<nt;++e){
            mean+=local[e].energy;
            dwell[e]=local[e].dwell;
            if(dwell[e]>0)observed+=particles[e]-(e?particles[e-1]:0);
            const auto& s=local[e];const auto& d=zones[e].N;
            ion_total+=d[0]*s.ar+d[1]*(s.n2+s.di)+d[2]*s.n;
        }
        stats["mc_Te"]=mean/(1.5*visits);stats["mc_coverage"]=observed/reference_N;
        stats["mc_ionizations_s"]=ion_total*reference_N/visits;
        // Estimate spatial coefficients by convolving numerator and residence
        // separately with a volume-weighted Helmholtz filter. No raw divisions
        // at cells unvisited by particles. Filter width is a physical input.
        double ell=get(p,"electron_smoothing",.008);
        std::vector<std::pair<int,int>> edges;
        for(auto& t:m.tri)if(!t.mat)for(int i:t.v)for(int j:t.v)if(i<j)edges.emplace_back(m.gas[i],m.gas[j]);
        Pattern pat((int)m.node.size(),edges);
        Sym<double> A(pat);
        for(size_t i=0;i<m.node.size();++i)A((int)i,(int)i)=m.volumes[i];
        for(auto& t:m.tri)if(!t.mat)for(int j=0;j<3;++j)for(int k=j;k<3;++k)
            A(m.gas[t.v[j]],m.gas[t.v[k]])+=t.vol*ell*ell*(t.dr[j]*t.dr[k]+t.dz[j]*t.dz[k]);
        A.factor();
        Vec norm;
        for(auto [name,member]:std::array<std::pair<const char*,double Sample::*>,13>{{
            {"mc_ne",&Sample::dwell},{"mc_Te",&Sample::energy},{"mc_Ar_ion",&Sample::ar},
            {"mc_N2_ion",&Sample::n2},{"mc_N_ion",&Sample::n},{"mc_N2_di",&Sample::di},
            {"mc_Ar_meta",&Sample::arMeta},{"mc_N2_A",&Sample::n2A},{"mc_N2_diss",&Sample::diss},
            {"mc_loss",&Sample::loss},{"mc_q_mw",&Sample::rf},{"mc_q_dc",&Sample::dc},{"mc_q_bias",&Sample::bias}}}){
            Vec b(m.node.size());
            for(int e=0;e<nt;++e){
                const auto& t=m.tri[e];
                if(t.mat)continue;
                for(int j:t.v)b[m.gas[j]]+=local[e].*member*(3*t.r+m.x[j][0])/(12*t.r);
            }
            auto y=A.solve(b);
            if(member==&Sample::dwell)norm=y;
            for(size_t i=0;i<y.size();++i){
                if(member==&Sample::dwell)y[i]*=reference_N/(monitor*count);
                else if(member==&Sample::dc || member==&Sample::rf || member==&Sample::bias)y[i]*=q*reference_N/(monitor*count);
                else {
                    y[i]=norm[i]>0?std::max(0.,y[i]/norm[i]):0.;
                    if(member==&Sample::energy)y[i]/=1.5;
                }
            }
            nodes[name]=m.extend(y);
        }
        // A paired estimator removes the convolution bias: local rates are
        // sampled along exactly the same paths and filtered identically.
        for(const auto& [key,local_k]:reference)if(key.starts_with("ref_")){
            Vec b(m.node.size());
            for(int e=0;e<nt;++e)if(!m.tri[e].mat){
                const auto& t=m.tri[e];
                double x=local[e].dwell*m.mean(t,local_k);
                for(int j:t.v)b[m.gas[j]]+=x*(3*t.r+m.x[j][0])/(12*t.r);
            }
            auto y=A.solve(b);
            for(size_t i=0;i<y.size();++i)y[i]=norm[i]>0?std::max(0.,y[i]/norm[i]):0.;
            nodes[key]=m.extend(y);
        }
        c["mc_dwell"]=std::move(dwell);
        if(batches<4 || stats["mc_window_se"]>.15*std::abs(stats["mc_window_mw_W"]) ||
            stats["mc_ionizations_se"]>.15*stats["mc_ionizations_s"])
            result.warnings.emplace_back("mcc_noise");
        if(stats["mc_coverage"]<.95 || batches<4 || stats["mc_ionization_events"]<100)
            result.warnings.emplace_back("mcc_sparse");
        if(stats["mc_outside_energy"] || stats["mc_branch_limit"] || stats["mc_unlocated"])
            result.warnings.emplace_back("mcc_truncation");
        if(stats["mc_max_nu_dt"]>.2)result.warnings.emplace_back("mcc_timestep");
        if(std::abs(stats["mc_survival_fraction"]-1.)>.25)result.warnings.emplace_back("mcc_transient");
        return result;
    }
};
} // namespace
Output electron_mc(const Mesh& m,const Values& p,const Fields& node,const Fields& cell,const Fields& series,
                   const ETable& xs,const Vec& te,const Vec& grid,const std::vector<Vec>& cdf){
    auto start=std::chrono::steady_clock::now();
    Flight driver(m,p,node,cell,series,xs,te,grid,cdf);
    auto out=driver.solve();
    out.stats["seconds_electron_mcc"]=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    return out;
}
} // namespace ef::kinetic
