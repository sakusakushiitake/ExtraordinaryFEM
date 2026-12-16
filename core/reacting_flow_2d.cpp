#include "conservation.hpp"
#include <Eigen/SparseLU>
#include <set>

namespace ef::chem {
DomainGeometry::DomainGeometry(const Mesh& m):mesh(m),volume(m.volumes),nr(0),nz(0),dr(0.),dz(0.){
    // A P1 meridian can be a staircase, e.g. around the pedestal.
    std::map<std::pair<int,int>,std::pair<int,double>> cells;
    std::set<double> radii,heights;
    for(int i:m.node){radii.insert(m.x[i][0]);heights.insert(m.x[i][1]);}
    nr=int(radii.size());nz=int(heights.size());
    require(nr>1 && nz>1,"Missing mapped gas domain");
    for(const auto& t:m.tri)if(!t.mat)for(int k=0;k<3;++k){
        int l=(k+1)%3,i=m.gas[t.v[k]],j=m.gas[t.v[l]];
        auto& [owner,w]=cells[std::minmax(i,j)];
        require(owner>=0,"Nonmanifold gas edge");
        owner=owner?-1:t.v[(k+2)%3]+1;
        w-=t.vol*(t.dr[k]*t.dr[l]+t.dz[k]*t.dz[l]);
    }
    for(auto& [edge,info]:cells){
        auto [i,j]=edge;
        auto a=m.x[m.node[i]],b=m.x[m.node[j]];
        bool radial=a[1]==b[1],axial=a[0]==b[0];
        require(info.second>=0.,"Negative gas transmissibility");
        if(!radial && !axial){
            require(info.second==0. && info.first==-1,"Nonorthogonal gas link");continue;
        }
        double dx=std::hypot(b[0]-a[0],b[1]-a[1]);
        require(info.second>0 && dx>0,"Zero mapped face");
        interior.push_back({i,j,radial?0:1,{.5*(a[0]+b[0]),.5*(a[1]+b[1])},dx*info.second,dx});
    }
    for(int k:{Wafer,Ground,Interface,Inlet,Exhaust,Axis})patch_area[k].resize(m.node.size());
    for(int e=0;e<int(m.bd.size());++e){
        auto& f=m.bd[e];
        int i=m.gas[f.a],j=m.gas[f.b];
        auto it=cells.find(std::minmax(i,j));
        if(i<0 || j<0 || it==cells.end())continue;
        int& owner=it->second.first;
        require(owner>0,"Boundary is not an exterior gas edge");
        auto a=m.x[f.a],b=m.x[f.b],inside=m.x[owner-1];
        owner=0;
        int tag=f.tag==Insulator?Interface:f.tag;
        require(patch_area.contains(tag),"Unsupported gas boundary tag");
        if(tag==Axis)continue;
        int k=a[0]==b[0]?0:1;
        Point normal{};normal[k]=a[k]>inside[k]?1.:-1.;
        for(double t:{.5-.5/std::sqrt(3.),.5+.5/std::sqrt(3.)}){
            Point x={(1.-t)*a[0]+t*b[0],(1.-t)*a[1]+t*b[1]};
            double area=pi*f.length*x[0];
            boundary.push_back({e,tag,tag==Wafer?0:tag==Interface?2:1,{i,j},{1.-t,t},x,normal,area});
            patch_area[tag][i]+=area*(1.-t);patch_area[tag][j]+=area*t;
        }
    }
    for(auto& [edge,v]:cells)require(v.first<=0,"Missing gas boundary tag");
}

DomainGeometry::DomainGeometry(const Mesh& m,const Int& materials):mesh(m),volume(m.n){
    require(int(materials.size())==int(m.bd.size()) && m.n==int(m.node.size()),"Invalid gas domain");
    std::set<double> r,z;
    for(auto x:m.x){r.insert(x[0]);z.insert(x[1]);}
    nr=int(r.size());nz=int(z.size());
    require(nr>=3 && nz>=3 && nr*nz==m.n && *r.begin()==0 && *z.begin()==0,"Nonorthogonal mesh");
    dr=*r.rbegin()/(nr-1);dz=*z.rbegin()/(nz-1);
    std::map<std::pair<int,int>,double> weights;
    std::map<std::pair<int,int>,int> use;
    for(auto& t:m.tri)for(int k=0;k<3;++k){
        int j=(k+1)%3;
        auto key=std::minmax(t.v[k],t.v[j]);
        ++use[key];
        weights[key]-=t.vol*(t.dr[k]*t.dr[j]+t.dz[k]*t.dz[j]);
    }
    for(auto& [pair,w]:weights){
        require(w>=0.,"Negative transmissibility");
        auto [a,b]=pair;
        require(b-a==nr || (b-a==1 && a/nr==b/nr) ||
              ((b-a==nr-1 || b-a==nr+1) && w==0.),"Nonorthogonal link");
    }
    for(int k=0;k<nz;++k)for(int j=0;j<nr;++j){
        int i=k*nr+j;
        require(std::abs(m.x[i][0]-j*dr)<dr*1.e-11 && std::abs(m.x[i][1]-k*dz)<dz*1.e-11,
                "Uniform orthogonal r-fast mesh required");
        // Revolved P1 mass-lumped annular area (including the axis).
        double annulus=pi*dr*dr*(j==0?1./3.:j==nr-1?j-1./3.:2.*j);
        double h=(k==0 || k==nz-1)?.5*dz:dz;
        volume[i]=annulus*h;
        if(j+1<nr)interior.push_back({i,i+1,0,{(j+.5)*dr,k*dz},2*pi*(j+.5)*dr*h,dr});
        if(k+1<nz)interior.push_back({i,i+nr,1,{j*dr,(k+.5)*dz},annulus,dz});
    }
    for(auto& f:interior)require(weights[{f.i,f.j}]>0.,"Absent or nonpositive mesh link");
    for(int k:{Wafer,Ground,Interface,Inlet,Exhaust,Axis})patch_area[k].resize(m.n);
    for(int e=0;e<int(m.bd.size());++e){
        auto& b=m.bd[e];
        require(patch_area.contains(b.tag) && use[std::minmax(b.a,b.b)]==1,"Invalid or repeated surface edge");
        use[std::minmax(b.a,b.b)]=0;
        auto a=m.x[b.a],c=m.x[b.b];
        Point normal{};
        if(a[0]==c[0])normal[0]=a[0]==0?-1.:1.;
        else if(a[1]==c[1])normal[1]=a[1]==0?-1.:1.;
        else throw std::invalid_argument("Nonorthogonal boundary");
        require((normal[0]==-1)==(b.tag==Axis),"Invalid axis tag");
        if(b.tag==Axis)continue;
        if(b.tag==Inlet || b.tag==Exhaust)require(normal[1]==1.,"Ports must be on the upper plane");
        for(double t:{.5-.5/std::sqrt(3.),.5+.5/std::sqrt(3.)}){
            Point x={(1-t)*a[0]+t*c[0],(1-t)*a[1]+t*c[1]};
            double area=pi*b.length*x[0];
            boundary.push_back({e,b.tag,materials[e],{b.a,b.b},{1-t,t},x,normal,area});
            patch_area[b.tag][b.a]+=area*(1-t);patch_area[b.tag][b.b]+=area*t;
        }
    }
    for(auto& [edge,count]:use)require(count==0 || count==2,"Incomplete boundary or non-manifold edge");
}

namespace {
using Sparse=Eigen::SparseMatrix<double>;
using Triples=std::vector<Eigen::Triplet<double>>;
using Vector=Eigen::VectorXd;
struct Matrix {
    Sparse a;
    explicit Matrix(int n,const Triples& t):a(n,n){a.setFromTriplets(t.begin(),t.end());}
    Vector solve(const Vector& b,bool polish=false)const{
        Eigen::SparseLU<Sparse> lu;
        lu.compute(a);
        require(lu.info()==Eigen::Success,"Singular reacting transport operator");
        Vector x=lu.solve(b);
        if(polish){Vector defect=b-a*x;x+=lu.solve(defect);}
        require(lu.info()==Eigen::Success && x.allFinite(),"Invalid reacting transport correction");
        return x;
    }
};
double sum(const Vec& v){return std::accumulate(v.begin(),v.end(),0.);}
struct Fluid {
    const DomainGeometry& d;
    const Network& net;
    const std::vector<Network>& materials;
    const Values& p;
    const Fields& data;
    int n,g;
    bool normal,thermal,balanced,external,fixed;
    double T0,P,mu,flow,dt;
    Vec feed,weights,D;
    SpeciesLayout layout;
    Int unknown;
    CoupledState state;
    Vec N,rho,X,dX,bulk,heat,inlet,outlet,wall,radial,axial,charge_mass,h_in,h_wall,htc;
    std::vector<Fields> surfaces;
    std::vector<Face> faces;
    Fields out;
    ConservationAudit audit;
    double area_in,area_out,total_volume,mass_scale,energy_scale=1.;
    int m;
    Fluid(const DomainGeometry& domain,const std::vector<Network>& nets,const Values& cfg,const Fields& input)
      :d(domain),net(nets.at(0)),materials(nets),p(cfg),data(input),n(d.mesh.n),g(net.gas),
       normal(get(p,"normal")),thermal(get(p,"thermal")),balanced(get(p,"mode")==1),
       external(get(p,"mode")==2),fixed(get(p,"fixed")),T0(p.at("Tin")),P(p.at("pressure")),
       mu(p.at("mu")),flow(p.at("flow")),dt(p.at("dt")),feed(data.at("feed")),weights(g),D(data.at("D")),
       layout(net,feed),N(n),rho(n),X(n*g),dX(n*g*g),bulk(n*g),heat(n),inlet(n),outlet(n),wall(n),
       radial(n),axial(n),charge_mass(d.interior.size()),h_in(n),h_wall(n),htc(n),surfaces(d.boundary.size()),
       faces(d.interior),audit(net){
        nonnegative(feed,g);nonnegative(D,g);
        require(std::abs(sum(feed)-1.)<1.e-12 && P>0 && T0>0 && mu>0,"Invalid flow controls");
        for(auto& a:nets)require(a.invariants==net.invariants && a.mass==net.mass && a.sites==net.sites,
                                 "Incompatible surface species");
        for(auto& b:d.boundary)require(b.material>=0 && b.material<int(nets.size()),"Invalid material slot");
        for(int k:layout.neutral){
            require(D[k]>0,"Invalid neutral diffusivity");
            weights[k]=feed[k]*net.mass[k];
        }
        double mean=sum(weights);
        for(double& v:weights)v/=mean;
        layout.carrier=int(get(p,"carrier",-1));
        if(layout.carrier<0)layout.carrier=int(std::max_element(weights.begin(),weights.end())-weights.begin());
        require(layout.carrier<g && !layout.z[layout.carrier] && weights[layout.carrier]>0,
                "Elimination carrier must be a present neutral");
        nonnegative(data.at("conductivities"),g);
        for(int k:layout.neutral)if(k!=layout.carrier)unknown.push_back(k);
        m=int(unknown.size());
        require(m>=1 && m<=48,"Expected 2 to 49 mobile neutrals");
        for(int k:layout.charged)require(!feed[k],"Charged species in neutral feed");
        area_in=sum(d.patch_area.at(Inlet));area_out=sum(d.patch_area.at(Exhaust));
        total_volume=sum(d.volume);
        require(area_out>0 && (normal || (area_in>0 && flow>0)),"Missing pressure outlet or feed");
        mass_scale=normal?P/(kb*T0)*mean*area_out*norm_inf(D)/(d.dz*(d.nz-1)):flow;
        state.mass_fraction.resize(n*g);state.Tg.assign(n,T0);
        for(int i=0;i<n;++i){
            for(int k=0;k<g;++k)state.mass_fraction[i*g+k]=weights[k];
            if(!normal)inlet[i]=flow*d.patch_area.at(Inlet)[i]/area_in;
            double area=d.patch_area.at(Exhaust)[i];
            if(area>0)faces.push_back({i,-1,1,d.mesh.x[i],area,.5*d.dz});
        }
        for(auto key:{"incident","energy","coverage","temperature","h","power"}){
            int count=std::string_view(key)=="incident" || std::string_view(key)=="energy"?g:
                      std::string_view(key)=="coverage"?net.surf:1;
            nonnegative(data.at(key),int(d.boundary.size())*count);
        }
        nonnegative(data.at("Te"),n);nonnegative(data.at("ne"),n);
        require(int(data.at("phi").size())==n,"Missing potential");
        state.Te=data.at("Te");state.ne=data.at("ne");state.phi=data.at("phi");
        state.wall_temperature=data.at("temperature");
    }
    bool reservoir(int i)const{return normal && i>=n-d.nr;}
    double cp(int k)const{return (net.cv[k]+1.)*kb/net.mass[k];}
    void composition(){
        for(int i=0;i<n;++i){
            double v=0.;
            for(int k:layout.neutral)v+=state.mass_fraction[i*g+k]/net.mass[k];
            N[i]=P/(kb*state.Tg[i]);rho[i]=N[i]/v;
            for(int k:layout.neutral){
                double x=X[i*g+k]=state.mass_fraction[i*g+k]/(net.mass[k]*v);
                for(int l:unknown)
                    dX[(i*g+k)*g+l]=((l==k?1./net.mass[k]:0.)-(layout.carrier==k?1./net.mass[k]:0.)
                                     -x*(1./net.mass[l]-1./net.mass[layout.carrier]))/v;
            }
        }
    }
    Vec density(int i)const{
        Vec c(g);
        for(int k:layout.neutral)c[k]=N[i]*X[i*g+k];
        if(layout.electron>=0)c[layout.electron]=state.ne[i];
        return c;
    }
    void sources(bool final){
        for(Vec* f:{&wall,&axial,&radial,&h_wall,&htc,&heat,&bulk})std::fill(f->begin(),f->end(),0.);
        Vec charged(n);
        double impact=0.;
        const auto& phi=state.phi;
        // Only disjoint source writes in parallel. The final inventory
        // projection and the first exception use canonical node order.
        std::vector<std::exception_ptr> failures(n);
        #pragma omp parallel for schedule(static) if(n>=64 && !final)
        for(int i=0;i<n;++i)try{
            if(reservoir(i))continue;
            auto c=density(i);
            Values moments,derivatives;
            for(auto& event:net.events)if(!event.wall && !event.moment.empty()){
                auto& a=data.at("k_"+event.moment);
                require(int(a.size())==n,"Invalid prescribed moment");
                moments[event.moment]=a[i];
            }
            Vec empty;
            RateContext ctx{state.Te[i],state.Tg[i],state.ne[i],0.,moments,derivatives,empty};
            auto r=net.evaluate(c,state.Tg[i],state.Te[i],false,&ctx);
            for(int k=0;k<g;++k){
                bulk[i*g+k]=d.volume[i]*net.mass[k]*r.source[k];
                if(final)audit.add("bulk",k,d.volume[i]*r.source[k]);
            }
            heat[i]+=q*d.volume[i]*r.energy[1];
        }catch(...){failures[i]=std::current_exception();}
        for(auto& err:failures)if(err)std::rethrow_exception(err);
        for(size_t f=0;f<d.boundary.size();++f){
            auto& pt=d.boundary[f];
            if(pt.patch==Inlet || pt.patch==Exhaust)continue;
            BoundaryRateContext b;
            b.Tg=b.Te=0.;b.Tw=state.wall_temperature[f];
            Vec c(g);
            for(int a=0;a<2;++a){
                int i=pt.nodes[a];double h=pt.shape[a];
                b.Te+=h*state.Te[i];b.Tg+=h*state.Tg[i];b.phi+=h*phi[i];
                auto u=density(i);
                for(int k=0;k<g;++k)c[k]+=h*u[k];
            }
            b.drop=b.phi;
            auto read=[&](const char* key,int len){
                auto start=data.at(key).begin()+f*len;
                return Vec(start,start+len);
            };
            b.incident=read("incident",g);b.energy=read("energy",g);
            for(auto& event:materials[pt.material].events)if(event.wall && !event.moment.empty()){
                auto& a=data.at("k_"+event.moment);
                require(int(a.size())==n,"Invalid prescribed surface moment");
                b.moments[event.moment]=pt.shape[0]*a[pt.nodes[0]]+pt.shape[1]*a[pt.nodes[1]];
            }
            auto& w=surfaces[f];
            w=materials[pt.material].wall(c,read("coverage",net.surf),dt,b);
            auto& flux=w.at("net_gas_flux");
            double ion=0.,neutral=0.,enthalpy=0.;
            for(int k:layout.neutral){
                neutral+=net.mass[k]*flux[k];
                enthalpy+=net.mass[k]*flux[k]*cp(k);
            }
            for(int k:layout.charged){
                if((balanced || external) && k!=int(p.at("ion")) && !(balanced && k==layout.electron))
                    require(flux[k]==0.,"Unaccounted prescribed ion or electron flux");
                ion+=net.mass[k]*flux[k];
                if(balanced && k==int(p.at("ion")))impact+=pt.area*flux[k];
                if(final && external)audit.add("external",k,pt.area*flux[k]);
                if(!external && !balanced)require(flux[k]==0.,"Catalytic drive cannot add or consume ions");
            }
            if(balanced){
                require(layout.electron>=0 && std::abs(flux[layout.electron]-flux.at(int(p.at("ion"))))
                        <=1.e-12*std::max(1.,flux[layout.electron]),"Unbalanced ion/electron flux");
            }
            for(int a=0;a<2;++a){
                int i=pt.nodes[a];double area=pt.area*pt.shape[a];
                double mass=area*(neutral+(balanced?ion:0.));
                wall[i]+=mass;radial[i]+=mass*pt.normal[0];axial[i]+=mass*pt.normal[1];
                charged[i]+=area*ion;
                htc[i]+=area*(enthalpy+data.at("h")[f]);
                h_wall[i]+=area*(data.at("h")[f]*b.Tw+data.at("power")[f]+q*w.at("energy_ev")[1]);
            }
            if(final){
                double density=pt.shape[0]*rho[pt.nodes[0]]+pt.shape[1]*rho[pt.nodes[1]];
                out["stefan_velocity"].push_back((neutral+(balanced?ion:0.))/density);
                for(int k=0;k<g;++k)audit.add("wall_gas",k,pt.area*flux[k]);
                for(int k=0;k<net.surf;++k)audit.add("ads_storage",g+k,pt.area*w.at("surface_storage")[k]);
                for(int k=g+net.surf;k<net.n;++k)
                    audit.add(pt.patch==Wafer?"wafer":"chamber",k,pt.area*w.at("solid")[k-g-net.surf]);
                audit.electrode(pt.area*w.at("diagnostics")[4]);
            }
        }
        if(balanced){
            // The prescribed plasma supplies one pair per captured ion.
            // Transfer that mass from a conservative neutral precursor.
            auto& pair=data.at("pair");
            require(int(pair.size())==g && !normal,"Invalid balanced source");
            for(int i=0;i<n;++i){
                double events=impact*d.volume[i]/total_volume;
                for(int k=0;k<g;++k){
                    bulk[i*g+k]+=events*net.mass[k]*pair[k];
                    if(final)audit.add("bulk",k,events*pair[k]);
                }
            }
            Triples L;Vector load(n);
            for(auto& f:d.interior){
                double z=f.area/f.distance;
                for(int i:{f.i,f.j}){L.emplace_back(i,i,z);L.emplace_back(i,i==f.i?f.j:f.i,-z);}
            }
            for(int i=0;i<n;++i){
                load[i]=-charged[i];
                for(int k:layout.charged)load[i]+=bulk[i*g+k];
            }
            L.emplace_back(0,0,d.dr);
            auto psi=Matrix(n,L).solve(load);
            for(size_t e=0;e<d.interior.size();++e){
                auto& f=d.interior[e];charge_mass[e]=f.area/f.distance*(psi[f.i]-psi[f.j]);
            }
        }
    }
    // Staggered Stokes: face normal speed, nodal mechanical pressure.
    // Each hydraulic row uses the same oriented mass flux as species.
    // Exterior pressure correction is zero at the open port.
    double stokes(bool audit_only){
        int h=int(faces.size());
        Triples M;
        Vector b=Vector::Zero(h+n);
        std::map<std::pair<int,int>,int> by_node;
        for(int e=0;e<h;++e)by_node[{faces[e].axis,faces[e].i}]=e;
        for(int i=0;i<n;++i)b[h+i]=inlet[i]-wall[i];
        for(int e=0;e<h;++e){
            auto& f=faces[e];
            int i=f.i,j=f.j,axis=f.axis,col=i%d.nr,row=i/d.nr;
            double rho_f=j<0?rho[i]:.5*(rho[i]+rho[j]);
            double V=f.area*f.distance;
            if(axis==0)M.emplace_back(e,e,mu*V/sq(f.center[0]));
            // Viscous exchanges on the dual face grid. Missing neighbours
            // supply the wall-normal Stefan velocity or no slip for tangents.
            for(int k:{0,1})for(int sign:{-1,1}){
                int r=col+(k==0?sign:0),z=row+(k==1?sign:0);
                int node=r+z*d.nr;
                double dx=k?d.dz:d.dr;
                auto it=by_node.find({axis,node});
                if(r>=0 && r<d.nr && z>=0 && z<d.nz && it!=by_node.end()){
                    int other=it->second;
                    if(other<=e)continue;
                    auto& v=faces[other];
                    double a=mu*.5*(V+v.area*v.distance)/sq((v.center[k]-f.center[k]));
                    for(int l:{e,other}){
                        M.emplace_back(l,l,a);
                        M.emplace_back(l,l==e?other:e,-a);
                    }
                }else if(axis==k){
                    if(j<0 && sign>0)continue;
                    int u=sign>0?j:i;
                    double w=0.,area=0.;
                    if(k==0){
                        area=d.patch_area.at(Ground)[u];
                        w=radial[u];
                    }else{
                        area=d.patch_area.at(Wafer)[u]+d.patch_area.at(Interface)[u]+d.patch_area.at(Inlet)[u];
                        w=axial[u]-inlet[u];
                    }
                    double a=2.*mu*V/sq(dx);
                    M.emplace_back(e,e,a);
                    if(area)b[e]+=a*w/(area*rho[u]);
                }else if((k==1 || (r>=d.nr && !normal)) && j>=0){
                    M.emplace_back(e,e,4.*mu*V/sq(dx));
                }
            }
            M.emplace_back(e,h+i,-f.area);
            M.emplace_back(h+i,e,rho_f*f.area);
            if(j>=0){
                M.emplace_back(e,h+j,f.area);
                M.emplace_back(h+j,e,-rho_f*f.area);
            }
        }
        Matrix A(h+n,M);
        Vector x(h+n);
        if(audit_only){
            for(int e=0;e<h;++e)x[e]=state.velocity[e];
            for(int i=0;i<n;++i)x[h+i]=state.pressure[i];
        }else{
            x=A.solve(b,true);
            state.velocity.assign(x.data(),x.data()+h);
            state.pressure.assign(x.data()+h,x.data()+h+n);
            state.mass_flow.resize(h);
            std::fill(outlet.begin(),outlet.end(),0.);
            for(int e=0;e<h;++e){
                auto& f=faces[e];
                double rate=x[e]*f.area*(f.j<0?rho[f.i]:.5*(rho[f.i]+rho[f.j]));
                state.mass_flow[e]=rate;
                if(f.j<0)outlet[f.i]+=rate;
            }
        }
        Vector residual=A.a*x-b;
        Vector terms=A.a.cwiseAbs()*x.cwiseAbs();
        double momentum=residual.head(h).lpNorm<1>()/std::max(1.e-60,terms.head(h).sum()+b.head(h).lpNorm<1>());
        double continuity=residual.tail(n).lpNorm<1>()/mass_scale;
        if(audit_only)out["mechanical"]={momentum,continuity};
        return std::max(momentum,continuity);
    }

    double species(bool final,Vec& correction){
        Triples J;
        Vector r=Vector::Zero(n*m);
        auto add=[&](int i,int k,int j,int l,double v){
            if(!final && !reservoir(i))J.emplace_back(i*m+k,j*m+l,v);
        };
        auto& Y=state.mass_fraction;
        auto& mdot=state.mass_flow;
        Vec all(n*g);
        auto transfer=[&](int i,int j,double area_dx,double count,double flowrate,double jc){
            // i == -1 denotes a composition reservoir upstream of inlet j.
            Vec avg(g),raw(g);
            double mean=0.;
            for(int k:layout.neutral){
                double a=i<0?feed[k]:X[i*g+k],b=X[j*g+k];
                avg[k]=.5*net.mass[k]*(a+b);mean+=avg[k];
                raw[k]=-net.mass[k]*D[k]*count*area_dx*(b-a);
            }
            for(auto& v:avg)v/=mean;
            auto f=corrected_flux(avg,raw,flowrate,jc);
            for(int k:layout.neutral){
                if(i>=0)all[i*g+k]+=f.total[k];
                all[j*g+k]-=f.total[k];
            }
            if(!final)for(int u:{i,j})if(u>=0){
                for(int l=0;l<m;++l){
                    double dmean=0.,dsum=0.;
                    for(int k:layout.neutral){
                        double a=net.mass[k]*dX[(u*g+k)*g+unknown[l]];
                        dmean+=.5*a;
                        dsum+=(u==i?1.:-1.)*a*count*area_dx*D[k];
                    }
                    for(int t=0;t<m;++t){
                        int k=unknown[t];
                        double a=net.mass[k]*dX[(u*g+k)*g+unknown[l]];
                        double dy=(.5*a-avg[k]*dmean)/mean;
                        double d=(flowrate-f.correction)*dy-avg[k]*dsum+
                            (u==i?1.:-1.)*a*count*area_dx*D[k];
                        if(i>=0)add(i,t,u,l,d);
                        add(j,t,u,l,-d);
                    }
                }
            }
            return f;
        };
        for(int i=0;i<n;++i){
            for(int k:layout.neutral)all[i*g+k]-=bulk[i*g+k];
            if(!final && !reservoir(i)){
                Values km,dk;
                for(auto& e:net.events)if(!e.wall && !e.moment.empty())km[e.moment]=data.at("k_"+e.moment)[i];
                Vec empty;RateContext ctx{state.Te[i],state.Tg[i],state.ne[i],0.,km,dk,empty};
                auto chem=net.evaluate(density(i),state.Tg[i],state.Te[i],false,&ctx);
                for(int t=0;t<m;++t)for(int l=0;l<m;++l){
                    int k=unknown[t];
                    double a=0.;
                    for(int s:layout.neutral)a+=chem.jac[k*net.n+s]*dX[(i*g+s)*g+unknown[l]];
                    add(i,t,i,l,-a*N[i]*d.volume[i]*net.mass[k]);
                }
            }
        }
        for(size_t l=0;l<d.boundary.size();++l){
            auto& pt=d.boundary[l];
            if(pt.patch==Inlet || pt.patch==Exhaust)continue;
            auto& w=surfaces[l];auto& j=w.at("jacobian");
            for(int a=0;a<2;++a)for(int k:layout.neutral)
                all[pt.nodes[a]*g+k]+=pt.area*pt.shape[a]*net.mass[k]*w.at("net_gas_flux")[k];
            if(!final)for(int t=0;t<m;++t){
                int k=unknown[t];
                for(int s:layout.neutral)scatter_wall(pt,net.mass[k]*j[k*(3*g+5)+s],
                    [&](int i,int u,double v){
                        for(int h=0;h<m;++h)add(i,t,u,h,v*N[u]*dX[(u*g+s)*g+unknown[h]]);
                    });
            }
        }
        // Internal fluxes are computed once per face, in canonical order.
        energy_faces.assign(d.interior.size(),0.);
        for(size_t e=0;e<d.interior.size();++e){
            auto& a=faces[e];
            auto f=transfer(a.i,a.j,a.area/a.distance,.5*(N[a.i]+N[a.j]),mdot[e],charge_mass[e]);
            for(int k:layout.neutral)energy_faces[e]+=cp(k)*f.total[k];
            if(final){
                if(balanced){
                    int ion=int(p.at("ion"));
                    double electron=charge_mass[e]*me/(me+net.mass[ion]);
                    f.total[layout.electron]=f.diff[layout.electron]=electron;
                    f.total[ion]=f.diff[ion]=charge_mass[e]-electron;
                }
                out["mass_flux"].insert(out["mass_flux"].end(),f.total.begin(),f.total.end());
                out["diffusion"].insert(out["diffusion"].end(),f.diff.begin(),f.diff.end());
            }
        }
        std::fill(h_in.begin(),h_in.end(),0.);
        h_out.assign(n,0.);
        for(int i=0;i<n;++i){
            if(reservoir(i)){
                for(int k:layout.neutral){
                    if(final){
                        audit.add("advective",k,-outlet[i]*Y[i*g+k]/net.mass[k]);
                        audit.add("diffusive",k,(all[i*g+k]+outlet[i]*Y[i*g+k])/net.mass[k]);
                    }
                    all[i*g+k]=0.;
                }
                for(int t=0;t<m;++t){
                    J.emplace_back(i*m+t,i*m+t,mass_scale);
                    r[i*m+t]=mass_scale*(Y[i*g+unknown[t]]-weights[unknown[t]]);
                }
                continue;
            }
            Flux in{Vec(g),Vec(g),0.};
            if(fixed && inlet[i]>0.)in=transfer(-1,i,2*d.patch_area.at(Inlet)[i]/d.dz,N[i],0.,0.);
            for(int k:layout.neutral){
                double adv=inlet[i]*weights[k],back=std::min(0.,outlet[i])*weights[k];
                double ex=std::max(0.,outlet[i])*Y[i*g+k];
                all[i*g+k]+=ex+back-adv;
                h_in[i]+=cp(k)*(adv+in.diff[k]-back);
                h_out[i]+=cp(k)*ex;
                if(final){
                    double m=net.mass[k];
                    audit.add("nominal",k,adv/m);audit.add("advective",k,adv/m);
                    audit.add("diffusive",k,in.diff[k]/m);audit.add("exhaust",k,ex/m);
                    audit.add("backflow",k,-back/m);
                }
            }
            for(int t=0;t<m;++t){
                r[i*m+t]=all[i*g+unknown[t]];
                add(i,t,i,t,std::max(0.,outlet[i]));
            }
        }
        if(final){
            out["species_defect"]=all;
            for(int i=0;i<n;++i)for(int k:layout.neutral)audit.add("species_defect",k,all[i*g+k]/net.mass[k]);
        }
        else{
            Vector delta=Matrix(n*m,J).solve(-r);
            correction.assign(n*g,0.);
            for(int i=0;i<n;++i)for(int t=0;t<m;++t){
                correction[i*g+unknown[t]]=delta[i*m+t];
                correction[i*g+layout.carrier]-=delta[i*m+t];
            }
        }
        double e=0.;
        for(double v:all)e+=std::abs(v);
        return e/mass_scale;
    }
    Vec h_out,energy_faces;
    double temperature(bool final,Vec& next){
        if(!thermal)return 0.;
        Triples J;
        Vector b(n);
        for(int i=0;i<n;++i){
            J.emplace_back(i,i,htc[i]+h_out[i]);
            b[i]=heat[i]+h_wall[i]+T0*h_in[i];
        }
        const auto& lambda=data.at("conductivities");
        Vec conductivity(n);
        for(int i=0;i<n;++i){
            for(int k:layout.neutral)conductivity[i]+=X[i*g+k]*lambda[k];
            require(conductivity[i]>0,"Invalid mixture conductivity");
        }
        if(final)out["conductivity"]=conductivity;
        for(size_t e=0;e<d.interior.size();++e){
            auto& f=faces[e];
            double a=2.*f.area/(f.distance*(1./conductivity[f.i]+1./conductivity[f.j]));
            double h=.5*energy_faces[e];
            J.emplace_back(f.i,f.i,a+h);J.emplace_back(f.i,f.j,h-a);
            J.emplace_back(f.j,f.j,a-h);J.emplace_back(f.j,f.i,-a-h);
        }
        Matrix A(n,J);
        Vector T=Eigen::Map<Vector>(state.Tg.data(),n);
        if(!final){
            Vector z=A.solve(b);
            next.assign(z.data(),z.data()+n);
        }
        Vector residual=A.a*T-b;
        double scale=std::max(1.e-30,b.lpNorm<1>());
        if(final){
            double stefan=0.,boundary=0.;
            for(int i=0;i<n;++i){
                boundary+=htc[i]*state.Tg[i];
                stefan+=h_out[i]*state.Tg[i]-h_in[i]*T0;
            }
            double heater=0.,transfer=0.,reaction=0.;
            for(size_t i=0;i<surfaces.size();++i)if(!surfaces[i].empty()){
                auto& pt=d.boundary[i];
                double t=pt.shape[0]*state.Tg[pt.nodes[0]]+pt.shape[1]*state.Tg[pt.nodes[1]];
                heater+=pt.area*data.at("power")[i];
                reaction+=q*pt.area*surfaces[i].at("energy_ev")[1];
                transfer+=pt.area*data.at("h")[i]*(t-state.wall_temperature[i]);
            }
            double sensible=boundary-transfer-sum(h_wall)+heater+reaction;
            double balance=transfer+sensible+stefan-heater-reaction-sum(heat);
            double energy=std::max(1.e-30,std::abs(transfer)+std::abs(sensible)+std::abs(stefan)+
                                  heater+std::abs(reaction)+std::abs(sum(heat)));
            out["thermal"]={residual.lpNorm<1>()/scale,balance/energy,sum(heat),heater,transfer,stefan,sensible,reaction};
        }
        return residual.lpNorm<1>()/scale;
    }
    Fields solve(){
        double err=0.;
        int it=0;
        for(;it<int(p.at("limit"));++it){
            composition();sources(false);
            stokes(false);
            Vec change,next;
            double e=species(false,change),t=temperature(false,next);
            err=std::max(e,t);
            if(err<p.at("tol"))break;
            double a=1.;
            for(size_t k=0;k<change.size();++k)if(change[k]<0)
                a=std::min(a,-.995*state.mass_fraction[k]/change[k]);
            require(a>1.e-12,"Positivity line search failed");
            double relax=get(p,"relax",.75);
            for(int i=0;i<n;++i){
                double y=1.;
                for(int k:unknown){
                    state.mass_fraction[i*g+k]+=a*relax*change[i*g+k];
                    y-=state.mass_fraction[i*g+k];
                }
                require(y>=0,"Depleted carrier");
                state.mass_fraction[i*g+layout.carrier]=y;
                if(thermal){
                    require(next[i]>0. && std::isfinite(next[i]),"Invalid gas heat iterate");
                    state.Tg[i]+=relax*(next[i]-state.Tg[i]);
                }
            }
        }
        require(it<int(p.at("limit")),"Coupled mass and heat iteration stalled");
        composition();sources(true);
        Vec unused;
        double mech=stokes(true),sp=species(true,unused),th=temperature(true,unused);
        out["solver"]={double(it),sp,th,mech,double(layout.carrier),mass_scale};
        out["algebra"]={0.,0.};
        for(size_t e=0;e<d.interior.size();++e){
            double diff=0.,total=-state.mass_flow[e];
            for(int k=0;k<g;++k){
                diff+=out["diffusion"][e*g+k];
                total+=out["mass_flux"][e*g+k];
            }
            out["algebra"][0]+=std::abs(diff)/mass_scale;
            out["algebra"][1]+=std::abs(total)/mass_scale;
        }
        out["mole"]=X;out["Y"]=state.mass_fraction;out["Tg"]=state.Tg;out["rho"]=rho;
        out["pressure_delta"]=state.pressure;out["velocity"]=state.velocity;
        out["mass_flow"]=state.mass_flow;out["charged_mass_flow"]=charge_mass;
        out["wall_rate"]=wall;out["outlet"]=outlet;out["inlet"]=inlet;out["volume"]=d.volume;
        for(auto& f:d.interior){
            out["edges"].insert(out["edges"].end(),{double(f.i),double(f.j),f.distance,f.area});
        }
        for(size_t f=0;f<d.boundary.size();++f){
            auto& pt=d.boundary[f];
            auto& w=surfaces[f];
            if(w.empty())continue;
            Vec& data=out["points"];
            data.insert(data.end(),{double(f),double(pt.edge),double(pt.patch),double(pt.material),
                pt.center[0],pt.center[1],pt.area,state.wall_temperature[f],double(pt.nodes[0]),
                double(pt.nodes[1]),pt.shape[0],pt.shape[1],pt.normal[0],pt.normal[1]});
            for(auto key:{"coverage","net_gas_flux","incident","taken","reflected","mass","solid","diagnostics","surface_storage"}){
                auto& a=w.at(key);
                out[key].insert(out[key].end(),a.begin(),a.end());
            }
        }
        audit.finish(out);
        return out;
    }
};
} // namespace

Fields reacting_flow_2d(const Mesh& mesh,const std::vector<Network>& nets,const Values& p,const Fields& data,const Int& materials){
    DomainGeometry domain(mesh,materials);
    return Fluid(domain,nets,p,data).solve();
}

// Smooth equal-mass binary diffusion, unit cylinder. Impose both axial
// traces. The quadratic is a discrete identity; the sine tests convergence.
Fields diffusion_mms(int intervals){
    require(intervals>=4 && intervals<=128,"Invalid MMS grid");
    int l=intervals+1;
    std::vector<Point> x;
    std::vector<Tags> cells,edges;
    double h=1./intervals;
    for(int i=0;i<l*l;++i){
        int r=i%l,z=i/l;
        x.push_back({r*h,z*h});
        if(r<intervals && z<intervals){
            cells.push_back({i,i+1,i+l});cells.push_back({i+1,i+l+1,i+l});
        }
        if(r<intervals && (!z || z==intervals))edges.push_back({i,i+1,Ground});
        if(z<intervals && (!r || r==intervals))edges.push_back({i,i+l,r?Ground:Axis});
    }
    Mesh mesh(x,cells,Int(cells.size()),edges);
    DomainGeometry d(mesh,Int(edges.size()));
    Triples J;
    Vector b=Vector::Zero(mesh.n),qres=Vector::Zero(mesh.n),exact(mesh.n);
    auto end=[&](int i){return i<l || i>=l*intervals;};
    for(int i=0;i<mesh.n;++i){
        double z=x[i][1];
        exact[i]=.25+.5*std::sin(pi*z);
        if(end(i)){J.emplace_back(i,i,1.);b[i]=exact[i];}
        else{b[i]=.5*pi*pi*std::sin(pi*z)*d.volume[i];qres[i]=-2*d.volume[i];}
    }
    for(auto& f:d.interior){
        double a=f.area/f.distance;
        auto poly=[&](int i){double z=x[i][1];return .25+z*(1.-z);};
        double v=a*(poly(f.i)-poly(f.j));
        auto flux=corrected_flux({.5,.5},{v,-v},0.,0.);
        for(int i:{f.i,f.j})if(!end(i)){
            J.emplace_back(i,i,a);J.emplace_back(i,i==f.i?f.j:f.i,-a);
            qres[i]+=(i==f.i?1.:-1.)*flux.total[0];
        }
    }
    auto z=Matrix(mesh.n,J).solve(b);
    return {{"errors",{qres.lpNorm<1>()/(2*pi),(z-exact).lpNorm<Eigen::Infinity>()}}};
}
} // namespace ef::chem
