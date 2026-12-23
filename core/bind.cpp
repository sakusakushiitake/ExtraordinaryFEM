#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <pybind11/complex.h>
#include "fields.hpp"
#include "harmonic_tm.hpp"
#include "reaction_network.hpp"
#include "reacting_domain.hpp"
#include "transport_properties.hpp"
#include "window.hpp"
#include "submesh.hpp"
#include "coulomb.hpp"
#include "rate_moments.hpp"
#include "moment_cache.hpp"
#include "electronegative.hpp"
#include "harmonics.hpp"
#include "transport.hpp"
#include "kinetic.hpp"
#include "vibration.hpp"
#include "electron.hpp"
#include "momentum.hpp"
#include "gpu_opencl.hpp"
#include <omp.h>
#include <span>

namespace py=pybind11;
namespace ef {
namespace coupled {Output discharge(const Mesh&,const Values&,const Media&,const chem::Network&,const Fields&,moment::Provider&,Progress);}
Output general_plasma(const Mesh&,const Values&,const Media&,const chem::Network&,const Fields&,moment::Provider&,Progress);
// Keep immutable quadrature channels at the binding, not per query. No
// EEPF crosses the Python boundary unless explicitly requested.
struct MomentChannels {
    std::vector<Vec> xs;
    Vec thresholds;
    Int mult;
};
Output driven_tm(const Mesh&,const Values&,const Media&,const Fields&,const CVec&,const Int&,const CVec&);
py::dict dict(const Fields &src){
    py::dict d;
    for(auto &[name,f]:src)d[py::str(name)]=py::array_t<double>(f.size(),f.data());
    return d;
}
py::dict result(const Output &o){
    py::dict d;
    d["nodes"]=dict(o.nodes);d["cells"]=dict(o.cells);d["series"]=dict(o.series);
    d["stats"]=o.stats;d["warnings"]=o.warnings;
    return d;
}
Media materials(const Mesh &mesh,const std::vector<std::array<double,5>>& table){
    require((int)table.size()>=mesh.nm,"Missing material");
    Media m;
    for(auto [eps,loss,sig,mu,source]:table){
        require(eps>0 && loss>=0 && sig>=0 && mu>0,"Invalid passive material constants");
        m.push_back({eps,loss,sig,mu,source});
    }
    return m;
}
Fields longitudinal_kinetic(const Values&);
PYBIND11_MODULE(_core, m){
    m.def("v4_population",[](const Fields& data,double lo,double hi,double tg,double te,double atoms){
        require(tg>0. && te>0. && atoms>=0. && std::isfinite(tg+te+atoms),"Invalid V4 bath");
        Vibrations v(1,data,{{"vibration",1.},{"two_moment_vdf",1.},{"gas_temperature",tg}});
        return v.reconstruct_v4(lo,hi,Vibrations::thermal_v4(tg,te,atoms));
    });
    m.def("longitudinal_kinetic",[](const Values& p){
        Fields out;
        {py::gil_scoped_release unlock;out=ef::longitudinal_kinetic(p);}
        return dict(out);
    });
    using ef::chem::Network;
    m.def("mixture_properties",[](const Vec& table,double T,double p,const Vec& x){
        properties::Mixture mix(table);
        require(T>0 && p>0 && mix.species.size()==x.size() &&
                std::abs(std::accumulate(x.begin(),x.end(),0.)-1)<1.e-12,"Invalid property mixture");
        chem::nonnegative(x,int(x.size()));
        Vec d(x.size()),cp(x.size()),h(x.size()),binary;
        double mu,lambda;
        mix.evaluate(T,p,x,d,cp,h,mu,lambda);
        for(auto& a:mix.species)for(auto& b:mix.species)binary.push_back(properties::binary(a,b,T,p));
        return Fields{{"D",d},{"binary",binary},{"cp",cp},{"h",h},{"mixture",{mu,lambda}}};
    });
    m.def("ms_face",[](const Vec& l,const Vec& r,const Vec& M,const Vec& D,double cw,
            double flow,double charged,const Vec& dl,const Vec& dr,double dflow){
        int n=int(M.size());
        properties::MaxwellStefan face(n);
        require(l.size()==M.size() && r.size()==l.size() && dl.size()==l.size() && dr.size()==l.size() &&
            D.size()==l.size()*l.size() && cw>0.,"Invalid MS input");
        chem::nonnegative(l,n);chem::nonnegative(r,n);
        for(auto& a:{&l,&r})require(std::abs(std::accumulate(a->begin(),a->end(),0.)-1.)<1.e-12,"MS fractions");
        for(int i=0;i<n;++i){
            require(std::isfinite(M[i]) && M[i]>0.,"MS mass");face.mass[i]=M[i];
            for(int j=0;j<i;++j){
                require(D[i*n+j]>0 && std::isfinite(D[i*n+j]) && D[i*n+j]==D[j*n+i],"MS binary diffusivity");
                face.inv[i][j]=face.inv[j][i]=1./D[i*n+j];
            }
        }
        face.apply(l,r,cw,flow,charged,&dl,&dr,dflow);
        return Fields{{"flux",Vec(face.total.begin(),face.total.begin()+n)},
                      {"jvp",Vec(face.jvp.begin(),face.jvp.begin()+n)}};
    });
    m.def("species_face",[](const Vec& l,const Vec& r,const Vec& a,double flow,double charge,double logM,
                            const Vec& dl,const Vec& dr,const Vec& da,double dlog,double dflow){
        require(!l.empty() && l.size()==r.size() && l.size()==a.size() && dl.size()==l.size() &&
                dr.size()==l.size() && da.size()==l.size() && *std::min_element(a.begin(),a.end())>0,"Invalid face");
        properties::Face f(int(l.size()));
        f.apply(l,r,a,flow,charge,logM);
        return Fields{{"flux",f.total},{"jvp",f.jvp(l,r,a,dl,dr,da,logM,dlog,dflow)}};
    });
    m.def("charged_face",[](int z,double a,double b,double g,double dv,double u,double v,double mu){
        require(z!=0 && u>0 && v>0 && mu>0 && g>0,"Invalid SG data");
        auto f=charged::Layout({-1,z}).face(1,a,b,g,dv,u,v,mu);
        return Vec{f.value(a,b),f.to,-f.from,f.derivative};
    });
    m.def("incident",[](const std::string& kind,const std::string& name,double n,double mass,
                        double T,double drop,double supplied,double reflection){
        using K=charged::BoundaryKind;
        using I=charged::IncidentLaw;
        static const std::map<std::string,K> boundaries={{"grounded",K::grounded},
            {"floating_conductor",K::floating_conductor},{"dielectric",K::dielectric},{"rf_electrode",K::rf_electrode}};
        static const std::map<std::string,I> laws={{"neutral_thermal",I::neutral_thermal},
            {"positive_ion_bohm",I::positive_ion_bohm},{"negative_ion_barrier",I::negative_ion_barrier},
            {"resolved_transport",I::resolved_transport},{"electron_barrier",I::electron_barrier}};
        require(boundaries.contains(kind) && laws.contains(name),"Unknown boundary or incident law");
        return charged::Boundary::incident(laws.at(name),n,mass,T,drop,supplied,reflection);
    });
    m.def("sheath_reference",&ef::charged::sheath_reference,py::call_guard<py::gil_scoped_release>());
    m.def("matched_1d",&ef::charged::matched,py::call_guard<py::gil_scoped_release>());
    m.def("matched_wall",[](const Vec& mass,const Vec& z,const Vec& n,const Vec& ratio,const Values& p){
        using namespace ef::charged;
        double ne=p.at("ne"),neg=p.at("negative"),T=p.at("Te"),Tm=p.at("Tminus"),M=p.at("negative_mass");
        auto speeds=ef::charged::Boundary::bohm(mass,z,n,ne,T,neg/Tm,ratio);
        ef::charged::Boundary wall{p.contains("drop")?BoundaryKind::grounded:BoundaryKind::floating_conductor,
                      get(p,"drop"),get(p,"reflection"),get(p,"emission")};
        double pos=0.;
        for(size_t i=0;i<n.size();++i)pos+=z[i]*n[i]*speeds[i];
        double v=wall.drop(pos,ne,neg,T,Tm,M);
        double e=ef::charged::Boundary::incident(IncidentLaw::electron_barrier,ne,me,T,v);
        double b=ef::charged::Boundary::incident(IncidentLaw::negative_ion_barrier,neg,M,Tm,v,0.,wall.reflection);
        Fields out{{"velocity",speeds},{"drop",{v}},{"positive",{pos}},{"negative",{b}},
                   {"electrons",{e}},{"current",{wall.current(pos,e,b)}}};
        return out;
    });
    using ef::chem::BoundaryRateContext;
    using ef::chem::WallEvent;
    m.def("reacting_flow_2d",&ef::chem::reacting_flow_2d,py::call_guard<py::gil_scoped_release>());
    m.def("diffusion_mms",&ef::chem::diffusion_mms,py::call_guard<py::gil_scoped_release>());
    py::class_<Network>(m,"CompiledNetwork")
        .def("context",&Network::context,py::call_guard<py::gil_scoped_release>())
        .def("evaluate",&Network::bulk,py::call_guard<py::gil_scoped_release>())
        .def("wall",[](const Network& net,const Vec& c,Vec x,double dt,double tg,double te){
            return net.wall(c,x,dt,tg,te);
        },py::call_guard<py::gil_scoped_release>())
        .def("boundary",[](const Network& net,const Vec& c,Vec x,double dt,const Values& p,const Fields& data,
                           const Values& moments,const Values& deriv){
            BoundaryRateContext ctx{p.at("Te"),p.at("Tg"),p.at("Tw"),p.at("phi"),p.at("drop"),
                data.at("incident"),data.at("energy"),data.at("dGamma"),data.at("dEnergy"),moments,deriv};
            return net.wall(c,x,dt,ctx);
        },py::call_guard<py::gil_scoped_release>())
        .def("reactor",&ef::chem::reactor,py::call_guard<py::gil_scoped_release>())
        .def("flow",&ef::chem::reacting_flow,py::call_guard<py::gil_scoped_release>());
    m.def("compile_network",[](py::dict data){
        Network s;
        if(data.contains("names"))s.names=data["names"].cast<std::vector<std::string>>();
        if(data.contains("element_ids"))s.elements=data["element_ids"].cast<std::vector<std::string>>();
        s.gas=data["gas"].cast<int>();s.surf=data["surface"].cast<int>();
        s.nel=data["elements"].cast<int>();
        s.invariants=data["invariants"].cast<std::vector<ef::Int>>();
        s.mass=data["masses"].cast<ef::Vec>();s.sites=data["sites"].cast<ef::Vec>();
        s.vacancies=data["vacancies"].cast<ef::Int>();
        s.formation=data["formation"].cast<ef::Vec>();s.cv=data["cv"].cast<ef::Vec>();
        s.validate();
        for(auto row:data["events"]){
            auto e=py::cast<py::dict>(row);
            s.add(e["left"].cast<ef::Int>(),e["right"].cast<ef::Int>(),e["orders"].cast<ef::Vec>(),
                  e["third"].cast<ef::Vec>(),e["params"].cast<ef::Vec>(),e["flags"].cast<ef::Int>(),
                  e.contains("moment")?e["moment"].cast<std::string>():"",
                  e.contains("electrode")?e["electrode"].cast<int>():0,
                  e.contains("external") && e["external"].cast<bool>());
            if(e.contains("event")){
                static const std::map<std::string,WallEvent> types={
                    {"capture",WallEvent::capture},{"neutralization",WallEvent::neutralization},
                    {"reflection",WallEvent::reflection},{"impact_assisted",WallEvent::impact_assisted},
                    {"thermal_desorption",WallEvent::thermal_desorption},{"incorporation",WallEvent::incorporation}};
                auto& event=s.events.back();
                event.kind=types.at(e["event"].cast<std::string>());
                event.wall_temperature=e["wall_temperature"].cast<bool>();
                event.energy_reference=e["energy_reference"].cast<double>();
            }
        }
        return s;
    });
    m.doc()="ExtraordinaryFEM double precision axisymmetric kernels (SI units)";
#ifdef __AVX2__
    m.attr("avx2")=true;
#else
    m.attr("avx2")=false;
#endif
    m.def("bernoulli",py::vectorize(&bernoulli));
    m.def("rf_circuit",[](const Values &cfg,const Vec& wafer,const Vec& ground,const CVec& Z){
        auto electrode=[&](const Vec& a){
            require(a.size()==5 && std::all_of(a.begin(),a.end(),[](double x){return x>0 && std::isfinite(x);}),
                "Electrodes specify area, electron temperature, density, ion current and collision length");
            auto y=get(cfg,"secondary_emission");
            Sheath s(a[0],a[1],a[2],a[3],y);
            if(get(cfg,"collisional_sheath"))s.collisions(a[4],y);
            return s;
        };
        RFState state;Output o;
        auto a=electrode(wafer),b=electrode(ground);
        if(get(cfg,"periodic_ions")){
            Vec hist_a,hist_b;
            for(int iter=0;iter<80;++iter){
                a.profile(hist_a,wafer[4],(int)get(cfg,"sheath_cells",128));
                b.profile(hist_b,ground[4],(int)get(cfg,"sheath_cells",128));
                state=rf_circuit(cfg,a,b,Z,state,0.);
                double da=a.advance_profile(hist_a,state.Vw,.55);
                double db=b.advance_profile(hist_b,state.Vg,.55);
                o.stats["rf_profile_residual"]=std::max(da,db);
                if(std::max(da,db)<1.e-6)break;
                if(iter==79)o.warnings.push_back("rf_profile");
            }
            a.ions.record(o,"wafer",wafer[3]/(wafer[0]*wafer[2]*q),wafer[2],wafer[0]);
            b.ions.record(o,"ground",ground[3]/(ground[0]*ground[2]*q),ground[2],ground[0]);
        }else state=rf_circuit(cfg,a,b,Z,RFState(),0.);
        state.append(o);
        return result(o);
    });
    m.def("edge_field",[](const Values &cfg,const Fields &data){
        Output out;
        {py::gil_scoped_release unlock;out=kinetic::edge_field(cfg,data);}
        return result(out);
    });
    m.def("edge_trace",[](const Values &cfg,const Fields &data){
        Fields out;
        {py::gil_scoped_release unlock;out=kinetic::edge_trace(cfg,data);}
        return dict(out);
    });
    m.def("ion_trace",[](const Values &cfg,const Fields &rf){
        Fields out;
        {py::gil_scoped_release unlock;out=kinetic::ion_trace(cfg,rf);}
        return dict(out);
    });
    py::class_<kinetic::GasTable>(m,"GasTable")
        .def(py::init<double,const Vec&,const Vec&,const Int&,const Int&,const Vec&,const std::vector<Vec>&>())
        .def_readonly("max_rate",&kinetic::GasTable::max_rate);
    m.def("swarm_mc",[](const Values& cfg,const kinetic::GasTable& xs,const Vec& density,const Vec& energy,const Vec& cdf){
        Output out;
        {py::gil_scoped_release unlock;out=kinetic::swarm_mc(cfg,xs,density,energy,cdf);}
        return result(out);
    });
    py::class_<kinetic::ETable>(m,"ElectronTable")
        .def(py::init<double,const Int&,const Int&,const Vec&,const std::vector<Vec>&>())
        .def(py::init<double,const Int&,const Int&,const Vec&,const std::vector<Vec>&,bool>())
        .def_readonly("max_rates",&kinetic::ETable::nu_max);
    m.def("swarm_mc",[](const Values& cfg,const kinetic::ETable& xs,const Vec& density,const Vec& energy,const Vec& cdf){
        Output out;
        {py::gil_scoped_release unlock;out=kinetic::swarm_mc(cfg,xs,density,energy,cdf);}
        return result(out);
    });
    m.def("electron_mc",[](const Mesh& mesh,const Values& cfg,const Fields& node,const Fields& cell,
                    const Fields& series,const kinetic::ETable& xs,const Vec& te,const Vec& energy,const std::vector<Vec>& cdf){
        Output out;
        {py::gil_scoped_release unlock;out=kinetic::electron_mc(mesh,cfg,node,cell,series,xs,te,energy,cdf);}
        return result(out);
    });
    m.def("pic_ion_cross_sections",&kinetic::pic_ion_cross_sections);
    m.def("rf_fluid",[](const Values& cfg,const Fields& state,const Fields& tables,py::object callback){
        Progress cb;
        if(!callback.is_none())cb=[&](int i,const Values& v,const Fields *snapshot){
            py::gil_scoped_acquire lock;
            if(snapshot)callback(i,v,dict(*snapshot));else callback(i,v,py::none());
        };
        Output out;
        {py::gil_scoped_release unlock;out=rf_fluid(cfg,state,tables,cb);}
        return result(out);
    },py::arg("config"),py::arg("state"),py::arg("tables"),py::arg("progress")=py::none());
    m.def("pic",[](const Values& cfg,const Fields& state,const kinetic::ETable& xs,py::object callback){
        Progress cb;
        if(!callback.is_none())cb=[&](int i,const Values& v,const Fields *snapshot){
            py::gil_scoped_acquire lock;
            if(snapshot)callback(i,v,dict(*snapshot));else callback(i,v,py::none());
        };
        Output out;
        {py::gil_scoped_release unlock;out=kinetic::pic(cfg,state,xs,cb);}
        return result(out);
    },py::arg("config"),py::arg("state"),py::arg("xs"),py::arg("progress")=py::none());
    m.def("landau_flux",[](const Vec& f,const Vec& edges){
        return Coulomb((int)f.size(),1.,edges).flux(f);
    });
    m.def("landau_flux",[](const Vec& f,double h){return Coulomb((int)f.size(),h).flux(f);});
    py::class_<StageCache>(m,"StageCache").def(py::init<>());
    using Array=py::array_t<double,py::array::c_style|py::array::forcecast>;
    m.def("local_moments",[](Array f,Array weights,Array u,Array face,Array mt,
                              const std::vector<std::tuple<double,int,int>>& growth,
                              Array ei,double omega,double gamma,double du,
                              const std::vector<std::pair<double,int>>& attachment){
        int n=(int)u.size();
        require(u.size()==n && n>=16 && n<=12000 && face.size()==n-1 && mt.size()==n &&
                f.ndim()==2 && f.shape(1)==n && f.shape(0)==ei.size() &&
                weights.ndim()==2 && weights.shape(1)==n && weights.shape(0)>0 &&
                weights.size()<=64000000 && f.size()<=64000000,"Invalid moment arrays");
        int rows=(int)f.shape(0),channels=(int)weights.shape(0);
        for(auto [_,ion,di]:growth)
            require(ion>=0 && ion<channels && di>=-1 && di<channels,"Invalid reaction index");
        py::array_t<double> rates({rows,channels}),transport({rows,4});
        {
            py::gil_scoped_release unlock;
            moments(f.data(),n,weights.data(),channels,u.data(),face.data(),mt.data(),growth,
                    ei.data(),omega,gamma,du,rates.mutable_data(),transport.mutable_data(),rows,attachment);
        }
        return py::make_tuple(rates,transport);
    },py::arg("f"),py::arg("weights"),py::arg("u"),py::arg("face"),py::arg("mt"),py::arg("growth"),
      py::arg("ei"),py::arg("omega"),py::arg("gamma"),py::arg("du"),
      py::arg("attachment")=std::vector<std::pair<double,int>>{});
    m.def("rate_threads",[](){return omp_get_max_threads();});
    m.def("set_omp_threads",[](int n){if(n>=1 && n<=64)omp_set_num_threads(n);});
    m.def("gpu_info",[](){
        py::list list;
        for(const auto& d:ef::gpu::devices()){
            py::dict row;
            row["name"]=d.name;
            row["vendor"]=d.vendor;
            row["platform"]=d.platform;
            row["compute_units"]=d.compute_units;
            row["vram_mb"]=d.vram_mb;
            row["fp64"]=d.fp64;
            row["discrete"]=d.discrete;
            list.append(row);
        }
        int sel=ef::gpu::selected_index();
        py::dict out;
        out["available"]=ef::gpu::available();
        out["backend"]="OpenCL";
        out["device_count"]=(int)ef::gpu::devices().size();
        out["selected_index"]=sel;
        out["selected_device"]=sel>=0?py::object(py::str(ef::gpu::devices()[sel].name)):py::none();
        out["devices"]=list;
        return out;
    });
    m.def("gpu_benchmark",[](int n){
        ef::gpu::BenchmarkResult r;
        {
            py::gil_scoped_release unlock;
            r=ef::gpu::benchmark_fp64(n);
        }
        py::dict out;
        out["available"]=r.available;
        out["device"]=r.device;
        out["n"]=r.n;
        out["gpu_ms"]=r.gpu_ms;
        out["max_abs_error"]=r.max_abs_error;
        out["message"]=r.message;
        return out;
    },py::arg("n")=65536);
    // One gas composition per caller. The contiguous input and output buffers
    // stay owned by Python for the lifetime of this GIL-free calculation.
    m.def("local_inverse",[](double du,double tg,double omega,const Vec& mt,const Vec& recoil,
                              const Vec& thresholds,const Int& mult,
                              py::array_t<double,py::array::c_style|py::array::forcecast> cross,
                              const Vec& te,const Vec& x,double density,bool ei){
        require(mt.size()>=16 && mt.size()<=12000 && te.size()<=64000000/mt.size() &&
                cross.ndim()==2 && cross.shape(1)==(py::ssize_t)mt.size() &&
                cross.shape(0)==(py::ssize_t)thresholds.size() && !te.empty() && x.size()==te.size()
                && density>0,"Invalid local inverse grid");
        std::vector<std::span<const double>> rows;
        for(py::ssize_t j=0;j<cross.shape(0);++j)rows.emplace_back(cross.data(j,0),mt.size());
        py::array_t<double> out({te.size(),mt.size()});
        py::array_t<double> field(te.size()),log_lambda(te.size());
        auto* dst=out.mutable_data();
        auto* td=field.mutable_data();
        auto* logs=log_lambda.mutable_data();
        {
            py::gil_scoped_release unlock;
            Swarm sw(du,tg,omega,mt,recoil,thresholds,mult,rows);
            for(size_t i=0;i<te.size();++i){
                auto row=InverseSwarm(sw,te[i],x[i],density,ei).solve();
                std::copy_n(row.data(),mt.size(),dst+i*mt.size());
                td[i]=row[mt.size()];
                logs[i]=row[mt.size()+1];
            }
        }
        return py::make_tuple(out,field,log_lambda);
    });
    namespace mc=ef::moment;
    py::class_<mc::Curve,std::shared_ptr<mc::Curve>>(m,"MomentCurve")
        .def(py::init<Vec,int,Vec>())
        .def_property_readonly("bytes",&mc::Curve::bytes)
        .def_readonly("knots",&mc::Curve::T)
        .def("row",[](const mc::Curve& c,size_t i){
            require(i<c.T.size(),"Invalid knot");
            return Vec(c.values.begin()+i*c.width,c.values.begin()+(i+1)*c.width);
        });
    m.def("moment_requests",[](const mc::Axes& axes,const std::vector<Vec>& requests){
        mc::validate_axes(axes);
        std::map<Vec,std::pair<double,double>> result;
        for(auto& x:requests){
            size_t n=axes.size();
            require(x.size()==n+2 && x[n]>0. && x[n+1]>=x[n],"Invalid request");
            mc::simplex(axes,std::span(x).first(n),[&](const Vec& key,double){
                auto& [lo,hi]=result.try_emplace(key,x[n],x[n+1]).first->second;
                lo=std::min(lo,x[n]);hi=std::max(hi,x[n+1]);
            });
        }
        std::vector<Vec> out;
        for(auto& [key,bounds]:result){
            auto& x=out.emplace_back(key);
            x.push_back(bounds.first);x.push_back(bounds.second);
        }
        return out;
    });
    py::class_<mc::FrozenRateView,mc::View>(m,"FrozenRateView")
        .def(py::init([](const mc::Axes& axes,const std::vector<Vec>& vertices,
                const std::vector<std::shared_ptr<mc::Curve>>& curves,const std::vector<std::string>& keys,
                const Int& linear,int branch){
            require(vertices.size()==curves.size(),"Mismatched curve count");
            mc::Curves rows;
            for(size_t i=0;i<curves.size();++i)rows.emplace(vertices[i],curves[i]);
            return std::make_shared<mc::FrozenRateView>(axes,std::move(rows),keys,linear,branch);
        }))
        .def("evaluate",&mc::FrozenRateView::evaluate)
        .def("expand",&mc::FrozenRateView::expand,py::call_guard<py::gil_scoped_release>())
        .def_readonly("bytes",&mc::FrozenRateView::bytes)
        .def("weights",[](const mc::FrozenRateView& view,const Vec& q,double t){
            auto pos=view.locate(q);
            mc::Sample sample(pos,t);
            std::vector<std::tuple<Vec,size_t,double>> result;
            int i=0;
            mc::simplex(view.axes,q,[&](const Vec& key,double w){
                auto& c=sample.cells[i++];
                auto j=c.index/c.curve->width;
                if(c.t<1.)result.emplace_back(key,j,w*(1.-c.t));
                if(c.t>0.)result.emplace_back(key,j+1,w*c.t);
            });
            return result;
        });
    py::class_<MomentChannels>(m,"MomentChannels")
        .def(py::init<std::vector<Vec>,Vec,Int>());
    py::class_<MomentRecord>(m,"MomentRecord")
        .def_readonly("stats",&MomentRecord::stats)
        .def_readonly("status",&MomentRecord::status)
        .def_readonly("rates",&MomentRecord::rates)
        .def_readonly("costs",&MomentRecord::costs)
        .def_readonly("F",&MomentRecord::F);
    py::class_<Swarm>(m,"Swarm")
        .def("moments",[](const Swarm& s,const MomentChannels& c,double td,double density,double ne,
                          double nz2,bool retain,bool coupled){
            return s.direct(td,density,ne,nz2,retain,c.xs,c.thresholds,c.mult,coupled);
        },py::call_guard<py::gil_scoped_release>())
        .def("direct",&Swarm::direct,py::arg("td"),py::arg("density")=1.,
             py::arg("electrons")=0.,py::arg("ion_z2_density")=0.,py::arg("retain")=false,
             py::arg("cross")=std::vector<Vec>{},py::arg("thresholds")=Vec{},py::arg("multiplicity")=Int{},
             py::arg("coupled")=false,py::call_guard<py::gil_scoped_release>())
        .def("moments_batch",[](const Swarm& s,const MomentChannels& c,const Vec& tds,double density,double ne,
                          double nz2,bool retain,bool coupled){
            return s.direct_batch(tds,density,ne,nz2,retain,c.xs,c.thresholds,c.mult,coupled);
        },py::call_guard<py::gil_scoped_release>())
        .def("direct_batch",&Swarm::direct_batch,py::arg("tds"),py::arg("density")=1.,
             py::arg("electrons")=0.,py::arg("ion_z2_density")=0.,py::arg("retain")=false,
             py::arg("cross")=std::vector<Vec>{},py::arg("thresholds")=Vec{},py::arg("multiplicity")=Int{},
             py::arg("coupled")=false,py::call_guard<py::gil_scoped_release>())
        .def(py::init<double,double,double,const Vec&,const Vec&,const Vec&,const Int&,const std::vector<Vec>&>())
        .def(py::init<double,double,double,const Vec&,const Vec&,const Vec&,const Int&,const std::vector<Vec>&,const Vec&,const Vec&,const Swarm::Pairs&>())
        .def("rotational_work",&Swarm::rotational_work)
        .def_readonly("last_up",&Swarm::last_up)
        .def("inverse",&inverse_table<false>,py::call_guard<py::gil_scoped_release>())
        .def("inverse_grid",&inverse_table<true>,py::call_guard<py::gil_scoped_release>())
        .def("table",&Swarm::table,py::call_guard<py::gil_scoped_release>());
    py::class_<WindowMap>(m,"WindowMap")
        .def(py::init([](const Mesh& m,double level,const Values& p,
                    const std::vector<std::array<double,5>>& mt,const std::vector<Fields>& gas,double cut){
              py::gil_scoped_release release;
              return WindowMap(m,level,p,materials(m,mt),gas,cut);
        }))
        .def_readonly("stats",&WindowMap::stats)
        .def("screen_shape",&WindowMap::screen_shape,py::call_guard<py::gil_scoped_release>())
        .def("screen",&WindowMap::screen,py::call_guard<py::gil_scoped_release>());
    py::class_<HarmonicTM>(m,"HarmonicTM")
        .def(py::init([](const Mesh& mesh,const Values& p,const std::vector<std::array<double,5>>& mt,
                         const Fields& load,int orders){
            py::gil_scoped_release unlock;
            return std::make_unique<HarmonicTM>(mesh,p,materials(mesh,mt),load,orders);
        }),py::keep_alive<1,2>())
        .def_readonly("density",&HarmonicTM::density)
        .def_readonly("collision",&HarmonicTM::collision)
        .def_property_readonly("quadrature",[](const HarmonicTM&){return quadrature;})
        .def("solve",[](const HarmonicTM& solver,int order,double incident,
                        py::array_t<C,py::array::c_style|py::array::forcecast> drive,bool recover){
            Output out;
            const auto size=drive.size();
            const auto values=drive.data();
            {py::gil_scoped_release unlock;out=solver.solve(order,incident,values,size,recover);}
            return result(out);
        },py::arg("order"),py::arg("incident"),py::arg("drive"),py::arg("recover")=false);
    py::class_<Mesh>(m,"Mesh")
        .def(py::init<std::vector<Point>,const std::vector<Tags>&,const Int&,const std::vector<Tags>&>())
        .def("ordering",[](const Mesh& m,bool modal,int pressure){
            py::gil_scoped_release rl;
            require(pressure>=0 && pressure<=11,"Too many pressure fields");
            return Pattern(m,modal,pressure).info();
        },py::arg("modal")=false,py::arg("pressure_fields")=0)
        .def_readonly("gas_nodes",&Mesh::node).def_readonly("volumes",&Mesh::volumes)
        .def("driven_tm",[](const Mesh& mesh,const Values& p,const std::vector<std::array<double,5>>& mt,
            const Fields& data,const CVec& magnetic,const Int& indices,const CVec& trace){
            Output out;
            {py::gil_scoped_release unlock;out=driven_tm(mesh,p,materials(mesh,mt),data,magnetic,indices,trace);}
            return result(out);
        },py::arg("parameters"),py::arg("media"),py::arg("plasma"),py::arg("magnetic_current"),
          py::arg("indices"),py::arg("trace"))
        .def("prescribed_ions",[](const Mesh& mesh,const Values& p,const Fields& values){
            Output out;
            {py::gil_scoped_release unlock;out=prescribed_ions(mesh,p,values);}
            return result(out);
        })
        .def("general_plasma",[](const Mesh& mesh,const Values& p,const std::vector<std::array<double,5>>& mt,
                                   const chem::Network& net,const Fields& init,py::object prepare,py::object cb){
            moment::Provider provider;
            provider.axes=prepare.attr("axes").cast<moment::Axes>();
            moment::validate_axes(provider.axes);
            provider.prepare=[&](const std::vector<Vec>& rows){
                py::gil_scoped_acquire lock;
                return prepare.attr("prepare_icp")(rows).cast<moment::View>();
            };
            Output out;
            Progress progress;
            if(!cb.is_none())progress=[&](int i,const Values& v,const Fields*){
                py::gil_scoped_acquire lock;cb(i,v);
            };
            {py::gil_scoped_release unlock;out=general_plasma(mesh,p,materials(mesh,mt),net,init,provider,progress);}
            return result(out);
        })
        .def("coupled_plasma",[](const Mesh& mesh,const Values& p,const std::vector<std::array<double,5>>& mt,
                                   const chem::Network& net,const Fields& init,py::object prepare,py::object cb){
            moment::Provider provider;
            provider.axes=prepare.attr("axes").cast<moment::Axes>();
            moment::validate_axes(provider.axes);
            provider.prepare=[&](const std::vector<Vec>& rows){
                py::gil_scoped_acquire lock;
                return prepare.attr("prepare_icp")(rows).cast<moment::View>();
            };
            Output out;
            Progress progress;
            if(!cb.is_none())progress=[&](int i,const Values& v,const Fields*){
                py::gil_scoped_acquire lock;cb(i,v);
            };
            {py::gil_scoped_release unlock;out=coupled::discharge(mesh,p,materials(mesh,mt),net,init,provider,progress);}
            return result(out);
        })
        .def("_argon_iteration",[](const Mesh& mesh,const Values& p,const std::vector<std::array<double,5>>& mt,
                                   const Fields& rates,const Fields& state){
            auto [image,stats]=[&](){
                py::gil_scoped_release unlock;
                return argon_iteration(mesh,p,materials(mesh,mt),rates,state);
            }();
            return py::make_tuple(dict(image),stats);
        })
        .def("discharge",[](const Mesh& mesh,const Values &p,const std::vector<std::array<double,5>>& mt,
                              const Fields& rates,const Fields& init,py::object callback,StageCache* cache,py::object prepare){
            moment::Provider provider;
            if(!prepare.is_none())provider.prepare=[&](const std::vector<Vec>& requests){
                py::gil_scoped_acquire lock;
                return prepare(requests).cast<moment::View>();
            };
            Output out;
            Progress cb;
            if(!callback.is_none()) cb=[&](int i,const Values& v,const Fields *state) {
                py::gil_scoped_acquire lock;
                if(state)callback(i,v,dict(*state));else callback(i,v,py::none());
            };
            {
                py::gil_scoped_release unlock;
                std::unique_lock<std::mutex> lock;
                if(cache){
                    lock=std::unique_lock(cache->mutex,std::try_to_lock);
                    require(lock.owns_lock(),"Concurrent use of a sheath-stage cache");
                }
                out=discharge(mesh,p,materials(mesh,mt),rates,init,cb,cache,provider.prepare?&provider:nullptr);
            }
            return result(out);
        },py::arg("parameters"),py::arg("media"),py::arg("rates"),py::arg("checkpoint")=Fields{},py::arg("progress")=py::none(),py::arg("stage_cache")=nullptr,py::arg("prepare_rates")=py::none())
        .def("recover_tm",[](const Mesh& mesh,const Values& cfg,const Fields& nodes,const Fields& cells){
            Output out;
            {py::gil_scoped_release unlock;out=kinetic::recover_tm(mesh,cfg,nodes,cells);}
            return result(out);
        })
        .def("wave_grid",[](const Mesh& mesh,const Vec& marks,const Fields& plasma){
            WaveGrid tree(mesh);
            Fields data;
            std::vector<Tags> tri,bd;
            Int ids;
            {
                py::gil_scoped_release unlock;
                tree.replay(marks);
                for(auto& [key,u]:plasma){
                    require(u.size()==mesh.node.size(),"Expected a gas field");
                    data[key]=tree.interpolate(u);
                }
                for(auto& t:tree.mesh().tri){tri.push_back(t.v);ids.push_back(t.mat);}
                for(auto& b:tree.mesh().bd)bd.push_back({b.a,b.b,b.tag});
            }
            auto& x=tree.mesh().x;
            return py::make_tuple(py::array_t<double>({int(x.size()),2},x[0].data()),
              py::array_t<int>({int(tri.size()),3},tri[0].data()),py::array_t<int>(ids.size(),ids.data()),
              py::array_t<int>({int(bd.size()),3},bd.empty()?nullptr:bd[0].data()),dict(data));
        },py::arg("marks"),py::arg("plasma")=Fields{})
        .def("wave_prolong",[](const Mesh& mesh,const Vec& marks,Fields nodes,Fields cells){
            {
                py::gil_scoped_release release;
                WaveGrid tree(mesh);
                tree.replay(marks);
                if(tree.finer){
                    for(auto& [name,x]:nodes){
                        require(x.size()==size_t(mesh.n),"Expected a global transport field");
                        x=tree.finer->extend(tree.interpolate(mesh.localize(x)));
                    }
                    for(auto& [name,x]:cells){
                        require(x.size()==mesh.tri.size(),"Expected a global element field");
                        Vec y(tree.owner.size());
                        for(size_t i=0;i<y.size();++i)y[i]=x[tree.owner[i]];
                        x.swap(y);
                    }
                }
            }
            return py::make_tuple(dict(nodes),dict(cells));
        })
        .def("wave_restrict_tracks",[](const Mesh& mesh,const Vec& marks,Fields nodes,Fields cells){
            {
                py::gil_scoped_release release;
                WaveGrid tree(mesh);
                tree.replay(marks);
                tree.restrict_tracks(nodes,cells);
            }
            return py::make_tuple(dict(nodes),dict(cells));
        })
        .def("tm_table",[](const Mesh& mesh,const Values& settings,
                         const std::vector<std::array<double,5>>& mt,const Fields& plasma,
                         const Vec& frequency,const Vec& fraction,const Vec& phase){
            const size_t count=frequency.size();
            require(count>0 && count<=100000 && fraction.size()==count && phase.size()==count,
                    "Provide equal numbers of frequencies, fractions and phases");
            Fields results;
            {
                py::gil_scoped_release release;
                auto mat=materials(mesh,mt);
                Pattern s(mesh,get(settings,"modal_port")!=0,plasma.contains("ne")?pressure_fields(settings):0,settings);
                Wave w(mesh,s,true,get(settings,"radial_basis"));
                CVec sigma(mesh.node.size());
                bool drude=plasma.contains("ne");
                if(w.thermal()){
                    require(plasma.contains("Te"),"Provide electron temperature for spatial dispersion");
                    w.pressure(plasma.at("ne"),plasma.at("Te"),get(settings,"wave_pressure"));
                }
                if(drude){
                    require(plasma.contains("nu") && plasma.at("ne").size()==sigma.size()
                           && plasma.at("nu").size()==sigma.size(),"Incorrect Drude fields");
                    for(auto &key:{"ne","nu"})for(double x:plasma.at(key))
                        require(std::isfinite(x) && x>=0.,"Invalid Drude parameters");
                }
                Values p=settings;
                double prev=0.;
                for(size_t j=0;j<count;++j){
                    require(frequency[j]>0. && std::isfinite(frequency[j]) && std::isfinite(phase[j]),
                            "Invalid microwave scan");
                    if(drude && frequency[j]!=prev){
                        const auto &n=plasma.at("ne"),&nu=plasma.at("nu");
                        for(size_t i=0;i<sigma.size();++i)sigma[i]=n[i]*q*q/me/C(nu[i],2*pi*frequency[j]);
                    }
                    p["frequency"]=prev=frequency[j];
                    p["inner_power_fraction"]=fraction[j];p["phase"]=phase[j];
                    auto out=w.tm(p,mat,sigma,false);
                    for(const auto& [key,v]:out.stats){
                        if(!results.contains(key))results[key].resize(count,std::numeric_limits<double>::quiet_NaN());
                        results[key][j]=v;
                    }
                }
            }
            return dict(results);
        },py::arg("parameters"),py::arg("media"),py::arg("plasma"),py::arg("frequency"),
        py::arg("fraction"),py::arg("phase"))
        .def("field",[](const Mesh& mesh,const std::string &kind,const Values &p,
                      const std::vector<std::array<double,5>>& mt,const Fields &data){
            Output out;
            {
                py::gil_scoped_release unlock;
                auto mat=materials(mesh,mt);
                if(kind=="tm" && get(p,"wave_refinements")>0.){
                    require(!get(p,"forms_only"),"Use an explicit mesh for response forms");
                    bool loaded=data.contains("ne");
                    NestedTM tm(mesh,p,mat,loaded);
                    const Vec empty;
                    auto find=[&](const char* name)->const Vec&{
                        return data.contains(name)?data.at(name):empty;
                    };
                    const auto& n=find("ne");
                    const auto& nu=find("nu");
                    const auto& te=find("Te");
                    require(!loaded || (n.size()==mesh.node.size() && nu.size()==n.size()),
                            "Invalid effective wave load");
                    const Vec* actual=data.contains("physical_Te")?&find("physical_Te"):nullptr;
                    while(!tm.complete())tm.solve(n,nu,te,false,true,actual);
                    out=tm.solve(n,nu,te,true,false,actual);
                }else{
                Pattern s(mesh,kind=="tm" && get(p,"modal_port")!=0,
                          kind=="tm" && data.contains("ne")?pressure_fields(p):0,p);
                if(kind=="tm" || kind=="te"){
                    Wave w(mesh,s,kind=="tm",get(p,"radial_basis")); CVec sigma(mesh.node.size(),0);
                    double omega=2*pi*get(p,"frequency");
                    require(omega>0 || kind=="te","TM frequency must be positive");
                    for(const auto &[key,f]:data)require(f.size()==mesh.node.size(),"Incorrect gas field size");
                    if(data.contains("ne")){
                        require(data.contains("nu"),"Provide momentum transfer frequency");
                        if(w.thermal()){
                            require(data.contains("Te"),"Provide electron temperature for spatial dispersion");
                            w.pressure(data.at("ne"),data.at("Te"),get(p,"wave_pressure"));
                        }
                        for(size_t i=0;i<sigma.size();++i){
                            double ne=data.at("ne")[i],nu=data.at("nu")[i];
                            require(ne>=0 && nu>=0 && omega+nu>0,"Invalid Drude parameters");
                            sigma[i]=ne*q*q/me/C(nu,omega);
                        }
                    }
                    out=kind=="tm"?w.tm(p,mat,sigma,!get(p,"forms_only")):w.te(p,mat,sigma);
                }
                else if(kind=="cavity_tm" || kind=="cavity_te" || kind=="surface_mode"){
                    bool tm=kind!="cavity_te";Wave w(mesh,s,tm,get(p,"radial_basis"));
                    out=w.cavity(p,mat,tm);
                }
                else if(kind=="scalar") out=scalar_field(mesh,s,p,mat,data);
#ifdef EFEM_MFEM
                else if(kind=="mfem")out=mfem_reference(mesh,p,mat);
#endif
                else throw std::invalid_argument("Unknown field type: "+kind);
                }
            }
            return result(out);
        },py::arg("kind"),py::arg("parameters"),py::arg("media"),py::arg("fields")=Fields{});
#ifdef EFEM_MFEM
    m.attr("mfem")=true;
#else
    m.attr("mfem")=false;
#endif
}
} // namespace ef
