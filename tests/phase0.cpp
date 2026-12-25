// Exercise internal solver state without exporting test hooks in the Python module.
#include "../core/plasma.cpp"
#include "../core/plasma.hpp"
#include "../core/boltzmann.hpp"
#include "../core/charged_transport.hpp"
#include "../core/electronegative.hpp"
#include "../core/reacting_domain.hpp"
#include "../core/spacecharge.cpp"
#include "../core/flight.cpp"
#include "../core/rf_fluid.cpp"
#include <cassert>
#include <cstring>
#include <iostream>
#include <iomanip>

using namespace ef;

void heat_test(){
    double ar=wall_heat(300,1e21,0,0),n2=wall_heat(300,0,1e21,0),n=wall_heat(300,0,0,1e21);
    assert(std::abs(n2/ar-std::sqrt(39.948/28.0134))<1e-12);
    assert(std::abs(n/n2-std::sqrt(2.))<1e-12);
    assert(std::abs(wall_heat(300,5e20,3e20,2e20)/(.5*ar+.3*n2+.2*n)-1)<1e-12);
    std::cout<<"h_Ar="<<ar<<" h_N2="<<n2<<" h_N="<<n<<"\n";
}

void barrier_test(const Mesh& mesh){
    Values cfg{{"electron_samples",1},{"discharge",3},{"secondary_emission",.1}};
    Fields node,series{{"wafer_drop",{0}},{"ground_drop",{0}}};
    for(auto name:{"potential","Ar","N2","N","Ar_plus","N2_plus","N_plus"})node[name]=Vec(3);
    node["Te"]=Vec(3,3);node["Tg"]=Vec(3,300);node["ne"]=Vec(3,1e15);
    kinetic::ETable xs(1,{0,1},{0,0},{0,0},{Vec(16,1e-20),Vec(16,1e-20)});
    auto barrier=[&](double fraction){
        node["Ar"]=Vec(3,(1-fraction)*1e21);node["Ar_plus"]=Vec(3,(1-fraction)*1e15);
        node["N2"]=Vec(3,fraction*1e21);node["N2_plus"]=Vec(3,fraction*1e15);
        return kinetic::Flight(mesh,cfg,node,{},series,xs,{1,4},Vec(16),{Vec(16,1),Vec(16,1)}).zones[0].barrier;
    };
    double ar=barrier(0),n2=barrier(1);
    assert(std::abs(n2-3*(.5*std::log(28.0134*amu/(2*pi*me))-std::log(1.1)))<1e-12);
    assert(std::abs(ar-n2-1.5*std::log(39.948/28.0134))<1e-12);
    assert(std::abs(std::exp(-barrier(.5)/3)-.5*(std::exp(-ar/3)+std::exp(-n2/3)))<1e-14);
    std::cout<<"V_Ar="<<ar<<" V_N2="<<n2<<"\n";
}

void transport_test(const Gas& g){
    Operator op(g);
    Vec wind(g.links.size(),.1);
    op.assemble(Vec(3,1),Vec(3,2),nullptr,false,&wind);
    op.factor();
    for(Vec rhs:{Vec(3),Vec{1,2,0},Vec{3,-1,2}}){
        Vec check=op.flux(op.solve_factored(rhs));
        for(int i=0;i<3;++i)assert(std::abs(check[i]-rhs[i])<1e-8);
    }
    assert(op.factorizations==1);
    // Keep the identity preconditioner and inject pathological flux matrices.
    auto breakdown=[&](const Vec& rhs,const char* reason){
        try {op.solve_factored(rhs);}
        catch(const std::runtime_error& e){
            assert(std::string(e.what()).find(reason)!=std::string::npos);
            return;
        }
        assert(false);
    };
    op.assemble(Vec(3),Vec(3,1));op.factor();
    op.drift_max=1.;
    op.a(0,0)=0.;
    breakdown({1,0,0},"dot(r0,v)");
    op.a(0,0)=std::numeric_limits<double>::infinity();
    breakdown({1,0,0},"rho");
    // A=[[1,1],[1,0]]: the intermediate residual is orthogonal to its image.
    op.a(0,0)=1.;op.a(0,1)=1.;op.a(1,1)=0.;
    breakdown({1,1,0},"omega");
    // A=[[2,0],[1,0]]: the intermediate residual is in the null space.
    assert(g.links[0].i==0 && g.links[0].j==1);
    op.adv[0]=-.5;
    op.a(0,0)=2.5;op.a(0,1)=.5;op.a(1,1)=-.5;
    breakdown({1,1,0},"dot(t,t)");
}

void topology_test(){
    // Identical gas node indices and counts, different off-diagonal pattern.
    Mesh a({{0,0},{1,0},{0,1}},{{0,1,2}},{0},{});
    Mesh b({{0,0},{1,0},{1,1}},{{0,1,2}},{0},{});
    StageCache cache;
    Values p{{"pressure",10},{"gas_temperature",300},{"charge_mixed",1.}},stats;
    Gas first(a,p,&cache);
    ChargeSolve charge(first,p);
    auto& s=dynamic_cast<ChargeImpl<3>&>(*charge.solver);
    s.gauge=0;
    for(auto& block:s.A.diagonal)block.setIdentity();
    s.A.factor(true);s.prepared=true;
    charge.save(cache);
    cache.pattern=std::make_unique<Pattern>(std::move(first.pattern));
    Gas same(a,p,&cache);
    ChargeSolve reused(same,p);
    reused.restore(cache,stats);
    auto& carried=dynamic_cast<ChargeImpl<3>&>(*reused.solver);
    assert(same.reused_pattern && carried.prepared);
    assert(carried.gauge==0 && carried.A.tree);
    // The old identity factor is only a preconditioner for the new operator.
    carried.number=carried.production=1.;
    for(auto& d:carried.A.diagonal){d.setIdentity();d*=2.;}
    for(auto& rhs:carried.A.b)rhs.setOnes();
    auto correction=carried.direction(1.,1.e-8,stats);
    assert(stats["charge_refined"]==1. && stats["charge_factorizations"]==0.);
    for(auto& x:correction)assert((x.array()-.5).abs().maxCoeff()<1.e-12);
    reused.save(cache);
    cache.pattern=std::make_unique<Pattern>(std::move(same.pattern));
    Gas other(b,p,&cache);
    ChargeSolve fresh(other,p);
    fresh.restore(cache,stats);
    auto& new_solver=dynamic_cast<ChargeImpl<3>&>(*fresh.solver);
    assert(!other.reused_pattern && !new_solver.prepared && !cache.factors);
    assert(new_solver.A.reduced.L.empty());
    assert(other.pattern.at(1,2)>=0);
}

void certification_test(){
    assert(!energy_converged(.001,.0001,true));
    assert(!energy_converged(0.,.0001,true));
    assert(energy_converged(.001,1.e-8,true));
    assert(!energy_converged(.001,1.e-8,false));
    assert(energy_converged(1.e-7,1.e-8,false));
    for(auto [key,limit]:Values{{"em_error",.005},{"rf_charge_error",1.e-5},{"energy_error",.01},
                             {"particle_error",.01},{"current_divergence",.01},{"element_local_error",.01}}){
        Output out;
        out.stats={{"converged",1.},{key,-limit}};
        certify_final(out);
        assert(out.stats["converged"]==1. && out.stats["post_finish_check_failed"]==0.);
        out.stats[key]=-1.001*limit;
        certify_final(out);
        assert(!out.stats["converged"] && out.stats["post_finish_check_failed"]==1.);
        assert(out.stats.at("post_finish_failed_"+key)==1.);
        assert(out.warnings.back()=="post_finish_check_failed");
    }
}

void mixed_fallback_test(const Gas& g){
    // A triangular system whose off-node entry exceeds FP32's range.
    // Its double solution and residual are both exactly representable.
    Values stats;
    ChargeImpl<3> solver(g,{{"charge_mixed",1.}},ion_metadata({}));
    auto& A=solver.A;
    for(auto& d:A.diagonal)d.setIdentity();
    for(auto& b:A.b)b.setZero();
    A.above[g.pattern.at(0,1)](0,0)=1.e40;
    A.b[1][0]=1.;
    solver.number=solver.production=1.;
    auto x=solver.direction(1.,1.e-8,stats);
    assert(!solver.mixed && stats["charge_double_fallbacks"]==1.);
    assert(stats["charge_factor_precision"]==64.);
    auto check=A.apply(x);
    for(int i=0;i<g.n;++i)assert((check[i]-A.b[i]).isZero());
}

void mixture_test(const Gas& g){
    Values p{{"pressure",10},{"gas_temperature",300},{"reactive_mixture",1},{"fraction_n2",.4}},stats;
    Mixture mix(g,p);
    mix.W=Vec(3,1);mix.reset();
    Operator op(g);
    for(double flux:{0.,.001}){
        mix.tracer_flux[0]=flux;
        auto y=mix.solve(op,Vec(3,.6),Vec(3,.4),Vec(3,300),0,stats);
        assert(std::abs(dot(g.vol,y)/sum(g.vol)-.4)<1e-12);
        if(flux)assert(maximum(y)>minimum(y));
        assert(op.factorizations==(flux?2u:1u));
    }
}

void jacobian_test(){
    Fields t,state{{"z",{0,.1,.2,.3}},{"potential",Vec(4)}};
    for(auto key:{"ne","ni","energy_density"})state[key]=Vec(4,1e15);
    for(std::string key:{"mobility","diffusion","ionization","loss"}){
        t[key+"_energy"]={0,10};t[key+"_coefficients"]={1,0,0,0};
    }
    rf1d::Solver s({{"dt",1e-9},{"ion_inertia",1},{"mui",1},{"di",1}},state,t);
    for(int side:{0,1}){
        int j=side?3:0;
        auto eval=[&](double v){
            s.rows[j].clear();s.now[j][4]=v;s.wall(side);
            return s.rows[j];
        };
        double x=(side?1:-1)*.4*s.sound/rf1d::velocity_scale,h=1e-6;
        auto a=eval(x),b=eval(x+h),c=eval(x-h);
        for(int k:{1,4}){
            double fd=(b.residual[k]-c.residual[k])/(2*h);
            std::cout<<"side="<<side<<" row="<<k<<" AD="<<a.diag(k,4)<<" FD="<<fd<<"\n";
            assert(std::abs(a.diag(k,4)/fd-1)<1e-8);
        }
    }
}

void anderson_test(){
    Mechanism rx(1,{},{});
    State u(1,{{"te_initial",20},{"gas_temperature",3000},{"space_charge",1},
               {"reactive_mixture",1},{"vibration",1}},
            {{"electron",{1}},{"phi_bulk",{-1}}},rx);
    Anderson a;
    // Collinear updates (1 and 2) force a pivot in the regularized system.
    auto y=u.packed(),x=y;
    auto parts=u.parts();
    auto index=[&](Vec& field){
        auto it=std::find(parts.begin(),parts.end(),&field);
        assert(it!=parts.end());
        return it-parts.begin();
    };
    for(int j:{0,1}){
        auto old=y;
        old[index(u.phi)]=-100;old[index(u.Te)]=100;old[index(u.Tg)]=30000;
        old[index(u.ev)]=100;old[index(u.mix)]=100;
        Vec f(y.size());f[index(u.phi)]=j;
        a.history.push_back({old,f});
    }
    x[index(u.phi)]-=3;
    a.mix(u,x,.1,2);
    assert(u.phi[0]==-6 && u.Te[0]==24 && u.Tg[0]==5000);
    assert(u.ev[0]==.0625 && u.mix[0]==0.);
    assert(a.history.size()==2);
}

void qr_test(){
    Anderson a;
    Vec b(3);Int skip(3);
    std::vector<Vec> delta{{1,0},{0,10},{2,0}};
    assert(a.filtered_qr(delta,{4,5},b,skip));
    assert(skip[0] && !skip[1] && !skip[2]);
    assert(b[0]==0 && b[1]==.5 && b[2]==2);
    // The old, tiny secant would violate the coefficient bound. Retry
    // with just the most recent one and reject even that if necessary.
    delta={{0,1.e-6},{1,0}};skip=Int(2);b=Vec(2);
    assert(a.filtered_qr(delta,{1,1},b,skip));
    assert(skip[0] && !skip[1] && b[1]==1 && a.norm_retries==1);
    delta={{1,0}};skip=Int(1);b=Vec(1);
    assert(!a.filtered_qr(delta,{10,0},b,skip));
    assert(skip[0] && a.rejected_norm==1);
    delta={{0,0}};skip=Int(1);b=Vec(1);
    assert(!a.filtered_qr(delta,{1,1},b,skip));
    assert(a.rejected_rank==1);
}

template<class T> void check_front(const Pattern& pattern,T diagonal,T edge){
    Sym<T> a(pattern);
    std::vector<T> exact(pattern.n);
    for(int j=0,k=0;j<pattern.n;++j){
        exact[j]=T(1.+(j%11)*.1);
        for(int e=pattern.addr[j];e<pattern.addr[j+1];++e,++k)
            a.a[k]=pattern.addr[e]==j?diagonal:edge;
    }
    auto b=a.apply(exact);
    omp_set_num_threads(1);
    a.factor();
    auto l=a.l,d=a.d,x=a.solve(b);
    for(int j=0;j<pattern.n;++j)assert(std::abs(x[j]-exact[j])<1.e-11);
    omp_set_num_threads(6);
    assert(pattern.front_workers(sizeof(T))>1);
    a.factor();
    auto y=a.solve(b);
    assert(!std::memcmp(a.l.data(),l.data(),sizeof(T)*l.size()));
    assert(!std::memcmp(a.d.data(),d.data(),sizeof(T)*d.size()));
    assert(!std::memcmp(x.data(),y.data(),sizeof(T)*x.size()));
}

void nd_test(){
    std::vector<Point> sites;
    std::vector<std::pair<int,int>> edges;
    constexpr int side=128;
    for(int i=0;i<side*side;++i){
        sites.push_back({double(i%side),double(i/side)});
        if(i%side)edges.emplace_back(i-1,i);
        if(i>=side)edges.emplace_back(i-side,i);
    }
    auto order=nd_order(sites,edges);
    std::reverse(edges.begin(),edges.end());
    assert(order==nd_order(sites,edges));
    Pattern p((int)sites.size(),edges,order,true,true);
    assert(p.front && !p.arena_fallback);
    for(int i=0;i<p.n;++i)assert(p.perm[p.inv[i]]==i);
    check_front(p,6.,-1.);
    check_front(p,C(6.,.4),C(-1.,.3));
    #pragma omp parallel num_threads(2)
    {assert(p.front_workers(sizeof(C))==1);}
    p.extra_budget=0;
    assert(p.front_workers(sizeof(C))==1);
}

void schur_test(const Gas& g){
    // Exact, well-scaled Gauss/current and species blocks. Verify a
    // second Newton RHS reuses the hierarchy without a hidden LDU.
    for(int fail:{0,1}){
        Values stats;
        ChargeImpl<3> s(g,{{"charge_mixed",1.},{"schur_amg",1.}},ion_metadata({}));
        s.number=s.production=1.;
        for(auto& d:s.A.diagonal){
            d.setIdentity();
            d.row(0).swap(d.row(1));
            if(fail)d(1,0)=-1.; // invalid conductivity but nonsingular
        }
        for(int i=1;i<=2;++i){
            for(auto& v:s.A.b)v.setConstant(double(i));
            auto x=s.direction(1.,1.e-8,stats);
            auto b=s.A.apply(x);
            for(int j=0;j<g.n;++j)assert((b[j]-s.A.b[j]).norm()<1.e-10);
        }
        if(fail){
            assert(!s.schur && stats["schur_fallbacks"]==1.);
            assert(stats["charge_factorizations"]==1. && stats["charge_refined"]==2.);
        }else{
            assert(stats["schur_setups"]==1. && stats["schur_reuses"]==1.);
            assert(stats["schur_accepted"]==2. && stats["schur_true_max"]<=1.);
            assert(stats["charge_factorizations"]==0.);
        }
    }
}

void swarm_kernel_test(){
    using namespace ef::kinetic;
    Random rng(913);
    // Force an actual ionization on a single-channel table. The daughter
    // is the less energetic particle; check its CDF and the pair energy.
    for(int gas:{0,1}){
        ETable ion(1.,{gas},{Ionization},{16.},{Vec(100,1.)});
        Densities target{};
        target[gas]=1.;
        double w=gas?13.:10.;
        int below=0;
        for(int k=0;k<50000;++k){
            V3 v{0.,0.,std::sqrt(2*76.*q/me)},child;
            ElectronEvent ev;
            assert(ion.collide(target,300.,v.norm(),v,child,rng,ev,true));
            double a=.5*me/q*v.norm2(),b=.5*me/q*child.norm2();
            assert(b<=30. && std::abs(a+b+ev.loss-76.)<1.e-12);
            below+=b<=w;
        }
        assert(std::abs(below/50000.-std::atan(1.)/std::atan(30./w))<.009);
    }
    ETable elastic_xs(.1,{0},{kinetic::Momentum},{0.},{Vec(2000,2.e-20)},true);
    for(int j:{0,100,1000,1999}){
        double e=(j+.5)*elastic_xs.de,mean=0.;
        for(int k=0;k<100000;++k)mean+=1.-vs_cosine(e,(k+.5)/100000.);
        double total=elastic_xs.partial[j][0].total;
        assert(std::abs(total*(mean/100000.)/2.e-20-1.)<2.e-9);
        assert(total*std::sqrt(2*q*e/me)<=elastic_xs.nu_max[0]);
    }
}

void saved_state_test(){
    Mesh m({{0,0},{1,0},{0,1}},{{0,1,2}},{0},{{0,1,Wafer},{1,2,Ground}});
    Values cfg{{"discharge",3},{"pressure",10.},{"gas_temperature",300.},
               {"ne_initial",1.e15},{"te_initial",3.},{"collision_frequency",1.e8}};
    Media media;
    Fields table{{"temperature",{1.,6.}},{"Ar_loss",{1.e-14,6.e-14}}};
    StageCache cache;
    Plasma a(m,cfg,media,table,{},&cache);
    a.wafer_history={1.,2.};a.ground_history={3.,4.};
    a.u.phi={.1,.2,.3};
    a.update();
    for(int i=0;i<a.n;++i){
        double t=a.u.Te[i];
        a.Q[i]=q*(a.ne[i]*a.electron_loss(i,t)+a.edge_loss(i,t)/a.g.vol[i]);
    }
    Anderson aa;
    auto original=a.u.packed();
    auto wafer=a.wafer_history,ground=a.ground_history;
    auto phi=a.u.phi;
    auto eval=[&](){return a.evaluate_final_state(a.u);};
    double clean=eval();
    double repeat=std::abs(eval()-clean);
    assert(clean<1.e-12 && repeat==0.);
    assert(original==a.u.packed() && phi==a.u.phi && wafer==a.wafer_history && ground==a.ground_history);
    assert(!cache.pattern && aa.history.empty());
    bool unchanged=original==a.u.packed() && phi==a.u.phi && wafer==a.wafer_history &&
                   ground==a.ground_history && !cache.pattern && aa.history.empty();
    a.u.Te[1]*=1.05;
    a.update();
    double perturbed=eval();
    assert(perturbed>energy_goal);
    double cancellation=imbalance({1.,-1.},{0.,0.},2.);
    assert(cancellation==1.);
    ActiveEquations mask{true,true,true,true,true,true,.001};
    Output out;
    for(auto k:{"energy_error","particle_error","N_balance_error","cost_error","rf_balance_error",
                "rf_charge_error","em_error","gas_energy_error","poisson_error","current_divergence",
                "ion_local_error","element_error","element_local_error","vibration_error",
                "rf_profile_residual","gas_heat_local_residual","thermal_limited"})out.stats[k]=0.;
    for(auto k:{"energy_exact_at_exit","bias_field_exact","rf_exact_at_exit","transport_exact_at_exit","converged"})
        out.stats[k]=1.;
    out.stats["energy_local_residual"]=clean;
    certify_final(out,&mask);
    assert(out.stats.at("converged")==1.);
    int rejected=0;
    for(auto [k,v]:out.stats){
        if(k=="post_finish_check_failed" || k=="converged")continue;
        for(int test=0;test<2;++test){
            Output broken=out;
            if(test)broken.stats[k]=std::numeric_limits<double>::quiet_NaN();
            else broken.stats.erase(k);
            certify_final(broken,&mask);
            assert(!broken.stats.at("converged"));
            ++rejected;
        }
    }
    out.stats["energy_local_residual"]=perturbed;
    out.stats["energy_inner_residual"]=clean;
    certify_final(out,&mask);
    assert(!out.stats.at("converged"));
    std::cout<<"saved "<<clean<<" "<<perturbed<<" "<<cancellation<<" "<<rejected<<" "<<int(unchanged)<<" "<<repeat<<"\n";
}

void signed_swarm_test(){
    constexpr int n=32;
    double worst=0.;
    for(int m:{0,1,2}){
        std::vector<Vec> cross{Vec(n,2.e-20)};
        Swarm s(.1,300.,0.,Vec(n,1.e-19),Vec(n,1.e-24),{.3},{m},cross);
        for(int i=3;i<n;++i){
            double count=0.;
            for(auto [k,v]:s.gain[i]){
                assert(k>=0 && k<n);
                count+=v;
            }
            worst=std::max(worst,std::abs(count/s.loss[i]-m));
            if(!m){
                assert(s.gain[i].empty() && s.attachment[i]==s.loss[i]);
                assert(s.physical_cost[i]==((i+.5)*.1)*s.loss[i]);
            }
        }
    }
    assert(worst<1.e-12);
    // A nearly zero pivot in a nonsingular anchored block must trigger
    // the pivoting path. Compare the solution with the original two rows.
    Swarm s(.1,300.,0.,Vec(n,1.e-19),Vec(n,1.e-24),{-.1},{1},std::vector<Vec>{Vec(n)});
    s.last_up=2;
    Reversible b(s);
    b.col(1)[1]=-2.;b.col(1)[2]=-1.;b.col(2)[1]=-1.;b.col(2)[2]=-1.e-18;
    assert(!b.factor());
    b.pivoted=true;
    b.pivot_factor();
    Vec rhs{0.,5.,2.};
    b.solve(rhs);
    double defect=std::max(std::abs(2*rhs[1]+rhs[2]-5.),std::abs(rhs[1]+1.e-18*rhs[2]-2.));
    assert(defect<1.e-14);
    std::cout<<"multiplicity "<<worst<<" pivot "<<defect<<"\n";
}

template<int N>
void ion_blocks(const Pattern& p){
    using System=Blocks<N>;
    System a(p);
    a.clear();a.plan_solve();
    assert(a.split);
    typename System::Vector exact(p.n);
    for(int i=0,k=0;i<p.n;++i){
        auto& d=a.diagonal[i];
        d.diagonal().setConstant(6.);
        for(int j=0;j<N;++j){
            exact[i][j]=1.+((i+j*3)%23)*.01;
            d(j,(j+1)%N)=.12;
        }
        for(int e=p.addr[i];e<p.addr[i+1];++e,++k)if(p.addr[e]!=i){
            a.above[k].diagonal().setConstant(-.79);
            a.below[k].diagonal().setConstant(-1.11);
        }
    }
    omp_set_num_threads(1);
    auto rhs=a.apply(exact);
    double fp,mixed,repeat;
    auto x=a.checked_solve(rhs,false,1.e-11,fp);
    auto y=a.checked_solve(rhs,true,1.e-11,mixed);
    assert(!a.precision_fallback && !a.reduced.L.empty());
    omp_set_num_threads(6);
    auto b=a.apply(exact);
    auto z=a.checked_solve(b,true,1.e-11,repeat);
    double error=0;
    for(int i=0;i<p.n;++i){
        assert(!std::memcmp(y[i].data(),z[i].data(),sizeof(double)*N));
        assert(!std::memcmp(rhs[i].data(),b[i].data(),sizeof(double)*N));
        error=std::max(error,(x[i]-y[i]).norm()/x[i].norm());
    }
    assert(error<1.e-10 && fp<1.e-11 && mixed<1.e-11);
    Pattern two(2,{{0,1}});
    System big(two);
    big.clear();
    for(auto& d:big.diagonal)d.setIdentity();
    // Triangular and nonsingular in FP64; one off-node factor exceeds FP32.
    big.above.entries[0](0,0)=1.e42;
    big.factor(true);
    assert(big.precision_fallback && big.reduced.L.empty() && !big.full.L.empty());
    std::cout<<"block "<<N<<" "<<fp<<" "<<mixed<<" "<<error<<" "<<big.precision_fallback<<"\n";
}
void charge_blocks(bool explicit_h2=false){
    std::vector<std::pair<int,int>> edges;
    std::vector<Point> sites;
    for(int i=0;i<4096;++i){
        if(i%64)edges.emplace_back(i-1,i);
        if(i>=64)edges.emplace_back(i-64,i);
        sites.push_back({double(i%64),double(i/64)});
    }
    Pattern grid(4096,edges,nd_order(sites,edges),true,true);
    if(explicit_h2){
        ion_blocks<9>(grid);
        using State=Eigen::Matrix<double,9,1>;
        using Matrix=Eigen::Matrix<double,9,9>;
        Vec masses={me,39.948*amu,31*amu,30*amu,3*amu,2*amu,31*amu};
        State x;x<<11.,1.,.3,.4,.1,.15,.2,.15,3.2;
        double worst=0.;
        for(auto kind:{charged::BoundaryKind::grounded,charged::BoundaryKind::dielectric}){
            Matrix J;double drop;
            auto f=charged::matched_flux(x,.035,kind,masses,0.,drop,&J);
            assert(f[6]>0 && J(6,6)>0);
            for(int k=0;k<9;++k){
                double h=1.e-5*x[k];
                State p=x,m=x;p[k]+=h;m[k]-=h;
                auto a=charged::matched_flux<State,Matrix>(p,.035,kind,masses,0.,drop,nullptr);
                auto b=charged::matched_flux<State,Matrix>(m,.035,kind,masses,0.,drop,nullptr);
                worst=std::max(worst,((a-b)/(2*h)-J.col(k)).norm()/std::max(1.,J.col(k).norm()));
            }
        }
        std::cout<<"sheath "<<worst<<"\n";
        assert(worst<1.e-6);
        return;
    }
    ion_blocks<6>(grid);ion_blocks<7>(grid);ion_blocks<8>(grid);
}

void charge_rows(){
    charged::Layout layout{{-1,1,1,-1}};
    // Pair-balanced manufactured source. Volumes are not normalized away.
    chem::Rates rates(4,0);
    rates.source={3.,5.,2.,4.};
    Vec n{7.,3.,6.,2.},old{8.,2.,5.,1.};
    auto trial=layout.local(rates,n,old,4,.25,2.);
    auto steady=layout.local(rates,n,old,4,.25,0.);
    Eigen::VectorXd r(5);
    Eigen::MatrixXd J=Eigen::MatrixXd::Zero(5,5);
    r[0]=0.;
    for(int i=0;i<4;++i){
        r[i+1]=trial.residual[i];
        for(int k=0;k<4;++k)J(i+1,k+1)=trial.jac[i*4+k];
    }
    layout.current_row(r);layout.current_row(J);
    assert(r[1]==1. && r[1]==trial.accumulation);
    for(int i=0;i<4;++i)assert(J(1,i+1)==.5*layout.charge[i]);
    assert(steady.accumulation==0. && steady.charge==0.);
    assert(charged::Layout::positive_step(0.,1.,1.)==1.);
    assert(charged::Layout::positive_step(0.,-1.,1.)==0.);
    assert(charged::Layout::positive_step(1.,-4.,1.)<.25);
    std::cout<<"storage "<<r[1]<<" "<<steady.accumulation<<" "<<steady.charge<<"\n";
}

void c4_checks(){
    using namespace ef::chem;
    Mesh m({{0,0},{1,0},{2,0},{0,1},{1,1},{2,1},{0,2},{1,2},{2,2}},
           {{0,1,3},{1,4,3},{1,2,4},{2,5,4},{3,4,6},{4,7,6},{4,5,7},{5,8,7}},
           Int(8),{{0,1,Wafer},{1,2,Ground},{2,5,Ground},{5,8,Ground},
                   {8,7,Exhaust},{7,6,Inlet},{6,3,Axis},{3,0,Axis}});
    DomainGeometry d(m,{1,2,2,2,0,0,0,0});
    double area_error=0.,anti=0.,closure=0.;
    for(int e=0;e<6;++e)for(int a=0;a<2;++a){
        double v=0.;
        for(auto& pt:d.boundary)if(pt.edge==e)v+=pt.area*pt.shape[a];
        auto& b=m.bd[e];double ref=m.side(b,a?b.b:b.a);
        area_error=std::max(area_error,std::abs(v/ref-1.));
    }
    assert(area_error<1.e-13);
    for(double ion:{0.,.035}){
        auto f=corrected_flux({.2,.7,.1},{-.3,.2,.06},.8,ion);
        auto r=corrected_flux({.2,.7,.1},{.3,-.2,-.06},-.8,-ion);
        for(int i=0;i<3;++i)anti=std::max(anti,std::abs(f.total[i]+r.total[i]));
        closure=std::max(closure,std::abs(std::accumulate(f.diff.begin(),f.diff.end(),ion)));
        closure=std::max(closure,std::abs(std::accumulate(f.total.begin(),f.total.end(),ion)-.8));
    }
    assert(anti<1.e-13 && closure<1.e-13);
    Network net;
    net.nel=2;net.gas=3;net.surf=2;
    net.invariants={{1,0,0,0,1,1},{0,1,1,0,0,0},{0,1,0,0,0,0},{0,0,0,1,1,0}};
    net.sites={1.};net.vacancies={3};net.mass={amu,40*amu-me,40*amu,0.,amu,amu};
    net.cv=net.formation=Vec(6);net.validate();
    BoundaryRateContext context;
    context.Te=2.;context.Tg=310.;context.Tw=350.;context.phi=8.;context.drop=4.;
    context.incident={0.,.6,0.};context.energy={0.,5.,0.};
    int w=context.width();
    context.dEnergy=Vec(3*w);context.dEnergy[w+6]=.2;context.dEnergy[w+7]=.7;
    Vec gas={.01,.002,.01},initial={0.,.3};
    // All-abstraction limit: fixed loss of adsorbed H, no replenishment.
    // H_ads + Ar -> H + vacant + Ar. The projectile is catalytic.
    Network starved=net;
    starved.add({0,0,1,0,1,0},{1,0,1,1,0,0},{0,0,1,0,0,0},Vec(6),
                {.17,0.,1.,0.,0.,0.,0.,0.},{1,0,2,0});
    bool refused=false;
    try{linear_wall(starved,{0},gas.data(),context.incident.data(),context.energy.data(),2.,310.,350.);}
    catch(const std::domain_error& e){
        refused=std::string(e.what())=="Insufficient adsorbed H for prescribed abstraction";
    }
    assert(refused);
    auto dead=net.wall(gas,initial,0.,context);
    assert(dead.at("diagnostics")[2]==1 && dead.at("diagnostics")[3]==1 && dead.at("coverage")[1]==.3);
    Network degenerate=net;
    for(int s:{1,-1}){
        Int a={1,0,0,1,0,0},b={0,0,0,0,1,0};
        if(s<0)a.swap(b);
        degenerate.add(a,b,Vec(6),Vec(6),{1.,0.,1.,0.,0.,0.,0.,0.},{1,0,-1,0});
    }
    auto rank=degenerate.wall(gas,initial,0.,context);
    assert(rank.at("diagnostics")[2] && !rank.at("diagnostics")[3]);
    net.add({1,0,0,1,0,0},{0,0,0,0,1,0},{1,0,0,1,0,0},Vec(6),
            {.2,.2,300.,0.,0.,0.,0.,0.},{1,0,0,0});
    net.add({0,0,0,0,1,0},{1,0,0,1,0,0},{0,0,0,0,1,0},Vec(6),
            {.8,.6,300.,0.,0.,0.,0.,0.},{1,0,-1,1});
    net.events.back().wall_temperature=true;
    net.add({0,0,0,0,1,0},{0,0,0,1,0,1},{0,0,0,0,1,0},Vec(6),
            {.7,0.,1.,0.,0.,0.,0.,0.},{1,0,-1,0});
    net.add({0,1,0,0,1,0},{1,1,0,1,0,0},{0,1,0,0,1,0},Vec(6),
            {2.,.8,2.,0.,0.,0.,0.,0.},{1,1,1,0},"",0,true);
    net.events.back().kind=WallEvent::impact_assisted;
    net.events.back().energy_reference=4.;
    auto trigger=net.wall(gas,initial,0.,context);
    assert(trigger.at("taken")[1]==0. && trigger.at("net_gas_flux")[1]==0.);
    net.add({0,1,0,0,0,0},{0,0,1,0,0,0},{0,1,0,0,0,0},Vec(6),
            {1.,0.,1.,0.,0.,0.,0.,0.},{1,0,1,0},"",1,true);
    auto a=net.wall(gas,initial,0.,context);
    assert(a.at("taken")[1]==.6 && a.at("mass")[3]==-.6*me);
    double jac_error=0.,off=0.;
    auto eval=[&](int j,double h){
        auto b=context;Vec c=gas;
        if(j<3)c[j]+=h;
        else if(j==3)b.Te+=h;
        else if(j==4)b.Tg+=h;
        else if(j==5)b.Tw+=h;
        else if(j==6)b.phi+=h;
        else if(j==7)b.drop+=h;
        else if(j<11)b.incident[j-8]+=h;
        else b.energy[j-11]+=h;
        b.energy[1]+=b.dEnergy[w+j]*h;
        return net.wall(c,initial,0.,b).at("net_gas_flux");
    };
    for(int j=0;j<w;++j){
        if(j==8 || j==10 || j==11 || j==13)continue;
        double h=1.e-5*(j<3?.01:j==4 || j==5?300.:1.);
        auto x=eval(j,h),y=eval(j,-h);
        for(int k=0;k<3;++k){
            double fd=(x[k]-y[k])/(2*h),exact=a.at("jacobian")[k*w+j];
            jac_error=std::max(jac_error,std::abs(fd-exact)/std::max(1.e-9,std::abs(exact)));
        }
    }
    for(auto& pt:d.boundary)if(!pt.edge){
        scatter_wall(pt,a.at("jacobian")[0],[&](int i,int j,double v){
            if(i==j)return;
            double h=1.e-7;
            double fd=pt.area*pt.shape[i]*(eval(0,h*pt.shape[j])[0]-eval(0,-h*pt.shape[j])[0])/(2*h);
            off=std::max(off,std::abs(fd/v-1.));
        });
    }
    assert(jac_error<1.e-6 && off<1.e-6);
    std::cout<<"c4 "<<area_error<<" "<<anti<<" "<<closure<<" "<<jac_error<<" "<<off<<" "
             <<trigger.at("taken")[1]<<" "<<a.at("mass")[3]<<"\n";
}

int main(int argc,char** argv){
    assert(argc==2);
    std::cout<<std::setprecision(15);
    Mesh mesh({{0,0},{1,0},{0,1}},{{0,1,2}},{0},{});
    Gas gas(mesh,{{"pressure",10},{"gas_temperature",300}});
    std::string test=argv[1];
    if(test=="c4")c4_checks();
    else if(test=="heat")heat_test();
    else if(test=="barrier")barrier_test(mesh);
    else if(test=="transport")transport_test(gas);
    else if(test=="mixture")mixture_test(gas);
    else if(test=="jacobian")jacobian_test();
    else if(test=="anderson")anderson_test();
    else if(test=="qr")qr_test();
    else if(test=="nd")nd_test();
    else if(test=="schur")schur_test(gas);
    else if(test=="certification")certification_test();
    else if(test=="topology")topology_test();
    else if(test=="mixed_fallback")mixed_fallback_test(gas);
    else if(test=="swarm_kernel")swarm_kernel_test();
    else if(test=="saved_state")saved_state_test();
    else if(test=="general_plasma_state_copy")assert(verify_general_plasma_state_copy());
    else if(test=="signed_swarm")signed_swarm_test();
    else if(test=="explicit_h2")charge_blocks(true);
    else if(test=="charge_blocks")charge_blocks();
    else if(test=="charge_rows")charge_rows();
    else return 2;
}
