// Textually included inside struct Plasma in core/plasma.cpp.
    Vec vibration_v4(bool report,const Vec& wind){
        using System=Blocks<2>;
        using Pair=System::V;
        using Field=System::Vector;
        std::vector<V4Cell> cells(n);
        Field x(n);
        int nt_v4=std::min(omp_get_max_threads(),std::max(1,n/32));
        std::vector<std::exception_ptr> errors(n);
        auto each_node=[&](auto&& compute){
            #pragma omp parallel for schedule(static) num_threads(nt_v4) if(!omp_in_parallel() && nt_v4>1)
            for(int i=0;i<n;++i){
                try{compute(i);}
                catch(...){errors[i]=std::current_exception();}
            }
            for(auto& error:errors)if(error)std::rethrow_exception(error);
        };
        double inlet=sum(g.inlet);
        auto eq=Vibrations::thermal_v4(Tin);
        Pair feed=flow*gas_mix.Nin*fraction*Pair(eq.lo,eq.hi);
        each_node([&](int i){
            x[i]<<u.ev[i],u.ev_hi[i];
            auto& c=cells[i];
            double gasN=std::max(N2[i],1.);
            c.count=gasN*g.vol[i];
            c.bath=vib.bath(u.Tg[i],Ar[i],N2[i],u.N[i],1.,u.Te[i]);
            c.feed=feed*(inlet>0?g.inlet[i]/inlet:0.);
            auto k=local_rates(i,u.Te[i]);
            c.up=ne[i]*k.vibr;c.down=-ne[i]*k.super;
            c.other=rx.destruction[Mechanism::Nitrogen2][i]+u.ni[2][i]*exchange+
                ne[i]*(k.ion[1]+k.di+k.diss+k.exc_A+k.exc_B+k.exc_C+(n_resolved?k.n2ap:0.));
            if(cluster)c.other+=k3m[i]*u.ni[1][i];  // N2+ + N2 + M -> N4+ consumes one N2(X)
            if(arn && N2[i]>0.)c.other+=arn->hot[i]*u.ni[0][i]/N2[i];
            c.injection=rx.vib[i]/gasN;
            double diffusion=get(p,"binary_diffusion",2.e-5)*std::pow(u.Tg[i]/300.,1.75)*101325./pressure;
            D[i]=gasN*diffusion;
            c.outlet=per_area*g.exit[i]*gas_mix.Nin*(gas_mix.active?gasN/gas_mix.W[i]:fraction);
            auto areas=surfaces(i);
            c.surface=0.;
            for(int side=0;side<3;++side){
                double gamma=vib.quench[side],speed=gamma*thermal(u.Tg[i],masses[1]);
                if(rx.two_stream)speed*=2./(2.-gamma);
                if(!side)speed/=1.+speed*get(p,"sheath_height")/diffusion;
                c.surface+=areas[side]*gasN*speed;
            }
            sink[i]=c.surface+c.outlet;
            if(prior_step){
                c.feed+=g.vol[i]*inv_step*prior_n2[i]*Pair(prior_step->ev[i],prior_step->ev_hi[i]);
                sink[i]+=c.count*inv_step;
            }
            c.ar_plus=u.ni[0][i];c.n2_plus=u.ni[1][i];c.n_plus=u.ni[2][i];
            c.hot=two_group?hot[i]:0.;
            c.cex_rate=cex;
        });
        auto rates_at=[&](int i,const Pair& z,Vibrations::Row* population=nullptr){
            return evaluate_v4_cell_rates(vib,cells[i],z,u.ev[i],cex!=0.,two_group,
                                          r26_rate,k_ch_eff,k_hc,population);
        };

        // Lift the same SG edge stencil to both energy components.
        op.assemble(D,sink,nullptr,false,&wind);
        System A(g.pattern);
        A.clear();
        for(int i=0;i<n;++i)A.diagonal[i].diagonal().setConstant(op.a(i,i));
        for(size_t e=0;e<g.links.size();++e){
            auto [i,j,di,dj,k,w]=g.links[e];
            double f=op.adv[e];
            A.diagonal[i].diagonal().array()+=f;A.diagonal[j].diagonal().array()-=f;
            A.above[k].diagonal().setConstant(op.a.a[k]+f);
            A.below[k].diagonal().setConstant(op.a.a[k]-f);
        }
        const auto transport=A.diagonal;
        Field source0(n);
        V4Budget budget;
        double cold=0.;
        std::vector<V4Rates> initial(n);
        std::vector<Vibrations::Row> pop0(n);
        each_node([&](int i){
            initial[i]=rates_at(i,x[i],&pop0[i]);
            source0[i]=initial[i].net;
        });
        for(int i=0;i<n;++i)budget.add(cells[i],initial[i],x[i],sink[i],N2[i],g.vol[i]);
        const auto& scale=budget.scale;
        v["vibration_lo_error"]=budget.balance[0]/scale[0];
        v["vibration_hi_error"]=budget.balance[1]/scale[1];
        v["vibration_error"]=budget.balance.sum()/std::max(1.,budget.input+feed.sum());
        if(prior_step){
            double store=0.;
            for(int i=0;i<n;++i)store+=g.vol[i]*inv_step*(N2[i]*x[i].sum()-
                prior_n2[i]*(prior_step->ev[i]+prior_step->ev_hi[i]));
            v["vibration_storage_W"]=q*store;
            v["vibration_error"]=budget.balance.sum()/std::max({1.,budget.input+feed.sum(),std::abs(store)});
        }
        if(report){
            Vec tv(n),th(n),tail(n),pop(n),ct(n),vt(n),vvfield(n),ev(n),extra(n),excited(n);
            Vec events(n),diss_power(n),pump_hi(n);
            for(int i=0;i<n;++i){
                const auto& a=vib.gas[i];
                events[i]=N2[i]*a.escape_rate;
                diss_power[i]=q*N2[i]*initial[i].s.diss_energy;
                pump_hi[i]=q*N2[i]*initial[i].pump_hi;
                tv[i]=a.T;th[i]=a.T_high;tail[i]=a.last;pop[i]=a.p14_24;ct[i]=a.cx;
                vt[i]=q*N2[i]*a.vt;vvfield[i]=q*N2[i]*a.q_vv;
                ev[i]=q*N2[i]*(cells[i].up-cells[i].down);
                excited[i]=N2[i]*(1-a.p0);
                extra[i]=local_rates(i,u.Te[i]).cold;cold+=ne[i]*g.vol[i]*extra[i];
            }
            auto& y=result.nodes;
            y["Tv"]=m.extend(tv);y["Tv_high"]=m.extend(th);
            y["ev_lo"]=m.extend(u.ev);y["ev_hi"]=m.extend(u.ev_hi);
            y["p14_24"]=m.extend(pop);y["N2_vibrational"]=m.extend(excited);
            y["q_vt"]=m.extend(vt);y["q_vv"]=m.extend(vvfield);y["q_ev"]=m.extend(ev);
            y["vibration_diss_rate"]=m.extend(events);
            y["q_vibration_diss"]=m.extend(diss_power);
            v["vibration_escape_s"]=dot(g.vol,events);
            if(vib.products){
                v["vibration_N2_loss_s"]=v["vibration_escape_s"];
                v["vibration_N_source_s"]=2.*v["vibration_N2_loss_s"];
            }
            if(vib.resolved_pump){
                y["q_ev_hi"]=m.extend(pump_hi);
                v["vibration_pump_hi_W"]=dot(g.vol,pump_hi);
                v["vibration_pump_lo_W"]=dot(g.vol,ev)-v["vibration_pump_hi_W"];
            }
            y["eedf_extrapolation"]=m.extend(extra);y["k_Ar_charge"]=m.extend(ct);
            v["vibration_input_W"]=budget.input*q;v["superelastic_W"]=budget.recover*q;
            v["vibration_vt_W"]=budget.cool*q+budget.vv;v["vibration_vv_W"]=budget.vv;
            v["vibration_diss_W"]=budget.diss*q;v["vibration_chemical_W"]=budget.react*q;
            v["vibration_exhaust_W"]=budget.out*q;v["vibration_inlet_W"]=feed.sum()*q;
            v["vibration_wall_W"]=budget.wall*q;v["vibration_J"]=budget.total*q;
            v["vibration_tail_max"]=maximum(tail);v["vibration_cold_fraction"]=cold/dot(ne,g.vol);
            v["vibration_T_max"]=maximum(tv);v["vibration_T_avg"]=dot(g.vol,tv)/sum(g.vol);
            v["vibration_T_high_max"]=maximum(th);v["p14_24_avg"]=dot(g.vol,pop)/sum(g.vol);
            if(v["vibration_cold_fraction"]>1.e-10)result.warnings.push_back("cold_eedf");
            if(maximum(tail)>.01)result.warnings.push_back("vibration_tail");
            return {};
        }

        std::vector<Vibrations::Row> trial_pop(n);
        std::vector<V4Rates> trial_rates(n);
        auto residual=[&](const Field& z,Field& rhs,Field& src,bool reuse=false){
            rhs=A.apply(z);
            Pair norm=Pair::Zero();
            each_node([&](int i){
                if(!reuse){
                    trial_rates[i]=rates_at(i,z[i],&trial_pop[i]);
                    src[i]=trial_rates[i].net;
                }
                rhs[i]=cells[i].count*src[i]+cells[i].feed-rhs[i];
            });
            for(int i=0;i<n;++i)norm+=rhs[i].cwiseAbs();
            // Use a common energy scale during ignition. A nearly empty
            // high band can grow by orders of magnitude in one Newton step.
            return norm.sum()/scale.sum();
        };
        Pair inv(1./vib.E46[7],1./vib.E46[45]);
        Field trial(n),rhs,trial_rhs,trial_src(n);
        double norm=residual(x,rhs,source0,true),inv_dt=norm>1.e-4?2000.:1.;
        constexpr double goal=1.e-9;
        double outer=get(v,"residual",1.);
        double tol=strict_inner || outer<1.6*get(p,"tolerance",.001) ? goal :
                   std::clamp(1.e-4*outer,goal,1.e-6);
        for(int iter=0;iter<16 && norm>tol;++iter){
            each_node([&](int i){
                double slack=std::max(0.,1-inv.dot(x[i]));
                A.diagonal[i].diagonal().array()+=cells[i].count*inv_dt;
                for(int j=0;j<2;++j){
                    double step=1.e-6*std::max(1.e-6,x[i][j]);
                    Pair z=x[i];
                    double dl=std::min(step,x[i][j]),dr=std::min(step,slack/inv[j]);
                    double delta=dr>0 && dr>=dl?dr:-dl;
                    if(delta==0.)continue;
                    z[j]+=delta;
                    A.diagonal[i].col(j)-=cells[i].count*(rates_at(i,z).net-source0[i])/delta;
                }
            });
            A.factor();
            auto dx=A.solve(rhs);
            A.diagonal=transport;
            double alpha=1.;
            auto limit=[&](double mass,double delta){
                if(delta<0)alpha=std::min(alpha,.99*mass/(-delta));
            };
            for(int i=0;i<n;++i){
                for(int j=0;j<2;++j)limit(x[i][j],dx[i][j]);
                limit(1-inv.dot(x[i]),-inv.dot(dx[i]));
            }
            bool accepted=false;
            for(;alpha>=.03125;alpha*=.5){
                for(int i=0;i<n;++i)trial[i]=x[i]+alpha*dx[i];
                double next=residual(trial,trial_rhs,trial_src);
                // Test the fully nonlinear backward Euler residual. In a
                // stiff exchange transient the steady residual can initially
                // grow while moving between conditional branches.
                double transient=0.;
                for(int i=0;i<n;++i)
                    transient+=(trial_rhs[i]-cells[i].count*inv_dt*(trial[i]-x[i])).lpNorm<1>();
                if(next<norm || transient<norm*scale.sum()*(1.-.1*alpha)){
                    x.swap(trial);rhs.swap(trial_rhs);source0.swap(trial_src);
                    pop0.swap(trial_pop);initial.swap(trial_rates);
                    norm=next;accepted=true;break;
                }
            }
            if(!accepted)inv_dt=std::max(100.,inv_dt*5.);
            else if(alpha<.25)inv_dt=std::max(100.,inv_dt*2.);
            else inv_dt*=norm<.001?.1:.25;
        }
        v["vibration_newton_residual"]=norm;
        vibration_inexact=!(std::isfinite(norm) && norm<=goal);
        v["vibration_newton_exhausted"]+=double(!(std::isfinite(norm) && norm<=tol));
        Vec next(n);next_hi.resize(n);
        each_node([&](int i){
            next[i]=x[i][0];next_hi[i]=x[i][1];
            vib.update_v4_cached(i,pop0[i],initial[i].s,cex);
        });
        return next;
    }

    // Conserve vibrational energy of the ground electronic manifold.
    // Unknown is eV per N2(X). Use the *actual* ground-state molecular
    // number flux from the elemental solve plus diffusive mixing of Ev.
    // Newly produced molecules enter v=0, apart from gas at the inlet.
    Vec vibration(bool report=false){
        if(!vib.active)return {};
        Vec wind;
        if(!gas_mix.active){
            wind=g.wind;
            for(double& x:wind)x*=gas_mix.Nin*fraction;
        }
        if(vib.v4_active)return vibration_v4(report,gas_mix.active?gas_mix.ground_molecule_flux:wind);
        double feed=flow*gas_mix.Nin*fraction*vib.inlet;
        double inlet=sum(g.inlet);
        double excite=0.,recover=0.,react=0.,cool=0.,out=0.,cold=0.,total=0.,wall=0.;
        Vec Tv(n),excited(n),tail(n),Qvt(n),Qev(n),extrapolated(n),ct(n);
        Vec Qvv(report && vib.vv_active?n:0);
        double vv_total=0.;
        for(int i=0;i<n;++i){
            double local=u.ev[i];
            double gasN=std::max(N2[i],1.);
            double count=gasN*g.vol[i];
            auto& a=vib.gas[i];
            auto k=local_rates(i,u.Te[i]);
            double up=ne[i]*k.vibr,down=-ne[i]*k.super;
            double energy=up-down;
            double other=rx.destruction[Mechanism::Nitrogen2][i]+u.ni[2][i]*exchange+
                         ne[i]*(k.ion[1]+k.di+k.diss+k.exc_A+k.exc_B+k.exc_C+(n_resolved?k.n2ap:0.));
            if(cluster)other+=k3m[i]*u.ni[1][i];  // N2+ + N2 + M -> N4+ consumes one N2(X)
            if(arn && N2[i]>0.)other+=arn->hot[i]*u.ni[0][i]/N2[i];
            double ct_loss=a.cx_energy*u.ni[0][i];
            // Reaction-network vibrational injection (e.g. N2(A) pooling) is
            // already in eV/m^3/s; convert to per-N2(X) molecule.
            double rx_vib=rx.vib[i]/gasN;
            double vib_gain=std::max(0.,rx_vib),vib_loss=std::max(0.,-rx_vib);
            // eV per ground-state molecule per second. Only R26 samples v=4..6.
            ct_loss+=r26_rate*a.e46*u.ni[2][i];
            double returned=0.;
            if(two_group){
                double quantum=u.ni[1][i]*N2[i]*vib.e1/gasN;
                returned=quantum*hot[i]*a.p0*k_hc;
                ct_loss+=quantum*(1.-hot[i])*(1.-a.p0)*k_ch_eff;
            }
            double chemical=local*other+ct_loss+vib_loss-returned-vib_gain;
            double diffusion=get(p,"binary_diffusion",2.e-5)*std::pow(u.Tg[i]/300.,1.75)*101325./pressure;
            D[i]=gasN*diffusion;
            double outlet=per_area*g.exit[i]*gas_mix.Nin*(gas_mix.active?gasN/gas_mix.W[i]:fraction);
            double surface=0.;
            auto areas=surfaces(i);
            for(int side=0;side<3;++side){
                double gamma=vib.quench[side];
                double speed=gamma*thermal(u.Tg[i],masses[1]);
                if(rx.two_stream)speed*=2./(2.-gamma);
                if(!side)speed/=1.+speed*get(p,"sheath_height")/diffusion;
                surface+=areas[side]*gasN*speed;
            }
            // Recoverable power and reaction removal are linearized as
            // implicit sinks to keep energy positive during ignition.
            double inv=1./std::max(1.e-25,local);
            double resistance=count*(other+(std::max(0.,a.vt)+down+ct_loss+vib_loss)*inv);
            sink[i]=resistance+outlet+surface;
            source[i]=count*(up+returned+vib_gain-std::min(0.,a.vt))+(inlet>0.?feed*g.inlet[i]/inlet:0.);
            if(vib.vv_active){
                double loss=N2[i]*a.vv; // eV per N2(X) per second
                sink[i]+=count*std::max(0.,loss)*inv;
                source[i]-=count*std::min(0.,loss);
                vv_total+=count*loss;
                if(report)Qvv[i]=q*N2[i]*loss;
            }
            excite+=count*up;recover+=count*down;
            react+=count*chemical;cool+=count*a.vt;
            wall+=surface*local;out+=outlet*local;
            if(report){
                total+=count*local;
                Tv[i]=a.T;ct[i]=a.cx;
                excited[i]=(1.-a.p0)*gasN;tail[i]=a.last;
                Qvt[i]=gasN*a.vt*q;Qev[i]=gasN*energy*q;
                cold+=ne[i]*g.vol[i]*k.cold;extrapolated[i]=k.cold;
            }
        }
        // The existing power ledger uses vibration_vt_W for all transfer
        // to translation. vibration_vv_W is the V-V share of that total.
        if(vib.vv_active)cool+=vv_total;
        double input=excite+feed,released=recover+react+cool+wall+out;
        v["vibration_error"]=(input-released)/std::max({1.,input,released});
        if(prior_step){
            double store=0.;
            for(int i=0;i<n;++i){
                double old=prior_n2[i]*prior_step->ev[i];
                store+=g.vol[i]*inv_step*(N2[i]*u.ev[i]-old);
                sink[i]+=g.vol[i]*inv_step*N2[i];
                source[i]+=g.vol[i]*inv_step*old;
            }
            v["vibration_storage_W"]=q*store;
            v["vibration_error"]=(input-released-store)/std::max({1.,input,released,std::abs(store)});
        }
        if(report){
            v["vibration_input_W"]=excite*q;
            v["superelastic_W"]=recover*q;
            v["vibration_vt_W"]=cool*q;
            v["vibration_chemical_W"]=react*q;
            v["vibration_exhaust_W"]=out*q;
            v["vibration_inlet_W"]=feed*q;
            v["vibration_wall_W"]=wall*q;
            v["vibration_J"]=total*q;
            v["vibration_tail_max"]=maximum(tail);
            v["vibration_cold_fraction"]=cold/dot(ne,g.vol);
            v["vibration_T_max"]=maximum(Tv);
            v["vibration_T_avg"]=dot(g.vol,Tv)/sum(g.vol);
            auto& y=result.nodes;
            y["Tv"]=m.extend(Tv);y["N2_vibrational"]=m.extend(excited);
            y["q_vt"]=m.extend(Qvt);y["q_ev"]=m.extend(Qev);
            if(vib.vv_active){
                v["vibration_vv_W"]=vv_total*q;
                y["q_vv"]=m.extend(Qvv);
            }
            y["eedf_extrapolation"]=m.extend(extrapolated);
            y["k_Ar_charge"]=m.extend(ct);
            if(v["vibration_cold_fraction"]>1.e-10)result.warnings.push_back("cold_eedf");
            if(v["vibration_tail_max"]>.01)result.warnings.push_back("vibration_tail");
            result.warnings.push_back("vibration_thermal");
            return {};
        }
        op.assemble(D,sink,nullptr,false,gas_mix.active?&gas_mix.ground_molecule_flux:&wind);
        Vec next=op.solve(source);
        for(double& x:next)x=std::clamp(x,1.e-20,vib.E.back());
        return next;
    }
