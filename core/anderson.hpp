#pragma once
// Type-II Anderson mixing on physically scaled updates. Limit extrapolation
// of trace populations and suppress it entirely when residuals grow rapidly.
struct Anderson {
    struct Step {Vec y,f;};
    std::deque<Step> history;
    double last=1e90;
    int calls=0,resets=0,rejected=0;
    void reset(){
        if(!history.empty())++resets;
        history.clear();
        last=1e90;
    }
    int dropped=0,rejected_norm=0,rejected_rank=0,norm_retries=0;
    // Newest-first normalized MGS with reorthogonalization. Retain a prefix
    // of the independent columns when the unscaled coefficients grow too large.
    bool filtered_qr(std::vector<Vec>& delta,const Vec& f,Vec& b,Int& skip){
        int m=(int)delta.size(),N=(int)f.size();
        Vec R(m*m),rhs(m),norm(m);
        Int active;
        for(int j=m-1;j>=0;--j){
            auto& col=delta[j];
            double length=std::sqrt(dot(col,col));
            if(!(length>1.e-14 && std::isfinite(length))){skip[j]=1;continue;}
            for(double& x:col)x/=length;
            int k=(int)active.size();
            for(int pass=0;pass<2;++pass)for(int i=0;i<k;++i){
                const auto& q=delta[active[i]];
                double r=dot(q,col);
                R[i*m+k]+=r;
                for(int l=0;l<N;++l)col[l]-=r*q[l];
            }
            double d=std::sqrt(dot(col,col));
            if(!(d>.01)){
                for(int i=0;i<k;++i)R[i*m+k]=0.;
                skip[j]=1;continue;
            }
            for(double& x:col)x/=d;
            R[k*m+k]=d;
            norm[k]=length;
            rhs[k]=dot(col,f);
            active.push_back(j);
        }
        if(active.empty()){++rejected_rank;return false;}
        while(!active.empty()){
            Vec c=rhs;
            for(int i=(int)active.size()-1;i>=0;--i){
                for(int j=i+1;j<(int)active.size();++j)c[i]-=R[i*m+j]*c[j];
                c[i]/=R[i*m+i];
                b[active[i]]=c[i]/norm[i];
            }
            if(dot(b,b)<80.)return true;
            int j=active.back();
            b[j]=0.;skip[j]=1;active.pop_back();
            ++norm_retries;
        }
        ++rejected_norm;
        return false;
    }
    void mix(State &u,const Vec&x,double err,int depth,bool qr=false,
             const std::vector<Vec*>& profiles={},double beta=1.){
        ++calls;
        if(err>last)beta=1.;
        if(err>last*2.5 || err>2.)reset();
        last=err;
        if(!depth || err>2.)return;
        auto y=u.packed();
        // The periodic sheath profiles are part of the fixed point, too.
        // Leaving them one Picard step behind invalidates extrapolated fields.
        int fields=(int)y.size();
        for(auto profile:profiles)y.insert(y.end(),profile->begin(),profile->end());
        if(x.size()!=y.size() || (!history.empty() && history.back().y.size()!=y.size())){reset();return;}
        int m=(int)history.size();
        int n=u.n, N=(int)x.size();
        Vec f(N);
        for(int i=0;i<N;++i)f[i]=y[i]-x[i];
        history.push_back({y,f});
        if(!m)return;
        auto parts=u.parts();
        Vec scale(N);
        for(int i=0;i<fields;i+=n){
            double peak=*std::max_element(y.begin()+i,y.begin()+i+n);
            for(int k=0;k<n;++k)scale[i+k]=parts[i/n]==&u.phi?.1:1./std::max(1e-10,y[i+k]+.05*peak);
        }
        int offset=fields;
        for(auto profile:profiles){
            double w=std::sqrt(double(n)/profile->size())/profile->back();
            for(size_t j=0;j<profile->size();++j)scale[offset++]=w;
        }
        std::vector<Vec> delta(m,Vec(N));
        for(int j=0;j<m;++j)
            for(int k=0;k<N;++k)delta[j][k]=(history[j+1].f[k]-history[j].f[k])*scale[k];
        for(int k=0;k<N;++k)f[k]*=scale[k];
        Vec b(m);
        Int skip(m);
        bool accept;
        if(qr)accept=filtered_qr(delta,f,b,skip);
        else {
            Vec H(m*m);
            double trace=0;
            for(int j=0;j<m;++j){
                b[j]=dot(f,delta[j]);
                for(int k=0;k<=j;++k)H[j*m+k]=H[k*m+j]=dot(delta[j],delta[k]);
                trace+=H[j*m+j];
            }
            // Regularized small dense normal equations.
            for(int j=0;j<m;++j)H[j*m+j]+=1.e-7*trace+1.e-26;
            for(int j=0;j<m;++j){
                int pivot=j;
                for(int k=j+1;k<m;++k)
                    if(std::abs(H[k*m+j])>std::abs(H[pivot*m+j]))pivot=k;
                if(!std::isfinite(H[pivot*m+j]) || H[pivot*m+j]==0.){
                    ++rejected;++rejected_rank;
                    reset();
                    return;
                }
                if(pivot!=j){
                    for(int l=j;l<m;++l)std::swap(H[j*m+l],H[pivot*m+l]);
                    std::swap(b[j],b[pivot]);
                }
                for(int k=j+1;k<m;++k){
                    double r=H[k*m+j]/H[j*m+j];
                    for(int l=j+1;l<m;++l)H[k*m+l]-=r*H[j*m+l];
                    b[k]-=r*b[j];
                }
            }
            for(int j=m-1;j>=0;--j){
                for(int k=j+1;k<m;++k)b[j]-=H[j*m+k]*b[k];
                b[j]/=H[j*m+j];
            }
            accept=dot(b,b)<80.;
            if(!accept)++rejected_norm;
        }
        if(accept){
            for(int i=0;i<N;++i){
                double step=0;
                for(int j=0;j<m;++j)step-=b[j]*(history[j+1].y[i]-history[j].y[i]);
                // Damped Anderson: only extend the component orthogonal to the
                // retained secants. Preserve Picard damping on residual growth.
                if(beta!=1. && i<fields){
                    double correction=history.back().f[i];
                    for(int j=0;j<m;++j)correction-=b[j]*(history[j+1].f[i]-history[j].f[i]);
                    step+=(beta-1.)*correction;
                }
                if(i>=fields){
                    y[i]=std::clamp(y[i]+step,.35*y[i],2.5*y[i]);
                    continue;
                }
                double z=parts[i/n]==&u.phi?y[i]+std::clamp(step,-5.,5.):std::clamp(y[i]+step,.35*y[i],2.5*y[i]);
                if(parts[i/n]==&u.Te)z=admissible_Te(z);
                if(parts[i/n]==&u.Tg)z=std::clamp(z,100.,5000.);
                if(parts[i/n]==&u.ev && u.ev_hi.empty())z=std::clamp(z,0.,1.85);
                if(parts[i/n]==&u.mix)z=std::clamp(z,0.,1.);
                (*parts[i/n])[i%n]=z;
            }
            for(size_t j=0;j<u.ev_hi.size();++j){
                double f=u.ev[j]/Vibrations::morse(7)+u.ev_hi[j]/Vibrations::morse(45);
                if(f>1.){u.ev[j]*=.999999999999/f;u.ev_hi[j]*=.999999999999/f;}
            }
            offset=fields;
            for(auto profile:profiles){
                std::copy_n(y.begin()+offset,profile->size(),profile->begin());
                std::sort(profile->begin(),profile->end());
                offset+=(int)profile->size();
            }
        }else ++rejected;
        // Remove the older endpoint after using the original secant pairs.
        for(int j=m-1;j>=0;--j)if(skip[j]){
            history.erase(history.begin()+j);
            ++dropped;
        }
        if((int)history.size()>depth)history.pop_front();
    }
};
