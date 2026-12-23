#pragma once
// Included after Swarm. Split the energy domain where the last upward
// transition ends. Shooting in the high-energy tail still costs O(n+nnz).
// Only the reversible low-energy block requires a factorization.
namespace ef {
struct Reversible {
    const Swarm& s;
    int n,K,M;
    Vec A,inv,src,sb,sc;
    Int first;
    // Preserve the banded path. On an unsafe pivot reassemble once, before
    // any eliminations, and solve the anchored (-A) system with pivoting.
    bool pivoted=false;
    Int permutation;
    void pivot_factor(){
        permutation.resize(M);
        for(int j=1;j<M;++j)for(int i=1;i<M;++i)col(j)[i]*=-1.;
        for(int j=1;j<M;++j){
            int p=j;
            for(int i=j+1;i<M;++i)if(std::abs(col(j)[i])>std::abs(col(j)[p]))p=i;
            permutation[j]=p;
            require(std::isfinite(col(j)[p]) && col(j)[p]!=0.,"Singular pivoted reversible block");
            for(int k=1;k<M;++k)std::swap(col(k)[j],col(k)[p]);
            for(int i=j+1;i<M;++i){
                double x=col(j)[i]/=col(j)[j];
                if(x)for(int k=j+1;k<M;++k)col(k)[i]-=x*col(k)[j];
            }
        }
    }
    Reversible(const Swarm&sw):s(sw),n(sw.n),K(sw.last_up),M(K+1),A(size_t(M)*M),inv(M),src(n),sb(n),sc(n),first(M){
        for(int j=1;j<M;++j)first[j]=j-1;
        for(int j=0;j<M;++j)for(auto [i,v]:s.gain[j])if(i>j)first[i]=std::min(first[i],j);
        for(int i=K;i>1;--i)first[i-1]=std::min(first[i-1],first[i]);
    }
    double* col(int j){return A.data()+size_t(j)*M;}
    // A stores -M (positive off-diagonals) in column-major order. Eliminate
    // from high to low, keeping F(0) fixed. The lower bandwidth is bounded
    // by the largest energy gain in the uneliminated suffix.
    bool factor(){
        for(int j=K;j>0;--j){
            const double* __restrict__ pivot=col(j);
            int top=1;
            while(top<j && pivot[top]==0.)++top;
            double scale=0.;
            for(int i=top;i<=j;++i)scale=std::max(scale,std::abs(pivot[i]));
            if(!(std::abs(pivot[j])>1.e-12*scale))return false;
            inv[j]=-1./pivot[j];
            require(std::isfinite(inv[j]),"Singular reversible energy operator");
            for(int k=first[j];k<j;++k){
                double* __restrict__ c=col(k);
                double a=c[j]*inv[j];
                if(a==0.)continue;
                for(int i=top;i<j;++i)c[i]+=a*pivot[i];
            }
        }
        return true;
    }
    void solve(Vec& rhs){
        if(pivoted){
            for(int i=1;i<M;++i)std::swap(rhs[i],rhs[permutation[i]]);
            for(int i=1;i<M;++i)for(int j=1;j<i;++j)rhs[i]-=col(j)[i]*rhs[j];
            for(int i=K;i>0;--i){
                for(int j=i+1;j<M;++j)rhs[i]-=col(j)[i]*rhs[j];
                rhs[i]/=col(i)[i];
            }
            return;
        }
        for(int j=K;j>0;--j){
            double x=rhs[j]*=inv[j];
            double* c=col(j);
            for(int i=1;i<j;++i)rhs[i]+=c[i]*x;
        }
        for(int i=1;i<=K;++i){
            double sum=0.;
            for(int k=first[i];k<i;++k)sum+=col(k)[i]*rhs[k];
            rhs[i]+=sum*inv[i];
        }
    }
    // Face arrays already include 1/du, zero at both exterior faces.
    // Differentiate both the tail and the condensed low energy system,
    // reusing the factorization for growth and heating sensitivities.
    template<bool sensitivity>
    void apply(double lambda,const Vec& root,const Vec& L,const Vec& R,
               const Vec& dB,const Vec& dC,Vec& y,Vec& b,Vec& c){
        std::fill(A.begin(),A.end(),0.);
        std::fill(src.begin(),src.end(),0.);
        if constexpr(sensitivity){
            std::fill(sb.begin(),sb.end(),0.);
            std::fill(sc.begin(),sc.end(),0.);
            b.back()=c.back()=0.;
        }
        double flux=0.,fb=0.,fc=0.;
        y.back()=1.e-50;
        for(int i=n-1;i>K;--i){
            // Above K there are no upward jumps. A closed thermal face
            // therefore disconnects the unpopulated tail at zero field.
            if constexpr(!sensitivity)if(L[i]==0. && R[i]==0.){
                std::fill(y.begin()+i,y.end(),0.);
                std::fill(src.begin(),src.end(),0.);
                flux=0.;y[i-1]=1.e-50;
                continue;
            }
            if(y[i]>1.e70){
                for(int j=i;j<n;++j){
                    y[j]*=1.e-125;
                    if constexpr(sensitivity){b[j]*=1.e-125;c[j]*=1.e-125;}
                }
                for(int j=0;j<=i;++j){
                    src[j]*=1.e-125;
                    if constexpr(sensitivity){sb[j]*=1.e-125;sc[j]*=1.e-125;}
                }
                flux*=1.e-125;fb*=1.e-125;fc*=1.e-125;
            }
            for(auto [k,v]:s.gain[i]){
                src[k]+=v*y[i];
                if constexpr(sensitivity){sb[k]+=v*b[i];sc[k]+=v*c[i];}
            }
            double a=s.loss[i]+lambda*root[i];
            flux+=a*y[i]-src[i];
            y[i-1]=(R[i]*y[i]+flux)/L[i];
            if constexpr(sensitivity){
                fb+=a*b[i]-sb[i]+root[i]*y[i];fc+=a*c[i]-sc[i];
                double jump=y[i-1]-y[i];
                b[i-1]=(R[i]*b[i]+fb-dB[i]*jump)/L[i];
                c[i-1]=(R[i]*c[i]+fc-dC[i]*jump)/L[i];
            }
        }
        double anchor=y[K];
        require(anchor!=0 && std::isfinite(anchor),"Invalid reversible Boltzmann tail");
        for(int i=K+1;i<n;++i){
            y[i]/=anchor;
            if constexpr(sensitivity){
                b[i]=(b[i]-y[i]*b[K])/anchor;
                c[i]=(c[i]-y[i]*c[K])/anchor;
            }
        }
        for(int j=0;j<=K;++j){
            auto a=col(j);
            a[j]-=s.loss[j]+lambda*root[j]+R[j]+L[j+1];
            if(j>0)a[j-1]+=R[j];
            if(j<K)a[j+1]+=L[j+1];
            for(auto [k,v]:s.gain[j])a[k]+=v;
            src[j]/=anchor;
            if constexpr(sensitivity){
                sb[j]=(sb[j]-src[j]*b[K])/anchor;
                sc[j]=(sc[j]-src[j]*c[K])/anchor;
            }
            col(K)[j]+=src[j];
        }
        if(K+1<n)col(K)[K]+=R[K+1]*y[K+1];
        if(pivoted)pivot_factor();
        else if(!factor()){
            pivoted=true;
            apply<sensitivity>(lambda,root,L,R,dB,dC,y,b,c);
            return;
        }
        y[0]=1.;
        std::fill(y.begin()+1,y.begin()+M,0.);
        solve(y);
        if constexpr(sensitivity){
            b[0]=c[0]=0.;
            for(int i=1;i<=K;++i){
                double left=y[i-1]-y[i];
                double right=i<K?y[i+1]-y[i]:(K+1<n?(y[K+1]-1.)*y[K]:0.);
                b[i]=sb[i]*y[K]-root[i]*y[i]+dB[i]*left+dB[i+1]*right;
                c[i]=sc[i]*y[K]+dC[i]*left+dC[i+1]*right;
            }
            if(K+1<n){b[K]+=R[K+1]*b[K+1]*y[K];c[K]+=R[K+1]*c[K+1]*y[K];}
            solve(b);solve(c);
        }
        for(int i=K+1;i<n;++i){
            if constexpr(sensitivity){
                b[i]=b[i]*y[K]+b[K]*y[i];
                c[i]=c[i]*y[K]+c[K]*y[i];
            }
            y[i]*=y[K];
        }
        double norm=s.du*dot(root,y);
        require(norm!=0 && std::isfinite(norm),"Reversible Boltzmann normalization failed");
        if constexpr(sensitivity){
            double nb=s.du*dot(root,b)/norm,nc=s.du*dot(root,c)/norm;
            for(int i=0;i<n;++i){b[i]=(b[i]-nb*y[i])/norm;c[i]=(c[i]-nc*y[i])/norm;}
        }
        for(double& a:y)a/=norm;
    }
};
inline Vec Swarm::reversible_solve(double td)const{
    if(signed_growth)return signed_solution(td);
    Reversible block(*this);
    Vec L(n+1),R(n+1),y(n),root(n),empty;
    const double gamma=std::sqrt(2*q/me);
    double lambda=0,lo=0,hi=0,flo=0,fhi=0;
    for(int i=0;i<n;++i){
        root[i]=root_weight(i);
        hi=std::max(hi,ion[i]/root[i]);
    }
    for(int iter=0;iter<110;++iter){
        for(int i=1;i<n;++i){
            double e=face(i),mt=.5*(momentum[i]+momentum[i-1])+lambda/std::sqrt(e);
            double drift=e*e*(elastic[i-1]+elastic[i]);
            double ac=1./(1+sq(omega_n/(gamma*std::sqrt(e)*mt)));
            double diff=drift*temperature+sq(td*1e-21)*e*ac/(3*mt);
            L[i]=diff/(span(i)*du)*bernoulli(span(i)*drift/diff)+rot_left[i]/du;
            R[i]=L[i]+(drift+rot_drift[i])/du;
            require(L[i]>0 && std::isfinite(R[i]),"Invalid reversible diffusion");
        }
        block.apply<false>(lambda,root,L,R,empty,empty,y,empty,empty);
        double v=dot(y,ion)*du;
        bool below=*std::min_element(y.begin(),y.end())< -1.e-17;
        if(!below && y[0]>0 && std::abs(v-lambda)<1.e-9*std::max(v,1.e-30)){
            require(y.back()*root.back()*du<1.e-5 && *std::min_element(y.begin(),y.end())>=-1.e-16,"Invalid reversible EEDF or energy cutoff");
            return y;
        }
        if(v>lambda || below || y[0]<=0){lo=lambda;flo=std::abs(v-lambda);}
        else{hi=lambda;fhi=v-lambda;}
        double next=fhi<0?lo+(hi-lo)*flo/(flo-fhi):std::abs(v);
        lambda=next>lo && next<hi && iter%8!=7?next:.5*(lo+hi);
    }
    throw std::runtime_error("Reversible Boltzmann growth did not converge, E/N="+std::to_string(td)+" Td, normalized growth interval "+std::to_string(lo*1e22)+" to "+std::to_string(hi*1e22));
}
} // namespace ef
