// Exact lexicographic Pareto depth; O(N^2 M) time and O(N) space.
#include <algorithm>
#include <cstddef>
#include <numeric>
#include <vector>
#include <cmath>
#if defined(_WIN32)
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif
extern "C" EXPORT int nido_rank_v1(const double* f,const double* cv,
    std::size_t n,std::size_t m,int* ranks) noexcept {
    try {
        if (!f || !cv || !ranks || !n || !m || n>2147483647u) return 1;
        std::vector<std::size_t> ids(n);
        std::iota(ids.begin(),ids.end(),0);
        std::stable_sort(ids.begin(),ids.end(),[&](auto a,auto b){
            if(cv[a]!=cv[b]) return cv[a]<cv[b];
            if(cv[a]>0) return false;
            for(std::size_t k=0;k<m;++k){
                if(f[a*m+k]!=f[b*m+k])return f[a*m+k]<f[b*m+k];
            }
            return false;
        });
        int maxrank=-1;
        int previous_infeasible=-1;
        double previous_cv=-1;
        for(std::size_t i=0;i<n;++i){
            auto a=ids[i];
            int best=0;
            if(cv[a]>0){
                if(previous_infeasible<0 || cv[a]!=previous_cv){
                    previous_infeasible=maxrank+1;
                    previous_cv=cv[a];
                }
                best=previous_infeasible;
            }else{
                for(std::size_t j=0;j<i;++j){
                    auto b=ids[j];
                    bool le=true,lt=false;
                    for(std::size_t k=0;k<m;++k){
                        auto u=f[b*m+k],v=f[a*m+k];
                        le &= u<=v; lt |= u<v;
                    }
                    if(le && lt)best=std::max(best,ranks[b]+1);
                }
            }
            ranks[a]=best;
            maxrank=std::max(maxrank,best);
        }
        return 0;
    } catch(...) {return 2;}
}
