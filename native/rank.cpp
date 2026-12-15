// Exact Pareto depth in lexicographic order. Sequential O(N) space;
// optional bounded parallel predecessor bitsets. x86-64 SSE2, scalar fallback.
#include <algorithm>
#include <cstddef>
#include <numeric>
#include <vector>
#include <cmath>
#include <cstdint>
#include <thread>
#include <limits>
#if defined(__x86_64__) || defined(_M_X64)
#include <emmintrin.h>
#define NIDO_SSE2 1
#endif
#if defined(_WIN32)
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif

static bool dominates(const double* u,const double* v,std::size_t m) noexcept {
    std::size_t k=0;
    bool lt=false;
#if defined(NIDO_SSE2)
    for(;k+2<=m;k+=2){
        auto a=_mm_loadu_pd(u+k), b=_mm_loadu_pd(v+k);
        if(_mm_movemask_pd(_mm_cmple_pd(a,b))!=3)return false;
        lt|=_mm_movemask_pd(_mm_cmplt_pd(a,b))!=0;
    }
#endif
    for(;k<m;++k){if(u[k]>v[k])return false;lt|=u[k]<v[k];}
    return lt;
}
static int rank_impl(const double* f,const double* cv,
    std::size_t n,std::size_t m,int* ranks,std::size_t workers) {
    if (!f || !cv || !ranks || !n || !m || n>2147483647u ||
        m>std::numeric_limits<std::size_t>::max()/n) return 1;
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
    auto nf=static_cast<std::size_t>(std::find_if(ids.begin(),ids.end(),
        [&](auto a){return cv[a]>0;})-ids.begin());
    auto words=(nf+63)/64;
    constexpr std::size_t max_words=8u*1024u*1024u; // at most 64 MiB
    workers=std::min<std::size_t>(workers,32);
    std::vector<std::uint64_t> predecessors;
    if(workers>1 && nf>=128 && words && nf<=max_words/words){
        predecessors.assign(nf*words,0);
        auto work=[&](std::size_t tid){
            for(std::size_t i=tid;i<nf;i+=workers){
                auto a=ids[i];
                auto row=predecessors.data()+i*words;
                for(std::size_t j=0;j<i;++j){
                    if(dominates(f+ids[j]*m,f+a*m,m))row[j/64]|=std::uint64_t(1)<<(j%64);
                }
            }
        };
        std::vector<std::thread> threads;
        try{
            for(std::size_t t=1;t<workers;++t)threads.emplace_back(work,t);
            work(0);
        }catch(...){
            for(auto& t:threads)if(t.joinable())t.join();
            throw;
        }
        for(auto& t:threads)t.join();
    }
    int maxrank=-1;
    for(std::size_t i=0;i<nf;++i){
        auto a=ids[i];
        int best=0;
        for(std::size_t j=0;j<i;++j){
            bool dom=predecessors.empty()?dominates(f+ids[j]*m,f+a*m,m):
                (predecessors[i*words+j/64]&(std::uint64_t(1)<<(j%64)))!=0;
            if(dom)best=std::max(best,ranks[ids[j]]+1);
        }
        ranks[a]=best;
        maxrank=std::max(maxrank,best);
    }
    double previous_cv=-1;
    for(std::size_t i=nf;i<n;++i){
        auto a=ids[i];
        if(cv[a]!=previous_cv){++maxrank;previous_cv=cv[a];}
        ranks[a]=maxrank;
    }
    return 0;
}
extern "C" EXPORT int nido_rank_v1(const double* f,const double* cv,
    std::size_t n,std::size_t m,int* ranks) noexcept {
    try{return rank_impl(f,cv,n,m,ranks,1);}catch(...){return 2;}
}
extern "C" EXPORT int nido_rank_v2(const double* f,const double* cv,
    std::size_t n,std::size_t m,int* ranks,std::size_t workers) noexcept {
    try{return rank_impl(f,cv,n,m,ranks,workers);}catch(...){return 2;}
}
extern "C" EXPORT int nido_has_sse2_v1() noexcept {
#if defined(NIDO_SSE2)
    return 1;
#else
    return 0;
#endif
}
