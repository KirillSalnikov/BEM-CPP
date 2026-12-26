#pragma once
#include "cuda.hpp"
#include "staging.hpp"
#include "lu_plan.hpp"

namespace prism {

// Only the copy stream is nonblocking. Compute stays on the cuBLAS stream.
// CUDA stages ordinary RAM itself. File-backed chunks use the shared
// pinned window, which must be safe to overwrite before the next pread.
// Two alternating destinations let a panel transfer overlap the preceding
// GEMM. During back substitution a second pair can supply left factors.
template<class T> class LuTransfer {
    HostWindow<T>& window;
    LuMetrics& stats;
    cudaStream_t uploads=nullptr;
    cudaEvent_t used[4]{};
    bool pending[4]{};
    int next_right=0,next_left=2;
    void close() noexcept {
        if(uploads) cudaStreamDestroy(uploads);
        for(auto event:used) if(event) cudaEventDestroy(event);
    }
public:
    LuTransfer(HostWindow<T>& buffer,LuMetrics& metrics,bool overlap):window(buffer),stats(metrics) {
        if(!overlap) return;
        try {
            checked(cudaStreamCreateWithFlags(&uploads,cudaStreamNonBlocking),"LU transfer stream");
            for(auto& event:used) checked(cudaEventCreateWithFlags(&event,cudaEventDisableTiming),"LU buffer event");
        } catch(...) {close();throw;}
    }
    LuTransfer(const LuTransfer&)=delete;
    LuTransfer& operator=(const LuTransfer&)=delete;
    ~LuTransfer(){close();}

    int acquire(bool left) {
        int& next=left?next_left:next_right;
        const int slot=next;
        next^=1;
        if(pending[slot]) checked(cudaStreamWaitEvent(uploads,used[slot],0),"LU wait for previous GEMM");
        return slot;
    }
    void consumed(int slot) {
        if(slot<0) return;
        checked(cudaEventRecord(used[slot],nullptr),"LU record GEMM");
        pending[slot]=true;
    }
    void load(Saved<T>& item,size_t start,size_t words,T* dst,int slot=-1) {
        item.template transfer<false>(start,words,window,[&](const T* host,size_t off,size_t n) {
            if(slot<0) {
                window.send(dst+off,host,n);
                return;
            }
            if(!window.pinned || n>window.capacity) throw std::logic_error("invalid LU upload window");
            const auto bytes=n*sizeof(T);
            checked(cudaMemcpyAsync(dst+off,host,bytes,cudaMemcpyHostToDevice,uploads),
                    "LU panel upload");
            if(host==window.pinned || off+n==words)
                checked(cudaStreamSynchronize(uploads),"LU upload complete");
            window.sent+=bytes;
            stats.async_bytes+=bytes;
        });
    }
};
} // namespace prism
