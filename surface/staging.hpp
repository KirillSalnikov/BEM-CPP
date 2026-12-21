#pragma once
#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>
#include <unistd.h>

// Column-major blocks for the optional four-way elimination. With no
// scratch directory all blocks reside in RAM. Each optional spill file
// is unlinked at creation, before the first byte is written. Closing its
// last descriptor, also on process termination, releases the space.
namespace prism {
struct Staging {
    std::string scratch;
    size_t limit,used=0,peak=0,disk=0,disk_peak=0,written=0,read=0;
    explicit Staging(std::string path="",size_t budget=0):
        scratch(std::move(path)),limit(scratch.empty()?size_t(-1):budget) {}
    static constexpr size_t chunk=32ULL<<20;
};

template<class T> struct Saved {
    Staging& pool;
    const size_t count;
    size_t cached;
    std::vector<T> host;
    int fd=-1;
    Saved(Staging& shared,size_t n):pool(shared),count(n),
            cached(std::min(n,(pool.limit-pool.used)/sizeof(T))),host(cached) {
        if(cached<count) {
            std::string file=pool.scratch+"/prism-lu-XXXXXX";
            fd=::mkstemp(file.data());
            if(fd<0) throw std::system_error(errno,std::generic_category(),"create LU scratch");
            if(::unlink(file.c_str())<0) {
                int err=errno;
                ::close(fd);
                throw std::system_error(err,std::generic_category(),"unlink LU scratch");
            }
        }
        pool.used+=cached*sizeof(T);
        pool.disk+=(count-cached)*sizeof(T);
        pool.peak=std::max(pool.peak,pool.used);
        pool.disk_peak=std::max(pool.disk_peak,pool.disk);
    }
    Saved(const Saved&)=delete;
    Saved& operator=(const Saved&)=delete;
    ~Saved() {
        if(fd>=0) ::close(fd);
        pool.disk-=(count-cached)*sizeof(T);
        pool.used-=cached*sizeof(T);
    }
    // A transfer callback sees cache-resident chunks directly. Only the
    // spilled part needs a staging buffer, shared across every block.
    template<bool store,class Buffer,class Callback>
    void transfer(size_t start,size_t words,Buffer& buffer,Callback process) {
        if(start>count || words>count-start) throw std::out_of_range("LU storage range");
        const size_t span=Staging::chunk/sizeof(T);
        for(size_t offset=0;offset<words;) {
            const size_t j=start+offset;
            size_t now=std::min(span,words-offset);
            if(j<cached) {
                now=std::min(now,cached-j);
                process(host.data()+j,offset,now);
            } else {
                if(buffer.size()<now) buffer.resize(now);
                if constexpr(store) process(buffer.data(),offset,now);
                const size_t bytes=now*sizeof(T);
                auto* data=reinterpret_cast<unsigned char*>(buffer.data());
                for(size_t done=0;done<bytes;) {
                    const off_t pos=off_t((j-cached)*sizeof(T)+done);
                    const auto n=store ? ::pwrite(fd,data+done,bytes-done,pos) :
                                         ::pread(fd,data+done,bytes-done,pos);
                    if(n<0 && errno==EINTR) continue;
                    if(n<=0) throw std::system_error(n<0?errno:EIO,std::generic_category(),
                                                    store?"write LU scratch":"read LU scratch");
                    done+=size_t(n);
                }
                if constexpr(store) pool.written+=bytes;
                else {
                    pool.read+=bytes;
                    process(buffer.data(),offset,now);
                }
            }
            offset+=now;
        }
    }
};
} // namespace prism
