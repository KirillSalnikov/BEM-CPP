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

// Column-major blocks for the optional tiled elimination. With no
// scratch directory all blocks reside in RAM. Each optional spill file
// is unlinked at creation, before the first byte is written. Closing its
// last descriptor, also on process termination, releases the space.
namespace prism {
struct ScratchVolume {
    std::string path;
    size_t limit,used=0,peak=0;
};

// A single saved block can cross a disk boundary. Each portion has its
// own anonymous file. Live weights and LU factors share the same quotas.
struct SpillFile {
    const size_t first,last;
    ScratchVolume* volume;
    int fd=-1;
    SpillFile(const std::string& path,size_t begin,size_t end,ScratchVolume* disk)
        : first(begin),last(end),volume(disk) {
        std::string file=path+"/prism-lu-XXXXXX";
        fd=::mkstemp(file.data());
        if(fd<0) throw std::system_error(errno,std::generic_category(),"create LU scratch");
        if(::unlink(file.c_str())<0) {
            int err=errno;
            ::close(fd);
            throw std::system_error(err,std::generic_category(),"unlink LU scratch");
        }
        if(volume) {
            volume->used+=last-first;
            volume->peak=std::max(volume->peak,volume->used);
        }
    }
    SpillFile(const SpillFile&)=delete;
    SpillFile& operator=(const SpillFile&)=delete;
    ~SpillFile() {
        if(fd>=0) ::close(fd);
        if(volume) volume->used-=last-first;
    }
};

struct Staging {
    std::string scratch;
    std::vector<ScratchVolume>* volumes=nullptr;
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
    std::vector<std::unique_ptr<SpillFile>> files;
    Saved(Staging& shared,size_t n,size_t reserve=0):pool(shared),count(n),
            cached(std::min(n,(pool.limit-pool.used-std::min(reserve,pool.limit-pool.used))/sizeof(T))),
            host(cached) {
        if(cached<count) {
            const size_t bytes=(count-cached)*sizeof(T);
            if(!pool.volumes) files.push_back(std::make_unique<SpillFile>(pool.scratch,0,bytes,nullptr));
            else {
                size_t start=0;
                for(auto& volume:*pool.volumes) {
                    if(start==bytes) break;
                    const size_t size=std::min(bytes-start,volume.limit-volume.used);
                    if(!size) continue;
                    files.push_back(std::make_unique<SpillFile>(volume.path,start,start+size,&volume));
                    start+=size;
                }
                if(start!=bytes) throw std::runtime_error("insufficient combined LU scratch space");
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
                size_t index=0;
                for(size_t done=0;done<bytes;) {
                    const size_t pos=(j-cached)*sizeof(T)+done;
                    while(files.at(index)->last<=pos) ++index;
                    const auto& file=*files[index];
                    const auto offset_file=off_t(pos-file.first);
                    const auto size=std::min(bytes-done,file.last-pos);
                    const auto n=store ? ::pwrite(file.fd,data+done,size,offset_file) :
                                         ::pread(file.fd,data+done,size,offset_file);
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
