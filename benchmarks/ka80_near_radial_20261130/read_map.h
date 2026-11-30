#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <utility>
// Immutable prepared arrays are shared with the warm filesystem cache of the CPU service.
template<class T> class ReadMap{
    const T* p_=nullptr;size_t n_=0;
public:
    ReadMap()=default;
    explicit ReadMap(const std::string& path){
        int fd=open(path.c_str(),O_RDONLY|O_CLOEXEC);struct stat st;
        if(fd<0)throw std::runtime_error(path);
        if(fstat(fd,&st)||st.st_size<=0||st.st_size%sizeof(T)){close(fd);throw std::runtime_error(path);}
        void* ptr=mmap(nullptr,st.st_size,PROT_READ,MAP_PRIVATE,fd,0);close(fd);
        if(ptr==MAP_FAILED)throw std::runtime_error(path);
        p_=static_cast<const T*>(ptr);n_=st.st_size/sizeof(T);
    }
    ReadMap(const ReadMap&)=delete;ReadMap& operator=(const ReadMap&)=delete;
    ReadMap(ReadMap&& b)noexcept{std::swap(p_,b.p_);std::swap(n_,b.n_);}
    ReadMap& operator=(ReadMap&& b)noexcept{std::swap(p_,b.p_);std::swap(n_,b.n_);return *this;}
    ~ReadMap(){if(p_)munmap(const_cast<T*>(p_),n_*sizeof(T));}
    size_t size()const{return n_;}const T* data()const{return p_;}
    const T& operator[](size_t j)const{return p_[j];}
    const T& at(size_t j)const{if(j>=n_)throw std::out_of_range("mapped array");return p_[j];}
    const T& back()const{return at(n_-1);}
};
template<class T>ReadMap<T> mapped(const std::string& s){return ReadMap<T>(s);}
