#ifndef BEM_STREAMING_RECYCLE_SPACE_H
#define BEM_STREAMING_RECYCLE_SPACE_H

#include "krylov_deflation.h"
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <numeric>
#include <memory>
#include <stdexcept>
#include <string>
#include <unistd.h>

namespace bem_streaming {
using Complex=std::complex<double>;
using Action=std::function<void(const Complex*,Complex*)>;
inline Complex dot(const Complex* x,const Complex* y,int n) {
    double real=0,imaginary=0;
#pragma omp parallel for reduction(+:real,imaginary)
    for(int i=0;i<n;++i) {
        const Complex value=std::conj(x[i])*y[i];
        real+=value.real();imaginary+=value.imag();
    }
    return Complex(real,imaginary);
}
inline double norm(const Complex* x,int n) {
    const double squared=dot(x,x,n).real();
    return std::sqrt(squared<0?0:squared);
}

inline bool sector_panel32_enabled() {
    const char* value=std::getenv("BEM_SECTOR_DGKS_PANEL32");
    if (!value || std::strcmp(value,"0")==0) return false;
    if (std::strcmp(value,"1")==0) return true;
    throw std::invalid_argument("BEM_SECTOR_DGKS_PANEL32 must be 0 or 1");
}

// Classical Gram-Schmidt inside each panel, modified Gram-Schmidt between
// panels. DGKS retries the projection if the squared norm falls by half.
// Project one new sector vector on panels of old basis columns. Keeping a
// small interval of the image in cache avoids a full read/write for each row.
template<class Column>
double panel_orthogonalize(Column column,Complex* image,int width,int count,int stride,Complex* coefficients) {
    constexpr int panel=32;
    double before=0.,after=0.;
    #pragma omp simd reduction(+:before)
    for(int i=0;i<width;++i) before+=std::norm(image[i]);
    for(int pass=0;pass<2;++pass) {
        for(int first=0;first<count;first+=panel) {
            const int rows=std::min(panel,count-first);
            std::array<double,panel> re{},im{};
            std::array<decltype(column(0)),panel> pointers{};
            for(int j=0;j<rows;++j)pointers[j]=column(first+j);
            constexpr int tile=512;
            for(int lo=0;lo<width;lo+=tile) {
                const int hi=std::min(width,lo+tile);
                for(int j=0;j<rows;++j) {
                    const auto* v=pointers[j];
                    double ar=0.,ai=0.;
                    #pragma omp simd reduction(+:ar,ai)
                    for(int i=lo;i<hi;++i){
                        ar+=v[i].real()*image[i].real()+v[i].imag()*image[i].imag();
                        ai+=v[i].real()*image[i].imag()-v[i].imag()*image[i].real();
                    }
                    re[j]+=ar;im[j]+=ai;
                }
            }
            for(int j=0;j<rows;++j)coefficients[(first+j)*stride]+=Complex(re[j],im[j]);
            for(int lo=0;lo<width;lo+=tile) {
                const int hi=std::min(width,lo+tile);
                for(int j=0;j<rows;++j) {
                    const auto* v=pointers[j];
                    const double a=re[j],b=im[j];
                    #pragma omp simd
                    for(int i=lo;i<hi;++i) {
                        image[i]=Complex(image[i].real()-(a*v[i].real()-b*v[i].imag()),
                                         image[i].imag()-(a*v[i].imag()+b*v[i].real()));
                    }
                }
            }
        }
        after=0.;
        #pragma omp simd reduction(+:after)
        for(int i=0;i<width;++i)after+=std::norm(image[i]);
        if(after>=.5*before)break;
    }
    return std::sqrt(after);
}

// Modified Gram-Schmidt with the DGKS norm-loss test. Keep the second
// pass for near-dependent vectors. Each sector has a separate Hessenberg block.
template<class BasisColumn>
inline double orthogonalize_sector_columns(BasisColumn column, Complex* image, int width,
                                            int count, int stride, Complex* coefficients) {
    if(width>=1024 && count>=2 && sector_panel32_enabled())
        return panel_orthogonalize(column,image,width,count,stride,coefficients);
    double before=0.;
    #pragma omp simd reduction(+:before)
    for(int i=0;i<width;++i)before+=std::norm(image[i]);
    double after=0.;
    for(int pass=0;pass<2;++pass) {
        for(int row=0;row<count;++row) {
            const auto* v=column(row);
            double re=0.,im=0.;
            #pragma omp simd reduction(+:re,im)
            for(int i=0;i<width;++i) {
                re+=v[i].real()*image[i].real()+v[i].imag()*image[i].imag();
                im+=v[i].real()*image[i].imag()-v[i].imag()*image[i].real();
            }
            const Complex a(re,im);
            coefficients[size_t(row)*stride]+=a;
            #pragma omp simd
            for(int i=0;i<width;++i)image[i]-=a*Complex(v[i]);
        }
        after=0.;
        #pragma omp simd reduction(+:after)
        for(int i=0;i<width;++i)after+=std::norm(image[i]);
        if(after>=.5*before)break;
    }
    return std::sqrt(after);
}

// A bounded GCRO-style space: C is orthonormal and A_inner U ~= C.
// Images come from the unrotated Arnoldi relation, without new FMM actions.
// They are an inner-solver model, NEVER a substitute for a strict residual.
class RecycleSpace {
    using Vector=std::vector<Complex>;
    int size_,capacity_;
    // Learning and pruning replace whole columns. Independent solver lanes
    // can retain the same immutable FP64 arrays until their bases diverge.
    using Column=std::shared_ptr<const Vector>;
    std::vector<Column> solutions_,images_;
    bool dirty_=false;
    std::uint64_t generation_=0;
    unsigned saturated_updates_=0;
    std::uint64_t deferred_updates_=0;
    static std::uint64_t hash_bytes(std::uint64_t h,const void* pointer,size_t bytes) {
        const auto* data=static_cast<const unsigned char*>(pointer);
        for(size_t i=0;i<bytes;++i) {h^=data[i];h*=1099511628211ULL;}
        return h;
    }
    // One sector is owned by the calling thread. Keep a short segment of the
    // destination hot while streaming matching segments of all source vectors.
    void subtract_sector_columns(Complex* dst,const Complex* weights,int count) const {
        constexpr int tile=256;
        for(int first=0;first<size_;first+=tile) {
            const int end=std::min(first+tile,size_);
            for(int j=0;j<count;++j) {
                const Complex a=weights[j];
                const Complex* src=solutions_[j]->data();
                #pragma omp simd
                for(int i=first;i<end;++i)dst[i]-=a*src[i];
            }
        }
    }
public:
    RecycleSpace(int size,int capacity):size_(size),capacity_(capacity) {
        if(size<1 || capacity<0 || capacity>64)throw std::invalid_argument("invalid recycle dimensions");
    }
    int size() const {return size_;}
    int rank() const {return int(images_.size());}
    int capacity() const {return capacity_;}
    // Read-only diagnostic export. In sector GMRES these are coordinates
    // BEFORE the fixed right inverse, not physical surface currents.
    const Vector& solution_column(int index) const {return *solutions_.at(index);}
    bool dirty() const {return dirty_;}
    std::uint64_t deferred_updates() const {return deferred_updates_;}
    std::uint64_t generation() const {return generation_;}
    double storage_gib() const {return 2.*rank()*size_*sizeof(Complex)/(1024.*1024.*1024.);}
    void clear() {solutions_.clear();images_.clear();saturated_updates_=0;dirty_=true;++generation_;}

    // Both spaces must describe the SAME fixed right-preconditioned operator
    // in the same coordinates. Call only after the producer lanes have joined.
    // Orthogonalize U and C together so the approximate A_inner U = C relation
    // survives the union. Its use still requires the original FP64 gate.
    int merge_from(const RecycleSpace& other) {
        if(size_!=other.size_)throw std::invalid_argument("recycle merge dimensions");
        if(this==&other || capacity_==0 || other.rank()==0)return 0;
        int added=0;
        for(int k=0;k<other.rank();++k) {
            Vector solution=*other.solutions_[k],image=*other.images_[k];
            const double before=norm(image.data(),size_);
            for(int pass=0;pass<2;++pass)for(int j=0;j<rank();++j) {
                const Complex a=dot(images_[j]->data(),image.data(),size_);
#pragma omp parallel for schedule(static)
                for(int i=0;i<size_;++i){image[i]-=a*(*images_[j])[i];solution[i]-=a*(*solutions_[j])[i];}
            }
            const double length=norm(image.data(),size_),unorm=norm(solution.data(),size_);
            if(!std::isfinite(before)||!std::isfinite(length)||!std::isfinite(unorm))
                throw std::runtime_error("nonfinite recycle merge");
            if(length<=1e-8*std::max(before,1e-300))continue;
#pragma omp parallel for schedule(static)
            for(int i=0;i<size_;++i){image[i]/=length;solution[i]/=length;}
            solutions_.push_back(std::make_shared<const Vector>(std::move(solution)));
            images_.push_back(std::make_shared<const Vector>(std::move(image)));++added;
        }
        if(rank()>capacity_) {
            // As in learn(), prefer large inverse images (slow directions).
            // Taking a subset preserves orthogonality and the image relation.
            std::vector<int> order(rank());std::iota(order.begin(),order.end(),0);
            std::vector<double> score(rank());
            for(int j=0;j<rank();++j)score[j]=norm(solutions_[j]->data(),size_);
            std::stable_sort(order.begin(),order.end(),[&](int a,int b){return score[a]>score[b];});
            std::vector<Column> kept_u,kept_c;
            for(int j=0;j<capacity_;++j){kept_u.push_back(std::move(solutions_[order[j]]));kept_c.push_back(std::move(images_[order[j]]));}
            solutions_.swap(kept_u);images_.swap(kept_c);
        }
        if(added){dirty_=true;++generation_;}
        return added; // independent candidates before capacity pruning
    }

    void correct(Complex* solution,Complex* residual) const {
        for(int pass=0;pass<2;++pass)for(int j=0;j<rank();++j) {
            const Complex a=dot(images_[j]->data(),residual,size_);
#pragma omp parallel for schedule(static)
            for(int i=0;i<size_;++i) {
                solution[i]+=a*(*solutions_[j])[i];residual[i]-=a*(*images_[j])[i];
            }
        }
    }
    void project(Complex* image,int column,int stride,std::vector<Complex>& couplings) const {
        for(int pass=0;pass<2;++pass)for(int j=0;j<rank();++j) {
            const Complex a=dot(images_[j]->data(),image,size_);
            couplings[size_t(j)*stride+column]+=a;
#pragma omp parallel for schedule(static)
            for(int i=0;i<size_;++i)image[i]-=a*(*images_[j])[i];
        }
    }
    // This path is called inside the parallel loop over independent sectors.
    void project_sector(Complex* image,int column,int stride,std::vector<Complex>& couplings) const {
        if(rank())orthogonalize_sector_columns([&](int j){return images_[j]->data();},
                                              image,size_,rank(),stride,couplings.data()+column);
    }
    void subtract_coupled_update(Complex* update,const Complex* coefficients,int count,
        const std::vector<Complex>& couplings,int stride,int original_rank) const {
        std::vector<Complex> values(original_rank,0.);
        for(int j=0;j<original_rank;++j)for(int c=0;c<count;++c)
            values[j]+=couplings[size_t(j)*stride+c]*coefficients[c];
#pragma omp parallel for schedule(static)
        for(int i=0;i<size_;++i)for(int j=0;j<original_rank;++j)
            update[i]-=values[j]*(*solutions_[j])[i];
    }

    // Keep slow directions learned from different RHS, rather than freezing
    // the first RHS's symmetry sectors. Each update adds at most eight new
    // directions after the first extraction. Dropping orthonormal image
    // columns preserves the remaining A_inner U ~= C relations.
    int learn(const std::vector<Complex>& basis,const std::vector<Complex>& h,
        int stride,int used,const Action& inverse,const std::vector<Complex>& couplings,
        int projected_rank) {
        return learn_strided(basis.data(),size_,h,stride,used,inverse,couplings,projected_rank);
    }
    // A sector occupies a contiguous segment of every full Arnoldi vector.
    // Read it in place instead of copying another restart-sized basis.
    template<class BasisEntry>
    int learn_strided(const BasisEntry* basis,size_t leading_dimension,const std::vector<Complex>& h,
        int stride,int used,const Action& inverse,const std::vector<Complex>& couplings,
        int projected_rank,unsigned refresh_interval=1,bool sector_update=false) {
        if(capacity_==0 || used<2)return 0;
        if(leading_dimension<size_t(size_))throw std::invalid_argument("recycle basis stride");
        if(refresh_interval<1 || refresh_interval>64)throw std::invalid_argument("invalid recycle refresh interval");
        // Continue applying and projecting with the existing space on every
        // solve. Only postpone the expensive replacement of a full basis.
        if(rank()==capacity_ && refresh_interval>1) {
            if(++saturated_updates_<refresh_interval){++deferred_updates_;return 0;}
            saturated_updates_=0;
        }
        const int wanted=rank()==0?capacity_:std::min(8,capacity_);
        std::vector<Complex> coefficients;
        const int candidates=bem_krylov::harmonic_ritz_coefficients(h,stride,used,wanted,coefficients);
        if(candidates==0)return 0;
        Vector vector(size_),solution(size_),image(size_);
        int added=0;
        for(int k=0;k<candidates;++k) {
            const Complex* coefficient=coefficients.data()+size_t(k)*used;
            std::vector<Complex> image_coefficient(used+1,0.);
            for(int row=0;row<=used;++row)for(int col=0;col<used;++col)
                image_coefficient[row]+=h[size_t(row)*stride+col]*coefficient[col];
#pragma omp parallel for schedule(static)
            for(int i=0;i<size_;++i) {
                Complex v=0.,c=0.;
                for(int col=0;col<used;++col)v+=coefficient[col]*Complex(basis[size_t(col)*leading_dimension+i]);
                for(int row=0;row<=used;++row)c+=image_coefficient[row]*Complex(basis[size_t(row)*leading_dimension+i]);
                vector[i]=v;image[i]=c;
            }
            inverse(vector.data(),solution.data());
            // If Arnoldi used (I-CC*) A M^-1, its physical update is
            // M^-1 V y - U B y. Original columns stay in place until pruning.
            subtract_coupled_update(solution.data(),coefficient,used,couplings,stride,projected_rank);
            const double before=norm(image.data(),size_);
            double length;
            if(sector_update && rank()) {
                std::vector<Complex> weights(rank());
                length=orthogonalize_sector_columns([&](int j){return images_[j]->data();},
                                                     image.data(),size_,rank(),1,weights.data());
                subtract_sector_columns(solution.data(),weights.data(),rank());
            } else {
                for(int pass=0;pass<2;++pass)for(int j=0;j<rank();++j) {
                    const Complex a=dot(images_[j]->data(),image.data(),size_);
#pragma omp parallel for schedule(static)
                    for(int i=0;i<size_;++i) {image[i]-=a*(*images_[j])[i];solution[i]-=a*(*solutions_[j])[i];}
                }
                length=norm(image.data(),size_);
            }
            const double unorm=norm(solution.data(),size_);
            if(!std::isfinite(length) || !std::isfinite(unorm) || length<=1e-10*std::max(before,1e-300))continue;
#pragma omp parallel for schedule(static)
            for(int i=0;i<size_;++i) {image[i]/=length;solution[i]/=length;}
            images_.push_back(std::make_shared<const Vector>(image));
            solutions_.push_back(std::make_shared<const Vector>(solution));++added;
        }
        if(rank()>capacity_) {
            std::vector<int> order(rank());std::iota(order.begin(),order.end(),0);
            std::vector<double> score(rank());
            for(int j=0;j<rank();++j)score[j]=norm(solutions_[j]->data(),size_);
            std::stable_sort(order.begin(),order.end(),[&](int a,int b){return score[a]>score[b];});
            std::vector<Column> kept_u,kept_c;
            for(int j=0;j<capacity_;++j) {
                kept_u.push_back(std::move(solutions_[order[j]]));kept_c.push_back(std::move(images_[order[j]]));
            }
            solutions_.swap(kept_u);images_.swap(kept_c);
        }
        if(added) {dirty_=true;++generation_;}
        return added;
    }

    bool validate() const {
        for(int j=0;j<rank();++j) {
            for(const auto& x:*solutions_[j])if(!std::isfinite(x.real()) || !std::isfinite(x.imag()))return false;
            for(const auto& x:*images_[j])if(!std::isfinite(x.real()) || !std::isfinite(x.imag()))return false;
            for(int k=0;k<=j;++k)
                if(std::abs(dot(images_[j]->data(),images_[k]->data(),size_)-(j==k?1.:0.))>1e-8)return false;
        }
        return rank()>0;
    }
    // Exact builder signature binds mesh, material, binary and solver knobs.
    // Checksums and atomic replacement make a corrupt/interrupted cache a miss.
    bool load(const std::string& path,const std::string& signature) {
        if(capacity_==0 || signature.size()!=64)return false;
        std::ifstream stream(path.c_str(),std::ios::binary|std::ios::ate);
        if(!stream)return false;
        const auto file_size=stream.tellg();stream.seekg(0);
        char magic[16]={},stored_signature[64]={};
        std::uint64_t dimensions[3]={};
        stream.read(magic,16);stream.read(stored_signature,64);
        stream.read(reinterpret_cast<char*>(dimensions),sizeof(dimensions));
        const std::uint64_t count=dimensions[1];
        const char expected[16]="BEM_T_RECYCLE_1";
        if(!stream || std::memcmp(magic,expected,16) || std::string(stored_signature,64)!=signature ||
           dimensions[0]!=std::uint64_t(size_) || count==0 || count>std::uint64_t(capacity_) ||
           file_size!=std::streamoff(104+2*count*size_*sizeof(Complex)))return false;
        std::vector<Column> u(count),c(count);
        std::uint64_t checksum=1469598103934665603ULL;
        for(auto* list: {&u,&c})for(auto& column:*list) {
            Vector v(size_);
            stream.read(reinterpret_cast<char*>(v.data()),v.size()*sizeof(Complex));
            checksum=hash_bytes(checksum,v.data(),v.size()*sizeof(Complex));
            column=std::make_shared<const Vector>(std::move(v));
        }
        if(!stream || checksum!=dimensions[2])return false;
        solutions_.swap(u);images_.swap(c);
        if(!validate()) {solutions_.swap(u);images_.swap(c);return false;}
        saturated_updates_=0;
        dirty_=false;++generation_;return true;
    }
    void save(const std::string& path,const std::string& signature) {
        if(!dirty_ || rank()==0 || path.empty() || signature.size()!=64)return;
        std::uint64_t checksum=1469598103934665603ULL;
        for(const auto* list: {&solutions_,&images_})for(const auto& v:*list)
            checksum=hash_bytes(checksum,v->data(),v->size()*sizeof(Complex));
        const std::string temporary=path+".tmp."+std::to_string(getpid());
        std::ofstream stream(temporary.c_str(),std::ios::binary|std::ios::trunc);
        const char magic[16]="BEM_T_RECYCLE_1";
        const std::uint64_t dimensions[3]={std::uint64_t(size_),std::uint64_t(rank()),checksum};
        stream.write(magic,16);stream.write(signature.data(),64);
        stream.write(reinterpret_cast<const char*>(dimensions),sizeof(dimensions));
        for(const auto* list: {&solutions_,&images_})for(const auto& v:*list)
            stream.write(reinterpret_cast<const char*>(v->data()),v->size()*sizeof(Complex));
        stream.close();
        if(!stream || std::rename(temporary.c_str(),path.c_str())) {
            std::remove(temporary.c_str());throw std::runtime_error("could not save T recycle space");
        }
        dirty_=false;
    }
};
}
#endif
