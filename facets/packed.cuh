// Optional host format for normalized rows. Included in prism::facets.
// Each group holds four complex coefficients in eleven 16-bit words.
// No arithmetic is performed in this format.
#pragma once

namespace packed {
using Word=unsigned short;
static_assert(sizeof(Word)==2 && sizeof(C)==8);
constexpr unsigned origin=103u<<16; // FP32 exponent bias 127 minus 24

// 1 sign, 5 exponent and 16 fraction bits. All exponents are finite.
// Round to nearest, ties to even. Below 2^-23 the spacing is 2^-39.
__device__ inline unsigned encode(float x,int* error) {
    const unsigned raw=__float_as_uint(x);
    const unsigned sign=(raw>>31)<<21;
    const unsigned mag=raw&0x7fffffffu;
    if(mag<(104u<<23))return sign|__float2uint_rn(fabsf(x)*0x1p39f);
    const unsigned rounded=(mag+63u+((mag>>7)&1u))>>7;
    if(rounded>=origin+(32u<<16)) {
        atomicExch(error,1);
        return 0;
    }
    return sign|(rounded-origin);
}

__device__ inline float decode(unsigned bits) {
    const unsigned mag=bits&0x1fffffu;
    const unsigned u=mag<(1u<<16)?__float_as_uint(mag*0x1p-39f):((origin+mag)<<7);
    return __uint_as_float(u|((bits>>21)<<31));
}

__global__ void store(const float* src,Word* dst,int groups,int* error) {
    const int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=groups)return;
    unsigned long long tails=0;
    #pragma unroll
    for(int j=0;j<8;++j) {
        const unsigned v=encode(src[8*i+j],error);
        dst[11*i+j]=Word(v>>6);
        tails|=static_cast<unsigned long long>(v&63u)<<(6*j);
    }
    #pragma unroll
    for(int j=0;j<3;++j)dst[11*i+8+j]=Word(tails>>(16*j));
}

__global__ void load(const Word* src,float* dst,int groups) {
    const int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=groups)return;
    unsigned long long tails=0;
    #pragma unroll
    for(int j=0;j<3;++j)tails|=static_cast<unsigned long long>(src[11*i+8+j])<<(16*j);
    #pragma unroll
    for(int j=0;j<8;++j)dst[8*i+j]=decode((unsigned(src[11*i+j])<<6)|unsigned((tails>>(6*j))&63u));
}
} // namespace packed

void pack_rows(const C* src,unsigned char* dst,int cells,int* error,void* stream) {
    if(cells<=0 || cells%4 || cells>(8<<20))throw std::invalid_argument("invalid row pack size");
    packed::store<<<(cells/4+127)/128,128,0,static_cast<cudaStream_t>(stream)>>>(reinterpret_cast<const float*>(src),
        reinterpret_cast<packed::Word*>(dst),cells/4,error);
    checked(cudaGetLastError(),"pack upper rows");
}

void unpack_rows(const unsigned char* src,C* dst,int cells,void* stream) {
    if(cells<=0 || cells%4 || cells>(8<<20))throw std::invalid_argument("invalid row unpack size");
    packed::load<<<(cells/4+127)/128,128,0,static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const packed::Word*>(src),
        reinterpret_cast<float*>(dst),cells/4);
    checked(cudaGetLastError(),"unpack upper rows");
}
