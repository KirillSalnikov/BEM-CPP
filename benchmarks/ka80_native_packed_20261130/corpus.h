#pragma once
#include "muller_near_correction.h"
#include "host_muller_correction.h"
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

using Complex=std::complex<double>;
using Clock=std::chrono::steady_clock;

template<class T>
std::vector<T> read(const std::string& path) {
    std::ifstream file(path,std::ios::binary|std::ios::ate);
    const std::streamoff size=file.tellg();
    if(size<0 || size%sizeof(T)) throw std::runtime_error(path);
    std::vector<T> data(size/sizeof(T));
    file.seekg(0);
    if(!file.read(reinterpret_cast<char*>(data.data()),size)) throw std::runtime_error(path);
    return data;
}

template<class Entries>
double apply(const Entries& rows,const std::vector<int>& offsets,const std::vector<Complex>& x,std::vector<Complex>& y) {
    const size_t n=offsets.size()-1;
    y.assign(4*n,Complex(.1,-.25));
    const auto start=Clock::now();
    bem_host::correct_current_pair(n,offsets.data(),rows,x.data(),y.data(),y.data()+n,y.data()+2*n,y.data()+3*n);
    return std::chrono::duration<double>(Clock::now()-start).count();
}

template<class Visitor>
void visit(const std::string& path,size_t count,const Visitor& callback) {
    using Triple=std::array<Complex,3>;
    std::ifstream file(path,std::ios::binary);
    std::vector<Triple> values(65536);
    for(size_t start=0;start<count;start+=values.size()){
        const size_t n=std::min(values.size(),count-start);
        if(!file.read(reinterpret_cast<char*>(values.data()),sizeof(Triple)*n)) throw std::runtime_error(path);
        for(size_t j=0;j<n;++j) callback(start+j,values[j]);
    }
    if(file.peek()!=std::ifstream::traits_type::eof()) throw std::runtime_error("trailing coefficients");
}

inline MullerNearCorrection load_table(const std::string& dir,const std::vector<int>& columns) {
    MullerNearCorrection table;
    table.row_offsets=read<int>(dir+"/near_rows.bin");

    if(table.row_offsets.back()!=int(columns.size())) throw std::runtime_error("row dimension");
    table.entries.resize(columns.size());
    visit(dir+"/near_values.bin",columns.size(),[&](size_t i,const std::array<Complex,3>& v){
        auto& e=table.entries[i];e.column=columns[i];e.k1=v[0];e.k2_epsilon=v[1];e.k2_mu=v[2];
    });
    return table;
}
