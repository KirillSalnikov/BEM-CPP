#pragma once
#include <charconv>
#include <stdexcept>
#include <string>

namespace prism {
// IITM's native D6h blocks have the same ordering for solid columns and
// paired pyramidal cavities. A bore requires a different geometry model.
inline double column_cavity(const std::string& tag) {
    if(tag=="IITMPLN1" || (tag.size()==8 && tag.compare(0,7,"IITMHEX")==0 &&
                           tag[7]>='1' && tag[7]<='6')) return 0.;
    if(tag.size()>9 && tag.compare(0,7,"IITMCAV")==0 && tag[7]>='2' && tag[7]<='6'
       && tag[8]=='_') {
        double mu=0.;
        const char* end=tag.data()+tag.size();
        const auto value=std::from_chars(tag.data()+9,end,mu);
        if(value.ec==std::errc{} && value.ptr==end && mu>0. && mu<1.) return mu;
    }
    throw std::invalid_argument("invalid column geometry tag "+tag);
}
} // namespace prism
