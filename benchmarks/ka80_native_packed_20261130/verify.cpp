#include "corpus.h"
template<class Entries>
std::vector<Complex> native_paths(const Entries& entries,const std::vector<int>& offsets,const std::vector<Complex>& x){
    const size_t n=offsets.size()-1;
    std::vector<Complex> y(6*n,Complex(.125,-.375));
    bem_host::correct_single_current(n,offsets.data(),entries,x.data(),true,y.data(),y.data()+n);
    bem_host::correct_single_current(n,offsets.data(),entries,x.data()+n,false,y.data()+2*n,y.data()+3*n);
    bem_host::add_correction(n,offsets.data(),entries,Complex(0,1./80.),x.data(),y.data()+4*n);
    return y;
}

int main(int argc,char** argv) try {
    if(argc!=2) throw std::runtime_error("expected native export directory");
    const std::string dir=argv[1];
    auto columns=read<int>(dir+"/near_cols.bin");
    auto table=load_table(dir,columns);
    const std::array<std::string,2> names={{"smooth","random"}};
    const size_t before=table.storage_bytes();
    std::array<std::vector<Complex>,2> currents,expected,original_native;
    std::array<double,2> old,newer,error;
    bool bitwise=true;
    double native_error=0;
    for(size_t i=0;i<2;++i){
        currents[i]=read<Complex>(dir+"/"+names[i]+".bin");
        if(currents[i].size()!=2*(table.row_offsets.size()-1)) throw std::runtime_error("current dimensions");
        old[i]=apply(table.entries.data(),table.row_offsets,currents[i],expected[i]);
        original_native[i]=native_paths(table.entries.data(),table.row_offsets,currents[i]);
    }
    auto t=Clock::now();
    if(!table.pack() || !table.packed()) throw std::runtime_error("expected compressible native coefficients");
    const double packing=std::chrono::duration<double>(Clock::now()-t).count();
    visit(dir+"/near_values.bin",columns.size(),[&](size_t i,const std::array<Complex,3>& original){
        auto e=table[i];
        const std::array<Complex,3> v={{e.k1,e.k2_epsilon,e.k2_mu}};
        if(e.column!=columns[i] || std::memcmp(v.data(),original.data(),sizeof(v))) throw std::runtime_error("entry mismatch");
    });
    for(size_t i=0;i<2;++i){
        std::vector<Complex> actual;
        newer[i]=apply(table,table.row_offsets,currents[i],actual);
        bitwise=bitwise && !std::memcmp(actual.data(),expected[i].data(),actual.size()*sizeof(Complex));
        long double err=0,ref=0;
        for(size_t j=0;j<actual.size();++j){err+=std::norm(actual[j]-expected[i][j]);ref+=std::norm(expected[i][j]);}
        error[i]=std::sqrt(double(err/ref));
        const auto checked=native_paths(table,table.row_offsets,currents[i]);
        long double native_err=0,native_ref=0;
        for(size_t j=0;j<checked.size();++j){
            native_err+=std::norm(checked[j]-original_native[i][j]);
            native_ref+=std::norm(original_native[i][j]);
        }
        const double relative=std::sqrt(double(native_err/native_ref));
        if(!(relative<1.e-13)) throw std::runtime_error("native current or warm correction mismatch");
        native_error=std::max(native_error,relative);
        if(!(error[i]<1.e-13)) throw std::runtime_error("action mismatch "+std::to_string(error[i]));
    }
    // The fallback must keep every original entry when a 16-bit index overflows.
    MullerNearCorrection unique;
    unique.entries.resize(65537);
    for(size_t i=0;i<unique.size();++i) unique.entries[i].k1=double(i);
    if(unique.pack() || unique.packed() || unique.size()!=65537 || unique[65536].k1!=Complex(65536,0))
        throw std::runtime_error("unique-row fallback");
    std::cout<<"{\"entries\":"<<table.size()<<",\"unique\":"<<table.unique_coefficients()
        <<",\"dense_bytes\":"<<before<<",\"packed_bytes\":"<<table.storage_bytes()
        <<",\"packing_s\":"<<packing<<",\"dense_action_s\":["<<old[0]<<","<<old[1]
        <<"],\"packed_action_s\":["<<newer[0]<<","<<newer[1]
        <<"],\"action_relative_error\":["<<error[0]<<","<<error[1]
        <<"],\"native_single_and_warm_relative_error\":"<<native_error
        <<",\"all_entries_bitwise_equal\":true,\"outputs_bitwise_equal\":"<<(bitwise?"true":"false")
        <<",\"overflow_fallback_verified\":true}\n";
    return 0;
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
