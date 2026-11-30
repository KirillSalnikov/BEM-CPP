#include "corpus.h"
#include "external_fft_action.h"

int main(int argc,char** argv) try {
    if(argc!=4) throw std::runtime_error("socket native_directory dense|packed");
    const std::string dir=argv[2],mode=argv[3];
    auto table=load_table(dir,read<int>(dir+"/near_cols.bin"));
    if(mode=="packed") {
        if(!table.pack()) throw std::runtime_error("packing failed");
    } else if(mode!="dense") throw std::runtime_error("unknown mode");
    const int n=2*(table.row_offsets.size()-1);
    ExternalFFTAction action(argv[1],n,7,80.,{1.3116,0},1.6495721976846451,7,6,ExternalFFTAction::Role::FullStrict);
    for(const std::string name:{"random","smooth","smooth","random"}) {
        auto x=read<Complex>(dir+"/"+name+".bin");
        if(int(x.size())!=n) throw std::runtime_error("unexpected current size");
        std::vector<Complex> y;
        // Touch the actual resident CSR before the strict request as a host near action does.
        const double local=table.packed()?apply(table,table.row_offsets,x,y):apply(table.entries.data(),table.row_offsets,x,y);
        y.resize(n);
        const auto t=Clock::now();
        action.begin(x.data());action.finish(y.data());
        const double wire=std::chrono::duration<double>(Clock::now()-t).count();
        const auto ref=read<Complex>(dir+"/current_depth6_"+name+".bin");
        if(ref.size()!=x.size()) throw std::runtime_error("reference size");
        long double err=0,mag=0;
        for(size_t j=0;j<ref.size();++j){err+=std::norm(y[j]-ref[j]);mag+=std::norm(ref[j]);}
        const double defect=std::sqrt(double(err/mag));
        if(!(defect<1.e-10)) throw std::runtime_error("full-vector comparison failed");
        std::cout<<"{\"current\":\""<<name<<"\",\"equations\":"<<n<<",\"local_s\":"<<local
                 <<",\"strict_s\":"<<wire<<",\"relative\":"<<defect<<"}"<<std::endl;
    }
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
