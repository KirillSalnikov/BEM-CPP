// Dump the native polar ordering, direction cosines and weights used by FMM.
#include "sphere_quad.h"
#include <fstream>
int main(int argc,char** argv){
    if(argc!=3)return 1;
    SphereQuad q;q.init(std::stoi(argv[1]));
    std::ofstream out(argv[2],std::ios::binary);
    out.write(reinterpret_cast<const char*>(q.dirs.data()),q.dirs.size()*sizeof(double));
    out.write(reinterpret_cast<const char*>(q.weights.data()),q.weights.size()*sizeof(double));
    return !out;
}
