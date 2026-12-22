#pragma once
#include <vector>
#include <cstddef>

// Each occupied 4^3 brick has a compact offset in the surface buffers.
// Only the small integer directory spans the entire bounding box.
struct Bricks {
    int ny, nz;
    std::vector<int> offset;
    size_t cells = 0;
    Bricks(const int *m, int n, int w, const int *origins)
        : ny((m[1]+3)/4), nz((m[2]+3)/4),
          offset(size_t((m[0]+3)/4)*ny*nz, -1) {
        for(int i=0;i<n;++i) {
            const int *p = origins+3*i;
            for(int x=p[0]/4;x<=(p[0]+w-1)/4;++x)
                for(int y=p[1]/4;y<=(p[1]+w-1)/4;++y)
                    for(int z=p[2]/4;z<=(p[2]+w-1)/4;++z)
                        offset[(x*ny+y)*nz+z]=0;
        }
        for(auto &v:offset) if(v==0) {
            v=int(cells);
            cells+=64;
        }
    }
};
