// Mesh in owner/neighbour form, read from the binary file written by cfd/solver/export.py
#pragma once
#include "common.hpp"
#include <fstream>

namespace cfd {

struct Pattern {                    // CSR sparsity pattern, diagonal entry FIRST in every row
    idx n = 0;
    std::vector<idx> rp, ci;
    size_t nnz() const { return ci.size(); }
};
struct Mat {
    std::shared_ptr<Pattern> P;
    std::vector<double> v;
};

struct Mesh {
    int nd = 2;
    idx C = 0, F = 0;
    int nPatches = 0;
    std::vector<idx> own, nei, fpatch;       // F
    std::vector<double> fc, Sf;              // F*3
    std::vector<double> cc, V;               // C*3, C
    // cell -> faces
    std::vector<idx> cfStart, cfFace;
    std::vector<int8_t> cfSign;              // +1 if the cell owns the face, -1 if it is the neighbour
    std::shared_ptr<Pattern> pat;            // matrix pattern (diag + internal neighbours)
    std::vector<idx> cfPos;                  // CSR position of each cell-face entry (-1: boundary face)
    // boundary faces
    std::vector<idx> bfaces;                 // list of boundary face ids
    std::vector<idx> bmap;                   // face -> index in bfaces (-1 internal)

    void load(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) throw Error("cannot open mesh file " + path);
        char magic[4];
        int32_t hdr[5];
        f.read(magic, 4);
        if (std::memcmp(magic, "CFDM", 4) != 0) throw Error("bad mesh file magic");
        f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
        if (hdr[0] != 1) throw Error("unsupported mesh file version");
        nd = hdr[1]; C = hdr[2]; F = hdr[3]; nPatches = hdr[4];
        auto rd = [&](auto& vec, size_t n) {
            vec.resize(n);
            f.read(reinterpret_cast<char*>(vec.data()), static_cast<std::streamsize>(n * sizeof(vec[0])));
            if (!f) throw Error("mesh file truncated");
        };
        rd(own, F); rd(nei, F); rd(fpatch, F);
        rd(fc, 3 * (size_t)F); rd(Sf, 3 * (size_t)F); rd(cc, 3 * (size_t)C); rd(V, C);
        build();
    }

    void build() {
        cfStart.assign(C + 1, 0);
        for (idx f = 0; f < F; ++f) {
            cfStart[own[f] + 1]++;
            if (nei[f] >= 0) cfStart[nei[f] + 1]++;
        }
        for (idx c = 0; c < C; ++c) cfStart[c + 1] += cfStart[c];
        size_t ne = cfStart[C];
        cfFace.resize(ne);
        cfSign.resize(ne);
        std::vector<idx> fill(cfStart.begin(), cfStart.end() - 1);
        for (idx f = 0; f < F; ++f) {
            idx o = own[f];
            cfFace[fill[o]] = f; cfSign[fill[o]++] = 1;
            if (nei[f] >= 0) { idx n = nei[f]; cfFace[fill[n]] = f; cfSign[fill[n]++] = -1; }
        }
        pat = std::make_shared<Pattern>();
        pat->n = C;
        pat->rp.assign(C + 1, 0);
        cfPos.assign(ne, -1);
        size_t nnz = 0;
        for (idx c = 0; c < C; ++c) {
            size_t cnt = 1;
            for (idx k = cfStart[c]; k < cfStart[c + 1]; ++k) if (nei[cfFace[k]] >= 0) ++cnt;
            pat->rp[c] = static_cast<idx>(nnz);
            nnz += cnt;
        }
        pat->rp[C] = static_cast<idx>(nnz);
        pat->ci.resize(nnz);
        for (idx c = 0; c < C; ++c) {
            idx pos = pat->rp[c];
            pat->ci[pos++] = c;
            for (idx k = cfStart[c]; k < cfStart[c + 1]; ++k) {
                idx f = cfFace[k];
                if (nei[f] < 0) continue;
                pat->ci[pos] = (cfSign[k] > 0) ? nei[f] : own[f];
                cfPos[k] = pos++;
            }
        }
        bmap.assign(F, -1);
        for (idx f = 0; f < F; ++f) if (nei[f] < 0) { bmap[f] = static_cast<idx>(bfaces.size()); bfaces.push_back(f); }
    }
};

}  // namespace cfd
