// VTU (VTK XML UnstructuredGrid) writer: inline binary DataArrays (base64, UInt64 size headers). Reads in ParaView/VisIt and meshio.
// (v0.4 wrote raw appended data; meshio's raw reader mis-decodes some array lengths, so the portable base64 form is used.)
// SU2 and VTK use the same cell types and node order.
#pragma once
#include "su2mesh.hpp"

namespace cfd {

struct VtuField {
    std::string name;
    int comps;
    std::vector<double> data;     // comps * C, interleaved
};

inline void b64_append(std::string& out, const unsigned char* d, size_t n) {
    static const char* T = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    size_t i = 0;
    for (; i + 2 < n; i += 3) {
        uint32_t v = (uint32_t(d[i]) << 16) | (uint32_t(d[i + 1]) << 8) | d[i + 2];
        out += T[(v >> 18) & 63]; out += T[(v >> 12) & 63]; out += T[(v >> 6) & 63]; out += T[v & 63];
    }
    if (i < n) {
        uint32_t v = uint32_t(d[i]) << 16;
        if (i + 1 < n) v |= uint32_t(d[i + 1]) << 8;
        out += T[(v >> 18) & 63]; out += T[(v >> 12) & 63];
        out += (i + 1 < n) ? T[(v >> 6) & 63] : '=';
        out += '=';
    }
}

// one DataArray: base64( UInt64 byte count + payload )
inline void vtu_array(FILE* f, const char* type, const std::string& name, int comps, const void* data, size_t bytes) {
    std::string hdr = "<DataArray type=\"" + std::string(type) + "\" Name=\"" + name + "\" NumberOfComponents=\"" + std::to_string(comps) +
                      "\" format=\"binary\">\n";
    std::fwrite(hdr.data(), 1, hdr.size(), f);
    std::vector<unsigned char> buf(8 + bytes);
    uint64_t n = bytes;
    std::memcpy(buf.data(), &n, 8);
    if (bytes) std::memcpy(buf.data() + 8, data, bytes);
    std::string enc;
    enc.reserve((buf.size() + 2) / 3 * 4 + 2);
    b64_append(enc, buf.data(), buf.size());
    enc += "\n</DataArray>\n";
    std::fwrite(enc.data(), 1, enc.size(), f);
}

inline void write_vtu(const std::string& path, const RawMesh& R, int nd, const std::vector<double>* u, const std::vector<double>& p,
                      const std::vector<VtuField>& extra = {}) {
    const idx C = R.n_cells();
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) throw Error("cannot write " + path);
    std::string h = "<?xml version=\"1.0\"?>\n<VTKFile type=\"UnstructuredGrid\" version=\"1.0\" byte_order=\"LittleEndian\" header_type=\"UInt64\">\n"
                    "<UnstructuredGrid>\n<Piece NumberOfPoints=\"" + std::to_string(R.N) + "\" NumberOfCells=\"" + std::to_string(C) + "\">\n<Points>\n";
    std::fwrite(h.data(), 1, h.size(), f);
    vtu_array(f, "Float64", "Points", 3, R.pts.data(), 3 * (size_t)R.N * 8);
    const char* m1 = "</Points>\n<Cells>\n";
    std::fwrite(m1, 1, std::strlen(m1), f);
    vtu_array(f, "Int32", "connectivity", 1, R.cconn.data(), R.cconn.size() * 4);
    std::vector<int32_t> offs(C);
    for (idx c = 0; c < C; ++c) offs[c] = R.cstart[c + 1];
    vtu_array(f, "Int32", "offsets", 1, offs.data(), (size_t)C * 4);
    vtu_array(f, "UInt8", "types", 1, R.ctype.data(), (size_t)C);
    const char* m2 = "</Cells>\n<CellData>\n";
    std::fwrite(m2, 1, std::strlen(m2), f);
    std::vector<double> U(3 * (size_t)C, 0.0), sp(C, 0.0);
    for (idx c = 0; c < C; ++c) {
        double s2 = 0;
        for (int k = 0; k < nd; ++k) { U[3 * (size_t)c + k] = u[k][c]; s2 += u[k][c] * u[k][c]; }
        sp[c] = std::sqrt(s2);
    }
    vtu_array(f, "Float64", "U", 3, U.data(), U.size() * 8);
    vtu_array(f, "Float64", "p", 1, p.data(), (size_t)C * 8);
    vtu_array(f, "Float64", "speed", 1, sp.data(), (size_t)C * 8);
    for (const auto& e : extra) vtu_array(f, "Float64", e.name, e.comps, e.data.data(), e.data.size() * 8);
    const char* tail = "</CellData>\n</Piece>\n</UnstructuredGrid>\n</VTKFile>\n";
    std::fwrite(tail, 1, std::strlen(tail), f);
    std::fclose(f);
}

}  // namespace cfd
