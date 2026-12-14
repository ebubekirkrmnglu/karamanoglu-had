// SU2 ASCII mesh reader + topology (owner/neighbour faces) + geometry, all in C++ (no Python in the loop).
// Same definitions as cfd/mesh/{topology,geometry}.py: orientation of Sf owner->neighbour, pyramid-decomposed volumes,
// 2-D unit depth. Limitations (explicit errors): multi-zone, periodic markers, hanging nodes (non-conformal meshes).
#pragma once
#include "mesh.hpp"
#include <cstring>
#include <fstream>
#include <map>
#include <string_view>

namespace cfd {

struct RawMesh {
    int nd = 0;
    idx N = 0;
    std::vector<double> pts;                 // 3*N
    std::vector<uint8_t> ctype;              // SU2 element type per cell
    std::vector<idx> cstart, cconn;          // cell connectivity (CSR)
    struct Marker { std::string name; std::vector<uint8_t> ftype; std::vector<idx> fstart, fconn; };
    std::vector<Marker> markers;
    idx n_cells() const { return static_cast<idx>(ctype.size()); }
};

inline int su2_nodes(int t) {
    switch (t) { case 3: return 2; case 5: return 3; case 9: return 4; case 10: return 4; case 12: return 8; case 13: return 6; case 14: return 5; default: return 0; }
}
inline int su2_dim(int t) { return t == 3 ? 1 : (t == 5 || t == 9) ? 2 : (t >= 10 && t <= 14) ? 3 : 0; }

inline RawMesh read_su2(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw Error("cannot open mesh file " + path);
    std::streamsize size = f.tellg();
    f.seekg(0);
    std::vector<char> buf(static_cast<size_t>(size) + 2);
    if (!f.read(buf.data(), size)) throw Error("cannot read mesh file " + path);
    buf[size] = '\n';
    buf[size + 1] = '\0';
    const char* p = buf.data();
    const char* end = buf.data() + size + 1;
    RawMesh m;
    long lineno = 0;
    auto next_line = [&](std::string_view& out) -> bool {         // next non-empty line without comments
        while (p < end) {
            const char* nl = static_cast<const char*>(std::memchr(p, '\n', end - p));
            if (!nl) nl = end;
            std::string_view ln(p, nl - p);
            p = nl + 1;
            ++lineno;
            size_t c = ln.find('%');
            if (c != std::string_view::npos) ln = ln.substr(0, c);
            while (!ln.empty() && (ln.back() == '\r' || ln.back() == ' ' || ln.back() == '\t')) ln.remove_suffix(1);
            size_t b = 0;
            while (b < ln.size() && (ln[b] == ' ' || ln[b] == '\t')) ++b;
            ln.remove_prefix(b);
            if (!ln.empty()) { out = ln; return true; }
        }
        return false;
    };
    auto fail = [&](const std::string& msg) { throw Error(path + ": line " + std::to_string(lineno) + ": " + msg); };
    auto num_i = [&](const char*& q) -> long { char* e; long v = std::strtol(q, &e, 10); if (e == q) fail("integer expected"); q = e; return v; };
    auto num_d = [&](const char*& q) -> double { char* e; double v = std::strtod(q, &e); if (e == q) fail("number expected"); q = e; return v; };

    std::string_view ln;
    std::string cur_tag;
    bool have_tag = false;
    idx npoin = 0;
    while (next_line(ln)) {
        size_t eq = ln.find('=');
        if (eq == std::string_view::npos) fail("expected 'KEY= value'");
        std::string key(ln.substr(0, eq));
        while (!key.empty() && key.back() == ' ') key.pop_back();
        for (auto& c : key) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
        std::string val(ln.substr(eq + 1));
        const char* vp = val.c_str();
        if (key == "NDIME") { m.nd = static_cast<int>(std::strtol(vp, nullptr, 10)); if (m.nd != 2 && m.nd != 3) fail("NDIME must be 2 or 3"); }
        else if (key == "NZONE") { if (std::strtol(vp, nullptr, 10) != 1) throw Error("multi-zone SU2 meshes are not supported"); }
        else if (key == "IZONE" || key == "NMARK") {}
        else if (key == "NELEM") {
            long cnt = std::strtol(vp, nullptr, 10);
            m.ctype.reserve(cnt); m.cstart.reserve(cnt + 1); m.cstart.push_back(0); m.cconn.reserve(cnt * 4);
            for (long i = 0; i < cnt; ++i) {
                if (!next_line(ln)) fail("file ended inside NELEM");
                const char* q = ln.data();
                int t = static_cast<int>(num_i(q));
                int n = su2_nodes(t);
                if (n == 0) fail("unknown element type " + std::to_string(t));
                if (su2_dim(t) != m.nd) fail("element dimension does not match NDIME");
                m.ctype.push_back(static_cast<uint8_t>(t));
                for (int k = 0; k < n; ++k) m.cconn.push_back(static_cast<idx>(num_i(q)));
                m.cstart.push_back(static_cast<idx>(m.cconn.size()));
            }
        } else if (key == "NPOIN") {
            if (m.nd == 0) fail("NDIME must precede NPOIN");
            npoin = static_cast<idx>(std::strtol(vp, nullptr, 10));
            m.N = npoin;
            m.pts.assign(3 * (size_t)npoin, 0.0);
            for (idx i = 0; i < npoin; ++i) {
                if (!next_line(ln)) fail("file ended inside NPOIN");
                const char* q = ln.data();
                for (int k = 0; k < m.nd; ++k) m.pts[3 * (size_t)i + k] = num_d(q);
            }
        } else if (key == "MARKER_TAG") {
            cur_tag.assign(val);
            size_t b = cur_tag.find_first_not_of(' ');
            cur_tag = (b == std::string::npos) ? "" : cur_tag.substr(b);
            while (!cur_tag.empty() && (cur_tag.back() == ' ' || cur_tag.back() == '\r')) cur_tag.pop_back();
            have_tag = true;
        } else if (key == "MARKER_ELEMS") {
            if (!have_tag) fail("MARKER_ELEMS without MARKER_TAG");
            long cnt = std::strtol(vp, nullptr, 10);
            RawMesh::Marker mk;
            mk.name = cur_tag;
            mk.fstart.push_back(0);
            for (long i = 0; i < cnt; ++i) {
                if (!next_line(ln)) fail("file ended inside MARKER_ELEMS");
                const char* q = ln.data();
                int t = static_cast<int>(num_i(q));
                int n = su2_nodes(t);
                if (n == 0 || su2_dim(t) != m.nd - 1) fail("invalid marker element type " + std::to_string(t) + " for a " + std::to_string(m.nd) + "-D mesh");
                mk.ftype.push_back(static_cast<uint8_t>(t));
                for (int k = 0; k < n; ++k) mk.fconn.push_back(static_cast<idx>(num_i(q)));
                mk.fstart.push_back(static_cast<idx>(mk.fconn.size()));
            }
            m.markers.push_back(std::move(mk));
            have_tag = false;
        } else if (key.rfind("NPERIODIC", 0) == 0 || key.rfind("PERIODIC", 0) == 0) throw Error("periodic SU2 markers are not supported");
        else fail("unknown keyword '" + key + "' - refusing to guess");
    }
    if (m.nd == 0 || m.N == 0 || m.ctype.empty()) throw Error(path + ": missing NDIME / NPOIN / NELEM");
    for (idx v : m.cconn) if (v < 0 || v >= m.N) throw Error(path + ": element refers to a point index outside [0, NPOIN)");
    for (auto& mk : m.markers) for (idx v : mk.fconn) if (v < 0 || v >= m.N) throw Error(path + ": marker element refers to a point index outside [0, NPOIN)");
    return m;
}

// ------------------------------------------------------------------------------------------------ topology + geometry
namespace detail {
struct Face { int32_t k[4]; idx cell; int8_t lf; };
inline bool face_less(const Face& a, const Face& b) {
    for (int i = 0; i < 4; ++i) if (a.k[i] != b.k[i]) return a.k[i] < b.k[i];
    return a.cell < b.cell;
}
inline bool key_less(const Face& a, const Face& b) {
    for (int i = 0; i < 4; ++i) if (a.k[i] != b.k[i]) return a.k[i] < b.k[i];
    return false;
}
// local faces (node indices inside the cell); VTK/SU2 node ordering
inline int local_faces(int t, int out[6][4], int cnt[6]) {
    static const int tri2[3][4] = {{0, 1, -1, -1}, {1, 2, -1, -1}, {2, 0, -1, -1}};
    static const int quad2[4][4] = {{0, 1, -1, -1}, {1, 2, -1, -1}, {2, 3, -1, -1}, {3, 0, -1, -1}};
    static const int tet[4][4] = {{0, 1, 2, -1}, {0, 1, 3, -1}, {1, 2, 3, -1}, {0, 2, 3, -1}};
    static const int hex[6][4] = {{0, 1, 2, 3}, {4, 5, 6, 7}, {0, 1, 5, 4}, {1, 2, 6, 5}, {2, 3, 7, 6}, {3, 0, 4, 7}};
    static const int pri[5][4] = {{0, 1, 2, -1}, {3, 4, 5, -1}, {0, 1, 4, 3}, {1, 2, 5, 4}, {2, 0, 3, 5}};
    static const int pyr[5][4] = {{0, 1, 2, 3}, {0, 1, 4, -1}, {1, 2, 4, -1}, {2, 3, 4, -1}, {3, 0, 4, -1}};
    const int (*src)[4] = nullptr;
    int n = 0;
    switch (t) {
        case 5: src = tri2; n = 3; break;
        case 9: src = quad2; n = 4; break;
        case 10: src = tet; n = 4; break;
        case 12: src = hex; n = 6; break;
        case 13: src = pri; n = 5; break;
        case 14: src = pyr; n = 5; break;
        default: throw Error("unsupported cell type in topology");
    }
    for (int i = 0; i < n; ++i) { cnt[i] = 0; for (int j = 0; j < 4; ++j) { out[i][j] = src[i][j]; if (src[i][j] >= 0) ++cnt[i]; } }
    return n;
}
inline void sort_key(const idx* nodes, int n, int32_t k[4]) {
    for (int i = 0; i < 4; ++i) k[i] = INT32_MAX;
    for (int i = 0; i < n; ++i) k[i] = nodes[i];
    std::sort(k, k + n);
}
inline void tri_geom(const double* a, const double* b, const double* c, double S[3], double C[3]) {
    double u[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]}, v[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
    S[0] = 0.5 * (u[1] * v[2] - u[2] * v[1]); S[1] = 0.5 * (u[2] * v[0] - u[0] * v[2]); S[2] = 0.5 * (u[0] * v[1] - u[1] * v[0]);
    for (int d = 0; d < 3; ++d) C[d] = (a[d] + b[d] + c[d]) / 3.0;
}
}  // namespace detail

// Build the solver mesh from the raw SU2 data. Cells keep the file order. Throws on non-manifold topology or unassigned boundary faces.
inline void build_mesh(const RawMesh& R, Mesh& M) {
    using namespace detail;
    const int nd = R.nd;
    const idx C = R.n_cells();
    M.nd = nd; M.C = C;
    // ---- face entries
    size_t total = 0;
    for (idx c = 0; c < C; ++c) { int o[6][4], cn[6]; total += local_faces(R.ctype[c], o, cn); }
    std::vector<Face> ent(total);
    {
        size_t q = 0;
        for (idx c = 0; c < C; ++c) {
            int o[6][4], cn[6];
            int nf = local_faces(R.ctype[c], o, cn);
            const idx* cn_nodes = &R.cconn[R.cstart[c]];
            for (int lf = 0; lf < nf; ++lf) {
                idx nodes[4];
                for (int j = 0; j < cn[lf]; ++j) nodes[j] = cn_nodes[o[lf][j]];
                Face& e = ent[q++];
                sort_key(nodes, cn[lf], e.k);
                e.cell = c; e.lf = static_cast<int8_t>(lf);
            }
        }
    }
    std::sort(ent.begin(), ent.end(), face_less);
    // ---- unique faces
    std::vector<Face> uniq;                       // representative (owner entry) per unique face
    std::vector<idx> nei;
    uniq.reserve(total / 2 + 16);
    for (size_t i = 0; i < ent.size();) {
        size_t j = i + 1;
        while (j < ent.size() && !key_less(ent[i], ent[j])) ++j;
        if (j - i > 2) throw Error("non-manifold topology: a face is shared by more than two cells");
        uniq.push_back(ent[i]);
        nei.push_back(j - i == 2 ? ent[i + 1].cell : -1);
        i = j;
    }
    std::vector<Face>().swap(ent);
    const idx F = static_cast<idx>(uniq.size());
    M.F = F;
    M.own.resize(F); M.nei = nei; M.fpatch.assign(F, -1);
    for (idx f = 0; f < F; ++f) M.own[f] = uniq[f].cell;
    // ---- face geometry (owner node order), cell centre estimates
    M.fc.assign(3 * (size_t)F, 0.0); M.Sf.assign(3 * (size_t)F, 0.0);
    M.cc.assign(3 * (size_t)C, 0.0); M.V.assign(C, 0.0);
    auto P = [&](idx i) { return &R.pts[3 * (size_t)i]; };
    auto face_nodes = [&](idx f, idx nodes[4]) {
        int o[6][4], cn[6];
        local_faces(R.ctype[uniq[f].cell], o, cn);
        const idx* cnodes = &R.cconn[R.cstart[uniq[f].cell]];
        int lf = uniq[f].lf;
        for (int j = 0; j < cn[lf]; ++j) nodes[j] = cnodes[o[lf][j]];
        return cn[lf];
    };
    if (nd == 2) {
        double zmean = 0;
        for (idx i = 0; i < R.N; ++i) zmean += R.pts[3 * (size_t)i + 2];
        zmean /= std::max<idx>(R.N, 1);
        for (idx c = 0; c < C; ++c) {              // polygon area / centroid (Shoelace), unit depth
            int n = su2_nodes(R.ctype[c]);
            const idx* cn = &R.cconn[R.cstart[c]];
            double a2 = 0, cx = 0, cy = 0, mx = 0, my = 0;
            for (int i = 0; i < n; ++i) {
                const double* a = P(cn[i]); const double* b = P(cn[(i + 1) % n]);
                double cr = a[0] * b[1] - b[0] * a[1];
                a2 += cr; cx += (a[0] + b[0]) * cr; cy += (a[1] + b[1]) * cr; mx += a[0]; my += a[1];
            }
            if (std::fabs(a2) > 1e-300) { cx /= 3 * a2; cy /= 3 * a2; } else { cx = mx / n; cy = my / n; }
            M.cc[3 * (size_t)c] = cx; M.cc[3 * (size_t)c + 1] = cy; M.cc[3 * (size_t)c + 2] = zmean;
            M.V[c] = std::fabs(0.5 * a2);
        }
        for (idx f = 0; f < F; ++f) {
            idx nd2[4]; face_nodes(f, nd2);
            const double* a = P(nd2[0]); const double* b = P(nd2[1]);
            double* fc = &M.fc[3 * (size_t)f]; double* S = &M.Sf[3 * (size_t)f];
            for (int d = 0; d < 3; ++d) fc[d] = 0.5 * (a[d] + b[d]);
            S[0] = b[1] - a[1]; S[1] = -(b[0] - a[0]); S[2] = 0;
            const double* co = &M.cc[3 * (size_t)M.own[f]];
            double dd = S[0] * (fc[0] - co[0]) + S[1] * (fc[1] - co[1]);
            if (dd < 0) { S[0] = -S[0]; S[1] = -S[1]; }
        }
    } else {
        for (idx f = 0; f < F; ++f) {
            idx nodes[4];
            int n = face_nodes(f, nodes);
            double* fc = &M.fc[3 * (size_t)f]; double* S = &M.Sf[3 * (size_t)f];
            if (n == 3) tri_geom(P(nodes[0]), P(nodes[1]), P(nodes[2]), S, fc);
            else {
                double c[3] = {0, 0, 0};
                for (int j = 0; j < 4; ++j) for (int d = 0; d < 3; ++d) c[d] += 0.25 * P(nodes[j])[d];
                double st[3] = {0, 0, 0}, sa[4][3], ca[4][3];
                for (int j = 0; j < 4; ++j) {
                    tri_geom(c, P(nodes[j]), P(nodes[(j + 1) % 4]), sa[j], ca[j]);
                    for (int d = 0; d < 3; ++d) st[d] += sa[j][d];
                }
                double sn = std::sqrt(st[0] * st[0] + st[1] * st[1] + st[2] * st[2]);
                double nh[3] = {st[0] / std::max(sn, 1e-300), st[1] / std::max(sn, 1e-300), st[2] / std::max(sn, 1e-300)};
                double ws = 0, cs[3] = {0, 0, 0};
                for (int j = 0; j < 4; ++j) {
                    double w = sa[j][0] * nh[0] + sa[j][1] * nh[1] + sa[j][2] * nh[2];
                    ws += w;
                    for (int d = 0; d < 3; ++d) cs[d] += w * ca[j][d];
                }
                for (int d = 0; d < 3; ++d) { S[d] = st[d]; fc[d] = cs[d] / (std::fabs(ws) > 1e-300 ? ws : 1.0); }
            }
        }
        std::vector<double> cest(3 * (size_t)C, 0.0);
        std::vector<int> cnt(C, 0);
        for (idx f = 0; f < F; ++f) {
            for (int side = 0; side < 2; ++side) {
                idx c = side == 0 ? M.own[f] : M.nei[f];
                if (c < 0) continue;
                for (int d = 0; d < 3; ++d) cest[3 * (size_t)c + d] += M.fc[3 * (size_t)f + d];
                ++cnt[c];
            }
        }
        for (idx c = 0; c < C; ++c) for (int d = 0; d < 3; ++d) cest[3 * (size_t)c + d] /= cnt[c];
        std::vector<double> vsum(C, 0.0);
        std::vector<double> csum(3 * (size_t)C, 0.0);
        for (idx f = 0; f < F; ++f) {
            double* S = &M.Sf[3 * (size_t)f]; const double* fc = &M.fc[3 * (size_t)f];
            const double* ce = &cest[3 * (size_t)M.own[f]];
            double dd = S[0] * (fc[0] - ce[0]) + S[1] * (fc[1] - ce[1]) + S[2] * (fc[2] - ce[2]);
            if (dd < 0) { S[0] = -S[0]; S[1] = -S[1]; S[2] = -S[2]; }
            for (int side = 0; side < 2; ++side) {
                idx c = side == 0 ? M.own[f] : M.nei[f];
                if (c < 0) continue;
                double sg = side == 0 ? 1.0 : -1.0;
                const double* cec = &cest[3 * (size_t)c];
                double pv = sg * (S[0] * (fc[0] - cec[0]) + S[1] * (fc[1] - cec[1]) + S[2] * (fc[2] - cec[2])) / 3.0;
                vsum[c] += pv;
                for (int d = 0; d < 3; ++d) csum[3 * (size_t)c + d] += pv * (0.75 * fc[d] + 0.25 * cec[d]);
            }
        }
        for (idx c = 0; c < C; ++c) {
            if (std::fabs(vsum[c]) > 1e-300) for (int d = 0; d < 3; ++d) M.cc[3 * (size_t)c + d] = csum[3 * (size_t)c + d] / vsum[c];
            else for (int d = 0; d < 3; ++d) M.cc[3 * (size_t)c + d] = cest[3 * (size_t)c + d];
            M.V[c] = std::fabs(vsum[c]);
        }
    }
    // ---- patches: match marker facets to boundary faces
    M.nPatches = static_cast<int>(R.markers.size());
    for (size_t mi = 0; mi < R.markers.size(); ++mi) {
        const auto& mk = R.markers[mi];
        for (size_t i = 0; i < mk.ftype.size(); ++i) {
            int n = su2_nodes(mk.ftype[i]);
            Face key;
            sort_key(&mk.fconn[mk.fstart[i]], n, key.k);
            auto it = std::lower_bound(uniq.begin(), uniq.end(), key, key_less);
            if (it == uniq.end() || key_less(key, *it)) throw Error("marker '" + mk.name + "': a facet does not match any mesh face");
            idx f = static_cast<idx>(it - uniq.begin());
            if (M.nei[f] >= 0) throw Error("marker '" + mk.name + "': a facet lies on an interior face");
            M.fpatch[f] = static_cast<idx>(mi);
        }
    }
    long unassigned = 0;
    for (idx f = 0; f < F; ++f) if (M.nei[f] < 0 && M.fpatch[f] < 0) ++unassigned;
    if (unassigned) throw Error(std::to_string(unassigned) + " boundary faces belong to no marker (open boundary); assign them to a patch in the mesher");
    M.build();
}

}  // namespace cfd
