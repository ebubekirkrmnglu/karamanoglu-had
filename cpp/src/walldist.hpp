// Wall distance d (distance from every cell centre to the nearest no-slip wall face), needed by Spalart-Allmaras.
//
// Method: k-d tree over the wall-face centroids + an exact candidate radius.
//   For a wall face i with centroid c_i and "radius" R_i (max distance of a face point from c_i),
//   dist(q, face_i) >= |q - c_i| - R_i. With d0 = distance to the face of the NEAREST centroid,
//   every face that can be closer than d0 satisfies |q - c_i| <= d0 + R_max. All those faces are tested exactly,
//   so the result is the exact minimum over the face set (not a nearest-centroid approximation).
// Face shape:
//   2-D: a face is the straight segment fc +- t*|S|/2 (t = in-plane tangent, |S| = length x 1 m depth): exact.
//   3-D: the face is represented by its plane and an equivalent disk of area |S| (radius sqrt(|S|/pi)). Where the
//        foot of the perpendicular falls inside the disk (all near-wall cells) the distance is the exact normal
//        distance; elsewhere the error is bounded by the face size. (Exact polygon distance needs the face nodes,
//        which the solver mesh does not keep - documented limitation.)
// Cost: O(N log Nw) build + O(C log Nw) queries, OpenMP parallel.
#pragma once
#include "mesh.hpp"
#include <numeric>

namespace cfd {

class WallDistance {
public:
    // faces: boundary face ids that are walls
    static std::vector<double> compute(const Mesh& M, const std::vector<idx>& faces) {
        std::vector<double> d(M.C, 1e30);
        if (faces.empty()) return d;
        WallDistance W(M, faces);
#pragma omp parallel for schedule(dynamic, 1024)
        for (idx c = 0; c < M.C; ++c) d[c] = W.query(&M.cc[3 * (size_t)c]);
        return d;
    }

private:
    const Mesh& M;
    int nd;
    size_t n;
    std::vector<double> c, nrm, t, R;         // centroid, unit normal, unit tangent (2-D), radius / half-length
    std::vector<int> perm;                    // k-d tree: implicit balanced tree over perm[lo,hi), split axis by depth
    double Rmax = 0;

    WallDistance(const Mesh& mesh, const std::vector<idx>& faces) : M(mesh), nd(mesh.nd), n(faces.size()) {
        c.resize(3 * n); nrm.resize(3 * n); t.resize(3 * n); R.resize(n);
        for (size_t i = 0; i < n; ++i) {
            idx f = faces[i];
            const double* S = &M.Sf[3 * (size_t)f];
            double a = std::sqrt(dot3(S, S));
            for (int k = 0; k < 3; ++k) { c[3 * i + k] = M.fc[3 * (size_t)f + k]; nrm[3 * i + k] = a > 0 ? S[k] / a : 0; }
            if (nd == 2) {
                t[3 * i] = -nrm[3 * i + 1]; t[3 * i + 1] = nrm[3 * i]; t[3 * i + 2] = 0;
                R[i] = 0.5 * a;                                  // half length (depth = 1 m)
            } else {
                R[i] = std::sqrt(a / 3.14159265358979323846);       // (M_PI is not standard C++: MSVC/MinGW)
            }
            Rmax = std::max(Rmax, R[i]);
        }
        perm.resize(n);
        std::iota(perm.begin(), perm.end(), 0);
        build(0, (int)n, 0);
    }

    void build(int lo, int hi, int depth) {
        if (hi - lo <= 1) return;
        int ax = depth % nd, mid = (lo + hi) / 2;
        std::nth_element(perm.begin() + lo, perm.begin() + mid, perm.begin() + hi,
                         [&](int a, int b) { return c[3 * (size_t)a + ax] < c[3 * (size_t)b + ax]; });
        build(lo, mid, depth + 1);
        build(mid + 1, hi, depth + 1);
    }

    double d2c(const double* q, int i) const {
        double s = 0;
        for (int k = 0; k < nd; ++k) { double e = q[k] - c[3 * (size_t)i + k]; s += e * e; }
        return s;
    }

    void nearest(const double* q, int lo, int hi, int depth, int& best, double& bd2) const {
        if (hi <= lo) return;
        int mid = (lo + hi) / 2, i = perm[mid], ax = depth % nd;
        double dd = d2c(q, i);
        if (dd < bd2) { bd2 = dd; best = i; }
        double diff = q[ax] - c[3 * (size_t)i + ax];
        int a0 = diff < 0 ? lo : mid + 1, a1 = diff < 0 ? mid : hi;
        int b0 = diff < 0 ? mid + 1 : lo, b1 = diff < 0 ? hi : mid;
        nearest(q, a0, a1, depth + 1, best, bd2);
        if (diff * diff < bd2) nearest(q, b0, b1, depth + 1, best, bd2);
    }

    void within(const double* q, double r2, int lo, int hi, int depth, double& best) const {
        if (hi <= lo) return;
        int mid = (lo + hi) / 2, i = perm[mid], ax = depth % nd;
        if (d2c(q, i) <= r2) best = std::min(best, exact(q, i));
        double diff = q[ax] - c[3 * (size_t)i + ax];
        if (diff <= 0 || diff * diff <= r2) within(q, r2, lo, mid, depth + 1, best);
        if (diff >= 0 || diff * diff <= r2) within(q, r2, mid + 1, hi, depth + 1, best);
    }

    double exact(const double* q, int i) const {
        const double* ci = &c[3 * (size_t)i];
        double r[3] = {q[0] - ci[0], q[1] - ci[1], q[2] - ci[2]};
        if (nd == 2) {                                     // point-segment distance
            double s = r[0] * t[3 * i] + r[1] * t[3 * i + 1];
            s = std::max(-R[i], std::min(R[i], s));
            double e0 = r[0] - s * t[3 * i], e1 = r[1] - s * t[3 * i + 1];
            return std::sqrt(e0 * e0 + e1 * e1);
        }
        double hn = dot3(r, &nrm[3 * i]);                  // point-disk distance
        double rp[3] = {r[0] - hn * nrm[3 * i], r[1] - hn * nrm[3 * i + 1], r[2] - hn * nrm[3 * i + 2]};
        double rl = std::sqrt(dot3(rp, rp));
        double ex = std::max(0.0, rl - R[i]);
        return std::sqrt(hn * hn + ex * ex);
    }

    double query(const double* q) const {
        int best = -1;
        double bd2 = 1e300;
        nearest(q, 0, (int)n, 0, best, bd2);
        double d0 = exact(q, best);
        double rad = d0 + Rmax;
        double res = d0;
        within(q, rad * rad, 0, (int)n, 0, res);
        return res;
    }
};

}  // namespace cfd
