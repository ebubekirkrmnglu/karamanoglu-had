// Sparse linear algebra: SpMV, BiCGStab (Jacobi), aggregation AMG + PCG. OpenMP parallel.
#pragma once
#include "mesh.hpp"
#include <map>
#include <numeric>

namespace cfd {

inline void spmv(const Mat& A, const double* x, double* y) {
    const idx n = A.P->n;
    const idx* rp = A.P->rp.data(); const idx* ci = A.P->ci.data(); const double* v = A.v.data();
#pragma omp parallel for schedule(static)
    for (idx i = 0; i < n; ++i) {
        double s = 0;
        for (idx k = rp[i]; k < rp[i + 1]; ++k) s += v[k] * x[ci[k]];
        y[i] = s;
    }
}
inline double dotp(const double* a, const double* b, idx n) {
    double s = 0;
#pragma omp parallel for reduction(+ : s) schedule(static)
    for (idx i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

// ---------------------------------------------------------------- BiCGStab with Jacobi preconditioner
inline int bicgstab(const Mat& A, const double* b, double* x, double rtol, int maxit) {
    const idx n = A.P->n;
    std::vector<double> r(n), r0(n), p(n, 0.0), v(n, 0.0), s(n), t(n), ph(n), sh(n), invd(n);
    for (idx i = 0; i < n; ++i) invd[i] = 1.0 / A.v[A.P->rp[i]];
    spmv(A, x, r.data());
#pragma omp parallel for schedule(static)
    for (idx i = 0; i < n; ++i) { r[i] = b[i] - r[i]; r0[i] = r[i]; }
    double bn = std::sqrt(dotp(b, b, n)), rn = std::sqrt(dotp(r.data(), r.data(), n));
    // relative to the INITIAL residual (relTol); a floor relative to |b| avoids chasing round-off
    double tol = std::max(rtol * rn, 1e-13 * std::max(bn, 1e-300));
    if (rn <= tol) return 0;
    double rho = 1, alpha = 1, omega = 1;
    int it = 0;
    for (; it < maxit; ++it) {
        double rho_new = dotp(r0.data(), r.data(), n);
        if (std::fabs(rho_new) < 1e-300) break;
        double beta = (rho_new / rho) * (alpha / omega);
        rho = rho_new;
#pragma omp parallel for schedule(static)
        for (idx i = 0; i < n; ++i) p[i] = r[i] + beta * (p[i] - omega * v[i]);
#pragma omp parallel for schedule(static)
        for (idx i = 0; i < n; ++i) ph[i] = invd[i] * p[i];
        spmv(A, ph.data(), v.data());
        double d = dotp(r0.data(), v.data(), n);
        if (std::fabs(d) < 1e-300) break;
        alpha = rho / d;
#pragma omp parallel for schedule(static)
        for (idx i = 0; i < n; ++i) s[i] = r[i] - alpha * v[i];
        if (std::sqrt(dotp(s.data(), s.data(), n)) <= tol) {
#pragma omp parallel for schedule(static)
            for (idx i = 0; i < n; ++i) x[i] += alpha * ph[i];
            return it + 1;
        }
#pragma omp parallel for schedule(static)
        for (idx i = 0; i < n; ++i) sh[i] = invd[i] * s[i];
        spmv(A, sh.data(), t.data());
        double tt = dotp(t.data(), t.data(), n);
        omega = (tt > 0) ? dotp(t.data(), s.data(), n) / tt : 0.0;
#pragma omp parallel for schedule(static)
        for (idx i = 0; i < n; ++i) { x[i] += alpha * ph[i] + omega * sh[i]; r[i] = s[i] - omega * t[i]; }
        if (std::sqrt(dotp(r.data(), r.data(), n)) <= tol) return it + 1;
        if (omega == 0) break;
    }
    return it;
}

// ---------------------------------------------------------------- aggregation AMG (pairwise x2), Jacobi smoother
class AMG {
public:
    struct Level {
        Mat A;
        std::vector<idx> agg;               // fine -> coarse (this level -> next)
        idx nc = 0;
        std::vector<idx> mem_start, mem;    // members of each coarse aggregate
        std::vector<idx> map;               // fine nnz -> coarse nnz
        std::vector<double> invd, x, b, r;
    };
    double omega = 0.7, over = 1.8;
    int nu = 2;
    idx coarse_limit = 400;

    void setup(const Mat& A0) {
        L.clear();
        L.emplace_back();
        L[0].A = A0;
        for (int lev = 0; lev < 30; ++lev) {
            Level& lv = L.back();
            idx n = lv.A.P->n;
            if (n <= coarse_limit) break;
            // two pairwise passes
            std::vector<idx> a1; idx n1 = pairwise(lv.A, a1);
            Mat A1; std::vector<idx> m1;
            galerkin(lv.A, a1, n1, A1, m1);
            std::vector<idx> a2; idx n2 = pairwise(A1, a2);
            lv.agg.resize(n);
            for (idx i = 0; i < n; ++i) lv.agg[i] = a2[a1[i]];
            lv.nc = n2;
            if (n2 >= static_cast<idx>(0.9 * n)) { lv.agg.clear(); lv.nc = 0; break; }
            Level next;
            galerkin(lv.A, lv.agg, n2, next.A, lv.map);
            members(lv);
            L.push_back(std::move(next));
        }
        for (auto& lv : L) { idx n = lv.A.P->n; lv.x.assign(n, 0); lv.b.assign(n, 0); lv.r.assign(n, 0); lv.invd.assign(n, 0); }
        finalize_values();
    }

    // recompute coarse-level values for new fine-level values (same pattern)
    void refresh(const std::vector<double>& fine_values) {
        L[0].A.v = fine_values;
        for (size_t l = 0; l + 1 < L.size(); ++l) {
            Level& lv = L[l]; Level& nx = L[l + 1];
            std::fill(nx.A.v.begin(), nx.A.v.end(), 0.0);
            const idx nc = lv.nc;
            const idx* rp = lv.A.P->rp.data();
#pragma omp parallel for schedule(static)
            for (idx I = 0; I < nc; ++I)
                for (idx m = lv.mem_start[I]; m < lv.mem_start[I + 1]; ++m) {
                    idx i = lv.mem[m];
                    for (idx e = rp[i]; e < rp[i + 1]; ++e) nx.A.v[lv.map[e]] += lv.A.v[e];
                }
        }
        finalize_values();
    }

    void precondition(const double* r, double* z) {          // z = M^{-1} r
        idx n = L[0].A.P->n;
        std::copy(r, r + n, L[0].b.begin());
        cycle(0);
        std::copy(L[0].x.begin(), L[0].x.end(), z);
    }
    size_t n_levels() const { return L.size(); }
    idx coarsest() const { return L.back().A.P->n; }

    // PCG solve of A x = b (A symmetric positive definite). Returns iterations.
    int pcg(const double* b, double* x, double rtol, int maxit, double* final_rel = nullptr) {
        const Mat& A = L[0].A;
        const idx n = A.P->n;
        std::vector<double> r(n), z(n), p(n), Ap(n);
        spmv(A, x, Ap.data());
#pragma omp parallel for schedule(static)
        for (idx i = 0; i < n; ++i) r[i] = b[i] - Ap[i];
        double bn = std::sqrt(dotp(b, b, n));
        double tol = std::max(rtol * std::max(bn, 1e-300), 1e-300);
        double rn = std::sqrt(dotp(r.data(), r.data(), n));
        if (rn <= tol) { if (final_rel) *final_rel = rn / std::max(bn, 1e-300); return 0; }
        precondition(r.data(), z.data());
        p = z;
        double rz = dotp(r.data(), z.data(), n);
        int it = 0;
        for (; it < maxit; ++it) {
            spmv(A, p.data(), Ap.data());
            double pAp = dotp(p.data(), Ap.data(), n);
            if (pAp <= 0) break;
            double alpha = rz / pAp;
#pragma omp parallel for schedule(static)
            for (idx i = 0; i < n; ++i) { x[i] += alpha * p[i]; r[i] -= alpha * Ap[i]; }
            rn = std::sqrt(dotp(r.data(), r.data(), n));
            if (rn <= tol) { ++it; break; }
            precondition(r.data(), z.data());
            double rz_new = dotp(r.data(), z.data(), n);
            double beta = rz_new / rz;
            rz = rz_new;
#pragma omp parallel for schedule(static)
            for (idx i = 0; i < n; ++i) p[i] = z[i] + beta * p[i];
        }
        if (final_rel) *final_rel = rn / std::max(bn, 1e-300);
        return it;
    }

private:
    std::vector<Level> L;
    std::vector<double> dense;      // Cholesky factor of coarsest matrix
    idx nd_ = 0;

    void finalize_values() {
        for (auto& lv : L) {
            idx n = lv.A.P->n;
            for (idx i = 0; i < n; ++i) lv.invd[i] = 1.0 / lv.A.v[lv.A.P->rp[i]];
        }
        // dense Cholesky of the coarsest level
        const Mat& A = L.back().A;
        nd_ = A.P->n;
        dense.assign((size_t)nd_ * nd_, 0.0);
        for (idx i = 0; i < nd_; ++i)
            for (idx k = A.P->rp[i]; k < A.P->rp[i + 1]; ++k) dense[(size_t)i * nd_ + A.P->ci[k]] = A.v[k];
        for (idx j = 0; j < nd_; ++j) {
            double d = dense[(size_t)j * nd_ + j];
            for (idx k = 0; k < j; ++k) d -= dense[(size_t)j * nd_ + k] * dense[(size_t)j * nd_ + k];
            if (d <= 0) d = 1e-300 + std::fabs(d);        // guard (pinned / near-singular coarse matrix)
            d = std::sqrt(d);
            dense[(size_t)j * nd_ + j] = d;
            for (idx i = j + 1; i < nd_; ++i) {
                double s = dense[(size_t)i * nd_ + j];
                for (idx k = 0; k < j; ++k) s -= dense[(size_t)i * nd_ + k] * dense[(size_t)j * nd_ + k];
                dense[(size_t)i * nd_ + j] = s / d;
            }
        }
    }

    static void members(Level& lv) {
        idx n = lv.A.P->n;
        lv.mem_start.assign(lv.nc + 1, 0);
        for (idx i = 0; i < n; ++i) lv.mem_start[lv.agg[i] + 1]++;
        for (idx I = 0; I < lv.nc; ++I) lv.mem_start[I + 1] += lv.mem_start[I];
        lv.mem.resize(n);
        std::vector<idx> fill(lv.mem_start.begin(), lv.mem_start.end() - 1);
        for (idx i = 0; i < n; ++i) lv.mem[fill[lv.agg[i]]++] = i;
    }

    // greedy pairwise matching on the strongest negative coupling
    static idx pairwise(const Mat& A, std::vector<idx>& agg) {
        const idx n = A.P->n;
        agg.assign(n, -1);
        idx nc = 0;
        for (idx i = 0; i < n; ++i) {
            if (agg[i] >= 0) continue;
            double mx = 0;
            for (idx k = A.P->rp[i] + 1; k < A.P->rp[i + 1]; ++k) mx = std::max(mx, -A.v[k]);
            idx best = -1; double bv = 0;
            for (idx k = A.P->rp[i] + 1; k < A.P->rp[i + 1]; ++k) {
                idx j = A.P->ci[k];
                double s = -A.v[k];
                if (agg[j] < 0 && s > bv && s >= 0.25 * mx) { bv = s; best = j; }
            }
            agg[i] = nc;
            if (best >= 0) agg[best] = nc;
            ++nc;
        }
        return nc;
    }

    // Galerkin coarse operator for piecewise-constant prolongation; also returns fine-nnz -> coarse-nnz map
    static void galerkin(const Mat& A, const std::vector<idx>& agg, idx nc, Mat& Ac, std::vector<idx>& map) {
        const idx n = A.P->n;
        std::vector<idx> ms(nc + 1, 0), mem(n);
        for (idx i = 0; i < n; ++i) ms[agg[i] + 1]++;
        for (idx I = 0; I < nc; ++I) ms[I + 1] += ms[I];
        { std::vector<idx> fill(ms.begin(), ms.end() - 1); for (idx i = 0; i < n; ++i) mem[fill[agg[i]]++] = i; }
        auto P = std::make_shared<Pattern>();
        P->n = nc;
        P->rp.assign(nc + 1, 0);
        std::vector<idx> rowlen(nc);
        // pass 1: row lengths
#pragma omp parallel
        {
            std::vector<idx> cols;
#pragma omp for schedule(static)
            for (idx I = 0; I < nc; ++I) {
                cols.clear();
                for (idx m = ms[I]; m < ms[I + 1]; ++m) {
                    idx i = mem[m];
                    for (idx e = A.P->rp[i]; e < A.P->rp[i + 1]; ++e) cols.push_back(agg[A.P->ci[e]]);
                }
                std::sort(cols.begin(), cols.end());
                rowlen[I] = static_cast<idx>(std::unique(cols.begin(), cols.end()) - cols.begin());
            }
        }
        for (idx I = 0; I < nc; ++I) P->rp[I + 1] = P->rp[I] + rowlen[I];
        P->ci.resize(P->rp[nc]);
        map.assign(A.P->nnz(), 0);
        Ac.v.assign(P->rp[nc], 0.0);
        // pass 2: fill (diagonal first)
#pragma omp parallel
        {
            std::vector<idx> cols;
#pragma omp for schedule(static)
            for (idx I = 0; I < nc; ++I) {
                cols.clear();
                for (idx m = ms[I]; m < ms[I + 1]; ++m) {
                    idx i = mem[m];
                    for (idx e = A.P->rp[i]; e < A.P->rp[i + 1]; ++e) cols.push_back(agg[A.P->ci[e]]);
                }
                std::sort(cols.begin(), cols.end());
                cols.erase(std::unique(cols.begin(), cols.end()), cols.end());
                idx base = P->rp[I];
                // put I first
                auto it = std::lower_bound(cols.begin(), cols.end(), I);
                std::rotate(cols.begin(), it, it + 1);
                for (size_t q = 0; q < cols.size(); ++q) P->ci[base + q] = cols[q];
                // local lookup: sort positions by column
                std::vector<std::pair<idx, idx>> lk(cols.size());
                for (size_t q = 0; q < cols.size(); ++q) lk[q] = {cols[q], static_cast<idx>(base + q)};
                std::sort(lk.begin(), lk.end());
                for (idx m = ms[I]; m < ms[I + 1]; ++m) {
                    idx i = mem[m];
                    for (idx e = A.P->rp[i]; e < A.P->rp[i + 1]; ++e) {
                        idx J = agg[A.P->ci[e]];
                        auto f = std::lower_bound(lk.begin(), lk.end(), std::make_pair(J, (idx)-1));
                        map[e] = f->second;
                        Ac.v[f->second] += A.v[e];
                    }
                }
            }
        }
        Ac.P = P;
    }

    void jacobi(Level& lv, int sweeps) {
        const idx n = lv.A.P->n;
        for (int s = 0; s < sweeps; ++s) {
            spmv(lv.A, lv.x.data(), lv.r.data());
#pragma omp parallel for schedule(static)
            for (idx i = 0; i < n; ++i) lv.x[i] += omega * lv.invd[i] * (lv.b[i] - lv.r[i]);
        }
    }

    void cycle(int l) {
        Level& lv = L[l];
        const idx n = lv.A.P->n;
        if (l == static_cast<int>(L.size()) - 1) {            // coarsest: dense Cholesky solve
            std::vector<double> y(nd_);
            for (idx i = 0; i < nd_; ++i) {
                double s = lv.b[i];
                for (idx k = 0; k < i; ++k) s -= dense[(size_t)i * nd_ + k] * y[k];
                y[i] = s / dense[(size_t)i * nd_ + i];
            }
            for (idx i = nd_ - 1; i >= 0; --i) {
                double s = y[i];
                for (idx k = i + 1; k < nd_; ++k) s -= dense[(size_t)k * nd_ + i] * lv.x[k];
                lv.x[i] = s / dense[(size_t)i * nd_ + i];
            }
            return;
        }
        std::fill(lv.x.begin(), lv.x.end(), 0.0);
        jacobi(lv, nu);
        spmv(lv.A, lv.x.data(), lv.r.data());
#pragma omp parallel for schedule(static)
        for (idx i = 0; i < n; ++i) lv.r[i] = lv.b[i] - lv.r[i];
        Level& nx = L[l + 1];
#pragma omp parallel for schedule(static)
        for (idx I = 0; I < lv.nc; ++I) {
            double s = 0;
            for (idx m = lv.mem_start[I]; m < lv.mem_start[I + 1]; ++m) s += lv.r[lv.mem[m]];
            nx.b[I] = s;
        }
        cycle(l + 1);
#pragma omp parallel for schedule(static)
        for (idx i = 0; i < n; ++i) lv.x[i] += over * nx.x[lv.agg[i]];
        jacobi(lv, nu);
    }
};

}  // namespace cfd
