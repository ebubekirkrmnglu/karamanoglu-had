// Incompressible finite-volume solver (collocated, unstructured, SIMPLE / SIMPLEC, Rhie-Chow); 2-D or 3-D.
// Laminar part: C++ port of cfd/solver/incompressible.py (same algorithm, same residual definitions).
// Turbulence: Spalart-Allmaras one-equation model (see sa_step(); equations documented in docs/TECHNICAL.md).
#pragma once
#include "linalg.hpp"
#include "settings.hpp"
#include "walldist.hpp"
#include <algorithm>
#include <deque>
#include <map>

namespace cfd {

struct IterRecord {
    int iteration = 0;
    double r_cont = 0, r_vel[3] = {0, 0, 0};
    double elapsed = 0, mass_imbalance = 0;
    std::vector<double> flows;       // per patch
    bool converged = false;
    int amg_iters = 0;
    double r_nt = 0;                 // Spalart-Allmaras residual
    double r_k = 0, r_e = 0;         // k and epsilon/omega residuals
    bool has_forces = false;
    double CL = 0, CD = 0, CM = 0, CLp = 0, CLv = 0, CDp = 0, CDv = 0;
};

// Spalart-Allmaras constants (NASA Turbulence Modeling Resource, "SA" standard version without ft2 = "SA-noft2")
namespace sa {
constexpr double cb1 = 0.1355, cb2 = 0.622, sigma = 2.0 / 3.0, kappa = 0.41, cw2 = 0.3, cw3 = 2.0, cv1 = 7.1;
constexpr double cv2 = 0.7, cv3 = 0.9;                     // S-tilde limiter (TMR, note 1(c))
constexpr double cw1 = cb1 / (kappa * kappa) + (1.0 + cb2) / sigma;
inline double fv1(double chi) { double c3 = chi * chi * chi; return c3 / (c3 + cv1 * cv1 * cv1); }
}  // namespace sa

class Incompressible {
public:
    Incompressible(const Mesh& mesh, const Settings& s) : M(mesh), S(s), nd(s.nd), C(mesh.C), F(mesh.F) {
        if (M.nd != S.nd) throw Error("mesh and case dimension differ");
        setup_geometry();
        setup_bcs();
        init_fields();
    }

    int iteration = 0;
    std::vector<double> u[3], p, Fl;
    std::vector<double> nt, mut, wd;          // SA: nuTilde [m2/s], eddy viscosity mu_t [Pa s], wall distance [m] (cells)
    std::vector<double> tk, te;               // two-equation models: k [m2/s2], epsilon [m2/s3] or omega [1/s] (cells)
    IterRecord last_forces;

    bool has_outlet() const { return has_outlet_; }
    bool has_force_walls() const { return has_force_walls_; }

    // one SIMPLE iteration
    IterRecord step() {
        using std::max; using std::min;
        const double rho = S.rho, mu = S.mu, au = S.alpha_u, ap = S.alpha_p;
        ++iteration;
        IterRecord rec;
        rec.iteration = iteration;
        for (int k = 0; k < nd; ++k) uold[k] = u[k];
        grad_p();
        for (int k = 0; k < nd; ++k) grad(u[k].data(), ubcur_comp(k), gU[k].data());
        const bool turb = S.turbulent();
        const double* mt = mut.data();
        const double* mtb = mutb.data();

        // ---- momentum matrix (k-independent); effective viscosity mu + mu_t (mu_t = 0 for laminar flow)
        const idx* cfS = M.cfStart.data(); const idx* cfF = M.cfFace.data(); const int8_t* cfG = M.cfSign.data();
        const idx* rp = M.pat->rp.data();
#pragma omp parallel for schedule(static)
        for (idx c = 0; c < C; ++c) {
            double diag = 0, dsym = 0;
            for (idx k = cfS[c]; k < cfS[c + 1]; ++k) {
                idx f = cfF[k];
                if (M.nei[f] >= 0) {
                    double Fout = cfG[k] * Fl[f];
                    double muf = turb ? mu + w[f] * mt[M.own[f]] + (1 - w[f]) * mt[M.nei[f]] : mu;
                    double D = muf * gam[f];
                    diag += max(Fout, 0.0) + D;
                    Amom.v[M.cfPos[k]] = -(max(-Fout, 0.0) + D);
                } else {
                    int b = M.bmap[f];
                    double mub = mu + mtb[b];
                    if (bkind[b] == B_OUTLET) diag += max(Fl[f], 0.0);
                    else {
                        diag += mub * gam[f];
                        if (bkind[b] == B_SYMMETRY) dsym += mub * gam[f];   // implicit part is cancelled by the explicit term: keep it out of D
                    }
                }
            }
            a0[c] = diag;
            asym[c] = dsym;
            Amom.v[rp[c]] = diag / au;
        }
        double denom = 0;
#pragma omp parallel for reduction(+ : denom) schedule(static)
        for (idx c = 0; c < C; ++c) denom += std::fabs(Amom.v[rp[c]]);
        denom *= u_ref;

        // ---- explicit part of the turbulent stress  div(mu_t (grad u)^T): per face and component (zero for laminar flow,
        //      where div(mu (grad u)^T) = mu grad(div u) = 0 for constant mu)
        if (turb) {
#pragma omp parallel for schedule(static)
            for (idx f = 0; f < F; ++f) {
                idx o = M.own[f];
                double mf, gf[3][3];                          // gf[j][k] = d u_j / d x_k at the face
                if (M.nei[f] >= 0) {
                    idx n = M.nei[f];
                    double ww = w[f];
                    mf = ww * mt[o] + (1 - ww) * mt[n];
                    for (int j = 0; j < nd; ++j) for (int d = 0; d < 3; ++d) gf[j][d] = ww * gU[j][3 * (size_t)o + d] + (1 - ww) * gU[j][3 * (size_t)n + d];
                } else {
                    mf = mtb[M.bmap[f]];
                    for (int j = 0; j < nd; ++j) for (int d = 0; d < 3; ++d) gf[j][d] = gU[j][3 * (size_t)o + d];
                }
                const double* Sf = &M.Sf[3 * (size_t)f];
                for (int k = 0; k < nd; ++k) {
                    double s = 0;
                    for (int j = 0; j < nd; ++j) s += gf[j][k] * Sf[j];
                    trn[3 * (size_t)f + k] = mf * s;
                }
            }
        }

        // ---- momentum right-hand sides, residuals, solve
        const bool limited = S.convection == "limited_linear_upwind";
        for (int k = 0; k < nd; ++k) {
            const double* phi = u[k].data();
            const double* gk = gU[k].data();
            if (limited) venkat_limiter(phi, ubcur_comp(k), gk, lim.data());
#pragma omp parallel for schedule(static)
            for (idx f = 0; f < F; ++f) {
                if (M.nei[f] < 0) continue;
                idx o = M.own[f], n = M.nei[f];
                double ww = w[f];
                double gf[3];
                for (int d = 0; d < 3; ++d) gf[d] = ww * gk[3 * o + d] + (1 - ww) * gk[3 * n + d];
                double muf = turb ? mu + ww * mt[o] + (1 - ww) * mt[n] : mu;
                nonorth[f] = muf * dot3(gf, &Tv[3 * f]);
                double cr = 0;
                if (S.convection != "upwind") {
                    bool up = Fl[f] >= 0;
                    idx U = up ? o : n;
                    if (S.convection == "linear_upwind" || limited) {
                        double rv[3];
                        for (int d = 0; d < 3; ++d) rv[d] = M.fc[3 * f + d] - M.cc[3 * U + d];
                        cr = dot3(&gk[3 * U], rv);
                        if (limited) cr *= lim[U];
                    } else {
                        double ga[3];
                        for (int d = 0; d < 3; ++d) ga[d] = gk[3 * o + d] + gk[3 * n + d];
                        cr = ww * phi[o] + (1 - ww) * phi[n] + 0.5 * dot3(ga, &sv[3 * f]) - phi[U];
                    }
                }
                corr[f] = cr;
            }
            double res = 0;
#pragma omp parallel for reduction(+ : res) schedule(static)
            for (idx c = 0; c < C; ++c) {
                double r = -gp[3 * (size_t)c + k] * M.V[c];
                for (idx kk = cfS[c]; kk < cfS[c + 1]; ++kk) {
                    idx f = cfF[kk];
                    if (M.nei[f] >= 0) {
                        r += cfG[kk] * nonorth[f] - cfG[kk] * Fl[f] * corr[f];
                    } else {
                        int b = M.bmap[f];
                        if (bkind[b] == B_OUTLET) r -= min(Fl[f], 0.0) * phi[c];
                        else {
                            r += (mu + mtb[b]) * gam[f] * ubcur[3 * (size_t)b + k];
                            if (bkind[b] == B_INLET) r -= Fl[f] * ubcur[3 * (size_t)b + k];
                        }
                    }
                    if (turb) r += cfG[kk] * trn[3 * (size_t)f + k];
                }
                r += ((1 - au) / au) * a0[c] * phi[c];
                rhs[k][c] = r;
                double ax = 0;
                for (idx e = rp[c]; e < rp[c + 1]; ++e) ax += Amom.v[e] * phi[M.pat->ci[e]];
                res += std::fabs(r - ax);
            }
            rec.r_vel[k] = res / denom;
            if (!std::isfinite(rec.r_vel[k]))
                throw Error("Divergence detected (non-finite residual). Reduce relaxation factors or use first-order upwind.");
        }
        for (int k = 0; k < nd; ++k) bicgstab(Amom, rhs[k].data(), u[k].data(), S.tol_mom, 200);
        update_ub();

        // ---- pressure correction
        std::vector<double>& Dc = Dcell;     // pressure-correction coefficient (SIMPLE: V/aP, SIMPLEC: V/(aP - sum|anb|))
        std::vector<double>& Dr = Drc;       // Rhie-Chow coefficient: always V/aP, so the converged solution is coupling-independent
#pragma omp parallel for schedule(static)
        for (idx c = 0; c < C; ++c) Dr[c] = M.V[c] / (Amom.v[rp[c]] - asym[c] / au);
        if (S.coupling == "simplec") {
#pragma omp parallel for schedule(static)
            for (idx c = 0; c < C; ++c) {
                double rs = 0;
                for (idx e = rp[c]; e < rp[c + 1]; ++e) rs += Amom.v[e];
                Dc[c] = M.V[c] / max(rs - asym[c] / au, 1e-300);
            }
        } else {
#pragma omp parallel for schedule(static)
            for (idx c = 0; c < C; ++c) Dc[c] = M.V[c] / (Amom.v[rp[c]] - asym[c] / au);
        }
#pragma omp parallel for schedule(static)
        for (idx f = 0; f < F; ++f) {
            idx o = M.own[f];
            if (M.nei[f] >= 0) {
                idx n = M.nei[f];
                double ww = w[f];
                double Dbar = ww * Dc[o] + (1 - ww) * Dc[n];
                double DbarRC = ww * Dr[o] + (1 - ww) * Dr[n];
                double gpf[3];
                for (int d = 0; d < 3; ++d) gpf[d] = ww * gp[3 * (size_t)o + d] + (1 - ww) * gp[3 * (size_t)n + d];
                double uS = 0, uoS = 0;
                for (int k = 0; k < nd; ++k) {
                    double ga[3];
                    for (int d = 0; d < 3; ++d) ga[d] = gU[k][3 * (size_t)o + d] + gU[k][3 * (size_t)n + d];
                    double skew = 0.5 * dot3(ga, &sv[3 * f]);
                    double uf = ww * u[k][o] + (1 - ww) * u[k][n] + skew;
                    double ufo = ww * uold[k][o] + (1 - ww) * uold[k][n] + skew;
                    uS += uf * M.Sf[3 * (size_t)f + k];
                    uoS += ufo * M.Sf[3 * (size_t)f + k];
                }
                double cf = rho * Dbar * gam[f];
                cfp[f] = cf;
                Fs[f] = rho * uS - rho * DbarRC * gam[f] * ((p[n] - p[o]) - dot3(gpf, &dv[3 * (size_t)f])) + (1 - au) * (Fl[f] - rho * uoS);
            } else {
                int b = M.bmap[f];
                double flux = 0;
                if (bkind[b] == B_INLET) { for (int k = 0; k < nd; ++k) flux += ubcur[3 * (size_t)b + k] * M.Sf[3 * (size_t)f + k]; flux *= rho; }
                else if (bkind[b] == B_OUTLET) { for (int k = 0; k < nd; ++k) flux += u[k][o] * M.Sf[3 * (size_t)f + k]; flux *= rho; }
                Fs[f] = flux;
                cfp[f] = 0;
            }
        }
        double cont = 0;
#pragma omp parallel for reduction(+ : cont) schedule(static)
        for (idx c = 0; c < C; ++c) {
            double im = 0;
            for (idx k = cfS[c]; k < cfS[c + 1]; ++k) im += cfG[k] * Fs[cfF[k]];
            bp[c] = -im;
            cont += std::fabs(im);
        }
        cont_hist.push_back(cont);
        double scale = 0;
        for (size_t i = 0; i < std::min<size_t>(5, cont_hist.size()); ++i) scale = max(scale, cont_hist[i]);
        rec.r_cont = scale > 0 ? cont / scale : 0.0;

        // pressure matrix
        const bool pin = !has_outlet_;
#pragma omp parallel for schedule(static)
        for (idx c = 0; c < C; ++c) {
            double diag = 0;
            for (idx k = cfS[c]; k < cfS[c + 1]; ++k) {
                idx f = cfF[k];
                if (M.nei[f] >= 0) {
                    double cf = cfp[f];
                    diag += cf;
                    idx nb = (cfG[k] > 0) ? M.nei[f] : M.own[f];
                    Pm.v[M.cfPos[k]] = (pin && (nb == 0 || c == 0)) ? 0.0 : -cf;
                } else if (bkind[M.bmap[f]] == B_OUTLET) {
                    diag += rho * Dc[c] * gam[f];
                }
            }
            if (pin && c == 0) { diag = 1.0; bp[0] = 0.0; }
            Pm.v[rp[c]] = diag;
        }
        if (!amg_ready) { amg.setup(Pm); amg_ready = true; } else amg.refresh(Pm.v);
        std::fill(pc.begin(), pc.end(), 0.0);
        rec.amg_iters = amg.pcg(bp.data(), pc.data(), S.tol_p, 200);

        // corrections
#pragma omp parallel for schedule(static)
        for (idx f = 0; f < F; ++f) {
            idx o = M.own[f];
            if (M.nei[f] >= 0) Fl[f] = Fs[f] - cfp[f] * (pc[M.nei[f]] - pc[o]);
            else if (bkind[M.bmap[f]] == B_OUTLET) Fl[f] = Fs[f] + rho * Dc[o] * gam[f] * pc[o];
            else Fl[f] = Fs[f];
        }
        for (size_t b = 0; b < M.bfaces.size(); ++b)
            pcb[b] = (bkind[b] == B_OUTLET) ? 0.0 : pc[M.own[M.bfaces[b]]];
        grad(pc.data(), pcb.data(), gpc.data());
#pragma omp parallel for schedule(static)
        for (idx c = 0; c < C; ++c) {
            for (int k = 0; k < nd; ++k) u[k][c] -= Dc[c] * gpc[3 * (size_t)c + k];
            p[c] += ap * pc[c];
        }
        update_ub();

        // ---- divergence guard (velocity far above every boundary velocity)
        {
            double umx = 0;
            bool fin = true;
            idx cmx = 0;
            for (idx c = 0; c < C; ++c) {
                double s2 = 0;
                for (int k = 0; k < nd; ++k) s2 += u[k][c] * u[k][c];
                if (!std::isfinite(s2)) { fin = false; cmx = c; break; }
                if (s2 > umx) { umx = s2; cmx = c; }
            }
            if (!fin || std::sqrt(umx) > 1e3 * u_ref) {
                char where[160];
                std::snprintf(where, sizeof(where), " Largest velocity in cell %ld at (%.4g, %.4g, %.4g), mu_t/mu there = %.3g.", (long)cmx,
                              M.cc[3 * (size_t)cmx], M.cc[3 * (size_t)cmx + 1], M.cc[3 * (size_t)cmx + 2], turb ? mut[cmx] / S.mu : 0.0);
                throw Error("Divergence detected: velocity exceeded 1000 x the largest boundary velocity (iteration " + std::to_string(iteration) +
                            ")." + where + " Use First Order Upwind, lower the under-relaxation factors (momentum 0.5, pressure 0.2), initialise "
                            "from the inlet/farfield and check the boundary conditions and the mesh quality report.");
            }
        }

        // ---- turbulence
        if (turb) turbulence_step(rec);

        // ---- bookkeeping
        rec.flows.assign(S.patches.size(), 0.0);
        for (size_t b = 0; b < M.bfaces.size(); ++b) {
            int pid = M.fpatch[M.bfaces[b]];
            if (pid >= 0 && pid < (int)rec.flows.size()) rec.flows[pid] += Fl[M.bfaces[b]];
        }
        double imb = 0;
#pragma omp parallel for reduction(+ : imb) schedule(static)
        for (idx c = 0; c < C; ++c) {
            double im = 0;
            for (idx k = cfS[c]; k < cfS[c + 1]; ++k) im += cfG[k] * Fl[cfF[k]];
            imb += std::fabs(im);
        }
        rec.mass_imbalance = imb;
        bool finite = std::isfinite(imb) && std::isfinite(rec.r_cont);
        for (double fv : rec.flows) finite = finite && std::isfinite(fv);
        if (!finite || rec.r_cont > 1e8 || imb > 1e30)
            throw Error("Divergence detected (non-finite or exploding mass imbalance). Reduce relaxation factors, use upwind, or check "
                        "boundary conditions / Reynolds number (steady laminar flow does not exist at high Re).");
        if (turb && !(std::isfinite(rec.r_nt) && std::isfinite(rec.r_k) && std::isfinite(rec.r_e)))
            throw Error("Divergence detected in the turbulence equations (non-finite residual).");
        bool conv = rec.r_cont <= S.target("continuity");
        for (int k = 0; k < nd; ++k) conv = conv && rec.r_vel[k] <= S.target(vel_name(k));
        if (S.sa()) conv = conv && rec.r_nt <= S.target("nuTilde");
        if (S.keps() || S.komega()) conv = conv && rec.r_k <= S.target("k") && rec.r_e <= S.target(S.keps() ? "epsilon" : "omega");
        const bool fmon = has_force_walls_ && S.force_conv_tol > 0;
        if (has_force_walls_ && ((S.force_every > 0 && iteration % S.force_every == 0) || conv || fmon)) {
            compute_forces(last_forces);
            last_forces.has_forces = true;
        }
        if (fmon) {
            // residuals alone can fall below their targets while the lift is still drifting (slow global circulation
            // adjustment): stop only when CL and CD have also been steady over the last force_conv_window iterations
            hist_cl_.push_back(last_forces.CL);
            hist_cd_.push_back(last_forces.CD);
            const size_t W = (size_t)std::max(10, S.force_conv_window);
            if (hist_cl_.size() > W) { hist_cl_.pop_front(); hist_cd_.pop_front(); }
            auto steady = [&](const std::deque<double>& h, double floor) {
                if (h.size() < W) return false;
                auto mm = std::minmax_element(h.begin(), h.end());
                return (*mm.second - *mm.first) <= S.force_conv_tol * std::max(std::fabs(h.back()), floor);
            };
            forces_steady_ = steady(hist_cl_, 0.1) && steady(hist_cd_, 0.01);
            conv = conv && forces_steady_;
        }
        rec.converged = conv;
        if (last_forces.has_forces) {
            rec.has_forces = true;
            rec.CL = last_forces.CL; rec.CD = last_forces.CD; rec.CM = last_forces.CM;
            rec.CLp = last_forces.CLp; rec.CLv = last_forces.CLv; rec.CDp = last_forces.CDp; rec.CDv = last_forces.CDv;
        }
        return rec;
    }

    static const char* vel_name(int k) { static const char* n[3] = {"x-velocity", "y-velocity", "z-velocity"}; return n[k]; }

    // gauge pressure shifted to zero mean when no outlet fixes the level
    std::vector<double> pressure_output() const {
        std::vector<double> q = p;
        if (!has_outlet_) {
            double s = 0, vs = 0;
            for (idx c = 0; c < C; ++c) { s += p[c] * M.V[c]; vs += M.V[c]; }
            for (auto& x : q) x -= s / vs;
        }
        return q;
    }

    void save_restart(const std::string& path) const {
        FILE* f = std::fopen(path.c_str(), "wb");
        if (!f) return;
        // h[4]: 1 = nuTilde, 2 = k + eps/omega follow; +8 = the (under-relaxed) mu_t field follows, so that a restart continues exactly
        // +16 = the continuity-residual normalisation (max of the first 5 iterations of the ORIGINAL run) follows, so the scaled
        //       continuity residual goes on from where it was instead of jumping back to 1 after a restart
        int32_t h[5] = {C, F, iteration, nd, (S.sa() ? 1 : ((S.keps() || S.komega()) ? 2 : 0)) + (S.turbulent() ? 8 : 0) + 16};
        std::fwrite(h, sizeof(h), 1, f);
        for (int k = 0; k < nd; ++k) std::fwrite(u[k].data(), sizeof(double), C, f);
        std::fwrite(p.data(), sizeof(double), C, f);
        std::fwrite(Fl.data(), sizeof(double), F, f);
        if (S.sa()) std::fwrite(nt.data(), sizeof(double), C, f);
        if ((h[4] & 7) == 2) { std::fwrite(tk.data(), sizeof(double), C, f); std::fwrite(te.data(), sizeof(double), C, f); }
        if (h[4] & 8) std::fwrite(mut.data(), sizeof(double), C, f);
        double cscale = 0;
        for (size_t i = 0; i < std::min<size_t>(5, cont_hist.size()); ++i) cscale = std::max(cscale, cont_hist[i]);
        std::fwrite(&cscale, sizeof(double), 1, f);
        std::fclose(f);
    }
    void load_restart(const std::string& path) {
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) throw Error("cannot open restart file " + path);
        int32_t h[5];
        if (std::fread(h, sizeof(h), 1, f) != 1 || h[0] != C || h[1] != F || h[3] != nd) { std::fclose(f); throw Error("restart file does not match this mesh"); }
        iteration = h[2];
        bool ok = true;
        for (int k = 0; k < nd; ++k) ok &= std::fread(u[k].data(), sizeof(double), C, f) == (size_t)C;
        ok &= std::fread(p.data(), sizeof(double), C, f) == (size_t)C;
        ok &= std::fread(Fl.data(), sizeof(double), F, f) == (size_t)F;
        // a restart from another model keeps the freestream turbulence of this model (velocity and pressure are reused)
        const int tf = h[4] & 7;
        bool same = (tf == 1 && S.sa()) || (tf == 2 && (S.keps() || S.komega()));
        std::vector<double> tmp(C);
        if (tf == 1) { ok &= std::fread(tmp.data(), sizeof(double), C, f) == (size_t)C; if (S.sa()) nt = tmp; }
        if (tf == 2) {
            ok &= std::fread(tmp.data(), sizeof(double), C, f) == (size_t)C; if (same) tk = tmp;
            ok &= std::fread(tmp.data(), sizeof(double), C, f) == (size_t)C; if (same) te = tmp;
        }
        bool have_mut = (h[4] & 8) && std::fread(tmp.data(), sizeof(double), C, f) == (size_t)C;
        double cscale = 0;
        if ((h[4] & 16) && std::fread(&cscale, sizeof(double), 1, f) == 1 && cscale > 0) {
            cont_hist.clear();
            cont_hist.push_back(cscale);           // keep the original normalisation of the continuity residual
        }
        std::fclose(f);
        if (!ok) throw Error("restart file truncated");
        update_ub();
        if (S.turbulent()) {
            update_mut_turb(true);
            if (have_mut && same) {        // same model family: continue with the stored relaxed mu_t
                mut = tmp;
                for (size_t b = 0; b < M.bfaces.size(); ++b)
                    if (bkind[b] != B_WALL && bkind[b] != B_INLET) mutb[b] = mut[M.own[M.bfaces[b]]];
            }
        }
    }

    size_t memory_bytes() const {
        size_t b = 0;
        auto add = [&](const auto& v) { b += v.capacity() * sizeof(v[0]); };
        add(M.own); add(M.nei); add(M.fpatch); add(M.fc); add(M.Sf); add(M.cc); add(M.V); add(M.cfFace); add(M.cfSign);
        add(M.cfStart); add(M.cfPos); add(M.pat->ci); add(M.pat->rp); add(M.bmap); add(M.bfaces);
        add(gam); add(w); add(sv); add(dv); add(Tv); add(p); add(Fl); add(Fs); add(cfp); add(nonorth); add(corr); add(pf); add(gp);
        add(gpc); add(gtmp); add(Dcell); add(Drc); add(a0); add(asym); add(bp); add(pc); add(Amom.v); add(Pm.v);
        for (int k = 0; k < 3; ++k) { add(u[k]); add(uold[k]); add(gU[k]); add(rhs[k]); }
        add(nt); add(tk); add(te); add(mut); add(wd); add(ntb_); add(mutb); add(trn); add(Asc.v); add(bsc); add(nt_in_b); add(k_in_b); add(e_in_b);
        add(tcorr); add(tlim); add(tGc); add(tSu); add(tSp); add(tg1); add(tg2); add(tb1_); add(tb2_); add(tpenW); add(ewt_lam); add(ewt_e); add(f1_);
        return b;
    }

    // ------------------------------------------------------------------ turbulence models
#include "turbulence_impl.inc"

    // ------------------------------------------------------------------ gradient limiter
    // Venkatakrishnan (1995) cell limiter for the linear-upwind reconstruction phi_f = phi_U + lim_U grad(phi)_U . (x_f - x_U):
    // keeps the reconstructed face values (nearly) inside the min/max of the cell and its face neighbours (incl. boundary
    // values). Smooth function (no limiter chattering). eps^2 = (K (max phi - min phi))^2 with K = 0.05 (the
    // "Venkatakrishnan-Wang" scaling): independent of the cell size, so the thin boundary-layer cells are not limited where
    // the solution is smooth (a volume-based eps limited them almost everywhere -> first-order accuracy, too much drag).
    void venkat_limiter(const double* phi, const double* phib, const double* g, double* L) const {
        double lo = 1e300, hi = -1e300;
        for (idx c = 0; c < C; ++c) { lo = std::min(lo, phi[c]); hi = std::max(hi, phi[c]); }
        const double range = std::max(hi - lo, 1e-300);
        const double K = 0.05;
#pragma omp parallel for schedule(static)
        for (idx c = 0; c < C; ++c) {
            double pmin = phi[c], pmax = phi[c];
            for (idx k = M.cfStart[c]; k < M.cfStart[c + 1]; ++k) {
                idx f = M.cfFace[k];
                double v = M.nei[f] >= 0 ? phi[M.cfSign[k] > 0 ? M.nei[f] : M.own[f]] : phib[M.bmap[f]];
                pmin = std::min(pmin, v); pmax = std::max(pmax, v);
            }
            double e2 = (K * range) * (K * range);
            double psi = 1.0;
            for (idx k = M.cfStart[c]; k < M.cfStart[c + 1]; ++k) {
                idx f = M.cfFace[k];
                double r[3];
                for (int d = 0; d < 3; ++d) r[d] = M.fc[3 * (size_t)f + d] - M.cc[3 * (size_t)c + d];
                double dm = dot3(&g[3 * (size_t)c], r);
                if (std::fabs(dm) < 1e-300) continue;
                double dp = dm > 0 ? pmax - phi[c] : pmin - phi[c];
                double num = (dp * dp + e2) * dm + 2 * dm * dm * dp;
                double den = dm * (dp * dp + 2 * dm * dm + dm * dp + e2);
                psi = std::min(psi, den != 0 ? num / den : 1.0);
            }
            L[c] = std::max(0.0, std::min(1.0, psi));
        }
    }

    // ------------------------------------------------------------------ forces on the walls (pressure + viscous, separately)
    // Pressure on the wall face: p_P + grad(p)_P . (x_f - x_P) (gauge). Wall shear: mu (u_P - u_wall)_t / d_n with d_n the
    // wall-normal distance of the cell centre (mu_t = 0 at the wall: nuTilde = 0 there). Force on the body = sum(p S + tau |S|),
    // S pointing out of the fluid domain (into the body).
    void compute_forces(IterRecord& out) {
        grad_p();
        double Fp[3] = {0, 0, 0}, Fv[3] = {0, 0, 0}, Mo = 0;
        for (size_t b = 0; b < M.bfaces.size(); ++b) {
            if (!force_face[b]) continue;
            double pw, tau[3], dn, x[3];
            wall_face(b, pw, tau, dn);
            idx f = M.bfaces[b];
            const double* Sf = &M.Sf[3 * (size_t)f];
            double a = std::sqrt(dot3(Sf, Sf));
            double dF[3];
            for (int k = 0; k < 3; ++k) { Fp[k] += pw * Sf[k]; Fv[k] += tau[k] * a; dF[k] = pw * Sf[k] + tau[k] * a; x[k] = M.fc[3 * (size_t)f + k] - S.ref_m[k]; }
            double m[3] = {x[1] * dF[2] - x[2] * dF[1], x[2] * dF[0] - x[0] * dF[2], x[0] * dF[1] - x[1] * dF[0]};
            Mo += dot3(m, S.moment_axis);
        }
        double q = 0.5 * S.ref_rho * S.ref_U * S.ref_U;
        double qa = q * S.ref_A;
        out.CLp = dot3(Fp, S.lift_dir) / qa; out.CLv = dot3(Fv, S.lift_dir) / qa;
        out.CDp = dot3(Fp, S.drag_dir) / qa; out.CDv = dot3(Fv, S.drag_dir) / qa;
        out.CL = out.CLp + out.CLv; out.CD = out.CDp + out.CDv;
        out.CM = Mo / (qa * S.ref_L);
    }

    // wall pressure, shear stress vector (on the body, flow direction) and wall-normal distance of the owner centre
    void wall_face(size_t b, double& pw, double* tau, double& dn) const {
        idx f = M.bfaces[b], o = M.own[f];
        const double* Sf = &M.Sf[3 * (size_t)f];
        double a = std::sqrt(dot3(Sf, Sf));
        double nrm[3] = {Sf[0] / a, Sf[1] / a, Sf[2] / a};
        double r[3];
        for (int k = 0; k < 3; ++k) r[k] = M.fc[3 * (size_t)f + k] - M.cc[3 * (size_t)o + k];
        pw = p[o] + dot3(&gp[3 * (size_t)o], r);
        dn = std::max(dot3(r, nrm), 1e-300);
        double du[3] = {0, 0, 0};
        for (int k = 0; k < nd; ++k) du[k] = u[k][o] - ubfix[3 * b + k];
        double un = dot3(du, nrm);
        for (int k = 0; k < 3; ++k) tau[k] = S.mu * (du[k] - un * nrm[k]) / dn;
    }

    // CSV with one row per no-slip wall face (all walls; column 'force' marks the faces used for the coefficients)
    void write_surface(const std::string& path) {
        grad_p();
        FILE* f = std::fopen(path.c_str(), "w");
        if (!f) throw Error("cannot write " + path);
        std::fprintf(f, "patch,force,x,y,z,Sx,Sy,Sz,p_gauge,tau_x,tau_y,tau_z,dn,yplus\n");
        for (size_t b = 0; b < M.bfaces.size(); ++b) {
            if (bkind[b] != B_WALL) continue;
            idx fc = M.bfaces[b];
            int pid = M.fpatch[fc];
            double pw, tau[3], dn;
            wall_face(b, pw, tau, dn);
            double tm = std::sqrt(dot3(tau, tau));
            double yp = S.rho * std::sqrt(tm / S.rho) * dn / S.mu;
            const double* x = &M.fc[3 * (size_t)fc];
            const double* Sf = &M.Sf[3 * (size_t)fc];
            std::fprintf(f, "%d,%d,%.12e,%.12e,%.12e,%.12e,%.12e,%.12e,%.12e,%.12e,%.12e,%.12e,%.12e,%.12e\n", pid, (int)force_face[b], x[0], x[1], x[2],
                         Sf[0], Sf[1], Sf[2], pw, tau[0], tau[1], tau[2], dn, yp);
        }
        std::fclose(f);
    }

public:
    std::vector<double> f1_;
    std::deque<double> hist_cl_, hist_cd_;                      // force convergence monitor
    bool forces_steady_ = false;                                   // SST blending function F1 (exported for inspection)
private:
    const Mesh& M;
    Settings S;
    int nd;
    idx C, F;
    std::vector<double> gam, w, sv, dv, Tv, Fs, cfp, nonorth, corr, pf, gp, gpc, gtmp, Dcell, Drc, a0, asym, bp, pc, pcb;
    std::vector<double> uold[3], gU[3], rhs[3];
    std::vector<int8_t> bkind;
    std::vector<double> ubfix, ubcur;
    std::vector<double> pbfix, ubcur_k;
    Mat Amom, Pm;
    AMG amg;
    bool amg_ready = false, has_outlet_ = false;
    double u_ref = 1e-30;
    std::vector<double> cont_hist;
    // turbulence / forces
    std::vector<double> mutb, trn;                              // boundary mu_t, explicit turbulent-stress term per face
    std::vector<double> nt_in_b, k_in_b, e_in_b;                // inflow nuTilde, k, epsilon/omega per boundary face
    std::vector<double> ntb_, tb1_, tb2_, bsc, tcorr, tlim, tGc, tSu, tSp, tg1, tg2, tpenW, ewt_lam, ewt_e, tcorr2_;
    ScalarBC bc1_, bc2_;
    Mat Asc;
    bool has_force_walls_ = false;
    std::vector<char> force_face;                              // per boundary face: part of the force integration
    std::vector<double> lim;                                   // gradient limiter (limited_linear_upwind)
    double lref_ = 1.0;                                        // domain length scale for the limiter's eps

    const double* ubcur_comp(int k) {                // boundary values of component k (contiguous copy)
        size_t nb = M.bfaces.size();
        ubcur_k.resize(nb);
        for (size_t b = 0; b < nb; ++b) ubcur_k[b] = ubcur[3 * b + k];
        return ubcur_k.data();
    }

    void setup_geometry() {
        gam.assign(F, 0); w.assign(F, 0.5); sv.assign(3 * (size_t)F, 0); dv.assign(3 * (size_t)F, 0); Tv.assign(3 * (size_t)F, 0);
        std::atomic<long> bad{0};
#pragma omp parallel for schedule(static)
        for (idx f = 0; f < F; ++f) {
            idx o = M.own[f];
            double d[3];
            for (int k = 0; k < 3; ++k) d[k] = (M.nei[f] >= 0 ? M.cc[3 * (size_t)M.nei[f] + k] : M.fc[3 * (size_t)f + k]) - M.cc[3 * (size_t)o + k];
            const double* Sf = &M.Sf[3 * (size_t)f];
            double Sd = dot3(Sf, d);
            if (Sd <= 0) { ++bad; continue; }
            gam[f] = dot3(Sf, Sf) / Sd;
            for (int k = 0; k < 3; ++k) { dv[3 * (size_t)f + k] = d[k]; Tv[3 * (size_t)f + k] = Sf[k] - gam[f] * d[k]; }
            if (M.nei[f] >= 0) {
                double fo[3];
                for (int k = 0; k < 3; ++k) fo[k] = M.fc[3 * (size_t)f + k] - M.cc[3 * (size_t)o + k];
                double t = dot3(Sf, fo) / Sd;
                w[f] = std::min(1.0, std::max(0.0, 1.0 - t));
                for (int k = 0; k < 3; ++k) sv[3 * (size_t)f + k] = M.fc[3 * (size_t)f + k] - (M.cc[3 * (size_t)o + k] + t * d[k]);
            }
        }
        if (bad > 0) throw Error("Mesh has faces with Sf.d <= 0 (extremely non-orthogonal or inverted cells); run the mesh quality check.");
    }

    void setup_bcs() {
        size_t nb = M.bfaces.size();
        bkind.assign(nb, B_WALL); ubfix.assign(3 * nb, 0); ubcur.assign(3 * nb, 0); pbfix.assign(nb, 0);
        nt_in_b.assign(nb, 0); k_in_b.assign(nb, 0); e_in_b.assign(nb, 0); force_face.assign(nb, 0);
        bool any_flag = false;
        for (const auto& ps : S.patches) any_flag = any_flag || ps.force;
        double umax = 0;
        for (size_t b = 0; b < nb; ++b) {
            idx f = M.bfaces[b];
            int pid = M.fpatch[f];
            if (pid < 0 || pid >= (int)S.patches.size()) throw Error("boundary face without a boundary condition");
            const PatchSpec& ps = S.patches[pid];
            int kind = ps.kind;
            const double* Sf = &M.Sf[3 * (size_t)f];
            if (kind == B_FARFIELD)                     // fixed classification by the sign of u_inf . n (never switches during the run)
                kind = (ps.a[0] * Sf[0] + ps.a[1] * Sf[1] + ps.a[2] * Sf[2] < 0) ? B_INLET : B_OUTLET;
            bkind[b] = static_cast<int8_t>(kind);
            double sn = std::sqrt(dot3(Sf, Sf));
            for (int k = 0; k < 3; ++k) {
                double v = ps.a[k];
                if (ps.kind == B_INLET && ps.mode == 1) v = -ps.a[0] * Sf[k] / sn;   // normal, into the domain
                ubfix[3 * b + k] = (kind == B_WALL || kind == B_INLET) ? v : 0.0;
            }
            if (kind == B_OUTLET) { pbfix[b] = ps.p; has_outlet_ = true; }
            turbulence_bc_values(b, ps);                 // used on inflow faces and for outlet backflow
            if (kind == B_WALL && (any_flag ? ps.force : true)) { force_face[b] = 1; has_force_walls_ = true; }
            umax = std::max(umax, std::sqrt(dot3(&ubfix[3 * b], &ubfix[3 * b])));
        }
        u_ref = std::max(umax, 1e-30);
        if (umax <= 1e-30) throw Error("All boundary velocities are zero: nothing drives the flow.");
        ubcur = ubfix;
    }

    void init_fields() {
        for (int k = 0; k < 3; ++k) { u[k].assign(C, k < nd ? S.init_u[k] : 0.0); uold[k].assign(C, 0); gU[k].assign(3 * (size_t)C, 0); rhs[k].assign(C, 0); }
        p.assign(C, S.init_p); Fl.assign(F, 0); Fs.assign(F, 0); cfp.assign(F, 0); nonorth.assign(F, 0); corr.assign(F, 0); pf.assign(F, 0);
        gp.assign(3 * (size_t)C, 0); gpc.assign(3 * (size_t)C, 0); gtmp.assign(3 * (size_t)C, 0);
        Dcell.assign(C, 0); Drc.assign(C, 0); a0.assign(C, 0); asym.assign(C, 0); bp.assign(C, 0); pc.assign(C, 0); pcb.assign(M.bfaces.size(), 0);
        Amom.P = M.pat; Amom.v.assign(M.pat->nnz(), 0.0);
        Pm.P = M.pat; Pm.v.assign(M.pat->nnz(), 0.0);
        const size_t nb = M.bfaces.size();
        if (S.convection == "limited_linear_upwind") {
            lim.assign(C, 1.0);
            double vt = 0;
            for (idx c = 0; c < C; ++c) vt += M.V[c];
            lref_ = nd == 2 ? std::sqrt(vt) : std::cbrt(vt);
        }
        mut.assign(C, 0.0); mutb.assign(nb, 0.0);
        if (S.turbulent()) turbulence_init();
        // initial face fluxes
        for (idx f = 0; f < F; ++f) {
            double flux = 0;
            if (M.nei[f] >= 0) {
                idx o = M.own[f], n = M.nei[f];
                for (int k = 0; k < nd; ++k) flux += (w[f] * u[k][o] + (1 - w[f]) * u[k][n]) * M.Sf[3 * (size_t)f + k];
                Fl[f] = S.rho * flux;
            } else {
                int b = M.bmap[f];
                if (bkind[b] == B_INLET) { for (int k = 0; k < nd; ++k) flux += ubfix[3 * (size_t)b + k] * M.Sf[3 * (size_t)f + k]; Fl[f] = S.rho * flux; }
                else if (bkind[b] == B_OUTLET) {      // flux of the initial field (v0.4 used 0: first-iteration blow-up at high Re)
                    for (int k = 0; k < nd; ++k) flux += u[k][M.own[f]] * M.Sf[3 * (size_t)f + k];
                    Fl[f] = S.rho * flux;
                } else Fl[f] = 0;
            }
        }
        update_ub();
    }

    void update_ub() {
        const size_t nb = M.bfaces.size();
        for (size_t b = 0; b < nb; ++b) {
            idx f = M.bfaces[b], o = M.own[f];
            double uP[3] = {u[0][o], u[1][o], u[2][o]};
            if (bkind[b] == B_OUTLET) { for (int k = 0; k < 3; ++k) ubcur[3 * b + k] = uP[k]; }
            else if (bkind[b] == B_SYMMETRY) {
                const double* Sf = &M.Sf[3 * (size_t)f];
                double sn = std::sqrt(dot3(Sf, Sf));
                double nrm[3] = {Sf[0] / sn, Sf[1] / sn, Sf[2] / sn};
                double un = dot3(uP, nrm);
                for (int k = 0; k < 3; ++k) ubcur[3 * b + k] = uP[k] - un * nrm[k];
            } else for (int k = 0; k < 3; ++k) ubcur[3 * b + k] = ubfix[3 * b + k];
        }
    }

    // Green-Gauss gradient; g0 = previous gradient for the skewness correction
    void grad_raw(const double* phi, const double* phib, const double* g0, double* g) {
#pragma omp parallel for schedule(static)
        for (idx f = 0; f < F; ++f) {
            if (M.nei[f] >= 0) {
                idx o = M.own[f], n = M.nei[f];
                double v = w[f] * phi[o] + (1 - w[f]) * phi[n];
                if (g0) {
                    double ga[3];
                    for (int d = 0; d < 3; ++d) ga[d] = g0[3 * (size_t)o + d] + g0[3 * (size_t)n + d];
                    v += 0.5 * dot3(ga, &sv[3 * (size_t)f]);
                }
                pf[f] = v;
            } else pf[f] = phib[M.bmap[f]];
        }
#pragma omp parallel for schedule(static)
        for (idx c = 0; c < C; ++c) {
            double a[3] = {0, 0, 0};
            for (idx k = M.cfStart[c]; k < M.cfStart[c + 1]; ++k) {
                idx f = M.cfFace[k];
                double v = M.cfSign[k] * pf[f];
                for (int d = 0; d < 3; ++d) a[d] += v * M.Sf[3 * (size_t)f + d];
            }
            for (int d = 0; d < 3; ++d) g[3 * (size_t)c + d] = a[d] / M.V[c];
        }
    }
    void grad(const double* phi, const double* phib, double* g) {
        grad_raw(phi, phib, nullptr, gtmp.data());
        grad_raw(phi, phib, gtmp.data(), g);
    }
    void grad_p() {
        const size_t nb = M.bfaces.size();
        std::vector<double> pb(nb);
        for (size_t b = 0; b < nb; ++b) pb[b] = (bkind[b] == B_OUTLET) ? pbfix[b] : p[M.own[M.bfaces[b]]];
        grad(p.data(), pb.data(), gp.data());
        for (size_t b = 0; b < nb; ++b) {
            idx f = M.bfaces[b], o = M.own[f];
            pb[b] = (bkind[b] == B_OUTLET) ? pbfix[b] : p[o] + dot3(&gp[3 * (size_t)o], &dv[3 * (size_t)f]);
        }
        grad(p.data(), pb.data(), gp.data());
    }
};

}  // namespace cfd
