// ============================================================================================================================
// Turbulence models (included INSIDE class Incompressible; uses its mesh/geometry arrays, gradients and linear solvers).
//
// All transport equations are solved with one generic, implicit, under-relaxed finite-volume scalar solver
// (assemble_solve_scalar):
//   div(F phi) - phi div(F) = div(Gamma grad phi) + Su - Sp phi            (multiplied by rho; steady)
//   convection : first-order upwind (implicit) or second-order upwind (limited linear upwind, deferred correction with the
//                Venkatakrishnan-Wang limiter: the scheme Fluent calls "Second Order Upwind" for scalars)
//   diffusion  : central, Gamma interpolated linearly to faces, explicit non-orthogonal correction
//   sources    : Su >= 0 explicit, Sp >= 0 implicit (diagonal) - keeps the matrix an M-matrix (positivity)
//   boundaries : Dirichlet (value at the face) or zero gradient; inflow faces carry the Dirichlet value, outflow backflow
//                carries the patch's inflow value
// Model equations (incompressible, no buoyancy: P_b = Y_M = S_k = S_eps = 0):
//   SA        : NASA TMR "SA-noft2" (see sa_sources)
//   k-epsilon : standard (Launder-Spalding), RNG (Yakhot et al.), realizable (Shih et al. 1995) - cfd-online.com Wiki forms,
//               with Enhanced Wall Treatment (two-layer: Wolfshtein one-equation model in the viscous region, Re_y < 200,
//               blended with lambda = 0.5 [1 + tanh((Re_y - 200)/A)], as described in the ANSYS Fluent theory guide)
//   k-omega   : Wilcox (1988) (cfd-online.com Wiki "Wilcox's k-omega model")
//   SST       : Menter SST-2003 (NASA TMR "SST-2003": strain-based mu_t, production limiter 10 beta* rho omega k in both
//               equations, CD_kw floor 1e-10)
// ============================================================================================================================

struct ScalarBC {                    // per boundary face
    std::vector<char> dir;           // 1 = Dirichlet value 'val' at the face, 0 = zero gradient
    std::vector<double> val;         // Dirichlet value
    std::vector<double> inflow;      // value carried by backflow through zero-gradient faces (outlets)
    std::vector<double> gamb;        // diffusion coefficient at Dirichlet faces
};

// boundary face values used for gradients: Dirichlet value or owner value
void scalar_bvals(const std::vector<double>& phi, const ScalarBC& bc, std::vector<double>& phib) const {
    const size_t nb = M.bfaces.size();
    phib.resize(nb);
    for (size_t b = 0; b < nb; ++b) phib[b] = bc.dir[b] ? bc.val[b] : phi[M.own[M.bfaces[b]]];
}

// Assemble and solve one scalar equation; returns the scaled residual sum|b - A phi| / (sum|aP| phi_ref).
// Gc: cell diffusion coefficient; Su, Sp: per unit volume; penW/penV (optional): per-cell penalty that pulls phi towards penV
// (used to impose the two-layer epsilon in the viscous sublayer).
double assemble_solve_scalar(std::vector<double>& phi, const ScalarBC& bc, const std::vector<double>& phib, const std::vector<double>& gphi,
                             const std::vector<double>& Gc, const std::vector<double>& Su, const std::vector<double>& Sp, double alpha,
                             double ref_min, double floor, const std::vector<double>* penW = nullptr, const std::vector<double>* penV = nullptr) {
    using std::max; using std::min;
    const idx* cfS = M.cfStart.data(); const idx* cfF = M.cfFace.data(); const int8_t* cfG = M.cfSign.data();
    const idx* rp = M.pat->rp.data();
    const bool second = S.convection_turb == "limited_linear_upwind";
    if (second) {
        tlim.resize(C);
        venkat_limiter(phi.data(), phib.data(), gphi.data(), tlim.data());
        // face corrections phi_f(HO) - phi_U, upwind cell U
#pragma omp parallel for schedule(static)
        for (idx f = 0; f < F; ++f) {
            tcorr[f] = 0.0;
            if (M.nei[f] < 0) continue;
            idx U = Fl[f] >= 0 ? M.own[f] : M.nei[f];
            double rv[3];
            for (int d = 0; d < 3; ++d) rv[d] = M.fc[3 * (size_t)f + d] - M.cc[3 * (size_t)U + d];
            tcorr[f] = tlim[U] * dot3(&gphi[3 * (size_t)U], rv);
        }
    }
    double ref = ref_min;
    for (idx c = 0; c < C; ++c) ref = max(ref, std::fabs(phi[c]));
    for (size_t b = 0; b < M.bfaces.size(); ++b) ref = max(ref, max(std::fabs(bc.inflow[b]), bc.dir[b] ? std::fabs(bc.val[b]) : 0.0));
    double sumdiag = 0;
#pragma omp parallel for reduction(+ : sumdiag) schedule(static)
    for (idx c = 0; c < C; ++c) {
        double diag = 0, bb = 0;
        for (idx k = cfS[c]; k < cfS[c + 1]; ++k) {
            idx f = cfF[k];
            if (M.nei[f] >= 0) {
                idx o = M.own[f], n = M.nei[f];
                double ww = w[f];
                double Fout = cfG[k] * Fl[f];
                double G = ww * Gc[o] + (1 - ww) * Gc[n];
                double D = G * gam[f];
                // bounded convection (OpenFOAM "bounded Gauss"): div(F phi) - phi_P div(F). With an upwind face value this gives
                // a_P = sum a_N exactly even while the mass fluxes are not yet conservative (early iterations), so the matrix stays an
                // M-matrix and k, epsilon, omega cannot undershoot; at convergence div(F) = 0 and the equation is unchanged.
                // (Without it epsilon dropped to the floor in single freestream cells and standard k-eps diverged on NACA 0012.)
                diag += max(-Fout, 0.0) + D;
                Asc.v[M.cfPos[k]] = -(max(-Fout, 0.0) + D);
                double gf[3];
                for (int d = 0; d < 3; ++d) gf[d] = ww * gphi[3 * (size_t)o + d] + (1 - ww) * gphi[3 * (size_t)n + d];
                // explicit non-orthogonal diffusion correction, LIMITED to half of the orthogonal flux (OpenFOAM "limited 0.5"):
                // omega varies by ~1e8 across the first cells (wall value 60 nu/(beta1 dn^2)), so on curved / skewed near-wall
                // cells (airfoil, trailing edge) the unlimited correction produced huge spurious sources and sinks of omega
                double corr = G * dot3(gf, &Tv[3 * (size_t)f]);
                double orth = 0.5 * D * std::fabs(phi[n] - phi[o]);
                bb += cfG[k] * max(-orth, min(orth, corr));
                if (second) bb -= cfG[k] * Fl[f] * tcorr[f];
            } else {
                int b = M.bmap[f];
                if (bc.dir[b]) { diag += bc.gamb[b] * gam[f]; bb += bc.gamb[b] * gam[f] * bc.val[b]; }
                if (Fl[f] < 0) { diag -= Fl[f]; bb -= Fl[f] * (bc.dir[b] ? bc.val[b] : bc.inflow[b]); }   // inflow; outflow: 0 (bounded)
            }
        }
        double V = M.V[c];
        bb += Su[c] * V;
        diag += Sp[c] * V;
        // positivity: a net negative explicit part is moved to the diagonal (Patankar), identical equation at convergence
        if (bb < 0) { diag += -bb / max(phi[c], floor); bb = 0; }
        if (penW && (*penW)[c] > 0) { double W = (*penW)[c] * diag; diag += W; bb += W * (*penV)[c]; }
        double a0n = diag;
        diag /= alpha;
        bb += (1 - alpha) / alpha * a0n * phi[c];
        Asc.v[rp[c]] = diag;
        bsc[c] = bb;
        sumdiag += std::fabs(diag);
    }
    double res = 0;
#pragma omp parallel for reduction(+ : res) schedule(static)
    for (idx c = 0; c < C; ++c) {
        double ax = 0;
        for (idx e = rp[c]; e < rp[c + 1]; ++e) ax += Asc.v[e] * phi[M.pat->ci[e]];
        res += std::fabs(bsc[c] - ax);
    }
    // k, epsilon and omega span many decades (1e-12 ... 1e-2 in one field): a loose relative tolerance leaves noise far larger than the
    // small values in the freestream / sublayer, so the two-equation models are solved tightly
    const bool two = S.keps() || S.komega();
    tcorr2_.resize(C);
    if (two) {
        // k, epsilon, omega span up to ~20 decades in one field (epsilon ~1e2 in the first wall cells, ~1e-9 in the freestream).
        // A residual-norm tolerance is then dominated by the largest rows and leaves the small values unresolved: epsilon could
        // come out negative in single freestream cells (clipped to the floor -> mu_t/mu ~ 1e10 -> divergence of standard k-eps on
        // NACA 0012). The system is therefore solved for psi = phi / s with s = |phi_old| and every row divided by A_ii s_i, so the
        // tolerance controls the RELATIVE change in every cell.
        const idx* ci = M.pat->ci.data();
#pragma omp parallel for schedule(static)
        for (idx c = 0; c < C; ++c) tcorr2_[c] = max(std::fabs(phi[c]), floor);
#pragma omp parallel for schedule(static)
        for (idx c = 0; c < C; ++c) {
            double r = 1.0 / (Asc.v[rp[c]] * tcorr2_[c]);
            for (idx e = rp[c]; e < rp[c + 1]; ++e) Asc.v[e] *= tcorr2_[ci[e]] * r;
            bsc[c] *= r;
            phi[c] /= tcorr2_[c];
        }
        bicgstab(Asc, bsc.data(), phi.data(), 1e-10, 1000);
#pragma omp parallel for schedule(static)
        for (idx c = 0; c < C; ++c) phi[c] *= tcorr2_[c];
    } else bicgstab(Asc, bsc.data(), phi.data(), S.tol_nt, 200);
#pragma omp parallel for schedule(static)
    for (idx c = 0; c < C; ++c) if (!(phi[c] >= floor)) phi[c] = floor;      // positivity (also catches NaN)
    return res / max(sumdiag * ref, 1e-300);
}

// velocity-gradient invariants of cell c: S = sqrt(2 Sij Sij), Om = sqrt(2 Wij Wij), and (realizable) W-invariant / U*
void vel_invariants(idx c, double& Smag, double& Om, double* Wr = nullptr, double* Ustar_over = nullptr) const {
    double g[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
    for (int i = 0; i < nd; ++i) for (int j = 0; j < 3; ++j) g[i][j] = gU[i][3 * (size_t)c + j];
    double Sij[3][3], s2 = 0, w2 = 0;
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) {
        Sij[i][j] = 0.5 * (g[i][j] + g[j][i]);
        double Wij = 0.5 * (g[i][j] - g[j][i]);
        s2 += Sij[i][j] * Sij[i][j];
        w2 += Wij * Wij;
    }
    Smag = std::sqrt(2 * s2);
    Om = std::sqrt(2 * w2);
    if (Wr) {
        double t = 0;                                             // Sij Sjk Ski
        for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) for (int k = 0; k < 3; ++k) t += Sij[i][j] * Sij[j][k] * Sij[k][i];
        double St = std::sqrt(s2);
        *Wr = St > 1e-300 ? t / (St * St * St) : 0.0;
        *Ustar_over = std::sqrt(s2 + w2);                         // U* (stationary frame: Omega~ = Omega)
    }
}

// ---------------------------------------------------------------------------------------------------------------- set-up
double tfloor_k() const { return 1e-14 * u_ref * u_ref; }
double tfloor_e() const { return S.keps() ? 1e-14 * u_ref * u_ref * u_ref / lref_ : 1e-14 * u_ref / lref_; }

void turbulence_init() {
    const size_t nb = M.bfaces.size();
    const double nu = S.mu / S.rho;
    // wall distance (all models: SA, SST and k-omega wall values, two-layer Re_y)
    std::vector<idx> wf;
    for (size_t b = 0; b < nb; ++b) if (bkind[b] == B_WALL) wf.push_back(M.bfaces[b]);
    wd = WallDistance::compute(M, wf);
    double vt = 0;
    for (idx c = 0; c < C; ++c) vt += M.V[c];
    lref_ = nd == 2 ? std::sqrt(vt) : std::cbrt(vt);
    Asc.P = M.pat; Asc.v.assign(M.pat->nnz(), 0.0);
    bsc.assign(C, 0); tcorr.assign(F, 0); trn.assign(3 * (size_t)F, 0);
    tGc.assign(C, 0); tSu.assign(C, 0); tSp.assign(C, 0); tg1.assign(3 * (size_t)C, 0); tg2.assign(3 * (size_t)C, 0);
    // initial values: explicit init_turb, else the area-weighted mean of the inflow-face values, else defaults
    double sums[4] = {0, 0, 0, 0}, wsum = 0;
    for (size_t b = 0; b < nb; ++b) if (bkind[b] == B_INLET) {
        double a = std::sqrt(dot3(&M.Sf[3 * (size_t)M.bfaces[b]], &M.Sf[3 * (size_t)M.bfaces[b]]));
        sums[0] += a * nt_in_b[b]; sums[1] += a * k_in_b[b]; sums[2] += a * e_in_b[b]; wsum += a;
    }
    double i_nt = wsum > 0 ? sums[0] / wsum : S.nt_init_ratio * nu;
    double i_k = wsum > 0 ? sums[1] / wsum : 1.5 * std::pow(0.01 * u_ref, 2);
    double i_e = wsum > 0 ? sums[2] / wsum : 0.0;
    if (S.init_t[0] >= 0) i_nt = S.init_t[0];
    if (S.init_t[1] >= 0) i_k = S.init_t[1];
    if (S.keps() && S.init_t[2] >= 0) i_e = S.init_t[2];
    if (S.komega() && S.init_t[3] >= 0) i_e = S.init_t[3];
    if (S.sa()) { nt.assign(C, i_nt); ntb_.assign(nb, 0); }
    if (S.keps() || S.komega()) {
        if (!(i_e > 0)) throw Error("two-equation model: no inflow / initial value for " + std::string(S.keps() ? "epsilon" : "omega"));
        tk.assign(C, std::max(i_k, tfloor_k()));
        te.assign(C, std::max(i_e, tfloor_e()));
        ewt_lam.assign(C, 1.0); ewt_e.assign(C, 0.0); f1_.assign(C, 1.0);
    }
    update_mut_turb(true);
}

// per-face inflow values from the patch specification (absolute values from patchturbv, else SA legacy ratio)
void turbulence_bc_values(size_t b, const PatchSpec& ps) {
    const double nu = S.mu / S.rho;
    nt_in_b[b] = ps.t_nt >= 0 ? ps.t_nt : ps.nt_ratio * nu;
    k_in_b[b] = ps.t_k >= 0 ? ps.t_k : 0.0;
    e_in_b[b] = S.komega() ? (ps.t_omega >= 0 ? ps.t_omega : 0.0) : (ps.t_eps >= 0 ? ps.t_eps : 0.0);
}

// ---------------------------------------------------------------------------------------------------------------- mu_t
// eddy viscosity per model (cells) and its boundary values (0 at walls, from inflow values on inlets, owner value elsewhere);
// under-relaxed with alpha_mut ("Turbulent Viscosity" factor in Fluent)
void update_mut_turb(bool first = false) {
    using std::max;
    const double rho = S.rho, mu = S.mu, nu = mu / rho;
    const double am = first ? 1.0 : S.alpha_mut;
    const std::string& m = S.turbulence;
#pragma omp parallel for schedule(static)
    for (idx c = 0; c < C; ++c) {
        double mt = 0;
        if (S.sa()) { double v = max(nt[c], 0.0); mt = rho * v * sa::fv1(v / nu); }
        else {
            double k = tk[c], e = te[c], Sm = 0, Om = 0;
            if (S.keps()) {
                double cmu = 0.09;
                if (m == "rng_k_epsilon") cmu = 0.0845;
                if (m == "realizable_k_epsilon") {
                    double Wr = 0, Us = 0;
                    vel_invariants(c, Sm, Om, &Wr, &Us);
                    double phi = std::acos(std::max(-1.0, std::min(1.0, std::sqrt(6.0) * Wr))) / 3.0;
                    double As = std::sqrt(6.0) * std::cos(phi);
                    cmu = 1.0 / (4.04 + As * k * Us / e);
                }
                double mt_ke = rho * cmu * k * k / e;
                // Enhanced wall treatment: two-layer viscosity in the viscous-affected region, blended with lambda
                double lam = ewt_lam[c];
                if (lam < 1.0) {
                    const double clstar = 0.41 * std::pow(0.09, -0.75), Amu = 70.0;
                    double y = wd[c], Rey = rho * y * std::sqrt(k) / mu;
                    double lmu = y * clstar * (1.0 - std::exp(-Rey / Amu));
                    double mt2 = rho * 0.09 * lmu * std::sqrt(k);
                    mt = lam * mt_ke + (1 - lam) * mt2;
                } else mt = mt_ke;
            } else if (m == "k_omega") {
                mt = rho * k / e;
            } else {                                                 // SST-2003: strain-based limiter
                vel_invariants(c, Sm, Om);
                double d = wd[c];
                double arg2 = max(2 * std::sqrt(k) / (0.09 * e * d), 500 * nu / (d * d * e));
                double F2 = std::tanh(arg2 * arg2);
                mt = rho * 0.31 * k / max(0.31 * e, Sm * F2);
            }
        }
        if (!std::isfinite(mt) || mt < 0) mt = 0;
        mut[c] = first ? mt : am * mt + (1 - am) * mut[c];
    }
    for (size_t b = 0; b < M.bfaces.size(); ++b) {
        idx o = M.own[M.bfaces[b]];
        if (bkind[b] == B_WALL) mutb[b] = 0.0;
        else if (bkind[b] == B_INLET) {
            if (S.sa()) mutb[b] = rho * nt_in_b[b] * sa::fv1(nt_in_b[b] / nu);
            else if (S.keps()) mutb[b] = e_in_b[b] > 0 ? rho * (m == "rng_k_epsilon" ? 0.0845 : 0.09) * k_in_b[b] * k_in_b[b] / e_in_b[b] : 0.0;
            else mutb[b] = e_in_b[b] > 0 ? rho * k_in_b[b] / e_in_b[b] : 0.0;
        } else mutb[b] = mut[o];
    }
}

// ---------------------------------------------------------------------------------------------------------------- step
// one segregated update of the turbulence equations (after the pressure correction); fills the residuals in rec
void turbulence_step(IterRecord& rec) {
    for (int k = 0; k < nd; ++k) grad(u[k].data(), ubcur_comp(k), gU[k].data());
    if (S.sa()) rec.r_nt = sa_step2();
    else if (S.keps()) keps_step(rec);
    else komega_step(rec);
    update_mut_turb();
}

// ---- Spalart-Allmaras (SA-noft2, NASA TMR) on the generic solver
double sa_step2() {
    using std::max; using std::min;
    const double rho = S.rho, mu = S.mu, nu = mu / rho;
    const size_t nb = M.bfaces.size();
    ScalarBC& bc = bc1_;
    bc.dir.assign(nb, 0); bc.val.assign(nb, 0); bc.inflow = nt_in_b; bc.gamb.assign(nb, 0);
    for (size_t b = 0; b < nb; ++b) {
        if (bkind[b] == B_WALL) { bc.dir[b] = 1; bc.val[b] = 0.0; bc.gamb[b] = mu / sa::sigma; }
        else if (bkind[b] == B_INLET) { bc.dir[b] = 1; bc.val[b] = nt_in_b[b]; bc.gamb[b] = (mu + rho * nt_in_b[b]) / sa::sigma; }
    }
    scalar_bvals(nt, bc, ntb_);
    grad(nt.data(), ntb_.data(), tg1.data());
    const double c6 = std::pow(sa::cw3, 6);
#pragma omp parallel for schedule(static)
    for (idx c = 0; c < C; ++c) {
        double Sm, Om;
        vel_invariants(c, Sm, Om);
        double v = max(nt[c], 0.0), d = wd[c];
        tGc[c] = (mu + rho * v) / sa::sigma;
        double chi = v / nu, f1 = sa::fv1(chi), f2 = 1.0 - chi / (1.0 + chi * f1);
        double kd2 = sa::kappa * sa::kappa * d * d;
        double Sb = v * f2 / kd2;
        double St = (Sb >= -sa::cv2 * Om) ? Om + Sb : Om + Om * (sa::cv2 * sa::cv2 * Om + sa::cv3 * Sb) / ((sa::cv3 - 2 * sa::cv2) * Om - Sb);
        St = max(St, 1e-16);
        double r = min(v / (St * kd2), 10.0);
        double g = r + sa::cw2 * (std::pow(r, 6) - r);
        double fw = g * std::pow((1 + c6) / (std::pow(g, 6) + c6), 1.0 / 6.0);
        double gn2 = dot3(&tg1[3 * (size_t)c], &tg1[3 * (size_t)c]);
        tSu[c] = rho * (sa::cb1 * St * v + sa::cb2 / sa::sigma * gn2);
        tSp[c] = rho * sa::cw1 * fw * v / (d * d);
    }
    return assemble_solve_scalar(nt, bc, ntb_, tg1, tGc, tSu, tSp, S.alpha_nt, nu, 0.0);
}

// ---- k-epsilon family with Enhanced Wall Treatment
void keps_step(IterRecord& rec) {
    using std::max; using std::min;
    const double rho = S.rho, mu = S.mu, nu = mu / rho;
    const size_t nb = M.bfaces.size();
    const std::string& m = S.turbulence;
    const bool rng = m == "rng_k_epsilon", real = m == "realizable_k_epsilon";
    const double sk = rng ? 0.7194 : 1.0, se = rng ? 0.7194 : (real ? 1.2 : 1.3);
    const double C1e = rng ? 1.42 : 1.44, C2e = rng ? 1.68 : (real ? 1.9 : 1.92), cmuR = rng ? 0.0845 : 0.09;
    // two-layer quantities (Re_y = rho y sqrt(k)/mu; Re_y* = 200; blending width A from dRe_y = 10 % of Re_y*)
    const double clstar = 0.41 * std::pow(0.09, -0.75), Aeps = 2 * clstar, Ablend = 20.0 / std::atanh(0.98);
#pragma omp parallel for schedule(static)
    for (idx c = 0; c < C; ++c) {
        double y = wd[c], k = tk[c];
        double Rey = rho * y * std::sqrt(k) / mu;
        ewt_lam[c] = std::isfinite(y) && y < 1e29 ? 0.5 * (1.0 + std::tanh((Rey - 200.0) / Ablend)) : 1.0;
        double leps = y * clstar * (1.0 - std::exp(-Rey / Aeps));
        ewt_e[c] = leps > 0 ? std::pow(k, 1.5) / leps : te[c];
        // Re_y < 200 also occurs far from walls where the freestream turbulence has decayed (tiny k); there the two-layer epsilon
        // is orders of magnitude below the transported one and would create an artificial discontinuity at Re_y = 200. Such cells
        // are treated as fully turbulent (in the true sublayer the two-layer epsilon ~ 2 nu k / y^2 is large, so this never fires there).
        if (ewt_lam[c] < 1.0 && ewt_e[c] < 1e-3 * te[c]) ewt_lam[c] = 1.0;
    }
    // --- k equation: div((mu + mu_t/sk) grad k) + P_k - rho eps; wall: zero gradient (enhanced wall treatment)
    ScalarBC& bk = bc1_;
    bk.dir.assign(nb, 0); bk.val.assign(nb, 0); bk.inflow = k_in_b; bk.gamb.assign(nb, 0);
    for (size_t b = 0; b < nb; ++b) if (bkind[b] == B_INLET) { bk.dir[b] = 1; bk.val[b] = k_in_b[b]; bk.gamb[b] = mu + mutb[b] / sk; }
    scalar_bvals(tk, bk, tb1_);
    grad(tk.data(), tb1_.data(), tg1.data());
#pragma omp parallel for schedule(static)
    for (idx c = 0; c < C; ++c) {
        double Sm, Om;
        vel_invariants(c, Sm, Om);
        tGc[c] = mu + mut[c] / sk;
        // P_k = mu_t S^2 with the production limiter P_k <= 10 rho eps (Fluent "Production Limiter", Menter 1994): inactive in
        // equilibrium boundary layers (P/eps ~ 1); prevents the stagnation-point k build-up of standard / RNG k-eps and the
        // early-iteration blow-up from a uniform initial field (standard and RNG diverged at iteration 12 on NACA 0012 without it)
        tSu[c] = std::min(mut[c] * Sm * Sm, 10.0 * rho * te[c]);
        tSp[c] = rho * te[c] / tk[c];                                 // rho eps = (rho eps/k) k  (implicit)
    }
    rec.r_k = assemble_solve_scalar(tk, bk, tb1_, tg1, tGc, tSu, tSp, S.alpha_k, tfloor_k(), tfloor_k());
    // --- epsilon equation; viscous sublayer: eps pulled to the two-layer value k^1.5 / l_eps (penalty weight (1 - lambda)/lambda)
    ScalarBC& be = bc2_;
    be.dir.assign(nb, 0); be.val.assign(nb, 0); be.inflow = e_in_b; be.gamb.assign(nb, 0);
    for (size_t b = 0; b < nb; ++b) if (bkind[b] == B_INLET) { be.dir[b] = 1; be.val[b] = e_in_b[b]; be.gamb[b] = mu + mutb[b] / se; }
    scalar_bvals(te, be, tb2_);
    grad(te.data(), tb2_.data(), tg2.data());
    tpenW.assign(C, 0.0);
#pragma omp parallel for schedule(static)
    for (idx c = 0; c < C; ++c) {
        double Sm, Om;
        vel_invariants(c, Sm, Om);
        double k = tk[c], e = te[c];
        tGc[c] = mu + mut[c] / se;
        if (real) {                                                   // Shih et al.: rho C1 S eps - rho C2 eps^2 / (k + sqrt(nu eps))
            double eta = Sm * k / e;
            double C1 = max(0.43, eta / (eta + 5.0));
            tSu[c] = rho * C1 * Sm * e;
            tSp[c] = rho * C2e * e / (k + std::sqrt(nu * e));
        } else {
            double Pk = std::min(mut[c] * Sm * Sm, 10.0 * rho * e);
            double C2 = C2e;
            if (rng) {                                                // C2* = C2 + Cmu eta^3 (1 - eta/eta0)/(1 + beta eta^3)
                double eta = Sm * k / e, e3 = eta * eta * eta;
                C2 = C2e + cmuR * e3 * (1.0 - eta / 4.38) / (1.0 + 0.012 * e3);
            }
            tSu[c] = C1e * e / k * Pk;
            if (C2 >= 0) tSp[c] = C2 * rho * e / k;
            else { tSp[c] = 0.0; tSu[c] += -C2 * rho * e * e / k; }
        }
        double lam = ewt_lam[c];
        if (lam < 0.999) tpenW[c] = (1.0 - lam) / max(lam, 1e-3);
    }
    rec.r_e = assemble_solve_scalar(te, be, tb2_, tg2, tGc, tSu, tSp, S.alpha_e, tfloor_e(), tfloor_e(), &tpenW, &ewt_e);
    // (no separate post-solve overwrite: the penalty already makes eps = lambda eps_transport + (1 - lambda) eps_2layer in the limit
    //  lambda -> 0 / 1, and an overwrite after the solve would change the converged solution every iteration - a residual plateau)
}

// ---- k-omega (Wilcox 1988) and SST-2003
void komega_step(IterRecord& rec) {
    using std::max; using std::min;
    const double rho = S.rho, mu = S.mu, nu = mu / rho;
    const size_t nb = M.bfaces.size();
    const bool sst = S.turbulence == "sst_k_omega";
    const double bstar = 0.09;
    // SST blending F1 (uses grad k, grad omega at the current iterate)
    ScalarBC& bk = bc1_;
    ScalarBC& bw = bc2_;
    bk.dir.assign(nb, 0); bk.val.assign(nb, 0); bk.inflow = k_in_b; bk.gamb.assign(nb, 0);
    bw.dir.assign(nb, 0); bw.val.assign(nb, 0); bw.inflow = e_in_b; bw.gamb.assign(nb, 0);
    const double beta_w = sst ? 0.075 : 3.0 / 40.0;
    for (size_t b = 0; b < nb; ++b) {
        if (bkind[b] == B_WALL) {
            idx f = M.bfaces[b], o = M.own[f];
            const double* Sf = &M.Sf[3 * (size_t)f];
            double a = std::sqrt(dot3(Sf, Sf)), r[3];
            for (int d = 0; d < 3; ++d) r[d] = M.fc[3 * (size_t)f + d] - M.cc[3 * (size_t)o + d];
            double dn = max(dot3(r, Sf) / a, 1e-300);
            bk.dir[b] = 1; bk.val[b] = 0.0;
            bw.dir[b] = 1; bw.val[b] = 10.0 * 6.0 * nu / (beta_w * dn * dn);      // Menter: omega_wall = 10 * 6 nu / (beta1 d1^2)
        } else if (bkind[b] == B_INLET) {
            bk.dir[b] = 1; bk.val[b] = k_in_b[b];
            bw.dir[b] = 1; bw.val[b] = e_in_b[b];
        }
    }
    scalar_bvals(tk, bk, tb1_);
    scalar_bvals(te, bw, tb2_);
    grad(tk.data(), tb1_.data(), tg1.data());
    grad(te.data(), tb2_.data(), tg2.data());
    if (sst) {
#pragma omp parallel for schedule(static)
        for (idx c = 0; c < C; ++c) {
            double k = tk[c], w = te[c], d = wd[c];
            double kw = dot3(&tg1[3 * (size_t)c], &tg2[3 * (size_t)c]);
            double CD = max(2 * rho * 0.856 / w * kw, 1e-10);
            double arg1 = min(max(std::sqrt(k) / (bstar * w * d), 500 * nu / (d * d * w)), 4 * rho * 0.856 * k / (CD * d * d));
            f1_[c] = std::isfinite(arg1) ? std::tanh(std::pow(arg1, 4)) : 1.0;
        }
    }
    auto blend = [&](idx c, double a1, double a2) { return sst ? f1_[c] * a1 + (1 - f1_[c]) * a2 : a1; };
    // --- k equation
    for (size_t b = 0; b < nb; ++b) if (bk.dir[b]) bk.gamb[b] = mu + (sst ? 0.85 : 0.5) * mutb[b];
#pragma omp parallel for schedule(static)
    for (idx c = 0; c < C; ++c) {
        double Sm, Om;
        vel_invariants(c, Sm, Om);
        double sigk = sst ? blend(c, 0.85, 1.0) : 0.5;
        tGc[c] = mu + sigk * mut[c];
        double Pk = mut[c] * Sm * Sm;
        Pk = min(Pk, 10 * bstar * rho * te[c] * tk[c]);            // production limiter (SST-2003; also applied to Wilcox k-omega,
                                                                    // as Fluent's default "Production Limiter", to survive the first
                                                                    // iterations from a uniform field)
        tSu[c] = Pk;
        tSp[c] = bstar * rho * te[c];
    }
    rec.r_k = assemble_solve_scalar(tk, bk, tb1_, tg1, tGc, tSu, tSp, S.alpha_k, tfloor_k(), tfloor_k());
    // --- omega equation
    for (size_t b = 0; b < nb; ++b) if (bw.dir[b]) bw.gamb[b] = mu + (sst ? 0.5 : 0.5) * mutb[b];
#pragma omp parallel for schedule(static)
    for (idx c = 0; c < C; ++c) {
        double Sm, Om;
        vel_invariants(c, Sm, Om);
        double k = tk[c], w = te[c];
        if (sst) {
            double sigw = blend(c, 0.5, 0.856), beta = blend(c, 0.075, 0.0828), gam_ = blend(c, 5.0 / 9.0, 0.44);
            tGc[c] = mu + sigw * mut[c];
            // Menter et al. (2003), TMR "SST-2003": omega production = gamma rho S^2 (= gamma P/nu_t with the UNLIMITED
            // P); the 10 beta* rho omega k limiter acts on the k equation only. (Using the limited P here starves omega
            // where the limiter is active -- stagnation / transition regions -- and drives mu_t to unphysical values.)
            double prod = gam_ * rho * Sm * Sm;
            double cd = 2 * (1 - f1_[c]) * rho * 0.856 / w * dot3(&tg1[3 * (size_t)c], &tg2[3 * (size_t)c]);
            tSu[c] = prod + max(cd, 0.0);
            tSp[c] = beta * rho * w + (cd < 0 ? -cd / w : 0.0);
        } else {                                                      // Wilcox 1988: alpha omega/k P_k = alpha rho S^2 (mu_t = rho k/omega)
            tGc[c] = mu + 0.5 * mut[c];
            tSu[c] = 5.0 / 9.0 * rho * Sm * Sm;                      // alpha (omega/k) P_k with mu_t = rho k/omega
            tSp[c] = 3.0 / 40.0 * rho * w;
        }
    }
    rec.r_e = assemble_solve_scalar(te, bw, tb2_, tg2, tGc, tSu, tSp, S.alpha_e, tfloor_e(), tfloor_e());
}
