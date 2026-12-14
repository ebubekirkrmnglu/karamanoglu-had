// Case settings parsed from the plain-text file written by cfd/solver/export.py
#pragma once
#include "common.hpp"
#include <fstream>
#include <map>
#include <sstream>

namespace cfd {

// B_FARFIELD is resolved per face at set-up: faces with u_inf.n < 0 become B_INLET (u = u_inf), the others B_OUTLET (p = p_inf).
enum BKind { B_WALL = 0, B_INLET = 1, B_OUTLET = 2, B_SYMMETRY = 3, B_FARFIELD = 4 };

struct PatchSpec {
    int id = 0;
    std::string name;
    int kind = B_WALL;
    int mode = 0;                 // inlet: 0 = fixed vector (a), 1 = normal to the boundary with magnitude a[0]
    double a[3] = {0, 0, 0};      // wall/inlet velocity
    double p = 0;                 // outlet / farfield gauge pressure
    double nt_ratio = 3.0;        // Spalart-Allmaras: nuTilde/nu on inflow (legacy 'patchturb' line; NASA TMR: 3)
    // absolute inflow turbulence values (inlet, farfield inflow, outlet backflow), from 'patchturbv'; < 0 = not given
    double t_nt = -1, t_k = -1, t_eps = -1, t_omega = -1;
    bool force = false;           // include this (wall) patch in the force integration
};

struct Settings {
    int nd = 2;
    double rho = 1.0, mu = 1.0e-3;
    std::string coupling = "simplec", convection = "linear_upwind";
    double alpha_u = 0.9, alpha_p = 0.9;
    int max_iter = 1000;
    double tol_mom = 1e-3, tol_p = 0.02;
    int threads = 0;
    std::map<std::string, double> targets;
    double init_u[3] = {0, 0, 0};
    double init_p = 0;
    std::vector<PatchSpec> patches;
    // turbulence
    // laminar | spalart_allmaras | k_epsilon | rng_k_epsilon | realizable_k_epsilon | k_omega | sst_k_omega
    std::string turbulence = "laminar";
    std::string convection_turb = "upwind";      // upwind (first order) | limited_linear_upwind (second order upwind) for k, eps, omega, nuTilde
    double alpha_nt = 0.8;                       // under-relaxation of nuTilde
    double alpha_k = 0.8, alpha_e = 0.8;         // under-relaxation of k and of epsilon / omega
    double alpha_mut = 0.6;                      // under-relaxation of the turbulent viscosity (0.6: RNG/realizable converge fully)
    double init_t[4] = {-1, -1, -1, -1};         // initial nuTilde, k, epsilon, omega (< 0: from the inflow patches)
    double tol_nt = 1e-3;                        // linear-solver relative tolerance for nuTilde
    double nt_init_ratio = 3.0;                  // initial nuTilde/nu in the whole field
    // mesh scale (applied to the point coordinates right after reading; 1 = coordinates are metres)
    double scale = 1.0;
    // reference values for force coefficients (SI); 2-D: area = length x 1 m depth
    double ref_rho = 1.0, ref_U = 1.0, ref_L = 1.0, ref_A = 1.0;
    double ref_m[3] = {0, 0, 0};                 // moment reference point
    double lift_dir[3] = {0, 1, 0}, drag_dir[3] = {1, 0, 0}, moment_axis[3] = {0, 0, 1};
    double force_conv_tol = 0;                   // > 0: also require CL and CD to be steady (Fluent report convergence criterion)
    int force_conv_window = 200;                 // ... over this many iterations: (max - min) <= tol * max(|C|, floor)
    int force_every = 1;                         // compute coefficients every N iterations (0 = only at the end)
    bool sa() const { return turbulence == "spalart_allmaras"; }
    bool keps() const { return turbulence == "k_epsilon" || turbulence == "rng_k_epsilon" || turbulence == "realizable_k_epsilon"; }
    bool komega() const { return turbulence == "k_omega" || turbulence == "sst_k_omega"; }
    bool turbulent() const { return turbulence != "laminar"; }

    double target(const std::string& n) const {
        auto it = targets.find(n);
        return it == targets.end() ? 1e-6 : it->second;
    }

    static Settings load(const std::string& path) {
        std::ifstream f(path);
        if (!f) throw Error("cannot open case file " + path);
        Settings s;
        std::string line;
        while (std::getline(f, line)) {
            std::istringstream ss(line);
            std::string key;
            if (!(ss >> key) || key[0] == '#') continue;
            if (key == "nd") ss >> s.nd;
            else if (key == "rho") ss >> s.rho;
            else if (key == "mu") ss >> s.mu;
            else if (key == "coupling") ss >> s.coupling;
            else if (key == "convection") ss >> s.convection;
            else if (key == "alpha_u") ss >> s.alpha_u;
            else if (key == "alpha_p") ss >> s.alpha_p;
            else if (key == "max_iter") ss >> s.max_iter;
            else if (key == "tol_mom") ss >> s.tol_mom;
            else if (key == "tol_p") ss >> s.tol_p;
            else if (key == "threads") ss >> s.threads;
            else if (key == "init_u") ss >> s.init_u[0] >> s.init_u[1] >> s.init_u[2];
            else if (key == "init_p") ss >> s.init_p;
            else if (key == "turbulence") ss >> s.turbulence;
            else if (key == "alpha_nt") ss >> s.alpha_nt;
            else if (key == "alpha_k") ss >> s.alpha_k;
            else if (key == "alpha_e") ss >> s.alpha_e;
            else if (key == "alpha_mut") ss >> s.alpha_mut;
            else if (key == "convection_turb") ss >> s.convection_turb;
            else if (key == "init_turb") ss >> s.init_t[0] >> s.init_t[1] >> s.init_t[2] >> s.init_t[3];
            else if (key == "patchturbv") {         // patchturbv <id> <nuTilde> <k> <epsilon> <omega> <force 0|1>  (absolute values)
                int id, fo; double a, b, c, d; ss >> id >> a >> b >> c >> d >> fo;
                if ((int)s.patches.size() <= id) s.patches.resize(id + 1);
                auto& q = s.patches[id];
                q.t_nt = a; q.t_k = b; q.t_eps = c; q.t_omega = d; q.force = fo != 0;
            }
            else if (key == "tol_nt") ss >> s.tol_nt;
            else if (key == "nt_init_ratio") ss >> s.nt_init_ratio;
            else if (key == "scale") ss >> s.scale;
            else if (key == "ref") ss >> s.ref_rho >> s.ref_U >> s.ref_L >> s.ref_A >> s.ref_m[0] >> s.ref_m[1] >> s.ref_m[2];
            else if (key == "lift_dir") ss >> s.lift_dir[0] >> s.lift_dir[1] >> s.lift_dir[2];
            else if (key == "drag_dir") ss >> s.drag_dir[0] >> s.drag_dir[1] >> s.drag_dir[2];
            else if (key == "moment_axis") ss >> s.moment_axis[0] >> s.moment_axis[1] >> s.moment_axis[2];
            else if (key == "force_every") ss >> s.force_every;
            else if (key == "force_conv_tol") ss >> s.force_conv_tol;
            else if (key == "force_conv_window") ss >> s.force_conv_window;
            else if (key == "patchturb") {          // patchturb <id> <nuTilde/nu ratio> <force 0|1>
                int id, fo; double r; ss >> id >> r >> fo;
                if ((int)s.patches.size() <= id) s.patches.resize(id + 1);
                s.patches[id].nt_ratio = r;
                s.patches[id].force = fo != 0;
            }
            else if (key == "target") { std::string n; double v; ss >> n >> v; s.targets[n] = v; }
            else if (key == "patch") {
                PatchSpec p;
                ss >> p.id >> p.kind >> p.mode >> p.a[0] >> p.a[1] >> p.a[2] >> p.p;
                if ((int)s.patches.size() <= p.id) s.patches.resize(p.id + 1);
                std::string nm = s.patches[p.id].name;
                PatchSpec old = s.patches[p.id];
                s.patches[p.id] = p;
                auto& q = s.patches[p.id];
                q.name = nm; q.nt_ratio = old.nt_ratio; q.force = old.force;
                q.t_nt = old.t_nt; q.t_k = old.t_k; q.t_eps = old.t_eps; q.t_omega = old.t_omega;
            } else if (key == "patchname") {
                int id; ss >> id;
                std::string nm; std::getline(ss, nm);
                size_t b = nm.find_first_not_of(' ');
                nm = (b == std::string::npos) ? "" : nm.substr(b);
                if ((int)s.patches.size() <= id) s.patches.resize(id + 1);
                s.patches[id].name = nm;
            } else throw Error("unknown key '" + key + "' in case file");
            if (ss.fail()) throw Error("case file: cannot parse the value(s) of '" + key + "' in line: " + line);
        }
        if (s.nd != 2 && s.nd != 3) throw Error("nd must be 2 or 3");
        if (s.coupling != "simple" && s.coupling != "simplec") throw Error("unknown coupling " + s.coupling);
        if (s.convection != "upwind" && s.convection != "linear_upwind" && s.convection != "limited_linear_upwind" && s.convection != "central")
            throw Error("unknown convection scheme " + s.convection);
        if (!(s.alpha_u > 0 && s.alpha_u <= 1 && s.alpha_p > 0 && s.alpha_p <= 1)) throw Error("relaxation factors must be in (0,1]");
        if (!(s.rho > 0 && s.mu > 0)) throw Error("rho and mu must be positive");
        if (!(s.turbulence == "laminar" || s.sa() || s.keps() || s.komega()))
            throw Error("turbulence model '" + s.turbulence + "' is not implemented (available: laminar, spalart_allmaras, k_epsilon, "
                        "rng_k_epsilon, realizable_k_epsilon, k_omega, sst_k_omega)");
        if (s.convection_turb != "upwind" && s.convection_turb != "limited_linear_upwind") throw Error("unknown turbulence convection scheme " + s.convection_turb);
        for (double a : {s.alpha_nt, s.alpha_k, s.alpha_e, s.alpha_mut})
            if (!(a > 0 && a <= 1)) throw Error("turbulence under-relaxation factors must be in (0,1]");
        if (!(s.scale > 0)) throw Error("mesh scale must be positive");
        if (!(s.ref_rho > 0 && s.ref_U > 0 && s.ref_L > 0 && s.ref_A > 0)) throw Error("reference rho, U, L and A must be positive");
        for (const auto& p : s.patches) {
            if (p.kind < 0 || p.kind > 4) throw Error("invalid boundary kind for patch '" + p.name + "'");
            if (!(p.nt_ratio >= 0)) throw Error("nuTilde ratio of patch '" + p.name + "' must be >= 0");
        }
        return s;
    }
};

}  // namespace cfd
