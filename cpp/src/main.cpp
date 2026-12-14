// cfdsolve - solver core executable.
//   cfdsolve --data DIR --out DIR [--restart FILE] [--threads N] [--watch-stdin]
// stdout protocol (same as the Python solver): @INFO text | @ITER {json} | @DONE {json} | @ERROR text
// stdin control: pause | resume | stop
#include "incompressible.hpp"
#include "su2mesh.hpp"
#include "vtu.hpp"
#include <fstream>
#include <thread>
#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
#else
#include <cerrno>
#include <csignal>
#include <sys/resource.h>
#endif

using namespace cfd;

static std::atomic<bool> g_pause{false}, g_stop{false};

static double peak_rss_mb() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS pmc;
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) return pmc.PeakWorkingSetSize / 1048576.0;
    return 0;
#else
    // VmHWM = peak resident set of THIS executable (ru_maxrss would also carry over the parent's peak across fork/exec)
    FILE* f = std::fopen("/proc/self/status", "r");
    if (f) {
        char line[256];
        while (std::fgets(line, sizeof(line), f)) {
            long kb;
            if (std::sscanf(line, "VmHWM: %ld kB", &kb) == 1) { std::fclose(f); return kb / 1024.0; }
        }
        std::fclose(f);
    }
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    return ru.ru_maxrss / 1024.0;
#endif
}

static std::string jesc(const std::string& s) {
    std::string o;
    for (char c : s) { if (c == '"' || c == '\\') o += '\\'; if ((unsigned char)c >= 32) o += c; }
    return o;
}
static void emit(const char* tag, const std::string& payload) {
    std::printf("@%s %s\n", tag, payload.c_str());
    std::fflush(stdout);
}
static std::string num(double v) { char b[40]; std::snprintf(b, sizeof(b), "%.10e", v); return b; }

// residual entries of the turbulence equations (names = residual monitor names in the GUI)
static std::string turb_residuals(const Settings& S, const IterRecord& r) {
    if (S.sa()) return "\"nuTilde\": " + num(r.r_nt) + ", ";
    if (S.keps()) return "\"k\": " + num(r.r_k) + ", \"epsilon\": " + num(r.r_e) + ", ";
    if (S.komega()) return "\"k\": " + num(r.r_k) + ", \"omega\": " + num(r.r_e) + ", ";
    return "";
}


// Control channel: a small file (run | pause | stop) polled between iterations. stdin is NOT used: a thread blocked on
// a pipe read could stall the solver process at start-up on Windows.
static std::string read_control(const std::string& path) {
    std::ifstream f(path);
    std::string s;
    if (f) std::getline(f, s);
    while (!s.empty() && (s.back() == '\r' || s.back() == ' ' || s.back() == '\n')) s.pop_back();
    for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s.empty() ? "run" : s;
}

static bool process_alive(long pid) {
#ifdef _WIN32
    HANDLE h = OpenProcess(SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, FALSE, static_cast<DWORD>(pid));
    if (!h) return false;
    bool alive = WaitForSingleObject(h, 0) == WAIT_TIMEOUT;
    CloseHandle(h);
    return alive;
#else
    return kill(static_cast<pid_t>(pid), 0) == 0 || errno == EPERM;
#endif
}

static void parent_watchdog(long pid) {          // the launching process (wrapper/GUI) vanished -> stop, never run orphaned
    while (!g_stop) {
        std::this_thread::sleep_for(std::chrono::seconds(1));
        if (!process_alive(pid)) { g_stop = true; g_pause = false; }
    }
}

static int run_main(int argc, char** argv) {
    std::string data, out, restart, control, su2, casefile;
    int threads = 0;
    long parent_pid = 0;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--data" && i + 1 < argc) data = argv[++i];
        else if (a == "--out" && i + 1 < argc) out = argv[++i];
        else if (a == "--restart" && i + 1 < argc) restart = argv[++i];
        else if (a == "--threads" && i + 1 < argc) threads = std::atoi(argv[++i]);
        else if (a == "--su2" && i + 1 < argc) su2 = argv[++i];
        else if (a == "--case" && i + 1 < argc) casefile = argv[++i];
        else if (a == "--control" && i + 1 < argc) control = argv[++i];
        else if (a == "--parent-pid" && i + 1 < argc) parent_pid = std::atol(argv[++i]);
        else if (a == "--version") { std::printf("cfdsolve 0.6.9\n"); return 0; }
        else { emit("ERROR", "unknown argument " + a); return 2; }
    }
    if ((data.empty() && (su2.empty() || casefile.empty())) || out.empty()) { emit("ERROR", "usage: cfdsolve (--data DIR | --su2 MESH --case CASE.txt) --out DIR [--restart F] [--threads N] [--control FILE] [--parent-pid PID]"); return 2; }
    if (parent_pid > 0) std::thread(parent_watchdog, parent_pid).detach();
    try {
        emit("INFO", "C++ solver core started");
        const bool direct = !su2.empty();
        Settings S = Settings::load(direct ? casefile : data + "/case.txt");
        if (threads > 0) S.threads = threads;
        set_threads(S.threads);
        Mesh M;
        RawMesh raw;
        if (direct) {
            double t1 = wall_time();
            emit("INFO", "mesh okunuyor (C++ okuyucu)");
            raw = read_su2(su2);
            if (S.scale != 1.0) {                       // unit conversion / chord scaling chosen in the GUI (never alters the file)
                for (auto& x : raw.pts) x *= S.scale;
                emit("INFO", "mesh koordinatları " + num(S.scale) + " ile ölçeklendi");
            }
            emit("INFO", "mesh okundu: " + std::to_string(raw.N) + " nokta, " + std::to_string(raw.n_cells()) + " hücre (" + num(wall_time() - t1) + " s); topoloji ve geometri hazırlanıyor");
            double t2 = wall_time();
            build_mesh(raw, M);
            if (S.nd != M.nd) throw Error("case file dimension (" + std::to_string(S.nd) + ") differs from the mesh dimension (" + std::to_string(M.nd) + ")");
            if ((int)S.patches.size() < M.nPatches) throw Error("case file defines fewer patches than the mesh has markers");
            for (int i = 0; i < M.nPatches; ++i)
                if (S.patches[i].name != raw.markers[i].name)
                    throw Error("patch name mismatch: the case lists '" + S.patches[i].name + "' as patch #" + std::to_string(i) +
                                " but the mesh marker #" + std::to_string(i) + " is '" + raw.markers[i].name + "' (case and mesh do not belong together)");
            emit("INFO", "topoloji/geometri hazır (" + num(wall_time() - t2) + " s)");
        } else M.load(data + "/mesh.bin");
        emit("INFO", "mesh: " + std::to_string(M.C) + " cells, " + std::to_string(M.F) + " faces, " + std::to_string(S.nd) + "-D | threads=" +
                         std::to_string(max_threads()));
        if (S.turbulent()) emit("INFO", "türbülans modeli: " + S.turbulence + "; duvar mesafesi hesaplanıyor");
        double tw = wall_time();
        Incompressible sol(M, S);
        if (S.turbulent()) {
            double dmin = 1e300, dmax = 0;
            for (double d : sol.wd) { dmin = std::min(dmin, d); dmax = std::max(dmax, d); }
            emit("INFO", "duvar mesafesi hazır (" + num(wall_time() - tw) + " s), min " + num(dmin) + " m, max " + num(dmax) + " m");
        }
        if (!restart.empty()) { sol.load_restart(restart); emit("INFO", "restarted at iteration " + std::to_string(sol.iteration)); }
        emit("INFO", "geometry ready; first iteration starts");
        double t0 = wall_time(), paused = 0;
        std::string status = "max_iterations";
        IterRecord last;
        std::vector<double> hist_r[4];
        while (sol.iteration < S.max_iter) {
            IterRecord r = sol.step();
            last = r;
            std::string j = "{\"iteration\": " + std::to_string(r.iteration) + ", \"residuals\": {";
            for (int k = 0; k < S.nd; ++k) j += std::string("\"") + Incompressible::vel_name(k) + "\": " + num(r.r_vel[k]) + ", ";
            j += turb_residuals(S, r);
            j += "\"continuity\": " + num(r.r_cont) + "}, \"elapsed\": " + num(wall_time() - t0 - paused) + ", \"flows\": {";
            for (size_t i = 0; i < r.flows.size(); ++i) j += (i ? ", \"" : "\"") + jesc(S.patches[i].name) + "\": " + num(r.flows[i]);
            j += "}, \"mass_imbalance\": " + num(r.mass_imbalance);
            if (r.has_forces)
                j += ", \"coefficients\": {\"CL\": " + num(r.CL) + ", \"CD\": " + num(r.CD) + ", \"CM\": " + num(r.CM) + ", \"CL_p\": " + num(r.CLp) +
                     ", \"CL_v\": " + num(r.CLv) + ", \"CD_p\": " + num(r.CDp) + ", \"CD_v\": " + num(r.CDv) + "}";
            j += std::string(", \"converged\": ") + (r.converged ? "true" : "false") + "}";
            emit("ITER", j);
            if (r.converged) { status = "converged"; break; }
            if (!control.empty()) {
                std::string cmd = read_control(control);
                if (cmd == "stop") g_stop = true;
                else if (cmd == "pause") g_pause = true;
                else g_pause = false;
            }
            if (g_pause && !g_stop) {
                double tp = wall_time();
                emit("INFO", "paused");
                while (g_pause && !g_stop) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(50));
                    if (!control.empty()) {
                        std::string cmd = read_control(control);
                        if (cmd == "stop") g_stop = true;
                        else if (cmd != "pause") g_pause = false;
                    }
                }
                paused += wall_time() - tp;
                emit("INFO", "resumed");
            }
            if (g_stop) { status = "stopped"; break; }
        }
        // results
        if (sol.has_force_walls() && sol.iteration > 0) { sol.compute_forces(last); last.has_forces = true; }   // final coefficients from the final fields
        std::vector<double> pout = sol.pressure_output();
        {
            std::string fp = out + "/fields.bin";
            FILE* f = std::fopen(fp.c_str(), "wb");
            if (!f) throw Error("cannot write " + fp);
            int32_t h[2] = {M.C, S.nd};
            std::fwrite(h, sizeof(h), 1, f);
            for (int k = 0; k < S.nd; ++k) std::fwrite(sol.u[k].data(), sizeof(double), M.C, f);
            std::fwrite(pout.data(), sizeof(double), M.C, f);
            // optional extra fields: int32 count, then per field 32-byte name + C doubles (readers of v0.4 stop before this block)
            std::vector<std::pair<std::string, const std::vector<double>*>> ex;
            if (S.sa()) ex.push_back({"nuTilde", &sol.nt});
            if (S.keps() || S.komega()) { ex.push_back({"k", &sol.tk}); ex.push_back({S.keps() ? "epsilon" : "omega", &sol.te}); }
            if (S.turbulent()) { ex.push_back({"mu_t", &sol.mut}); ex.push_back({"wall_distance", &sol.wd}); }
            if (S.turbulence == "sst_k_omega" && sol.f1_.size() == (size_t)M.C) ex.push_back({"sst_F1", &sol.f1_});
            int32_t ne = (int32_t)ex.size();
            std::fwrite(&ne, sizeof(ne), 1, f);
            for (auto& e : ex) {
                char nm[32] = {0};
                std::strncpy(nm, e.first.c_str(), 31);
                std::fwrite(nm, 1, 32, f);
                std::fwrite(e.second->data(), sizeof(double), M.C, f);
            }
            std::fclose(f);
        }
        try { sol.write_surface(out + "/surface.csv"); }
        catch (const std::exception& e) { emit("INFO", std::string("surface export failed: ") + e.what()); }
        sol.save_restart(out + "/cpp_restart.bin");
        if (direct) {                                   // results the Python side cannot derive without re-reading the mesh
            std::string fp = out + "/cell_centers.bin";
            FILE* f = std::fopen(fp.c_str(), "wb");
            if (f) { std::fwrite(M.cc.data(), sizeof(double), 3 * (size_t)M.C, f); std::fclose(f); }
            std::vector<VtuField> vx;
            if (S.sa()) vx.push_back({"nuTilde", 1, sol.nt});
            if (S.keps() || S.komega()) { vx.push_back({"k", 1, sol.tk}); vx.push_back({S.keps() ? "epsilon" : "omega", 1, sol.te}); }
            if (S.turbulent()) {
                vx.push_back({"mu_t", 1, sol.mut});
                std::vector<double> ratio(M.C);
                for (idx c = 0; c < M.C; ++c) ratio[c] = sol.mut[c] / S.mu;
                vx.push_back({"mu_t_over_mu", 1, ratio});
                vx.push_back({"wall_distance", 1, sol.wd});
            }
            try { write_vtu(out + "/result.vtu", raw, S.nd, sol.u, pout, vx); }
            catch (const std::exception& e) { emit("INFO", std::string("VTU export failed: ") + e.what()); }
        }
        std::string fr = "{";
        for (int k = 0; k < S.nd; ++k) fr += std::string("\"") + Incompressible::vel_name(k) + "\": " + num(last.r_vel[k]) + ", ";
        fr += turb_residuals(S, last);
        fr += "\"continuity\": " + num(last.r_cont) + "}";
        if (last.has_forces)
            fr += ", \"coefficients\": {\"CL\": " + num(last.CL) + ", \"CD\": " + num(last.CD) + ", \"CM\": " + num(last.CM) + ", \"CL_p\": " + num(last.CLp) +
                  ", \"CL_v\": " + num(last.CLv) + ", \"CD_p\": " + num(last.CDp) + ", \"CD_v\": " + num(last.CDv) + "}";
        fr += ", \"turbulence\": \"" + S.turbulence + "\"";
        emit("DONE", "{\"status\": \"" + status + "\", \"iterations\": " + std::to_string(sol.iteration) + ", \"elapsed\": " +
                         num(wall_time() - t0 - paused) + ", \"final_residuals\": " + fr + ", \"peak_memory_mb\": " + num(peak_rss_mb()) +
                         ", \"model_memory_mb\": " + num(sol.memory_bytes() / 1048576.0) + ", \"threads\": " + std::to_string(max_threads()) +
                         ", \"out\": \"" + jesc(out) + "\"}");
        return 0;
    } catch (const std::exception& e) {
        emit("ERROR", std::string(e.what()));
        return 1;
    }
}

// The stdin-listener thread may be blocked inside a read holding the stdio lock; a normal exit() would then deadlock
// while flushing stdin. Flush our own output and leave without running static destructors.
int main(int argc, char** argv) {
    int rc = run_main(argc, argv);
    std::fflush(stdout);
    std::fflush(stderr);
    std::_Exit(rc);
}
