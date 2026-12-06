// Command-line driver: runs one scenario and writes a CSV log.
//
//   adcs_sim [config.cfg] [--set key=value]... [--out log.csv]
#include <cmath>
#include <cstdio>
#include <string>

#include "adcs/scenario.hpp"

using namespace adcs;

namespace {

void usage() {
    std::fprintf(stderr, "usage: adcs_sim [config.cfg] [--set key=value]... [--out log.csv]\n");
}

const char* kHeader =
    "t,mode,q_w,q_x,q_y,q_z,w_x,w_y,w_z,h_x,h_y,h_z,"
    "qe_w,qe_x,qe_y,qe_z,be_x,be_y,be_z,b_x,b_y,b_z,"
    "sig_th_x,sig_th_y,sig_th_z,sig_b_x,sig_b_y,sig_b_z,"
    "ke_x,ke_y,ke_z,point_err,nadir_err,"
    "u_x,u_y,u_z,m_x,m_y,m_z,st_valid,est_valid,b_norm,r_x,r_y,r_z,qr_w,qr_x,qr_y,qr_z\n";

}  // namespace

int main(int argc, char** argv) {
    ScenarioConfig cfg;
    std::string outPath = "adcs_log.csv";
    std::string err;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--set" && i + 1 < argc) {
            const std::string kv = argv[++i];
            const auto eq = kv.find('=');
            if (eq == std::string::npos || !applySetting(cfg, kv.substr(0, eq), kv.substr(eq + 1), err)) {
                std::fprintf(stderr, "error: %s\n", err.empty() ? ("bad --set " + kv).c_str() : err.c_str());
                return 2;
            }
        } else if (a == "--out" && i + 1 < argc) {
            outPath = argv[++i];
        } else if (a == "-h" || a == "--help") {
            usage();
            return 0;
        } else if (!a.empty() && a[0] != '-') {
            if (!loadConfigFile(cfg, a, err)) {
                std::fprintf(stderr, "error: %s\n", err.c_str());
                return 2;
            }
        } else {
            usage();
            return 2;
        }
    }

    std::FILE* f = std::fopen(outPath.c_str(), "w");
    if (!f) {
        std::fprintf(stderr, "error: cannot write %s\n", outPath.c_str());
        return 1;
    }
    std::fputs(kHeader, f);

    const RunSummary s = runScenario(cfg, [f](const LogRow& r) {
        const AttitudeState& x = r.truth;
        const FswOutputs& o = r.fsw;
        Vec3 ke = Vec3::zeros();
        if (o.estValid) ke = toRotVec(conj(o.qEst) * x.q);  // body-frame knowledge error, same definition as the MEKF
        const double pointErr = angleBetween(r.qRef, x.q);
        const Vec3 zBody = dcm(x.q) * vec3(0, 0, 1);
        const Vec3 zRef = dcm(r.qRef) * vec3(0, 0, 1);
        const double nadirErr = std::acos(std::fmax(-1.0, std::fmin(1.0, dot(zBody, zRef))));
        std::fprintf(f,
                     "%.2f,%d,%.9f,%.9f,%.9f,%.9f,%.6e,%.6e,%.6e,%.6e,%.6e,%.6e,"
                     "%.9f,%.9f,%.9f,%.9f,%.6e,%.6e,%.6e,%.6e,%.6e,%.6e,"
                     "%.6e,%.6e,%.6e,%.6e,%.6e,%.6e,"
                     "%.6e,%.6e,%.6e,%.6e,%.6e,"
                     "%.6e,%.6e,%.6e,%.6e,%.6e,%.6e,%d,%d,%.6e,%.3f,%.3f,%.3f,%.9f,%.9f,%.9f,%.9f\n",
                     r.t, static_cast<int>(r.mode), x.q.w, x.q.x, x.q.y, x.q.z, x.w[0], x.w[1], x.w[2], x.h[0],
                     x.h[1], x.h[2], o.qEst.w, o.qEst.x, o.qEst.y, o.qEst.z, o.biasEst[0], o.biasEst[1],
                     o.biasEst[2], r.gyroBias[0], r.gyroBias[1], r.gyroBias[2], std::sqrt(o.P(0, 0)),
                     std::sqrt(o.P(1, 1)), std::sqrt(o.P(2, 2)), std::sqrt(o.P(3, 3)), std::sqrt(o.P(4, 4)),
                     std::sqrt(o.P(5, 5)), ke[0], ke[1], ke[2], pointErr, nadirErr, r.applied.wheelTorque[0],
                     r.applied.wheelTorque[1], r.applied.wheelTorque[2], r.applied.mtqDipole[0],
                     r.applied.mtqDipole[1], r.applied.mtqDipole[2], r.stValid ? 1 : 0, o.estValid ? 1 : 0,
                     r.bNorm, r.rEci[0], r.rEci[1], r.rEci[2], r.qRef.w, r.qRef.x, r.qRef.y, r.qRef.z);
    });
    std::fclose(f);

    std::printf("detumble_end_s=%.1f point_start_s=%.1f st_rejected=%u mag_rejected=%u mekf_resets=%u\n",
                s.detumbleEnd, s.pointStart, s.stRejected, s.magRejected, s.mekfResets);
    return 0;
}
