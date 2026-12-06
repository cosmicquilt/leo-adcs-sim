#include "adcs/scenario.hpp"

#include <cmath>
#include <fstream>
#include <random>
#include <sstream>

namespace adcs {

namespace {

std::string trim(const std::string& s) {
    const auto b = s.find_first_not_of(" \t\r\n");
    if (b == std::string::npos) return "";
    const auto e = s.find_last_not_of(" \t\r\n");
    return s.substr(b, e - b + 1);
}

bool parseDouble(const std::string& s, double& out) {
    std::istringstream is(s);
    is >> out;
    return !is.fail() && (is >> std::ws).eof();
}

bool parseVec3(const std::string& s, Vec3& out) {
    std::istringstream is(s);
    std::string tok;
    int i = 0;
    while (std::getline(is, tok, ',')) {
        if (i >= 3 || !parseDouble(trim(tok), out[i])) return false;
        ++i;
    }
    return i == 3;
}

}  // namespace

bool applySetting(ScenarioConfig& c, const std::string& keyIn, const std::string& valueIn, std::string& err) {
    const std::string key = trim(keyIn), value = trim(valueIn);
    double d = 0.0;
    Vec3 v = Vec3::zeros();
    auto num = [&](double& target, double scale = 1.0) {
        if (!parseDouble(value, d)) return false;
        target = d * scale;
        return true;
    };
    auto vec = [&](Vec3& target, double scale = 1.0) {
        if (!parseVec3(value, v)) return false;
        target = v * scale;
        return true;
    };

    bool ok = true;
    if (key == "seed") {
        ok = parseDouble(value, d) && d >= 0;
        if (ok) c.seed = static_cast<std::uint64_t>(d);
    } else if (key == "duration") ok = num(c.duration);
    else if (key == "dt") ok = num(c.dt);
    else if (key == "fsw_dt") ok = num(c.fswDt);
    else if (key == "st_period") ok = num(c.stPeriod);
    else if (key == "log_dt") ok = num(c.logDt);
    else if (key == "alt_km") ok = num(c.altitudeKm);
    else if (key == "inc_deg") ok = num(c.incDeg);
    else if (key == "raan_deg") ok = num(c.raanDeg);
    else if (key == "arglat_deg") ok = num(c.argLatDeg);
    else if (key == "epoch_jd") ok = num(c.epochJd);
    else if (key == "start_pointing") {
        ok = num(d);
        c.startPointing = d != 0.0;
    } else if (key == "target_lat_deg") ok = num(c.targetLatDeg);
    else if (key == "target_lon_deg") ok = num(c.targetLonDeg);
    else if (key == "target_max_off_nadir_deg") ok = num(c.targetMaxOffNadirDeg);
    else if (key == "j2") {
        ok = num(d);
        c.j2 = d != 0.0;
    } else if (key == "init_rate_deg_s") ok = num(c.initRateDegS);
    else if (key == "gyro_bias_sigma_deg_s") ok = num(c.gyroBiasSigmaDegS);
    else if (key == "inertia_diag") {
        ok = vec(v);
        if (ok) c.sc.J = Mat3::diag(v);
    } else if (key == "residual_dipole") ok = vec(c.sc.residualDipole);
    else if (key == "wheel_torque_max") ok = num(c.sc.wheelTorqueMax);
    else if (key == "wheel_momentum_max") ok = num(c.sc.wheelMomentumMax);
    else if (key == "mtq_dipole_max") ok = num(c.sc.mtqDipoleMax);
    else if (key == "gravity_gradient") {
        ok = num(d);
        c.sc.gravityGradient = d != 0.0;
    } else if (key == "gyro_arw") ok = num(c.gyroArw);
    else if (key == "gyro_rrw") ok = num(c.gyroRrw);
    else if (key == "st_sigma_arcsec") {
        ok = vec(c.st.sigma, kArcsec);
        c.fsw.stSigma = c.st.sigma;
    } else if (key == "st_rate_max_deg_s") ok = num(c.st.maxRate, kDeg);
    else if (key == "st_outage") {
        ok = parseVec3(value + ",0", v);
        if (ok) {
            c.st.outageStart = v[0];
            c.st.outageEnd = v[1];
        }
    } else if (key == "mag_sigma_nT") ok = num(c.magSigma, 1e-9);
    else if (key == "mag_bias_nT") ok = vec(c.magBias, 1e-9);
    else if (key == "fsw_point_wn") ok = num(c.fsw.pointWn);
    else if (key == "fsw_point_zeta") ok = num(c.fsw.pointZeta);
    else if (key == "fsw_slew_rate_deg_s") ok = num(c.fsw.slewRateLimit, kDeg);
    else if (key == "fsw_mag_only_after") ok = num(c.fsw.magOnlyAfter);
    else if (key == "fsw_dump_gain") ok = num(c.fsw.dumpGain);
    else if (key == "fsw_bdot_gain") ok = num(c.fsw.bdotGain);
    else if (key == "fsw_bdot_filter_tau") ok = num(c.fsw.bdotFilterTau);
    else if (key == "fsw_detumble_exit_deg_s") ok = num(c.fsw.detumbleExitRate, kDeg);
    else if (key == "fsw_detumble_exit_time") ok = num(c.fsw.detumbleExitTime);
    else if (key == "fsw_mag_sigma_unit") ok = num(c.fsw.magSigmaUnit);
    else if (key == "fsw_mag_update_every") {
        ok = num(d);
        c.fsw.magUpdateEvery = static_cast<int>(d);
    } else if (key == "fsw_gate_chi2") ok = num(c.fsw.mekf.gateChi2);
    else if (key == "fsw_field_scale") ok = num(c.fswFieldScale);
    else if (key == "fsw_pole_dlat_deg") ok = num(c.fswPoleDLatDeg);
    else if (key == "fsw_pole_dlon_deg") ok = num(c.fswPoleDLonDeg);
    else {
        err = "unknown key: " + key;
        return false;
    }
    if (!ok) err = "bad value for " + key + ": " + value;
    return ok;
}

bool loadConfigFile(ScenarioConfig& cfg, const std::string& path, std::string& err) {
    std::ifstream f(path);
    if (!f) {
        err = "cannot open " + path;
        return false;
    }
    std::string line;
    int lineNo = 0;
    while (std::getline(f, line)) {
        ++lineNo;
        const auto hash = line.find('#');
        if (hash != std::string::npos) line = line.substr(0, hash);
        line = trim(line);
        if (line.empty()) continue;
        const auto eq = line.find('=');
        if (eq == std::string::npos) {
            err = path + ":" + std::to_string(lineNo) + ": expected key = value";
            return false;
        }
        if (!applySetting(cfg, line.substr(0, eq), line.substr(eq + 1), err)) {
            err = path + ":" + std::to_string(lineNo) + ": " + err;
            return false;
        }
    }
    return true;
}

void finalizeConfig(ScenarioConfig& c) {
    c.fsw.dt = c.fswDt;
    c.fsw.J = c.sc.J;  // the FSW is given the true inertia (no inertia error modeled)
    c.fsw.wheelTorqueMax = c.sc.wheelTorqueMax;
    c.fsw.mtqDipoleMax = c.sc.mtqDipoleMax;
    c.fsw.stSigma = c.st.sigma;
    c.fsw.mekf.gyroArw = c.gyroArw;
    c.fsw.mekf.gyroRrw = c.gyroRrw;
    c.truthField.epochJd = c.epochJd;
    c.fsw.targetEcef = geodeticToEcef(c.targetLatDeg, c.targetLonDeg, 0.0);
    c.fsw.trackMaxOffNadir = c.targetMaxOffNadirDeg * kDeg;
    c.fsw.fieldModel = c.truthField;
    c.fsw.fieldModel.b0 *= c.fswFieldScale;
    c.fsw.fieldModel.poleLatDeg += c.fswPoleDLatDeg;
    c.fsw.fieldModel.poleLonDeg += c.fswPoleDLonDeg;
    if (c.fsw.bdotGain <= 0.0) {
        const double n = std::sqrt(kMuEarth / std::pow(kREarth + c.altitudeKm * 1e3, 3));
        const double jMin = std::fmin(c.sc.J(0, 0), std::fmin(c.sc.J(1, 1), c.sc.J(2, 2)));
        // xi_m: orbit inclination relative to the geomagnetic equator, taken
        // here as the geographic inclination plus the dipole tilt (capped at
        // 90 deg). For a near-polar orbit sin(xi_m) is close to 1 either way.
        const double incEff = std::fmin(c.incDeg, 180.0 - c.incDeg);
        const double xi = std::fmin(incEff + (90.0 - c.truthField.poleLatDeg), 90.0) * kDeg;
        c.fsw.bdotGain = Bdot::recommendedGain(n, xi, jMin);
    }
}

RunSummary runScenario(const ScenarioConfig& cfgIn, const std::function<void(const LogRow&)>& onLog) {
    ScenarioConfig cfg = cfgIn;
    finalizeConfig(cfg);

    std::mt19937_64 rng(cfg.seed);
    std::normal_distribution<double> n01(0.0, 1.0);

    OrbitState orbit = circularOrbit(cfg.altitudeKm * 1e3, cfg.incDeg * kDeg, cfg.raanDeg * kDeg, cfg.argLatDeg * kDeg);

    AttitudeState x;
    {
        const double a = n01(rng), b = n01(rng), c = n01(rng), d = n01(rng);
        x.q = normalized(Quat{a, b, c, d});
        const double r0 = n01(rng), r1 = n01(rng), r2 = n01(rng);
        x.w = normalized(vec3(r0, r1, r2)) * (cfg.initRateDegS * kDeg);
        x.h = Vec3::zeros();
        if (cfg.startPointing) {
            // Already settled on nadir: start the FSW in Acquire, which hands
            // over to Point on the first star-tracker fix.
            const Reference ref = nadirReference(orbit.r, orbit.v);
            x.q = normalized(ref.qIR * fromRotVec(vec3(r0, r1, r2) * (0.2 * kDeg)));
            x.w = ref.wR;
        }
    }
    const double b0 = n01(rng), b1 = n01(rng), b2 = n01(rng);
    Gyro gyro(cfg.gyroArw, cfg.gyroRrw, vec3(b0, b1, b2) * (cfg.gyroBiasSigmaDegS * kDeg));
    StarTracker st(cfg.st);
    Magnetometer mag(cfg.magSigma, cfg.magBias);
    Fsw fsw(cfg.fsw);
    if (cfg.startPointing) fsw.startInAcquire();

    const long fswEvery = std::lround(cfg.fswDt / cfg.dt);
    const long stEvery = std::lround(cfg.stPeriod / cfg.fswDt);
    const long logEvery = std::lround(cfg.logDt / cfg.dt);
    const long nSteps = std::lround(cfg.duration / cfg.dt);

    RunSummary summary;
    FswOutputs out;
    FswInputs in;
    Actuation cmd{Vec3::zeros(), Vec3::zeros()};
    long fswTick = 0;
    bool stValidLast = false;
    Mode prevMode = Mode::Detumble;

    for (long k = 0; k <= nSteps; ++k) {
        const double t = k * cfg.dt;
        const Vec3 bEci = dipoleFieldEci(cfg.truthField, orbit.r, t);

        if (k % fswEvery == 0) {
            const Mat3 RT = transpose(dcm(x.q));
            in.t = t;
            in.gyro = gyro.measure(x.w, cfg.fswDt, rng);
            in.mag = mag.measure(RT * bEci, rng);
            in.stValid = (fswTick % stEvery == 0) && st.measure(x.q, x.w, t, rng, in.st);
            in.rEci = orbit.r;
            in.vEci = orbit.v;
            in.wheelMomentum = x.h;
            fsw.step(in, out);
            cmd = Actuation{out.wheelTorque, out.mtqDipole};
            stValidLast = in.stValid;
            if (prevMode == Mode::Detumble && out.mode != Mode::Detumble) summary.detumbleEnd = t;
            const bool pointing = out.mode == Mode::Point || out.mode == Mode::Track;
            if (summary.pointStart < 0.0 && pointing) summary.pointStart = t;
            prevMode = out.mode;
            ++fswTick;
        }

        const Actuation applied = saturate(cfg.sc, x, cmd);

        if (onLog && k % logEvery == 0) {
            LogRow row;
            row.t = t;
            row.mode = out.mode;
            row.truth = x;
            row.gyroBias = gyro.bias();
            row.fsw = out;
            row.applied = applied;
            row.rEci = orbit.r;
            // Score against what the FSW is steering to, recomputed from the
            // true orbit; before Point mode, against nadir.
            row.qRef = out.mode >= Mode::Point ? out.qRef : nadirReference(orbit.r, orbit.v).qIR;
            row.stValid = stValidLast;
            row.bNorm = norm(bEci);
            onLog(row);
        }

        x = propagateAttitude(cfg.sc, x, applied, orbit.r, bEci, cfg.dt);
        orbit = propagateOrbit(orbit, cfg.dt, cfg.j2);
    }
    summary.stRejected = out.stRejected;
    summary.magRejected = out.magRejected;
    summary.mekfResets = out.mekfResets;
    return summary;
}

}  // namespace adcs
