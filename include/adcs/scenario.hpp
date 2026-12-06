// Scenario setup and the closed-loop simulation driver (truth + FSW).
#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <string>

#include "adcs/dynamics.hpp"
#include "adcs/env.hpp"
#include "adcs/fsw/fsw.hpp"
#include "adcs/sensors.hpp"

namespace adcs {

struct ScenarioConfig {
    std::uint64_t seed = 1;
    double duration = 20000.0;  // s
    double dt = 0.01;           // truth integration step, s
    double fswDt = 0.1;         // control period, s
    double stPeriod = 0.5;      // star-tracker sample period, s
    double logDt = 1.0;         // s

    // Orbit
    double altitudeKm = 550.0;
    double incDeg = 97.6;
    double raanDeg = 0.0;
    double argLatDeg = 0.0;
    bool j2 = true;
    double epochJd = 2461267.5;  // UTC Julian date at t = 0

    // Initial conditions (attitude direction and rate direction are random from the seed)
    double initRateDegS = 3.0;
    bool startPointing = false;  // start near nadir at the orbit rate instead of tumbling
    double gyroBiasSigmaDegS = 0.02;

    SpacecraftParams sc{};
    DipoleModel truthField{};

    // Sensors (truth side)
    double gyroArw = 5.0e-5;
    double gyroRrw = 1.0e-7;
    StarTrackerParams st{};
    double magSigma = 50e-9;  // T
    Vec3 magBias = vec3(100e-9, -50e-9, 80e-9);  // T

    // FSW settings and its (mismatched) field model
    FswConfig fsw{};
    double fswFieldScale = 1.005;
    double fswPoleDLatDeg = 0.3;
    double fswPoleDLonDeg = 0.5;

    // Ground target for Track mode
    double targetLatDeg = 0.0, targetLonDeg = 0.0, targetMaxOffNadirDeg = 0.0;
};

// Parse "key = value" lines (# comments) and apply them to cfg.
// Returns false and fills err on an unknown key or a bad value.
bool applySetting(ScenarioConfig& cfg, const std::string& key, const std::string& value, std::string& err);
bool loadConfigFile(ScenarioConfig& cfg, const std::string& path, std::string& err);

// Fill in derived FSW settings (dt, limits, B-dot gain, field model).
void finalizeConfig(ScenarioConfig& cfg);

struct LogRow {
    double t;
    Mode mode;
    AttitudeState truth;
    Vec3 gyroBias;
    FswOutputs fsw;
    Actuation applied;
    Vec3 rEci;   // true position, m
    Quat qRef;   // reference attitude the FSW is steering to
    bool stValid;
    double bNorm;
};

struct RunSummary {
    double detumbleEnd = -1.0;  // time FSW left Detumble, s (-1 if never)
    double pointStart = -1.0;   // time FSW entered Point, s
    std::uint32_t stRejected = 0, magRejected = 0, mekfResets = 0;
};

RunSummary runScenario(const ScenarioConfig& cfg, const std::function<void(const LogRow&)>& onLog);

}  // namespace adcs
