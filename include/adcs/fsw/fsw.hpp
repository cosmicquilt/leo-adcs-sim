// Flight-software top level: mode manager plus the estimator and controllers.
//
// The FSW sees only FswInputs (sensor samples, navigation and wheel
// tachometers) and returns actuator commands. It never reads the truth state.
// The step() path allocates no heap memory and throws no exceptions.
#pragma once

#include <cstdint>

#include "adcs/env.hpp"
#include "adcs/fsw/control.hpp"
#include "adcs/fsw/mekf.hpp"
#include "adcs/math.hpp"

namespace adcs {

// Point = nadir pointing; Track = pointing body +z at a ground target.
enum class Mode : std::uint8_t { Detumble = 0, Acquire = 1, Point = 2, Track = 3 };

struct FswConfig {
    double dt = 0.1;  // control period, s
    Mat3 J = Mat3::diag(vec3(2.5, 3.0, 2.0));
    double wheelTorqueMax = 0.01;
    double mtqDipoleMax = 5.0;

    // Detumble
    double bdotGain = 0.0;  // N m s; set from Bdot::recommendedGain if 0
    double bdotFilterTau = 1.0;
    double detumbleExitRate = 0.5 * kDeg;  // rad/s, on |gyro|
    double detumbleExitTime = 60.0;        // s below the threshold before leaving

    // Acquire: wheel rate damping until the MEKF has a star-tracker fix
    double acquireDampWn = 0.05;

    // Point
    double pointWn = 0.1;  // rad/s
    double pointZeta = 0.9;
    double slewRateLimit = 0.5 * kDeg;  // rad/s, below the star tracker's rate limit
    double dumpGain = 2e-3;  // 1/s
    Vec3 dumpTarget = Vec3::zeros();

    // Estimation
    MekfParams mekf{};
    Vec3 stSigma = vec3(10.0 * kArcsec, 10.0 * kArcsec, 60.0 * kArcsec);
    double magSigmaUnit = 0.03;  // per-axis sigma of the unit field vector, inflated for the correlated model error
    int magUpdateEvery = 10;     // magnetometer update every N control cycles...
    double magOnlyAfter = 5.0;   // ...but only once the last accepted star-tracker fix is this old, s
    int stRejectReset = 10;      // consecutive star-tracker rejections before re-initializing
    DipoleModel fieldModel{};

    // Ground-target tracking (Track mode) while the target is within
    // maxOffNadir of nadir; 0 disables it.
    Vec3 targetEcef = Vec3::zeros();
    double trackMaxOffNadir = 0.0;  // rad
    double trackHysteresis = 2.0 * kDeg;
};

struct FswInputs {
    double t = 0.0;
    Vec3 gyro = Vec3::zeros();  // rad/s
    Vec3 mag = Vec3::zeros();   // T, body frame
    bool stValid = false;
    Quat st{};                  // q_IB from the star tracker
    Vec3 rEci = Vec3::zeros();  // from GNSS
    Vec3 vEci = Vec3::zeros();
    Vec3 wheelMomentum = Vec3::zeros();  // from wheel tachometers, N m s
};

struct FswOutputs {
    Mode mode = Mode::Detumble;
    Vec3 wheelTorque = Vec3::zeros();
    Vec3 mtqDipole = Vec3::zeros();
    bool estValid = false;
    Quat qEst{};
    Vec3 biasEst = Vec3::zeros();
    Mat6 P = Mat6::zeros();
    Quat qRef{};
    std::uint32_t stRejected = 0;
    std::uint32_t magRejected = 0;
    std::uint32_t mekfResets = 0;
};

class Fsw {
public:
    explicit Fsw(const FswConfig& cfg);
    void step(const FswInputs& in, FswOutputs& out);
    Mode mode() const { return mode_; }
    void startInAcquire() { mode_ = Mode::Acquire; }

private:
    FswConfig cfg_;
    Mode mode_ = Mode::Detumble;
    double lowRateTime_ = 0.0;
    std::uint32_t cycle_ = 0;
    std::uint32_t stRejected_ = 0, magRejected_ = 0, resets_ = 0;
    int stRejectRun_ = 0;
    double lastStTime_ = -1e9;
    Bdot bdot_;
    Mekf mekf_;
    PointingGains gains_;
    Reference ref_{};
    bool havePrevTrackRef_ = false;
    Quat prevTrackRef_{};
};

}  // namespace adcs
