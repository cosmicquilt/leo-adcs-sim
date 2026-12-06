// Multiplicative extended Kalman filter for attitude and gyro bias.
//
// State: q_IB (kept as a unit quaternion, outside the filter) and gyro bias b.
// Error state: dx = [dtheta; db], where q_true = q_est (x) dq(dtheta) and
// dtheta is in the body frame. The gyro drives the propagation (no dynamics
// model), and the filter takes star-tracker quaternions and reference-vector
// measurements (here, the magnetometer against an onboard field model).
//
// Reference: Markley & Crassidis, Fundamentals of Spacecraft Attitude
// Determination and Control (2014), ch. 6; Sola, "Quaternion kinematics for
// the error-state Kalman filter" (2017), for the right-perturbation form.
#pragma once

#include "adcs/math.hpp"

namespace adcs {

struct MekfParams {
    double gyroArw = 5.0e-5;        // rad/sqrt(s), sigma_v
    double gyroRrw = 1.0e-7;        // rad/s^(3/2), sigma_u
    double initAttSigma = 1e-3;     // rad, added to the star-tracker sigma at init
    double initBiasSigma = 5.0e-4;  // rad/s
    double gateChi2 = 16.27;        // 3-dof chi-square, 99.9%; <= 0 disables gating
};

struct MekfUpdateResult {
    bool accepted;
    double chi2;  // normalized innovation squared
};

class Mekf {
public:
    void configure(const MekfParams& p) { p_ = p; }
    void initialize(const Quat& q, const Vec3& bias, const Vec3& attSigma);
    bool initialized() const { return init_; }

    // Propagate over dt with a gyro sample (rad/s).
    void propagate(const Vec3& gyro, double dt);

    // Star-tracker attitude q_IB with per-axis body-frame sigmas (rad).
    MekfUpdateResult updateAttitude(const Quat& qMeas, const Vec3& sigma);

    // Unit vector measured in body frame vs. the same unit vector in the
    // inertial frame from an onboard model; sigma is per axis, unitless.
    MekfUpdateResult updateVector(const Vec3& measBody, const Vec3& refInertial, double sigma);

    const Quat& attitude() const { return q_; }
    const Vec3& bias() const { return b_; }
    const Mat6& covariance() const { return P_; }
    Vec3 rate(const Vec3& gyro) const { return gyro - b_; }

private:
    MekfUpdateResult update(const Vec3& z, const Mat<3, 6>& H, const Mat3& R);

    MekfParams p_{};
    bool init_ = false;
    Quat q_{};
    Vec3 b_ = Vec3::zeros();
    Mat6 P_ = Mat6::identity();
};

}  // namespace adcs
