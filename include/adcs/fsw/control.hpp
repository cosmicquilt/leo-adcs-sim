// Control laws: B-dot detumbling, nadir-pointing PD with reaction wheels,
// and magnetic momentum dumping.
#pragma once

#include "adcs/math.hpp"

namespace adcs {

// B-dot on the measured field direction:
//   m = -(k / |B|) d(B/|B|)/dt
// The derivative comes from differencing successive magnetometer samples,
// smoothed by a first-order low-pass filter. Gain choice follows Avanzini &
// Giulietti, "Magnetic Detumbling of a Rigid Spacecraft", JGCD 35(4), 2012:
//   k = 2 n (1 + sin(xi_m)) J_min.
class Bdot {
public:
    void configure(double gain, double filterTau, double dipoleMax) {
        k_ = gain;
        tau_ = filterTau;
        mMax_ = dipoleMax;
    }
    void reset() { havePrev_ = false; }
    Vec3 step(const Vec3& magBody, double dt);

    static double recommendedGain(double orbitRate, double geomagIncRad, double jMin);

private:
    double k_ = 0.0, tau_ = 1.0, mMax_ = 0.0;
    bool havePrev_ = false;
    Vec3 prev_ = Vec3::zeros();
    Vec3 bdotFilt_ = Vec3::zeros();
};

// Nadir-pointing (LVLH) reference: body +z toward nadir, +y along the
// negative orbit normal, +x completing the triad (along velocity for a
// circular orbit).
struct Reference {
    Quat qIR;  // reference frame to inertial
    Vec3 wR;   // reference angular velocity, in the reference frame, rad/s
};
Reference nadirReference(const Vec3& rEci, const Vec3& vEci);

// Target-tracking reference: body +z along the line of sight to a target at
// inertial position tEci, +x as close to the velocity as possible. The
// reference rate is not filled in here; the FSW differences successive
// reference attitudes for it.
Quat targetReference(const Vec3& rEci, const Vec3& vEci, const Vec3& tEci);

// Angle between the line of sight to tEci and nadir, rad.
double offNadirAngle(const Vec3& rEci, const Vec3& tEci);

struct PointingGains {
    Mat3 Kp;  // N m per unit quaternion-vector error
    Mat3 Kd;  // N m s/rad
    double rateLimit = 0.5 * kDeg;  // rad/s, slew rate cap (see pointingControl)
    // Second-order closed-loop design per axis: Kp = 2 wn^2 J, Kd = 2 zeta wn J
    // (the factor 2 on Kp because the quaternion vector is about half the angle).
    static PointingGains fromBandwidth(const Mat3& J, double wn, double zeta, double rateLimit);
};

struct PointingErrors {
    Vec3 attErr;  // vector part of q_RB (w >= 0), about half the error angle per axis
    Vec3 rateErr; // body rate minus reference rate, body frame
};

// Returns the commanded wheel dh/dt (N m). Rate-limited PD:
//   w_cmd = -sat((wn/zeta) e, rateLimit),  tau = -Kd (w_err - w_cmd)
// which equals tau = -Kp e - Kd w_err while the saturation is inactive
// (Kp = (wn/zeta) Kd). Large slews then cruise at rateLimit instead of
// spinning up past the star tracker's rate limit. The wheel command also
// cancels the gyroscopic term and absorbs tauFeedforward, a known external
// torque (here the magnetorquer torque m x B_meas), so that
// J w_dot = tau + (tau_ext - tauFeedforward).
Vec3 pointingControl(const PointingGains& g, const Mat3& J, const Quat& qIB, const Vec3& wB, const Vec3& hWheel,
                     const Reference& ref, const Vec3& tauFeedforward, double torqueMax, PointingErrors* errs);

// Cross-product momentum dumping: m = k (h x B) / |B|^2. The torquer torque
// m x B is the component of -k h perpendicular to B; the pointing loop then
// moves that momentum out of the wheels.
Vec3 momentumDump(const Vec3& hWheel, const Vec3& hTarget, const Vec3& magBody, double gain, double dipoleMax);

}  // namespace adcs
