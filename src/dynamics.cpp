#include "adcs/dynamics.hpp"

#include <cmath>

#include "adcs/env.hpp"

namespace adcs {

Actuation saturate(const SpacecraftParams& p, const AttitudeState& s, const Actuation& cmd) {
    Actuation out = cmd;
    for (int i = 0; i < 3; ++i) {
        double u = std::fmax(-p.wheelTorqueMax, std::fmin(p.wheelTorqueMax, cmd.wheelTorque[i]));
        if ((s.h[i] >= p.wheelMomentumMax && u > 0.0) || (s.h[i] <= -p.wheelMomentumMax && u < 0.0)) u = 0.0;
        out.wheelTorque[i] = u;
        out.mtqDipole[i] = std::fmax(-p.mtqDipoleMax, std::fmin(p.mtqDipoleMax, cmd.mtqDipole[i]));
    }
    return out;
}

Vec3 externalTorque(const SpacecraftParams& p, const Quat& q, const Vec3& rEci, const Vec3& bEci,
                    const Vec3& mtqDipole) {
    const Mat3 RT = transpose(dcm(q));  // inertial -> body
    const Vec3 bBody = RT * bEci;
    Vec3 tau = cross(mtqDipole + p.residualDipole, bBody);
    if (p.gravityGradient) {
        const Vec3 rB = RT * rEci;
        const double rn = norm(rB);
        tau += (3.0 * kMuEarth / (rn * rn * rn * rn * rn)) * cross(rB, p.J * rB);
    }
    return tau;
}

namespace {

struct Deriv {
    Quat qd;
    Vec3 wd;
    Vec3 hd;
};

Deriv derivative(const SpacecraftParams& p, const Mat3& Jinv, const AttitudeState& s, const Actuation& act,
                 const Vec3& rEci, const Vec3& bEci) {
    const Vec3 tauExt = externalTorque(p, s.q, rEci, bEci, act.mtqDipole);
    const Vec3 H = p.J * s.w + s.h;
    Deriv d;
    d.hd = act.wheelTorque;
    d.wd = Jinv * (tauExt - cross(s.w, H) - act.wheelTorque);
    const Quat qw = s.q * Quat{0.0, s.w[0], s.w[1], s.w[2]};
    d.qd = Quat{0.5 * qw.w, 0.5 * qw.x, 0.5 * qw.y, 0.5 * qw.z};
    return d;
}

AttitudeState addScaled(const AttitudeState& s, const Deriv& d, double k) {
    AttitudeState o;
    o.q = Quat{s.q.w + k * d.qd.w, s.q.x + k * d.qd.x, s.q.y + k * d.qd.y, s.q.z + k * d.qd.z};
    o.w = s.w + k * d.wd;
    o.h = s.h + k * d.hd;
    return o;
}

}  // namespace

AttitudeState propagateAttitude(const SpacecraftParams& p, const AttitudeState& s, const Actuation& act,
                                const Vec3& rEci, const Vec3& bEci, double dt) {
    Mat3 Jinv;
    inverse3(p.J, Jinv);
    const Deriv k1 = derivative(p, Jinv, s, act, rEci, bEci);
    const Deriv k2 = derivative(p, Jinv, addScaled(s, k1, 0.5 * dt), act, rEci, bEci);
    const Deriv k3 = derivative(p, Jinv, addScaled(s, k2, 0.5 * dt), act, rEci, bEci);
    const Deriv k4 = derivative(p, Jinv, addScaled(s, k3, dt), act, rEci, bEci);
    AttitudeState o;
    const double c = dt / 6.0;
    o.q = normalized(Quat{s.q.w + c * (k1.qd.w + 2 * k2.qd.w + 2 * k3.qd.w + k4.qd.w),
                          s.q.x + c * (k1.qd.x + 2 * k2.qd.x + 2 * k3.qd.x + k4.qd.x),
                          s.q.y + c * (k1.qd.y + 2 * k2.qd.y + 2 * k3.qd.y + k4.qd.y),
                          s.q.z + c * (k1.qd.z + 2 * k2.qd.z + 2 * k3.qd.z + k4.qd.z)});
    o.w = s.w + c * (k1.wd + 2.0 * k2.wd + 2.0 * k3.wd + k4.wd);
    o.h = s.h + c * (k1.hd + 2.0 * k2.hd + 2.0 * k3.hd + k4.hd);
    return o;
}

}  // namespace adcs
