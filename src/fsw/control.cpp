#include "adcs/fsw/control.hpp"

#include <cmath>

namespace adcs {

Vec3 Bdot::step(const Vec3& magBody, double dt) {
    const double bn = norm(magBody);
    if (bn <= 0.0) return Vec3::zeros();
    const Vec3 b = magBody / bn;
    if (!havePrev_) {
        prev_ = b;
        bdotFilt_ = Vec3::zeros();
        havePrev_ = true;
        return Vec3::zeros();
    }
    const Vec3 raw = (b - prev_) / dt;
    prev_ = b;
    const double alpha = std::exp(-dt / tau_);
    bdotFilt_ = alpha * bdotFilt_ + (1.0 - alpha) * raw;
    return clampUniform(bdotFilt_ * (-k_ / bn), mMax_);
}

double Bdot::recommendedGain(double orbitRate, double geomagIncRad, double jMin) {
    return 2.0 * orbitRate * (1.0 + std::sin(geomagIncRad)) * jMin;
}

Reference nadirReference(const Vec3& rEci, const Vec3& vEci) {
    const Vec3 hOrb = cross(rEci, vEci);
    const Vec3 o3 = -normalized(rEci);
    const Vec3 o2 = -normalized(hOrb);
    const Vec3 o1 = cross(o2, o3);
    Mat3 R;  // columns are the reference axes in ECI
    for (int i = 0; i < 3; ++i) {
        R(i, 0) = o1[i];
        R(i, 1) = o2[i];
        R(i, 2) = o3[i];
    }
    const double rn = norm(rEci);
    Reference ref;
    ref.qIR = fromDcm(R);
    ref.wR = transpose(R) * (hOrb / (rn * rn));
    return ref;
}

Quat targetReference(const Vec3& rEci, const Vec3& vEci, const Vec3& tEci) {
    const Vec3 z = normalized(tEci - rEci);
    const Vec3 x = normalized(vEci - dot(vEci, z) * z);
    const Vec3 y = cross(z, x);
    Mat3 R;
    for (int i = 0; i < 3; ++i) {
        R(i, 0) = x[i];
        R(i, 1) = y[i];
        R(i, 2) = z[i];
    }
    return fromDcm(R);
}

double offNadirAngle(const Vec3& rEci, const Vec3& tEci) {
    const double c = dot(normalized(tEci - rEci), -normalized(rEci));
    return std::acos(std::fmax(-1.0, std::fmin(1.0, c)));
}

PointingGains PointingGains::fromBandwidth(const Mat3& J, double wn, double zeta, double rateLimit) {
    return PointingGains{(2.0 * wn * wn) * J, (2.0 * zeta * wn) * J, rateLimit};
}

Vec3 pointingControl(const PointingGains& g, const Mat3& J, const Quat& qIB, const Vec3& wB, const Vec3& hWheel,
                     const Reference& ref, const Vec3& tauFeedforward, double torqueMax, PointingErrors* errs) {
    const Quat qRB = positive(conj(ref.qIR) * qIB);
    const Vec3 e = qRB.vec();
    const Vec3 wRefB = transpose(dcm(qRB)) * ref.wR;
    const Vec3 wErr = wB - wRefB;
    if (errs) *errs = PointingErrors{e, wErr};
    // Kd^-1 Kp e, i.e. (wn/zeta) e for gains from fromBandwidth.
    Mat3 KdInv;
    inverse3(g.Kd, KdInv);
    const Vec3 wCmd = -clampUniform(KdInv * (g.Kp * e), g.rateLimit);
    const Vec3 tau = -(g.Kd * (wErr - wCmd));
    const Vec3 hdot = -tau - cross(wB, J * wB + hWheel) + tauFeedforward;
    return clampUniform(hdot, torqueMax);
}

Vec3 momentumDump(const Vec3& hWheel, const Vec3& hTarget, const Vec3& magBody, double gain, double dipoleMax) {
    const double b2 = dot(magBody, magBody);
    if (b2 <= 0.0) return Vec3::zeros();
    const Vec3 m = (gain / b2) * cross(hWheel - hTarget, magBody);
    return clampUniform(m, dipoleMax);
}

}  // namespace adcs
