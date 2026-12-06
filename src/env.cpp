#include "adcs/env.hpp"

#include <cmath>

namespace adcs {

Vec3 gravityAccel(const Vec3& r, bool useJ2) {
    const double rn = norm(r);
    const double r3 = rn * rn * rn;
    Vec3 a = r * (-kMuEarth / r3);
    if (useJ2) {
        const double z2 = (r[2] * r[2]) / (rn * rn);
        const double k = -1.5 * kJ2 * kMuEarth * kREarth * kREarth / (rn * rn * rn * rn);
        a[0] += k * (1.0 - 5.0 * z2) * r[0] / rn;
        a[1] += k * (1.0 - 5.0 * z2) * r[1] / rn;
        a[2] += k * (3.0 - 5.0 * z2) * r[2] / rn;
    }
    return a;
}

OrbitState propagateOrbit(const OrbitState& s, double dt, bool useJ2) {
    const Vec3 k1r = s.v;
    const Vec3 k1v = gravityAccel(s.r, useJ2);
    const Vec3 k2r = s.v + 0.5 * dt * k1v;
    const Vec3 k2v = gravityAccel(s.r + 0.5 * dt * k1r, useJ2);
    const Vec3 k3r = s.v + 0.5 * dt * k2v;
    const Vec3 k3v = gravityAccel(s.r + 0.5 * dt * k2r, useJ2);
    const Vec3 k4r = s.v + dt * k3v;
    const Vec3 k4v = gravityAccel(s.r + dt * k3r, useJ2);
    OrbitState out;
    out.r = s.r + (dt / 6.0) * (k1r + 2.0 * k2r + 2.0 * k3r + k4r);
    out.v = s.v + (dt / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v);
    return out;
}

OrbitState circularOrbit(double altitudeM, double incRad, double raanRad, double argLatRad) {
    const double a = kREarth + altitudeM;
    const double speed = std::sqrt(kMuEarth / a);
    // Position and velocity in the orbital plane, then rotate by inclination and RAAN.
    const Vec3 rP = vec3(a * std::cos(argLatRad), a * std::sin(argLatRad), 0.0);
    const Vec3 vP = vec3(-speed * std::sin(argLatRad), speed * std::cos(argLatRad), 0.0);
    const double ci = std::cos(incRad), si = std::sin(incRad);
    const double cO = std::cos(raanRad), sO = std::sin(raanRad);
    const Mat3 Rx = Mat3{{1, 0, 0, 0, ci, -si, 0, si, ci}};
    const Mat3 Rz = Mat3{{cO, -sO, 0, sO, cO, 0, 0, 0, 1}};
    const Mat3 R = Rz * Rx;
    return OrbitState{R * rP, R * vP};
}

double orbitalRate(const OrbitState& s) {
    const double rn = norm(s.r);
    return norm(cross(s.r, s.v)) / (rn * rn);
}

namespace {
// Coordinate-frame rotations (passive), as in Vallado.
Mat3 rot2(double a) {
    const double c = std::cos(a), s = std::sin(a);
    return Mat3{{c, 0, -s, 0, 1, 0, s, 0, c}};
}
Mat3 rot3(double a) {
    const double c = std::cos(a), s = std::sin(a);
    return Mat3{{c, s, 0, -s, c, 0, 0, 0, 1}};
}
}  // namespace

Mat3 ecefToEci(double jdUtc) {
    const double T = (jdUtc - 2451545.0) / 36525.0;
    // GMST in seconds of time (IAU 1982), then radians.
    double gmstSec = 67310.54841 + (876600.0 * 3600.0 + 8640184.812866) * T + 0.093104 * T * T -
                     6.2e-6 * T * T * T;
    gmstSec = std::fmod(gmstSec, 86400.0);
    const double gmst = gmstSec / 86400.0 * 2.0 * kPi;
    // IAU 1976 precession angles, arcsec.
    const double zeta = (2306.2181 * T + 0.30188 * T * T + 0.017998 * T * T * T) * kArcsec;
    const double z = (2306.2181 * T + 1.09468 * T * T + 0.018203 * T * T * T) * kArcsec;
    const double theta = (2004.3109 * T - 0.42665 * T * T - 0.041833 * T * T * T) * kArcsec;
    const Mat3 P = rot3(-z) * rot2(theta) * rot3(-zeta);  // J2000 -> mean of date
    // r_mod = rot3(-gmst) r_ecef;  r_j2000 = P^T r_mod
    return transpose(P) * rot3(-gmst);
}

Vec3 geodeticToEcef(double latDeg, double lonDeg, double heightM) {
    const double f = 1.0 / 298.257223563;
    const double e2 = f * (2.0 - f);
    const double lat = latDeg * kDeg, lon = lonDeg * kDeg;
    const double N = kREarth / std::sqrt(1.0 - e2 * std::sin(lat) * std::sin(lat));
    return vec3((N + heightM) * std::cos(lat) * std::cos(lon), (N + heightM) * std::cos(lat) * std::sin(lon),
                (N * (1.0 - e2) + heightM) * std::sin(lat));
}

Vec3 dipoleFieldEci(const DipoleModel& model, const Vec3& rEci, double t) {
    const double lat = model.poleLatDeg * kDeg;
    const double lon = model.poleLonDeg * kDeg;
    // The dipole moment points toward the southern geomagnetic pole.
    const Vec3 mEcef = vec3(-std::cos(lat) * std::cos(lon), -std::cos(lat) * std::sin(lon), -std::sin(lat));
    const Vec3 m = ecefToEci(model.epochJd + t / 86400.0) * mEcef;
    const double rn = norm(rEci);
    const Vec3 rhat = rEci / rn;
    const double scale = model.b0 * std::pow(kREarth / rn, 3);
    return scale * (3.0 * dot(m, rhat) * rhat - m);
}

}  // namespace adcs
