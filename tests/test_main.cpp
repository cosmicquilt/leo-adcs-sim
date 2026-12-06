// Unit and integration tests. No framework: each CHECK prints on failure
// and the process exit code is the number of failures.
#include <cmath>
#include <cstdio>
#include <random>
#include <string>

#include "adcs/dynamics.hpp"
#include "adcs/env.hpp"
#include "adcs/fsw/control.hpp"
#include "adcs/fsw/mekf.hpp"
#include "adcs/scenario.hpp"
#include "adcs/sensors.hpp"

using namespace adcs;

static int g_failures = 0;
static int g_checks = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        ++g_checks;                                                              \
        if (!(cond)) {                                                           \
            ++g_failures;                                                        \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);          \
        }                                                                        \
    } while (0)

#define CHECK_NEAR(a, b, tol)                                                    \
    do {                                                                         \
        ++g_checks;                                                              \
        const double va_ = (a), vb_ = (b);                                       \
        if (!(std::fabs(va_ - vb_) <= (tol))) {                                  \
            ++g_failures;                                                        \
            std::printf("FAIL %s:%d: %s = %.6g, %s = %.6g (tol %.3g)\n", __FILE__, \
                        __LINE__, #a, va_, #b, vb_, static_cast<double>(tol));   \
        }                                                                        \
    } while (0)

static double vecErr(const Vec3& a, const Vec3& b) { return norm(a - b); }

static void testQuaternions() {
    const Quat q = fromRotVec(vec3(0, 0, kPi / 2));
    CHECK(vecErr(dcm(q) * vec3(1, 0, 0), vec3(0, 1, 0)) < 1e-12);

    const Vec3 th = vec3(0.3, -1.1, 0.7);
    CHECK(vecErr(toRotVec(fromRotVec(th)), th) < 1e-12);

    const Quat a = normalized(Quat{0.3, -0.5, 0.2, 0.8});
    const Quat b = fromDcm(dcm(a));
    CHECK(angleBetween(a, b) < 1e-9);

    // Composition matches matrix products.
    const Quat c = normalized(Quat{-0.1, 0.4, 0.9, -0.2});
    const Mat3 lhs = dcm(a * c);
    const Mat3 rhs = dcm(a) * dcm(c);
    double maxDiff = 0;
    for (int i = 0; i < 9; ++i) maxDiff = std::fmax(maxDiff, std::fabs(lhs.m[i] - rhs.m[i]));
    CHECK(maxDiff < 1e-12);

    Mat3 inv;
    const Mat3 J = Mat3{{2.5, 0.1, -0.05, 0.1, 3.0, 0.02, -0.05, 0.02, 2.0}};
    CHECK(inverse3(J, inv));
    const Mat3 I = J * inv;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) CHECK_NEAR(I(i, j), i == j ? 1.0 : 0.0, 1e-12);
}

static void testOrbit() {
    OrbitState s = circularOrbit(550e3, 97.6 * kDeg, 0.3, 0.0);
    const double a = kREarth + 550e3;
    const double period = 2 * kPi * std::sqrt(a * a * a / kMuEarth);
    const double e0 = 0.5 * dot(s.v, s.v) - kMuEarth / norm(s.r);
    const OrbitState s0 = s;
    const int n = static_cast<int>(std::lround(period));
    const double dt = period / n;
    for (int i = 0; i < n; ++i) s = propagateOrbit(s, dt, false);
    const double e1 = 0.5 * dot(s.v, s.v) - kMuEarth / norm(s.r);
    CHECK(std::fabs((e1 - e0) / e0) < 1e-9);
    CHECK(vecErr(s.r, s0.r) < 1.0);  // back to the start within 1 m after one period
}

static void testDipole() {
    DipoleModel m;
    m.poleLatDeg = 90.0;  // aligned with the Earth's spin axis for an easy check
    const Mat3 R = ecefToEci(m.epochJd);
    const Vec3 north = R * vec3(0, 0, 1);
    const Vec3 bEq = dipoleFieldEci(m, R * vec3(kREarth, 0, 0), 0.0);
    const Vec3 bPole = dipoleFieldEci(m, R * vec3(0, 0, kREarth), 0.0);
    CHECK_NEAR(norm(bEq), m.b0, 1e-12);
    CHECK_NEAR(norm(bPole), 2 * m.b0, 1e-12);
    CHECK(dot(bPole, north) < 0);  // points into the ground at the north pole
    CHECK(dot(bEq, north) > 0);    // points north at the equator
    // 1/r^3 falloff
    const Vec3 bFar = dipoleFieldEci(m, R * vec3(2 * kREarth, 0, 0), 0.0);
    CHECK_NEAR(norm(bFar), m.b0 / 8, 1e-12);
}

static void testEarthOrientation() {
    // GMST at J2000.0 is 280.46061837 deg (Vallado). Precession is zero there,
    // so the ECEF x axis must sit at that angle in the J2000 equator.
    const Vec3 x = ecefToEci(2451545.0) * vec3(1, 0, 0);
    CHECK_NEAR(std::atan2(x[1], x[0]) / kDeg + 360.0, 280.46061837, 1e-6);
    // About 26 years later, precession tilts the pole by about 0.14 deg (2004" per century).
    const Mat3 R = ecefToEci(2461267.5);
    const Vec3 pole = R * vec3(0, 0, 1);
    CHECK_NEAR(std::acos(pole[2]) / kArcsec, 2004.3109 * 0.2662, 1.0);
    const Mat3 I = R * transpose(R);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) CHECK_NEAR(I(i, j), i == j ? 1.0 : 0.0, 1e-12);
    // WGS-84: polar radius 6356752.3 m.
    CHECK_NEAR(norm(geodeticToEcef(90.0, 0.0, 0.0)), 6356752.3, 0.1);
    CHECK_NEAR(norm(geodeticToEcef(0.0, 37.0, 100.0)), kREarth + 100.0, 1e-6);
}

static void testTorqueFreeConservation() {
    // No environment torques; wheels exchange momentum with the body.
    SpacecraftParams p;
    p.J = Mat3{{2.5, 0.1, -0.05, 0.1, 3.0, 0.02, -0.05, 0.02, 2.0}};
    p.gravityGradient = false;
    p.residualDipole = Vec3::zeros();
    p.wheelMomentumMax = 1e9;
    AttitudeState x{normalized(Quat{0.9, 0.1, -0.3, 0.2}), vec3(0.05, -0.03, 0.08), vec3(0.01, 0.02, -0.015)};
    const Vec3 r = vec3(7e6, 0, 0), b = Vec3::zeros();
    const Vec3 H0 = dcm(x.q) * (p.J * x.w + x.h);

    // Phase 1: wheels coasting, so rotational kinetic energy of the body is conserved too.
    Actuation coast{Vec3::zeros(), Vec3::zeros()};
    const double T0 = 0.5 * dot(x.w, p.J * x.w);
    for (int i = 0; i < 60000; ++i) x = propagateAttitude(p, x, coast, r, b, 0.01);
    const double T1 = 0.5 * dot(x.w, p.J * x.w);
    CHECK(std::fabs(T1 - T0) / T0 < 1e-9);
    CHECK(norm(dcm(x.q) * (p.J * x.w + x.h) - H0) / norm(H0) < 1e-9);

    // Phase 2: wheels torquing (internal torque), inertial momentum still conserved.
    Actuation spin{vec3(1e-3, -5e-4, 2e-4), Vec3::zeros()};
    for (int i = 0; i < 30000; ++i) x = propagateAttitude(p, x, spin, r, b, 0.01);
    CHECK(norm(dcm(x.q) * (p.J * x.w + x.h) - H0) / norm(H0) < 1e-9);
}

static void testGravityGradient() {
    SpacecraftParams p;
    p.residualDipole = Vec3::zeros();
    const Vec3 b = Vec3::zeros(), m = Vec3::zeros();
    // r along a principal axis: no gravity-gradient torque.
    CHECK(norm(externalTorque(p, Quat{}, vec3(7e6, 0, 0), b, m)) < 1e-15);
    // Tilted 45 deg in the x-z plane: torque about y, magnitude 3 mu/(2 r^3) |Jx - Jz|.
    const Vec3 r = vec3(7e6, 0, 7e6) / std::sqrt(2.0);
    const Vec3 tau = externalTorque(p, Quat{}, r, b, m);
    const double expected = 1.5 * kMuEarth / std::pow(7e6, 3) * std::fabs(p.J(0, 0) - p.J(2, 2));
    CHECK_NEAR(std::fabs(tau[1]), expected, 1e-12);
    CHECK(std::fabs(tau[0]) < 1e-15 && std::fabs(tau[2]) < 1e-15);
}

static void testSaturation() {
    SpacecraftParams p;
    AttitudeState x{Quat{}, Vec3::zeros(), vec3(p.wheelMomentumMax, 0, 0)};
    const Actuation a = saturate(p, x, Actuation{vec3(1.0, -1.0, 0.001), vec3(100, -100, 1)});
    CHECK(a.wheelTorque[0] == 0.0);  // wheel x is at its momentum limit
    CHECK_NEAR(a.wheelTorque[1], -p.wheelTorqueMax, 0);
    CHECK_NEAR(a.wheelTorque[2], 0.001, 0);
    CHECK_NEAR(a.mtqDipole[0], p.mtqDipoleMax, 0);
    CHECK_NEAR(a.mtqDipole[1], -p.mtqDipoleMax, 0);
}

static void testNadirReference() {
    const OrbitState s = circularOrbit(550e3, 97.6 * kDeg, 0.4, 1.0);
    const Reference ref = nadirReference(s.r, s.v);
    const Vec3 zRef = dcm(ref.qIR) * vec3(0, 0, 1);
    CHECK(vecErr(zRef, -normalized(s.r)) < 1e-12);
    const double n = orbitalRate(s);
    CHECK(vecErr(ref.wR, vec3(0, -n, 0)) < 1e-12);
    const Vec3 xRef = dcm(ref.qIR) * vec3(1, 0, 0);
    CHECK(vecErr(xRef, normalized(s.v)) < 1e-9);  // along-track for a circular orbit
}

static void testMomentumDump() {
    const Vec3 h = vec3(0.05, -0.02, 0.03);
    const Vec3 B = vec3(2e-5, 1e-5, -3e-5);
    const Vec3 m = momentumDump(h, Vec3::zeros(), B, 1e-3, 100.0);
    const Vec3 tau = cross(m, B);
    // The torque equals -k times the part of h perpendicular to B.
    const Vec3 hPerp = h - dot(h, normalized(B)) * normalized(B);
    CHECK(vecErr(tau, -1e-3 * hPerp) < 1e-15);
}

static void testMekfConvergesOnBias() {
    // Static spacecraft, gyro with a constant unknown bias, star tracker at 2 Hz.
    std::mt19937_64 rng(7);
    const Quat qTrue = normalized(Quat{0.2, 0.5, -0.4, 0.7});
    const Vec3 bTrue = vec3(3e-4, -2e-4, 1e-4);
    Gyro gyro(5e-5, 1e-7, bTrue);
    StarTrackerParams stp;
    StarTracker st(stp);

    Mekf f;
    MekfParams mp;
    f.configure(mp);
    Quat q0;
    st.measure(qTrue, Vec3::zeros(), 0.0, rng, q0);
    f.initialize(q0, Vec3::zeros(), stp.sigma);

    const double dt = 0.1;
    for (int k = 1; k <= 20000; ++k) {
        f.propagate(gyro.measure(Vec3::zeros(), dt, rng), dt);
        Quat qm;
        if (k % 5 == 0 && st.measure(qTrue, Vec3::zeros(), k * dt, rng, qm)) f.updateAttitude(qm, stp.sigma);
    }
    const Vec3 bErr = f.bias() - gyro.bias();
    const Vec3 thErr = toRotVec(conj(f.attitude()) * qTrue);
    for (int i = 0; i < 3; ++i) {
        CHECK(std::fabs(bErr[i]) < 4.0 * std::sqrt(f.covariance()(i + 3, i + 3)));
        CHECK(std::fabs(thErr[i]) < 4.0 * std::sqrt(f.covariance()(i, i)));
    }
    CHECK(norm(bErr) < 1e-5);
}

static void testClosedLoop() {
    ScenarioConfig cfg;
    cfg.seed = 3;
    cfg.duration = 14000.0;
    cfg.logDt = 10.0;
    double lastPointErr = 1e9, lastRate = 1e9;
    const RunSummary s = runScenario(cfg, [&](const LogRow& r) {
        lastPointErr = angleBetween(r.qRef, r.truth.q);
        lastRate = norm(r.truth.w);
    });
    CHECK(s.detumbleEnd > 0.0);
    CHECK(s.pointStart >= s.detumbleEnd);
    CHECK(lastPointErr < 0.05 * kDeg);
    CHECK(lastRate < 0.1 * kDeg);
}

static void testConfigParsing() {
    ScenarioConfig cfg;
    std::string err;
    CHECK(applySetting(cfg, "alt_km", "600", err) && cfg.altitudeKm == 600.0);
    CHECK(applySetting(cfg, "st_sigma_arcsec", "5, 5, 30", err) && std::fabs(cfg.st.sigma[2] - 30 * kArcsec) < 1e-15);
    CHECK(!applySetting(cfg, "not_a_key", "1", err));
    CHECK(!applySetting(cfg, "alt_km", "abc", err));
}

int main() {
    testQuaternions();
    testOrbit();
    testDipole();
    testEarthOrientation();
    testTorqueFreeConservation();
    testGravityGradient();
    testSaturation();
    testNadirReference();
    testMomentumDump();
    testMekfConvergesOnBias();
    testConfigParsing();
    testClosedLoop();
    std::printf("%d checks, %d failures\n", g_checks, g_failures);
    return g_failures;
}
