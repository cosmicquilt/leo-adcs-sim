// Orbit and geomagnetic field models.
//
// Shared by the truth simulation and the flight software. The FSW gets its
// own DipoleModel instance with slightly different coefficients so its field
// reference does not match the truth exactly.
#pragma once

#include "adcs/math.hpp"

namespace adcs {

constexpr double kMuEarth = 3.986004418e14;  // m^3/s^2
constexpr double kREarth = 6378137.0;        // m
constexpr double kJ2 = 1.08262668e-3;
constexpr double kOmegaEarth = 7.2921159e-5;  // rad/s

struct OrbitState {
    Vec3 r;  // ECI position, m
    Vec3 v;  // ECI velocity, m/s
};

// Two-body gravity, optionally with the J2 zonal term.
Vec3 gravityAccel(const Vec3& r, bool useJ2);

// One fixed-step RK4 step.
OrbitState propagateOrbit(const OrbitState& s, double dt, bool useJ2);

// Circular orbit from altitude, inclination, RAAN and argument of latitude.
OrbitState circularOrbit(double altitudeM, double incRad, double raanRad, double argLatRad);

double orbitalRate(const OrbitState& s);  // |r x v| / |r|^2, rad/s

// Earth-fixed to inertial (J2000) rotation at a UTC Julian date: Earth
// rotation from GMST (IAU 1982) and precession (IAU 1976). Nutation, polar
// motion and UT1-UTC are ignored (errors of order 20 arcsec). The simulation's
// inertial frame is J2000 so that it lines up with real ephemerides.
Mat3 ecefToEci(double jdUtc);

// Geodetic latitude/longitude (deg) and height (m) on the WGS-84 ellipsoid to ECEF (m).
Vec3 geodeticToEcef(double latDeg, double lonDeg, double heightM);

// Tilted centered dipole. Pole = north geomagnetic pole location in ECEF.
struct DipoleModel {
    double b0 = 2.98e-5;           // T, field magnitude at the equator, r = R_E
    double poleLatDeg = 80.65;     // geomagnetic north pole latitude
    double poleLonDeg = -72.68;    // geomagnetic north pole longitude
    double epochJd = 2461267.5;    // UTC Julian date at t = 0 (2026-08-15 00:00 UTC)
};

// Field vector in ECI (T) at ECI position r (m) and time t (s after the epoch).
Vec3 dipoleFieldEci(const DipoleModel& model, const Vec3& rEci, double t);

}  // namespace adcs
