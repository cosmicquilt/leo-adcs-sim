// Truth-side sensor models. These own the random number generators; the
// flight software only ever sees their outputs.
#pragma once

#include <random>

#include "adcs/math.hpp"

namespace adcs {

// Rate gyro: angle random walk plus a bias that does a random walk
// (the Farrenkopf model used in Crassidis & Junkins).
class Gyro {
public:
    Gyro(double arw, double rrw, const Vec3& initialBias) : arw_(arw), rrw_(rrw), bias_(initialBias) {}
    // arw: rad/sqrt(s), rrw: rad/s^(3/2), dt: sample interval.
    Vec3 measure(const Vec3& wTrue, double dt, std::mt19937_64& rng);
    const Vec3& bias() const { return bias_; }

private:
    double arw_, rrw_;
    Vec3 bias_;
};

// Star tracker: body attitude with small-angle noise in body axes
// (boresight along body -z, away from the Earth, so the z/roll sigma is larger). It returns no
// solution above maxRate or inside an outage window.
struct StarTrackerParams {
    Vec3 sigma = vec3(10.0 * kArcsec, 10.0 * kArcsec, 60.0 * kArcsec);
    double maxRate = 1.0 * kDeg;  // rad/s
    double outageStart = -1.0;    // s; no outage if outageEnd <= outageStart
    double outageEnd = -1.0;
};

class StarTracker {
public:
    explicit StarTracker(const StarTrackerParams& p) : p_(p) {}
    bool measure(const Quat& qTrue, const Vec3& wTrue, double t, std::mt19937_64& rng, Quat& out) const;

private:
    StarTrackerParams p_;
};

// Three-axis magnetometer: white noise (T, per axis) and a constant bias.
class Magnetometer {
public:
    Magnetometer(double sigma, const Vec3& bias) : sigma_(sigma), bias_(bias) {}
    Vec3 measure(const Vec3& bBody, std::mt19937_64& rng) const;

private:
    double sigma_;
    Vec3 bias_;
};

}  // namespace adcs
