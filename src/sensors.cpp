#include "adcs/sensors.hpp"

#include <cmath>

namespace adcs {

namespace {
Vec3 gauss3(std::mt19937_64& rng) {
    std::normal_distribution<double> n(0.0, 1.0);
    const double x = n(rng), y = n(rng), z = n(rng);
    return vec3(x, y, z);
}
}  // namespace

Vec3 Gyro::measure(const Vec3& wTrue, double dt, std::mt19937_64& rng) {
    const Vec3 biasPrev = bias_;
    bias_ += (rrw_ * std::sqrt(dt)) * gauss3(rng);
    // Discrete gyro model (Crassidis & Junkins, Optimal Estimation of Dynamic Systems, 2nd ed., sec. 7.2.1).
    const double sv = std::sqrt(arw_ * arw_ / dt + rrw_ * rrw_ * dt / 12.0);
    return wTrue + 0.5 * (bias_ + biasPrev) + sv * gauss3(rng);
}

bool StarTracker::measure(const Quat& qTrue, const Vec3& wTrue, double t, std::mt19937_64& rng,
                          Quat& out) const {
    if (norm(wTrue) > p_.maxRate) return false;
    if (p_.outageEnd > p_.outageStart && t >= p_.outageStart && t < p_.outageEnd) return false;
    const Vec3 g = gauss3(rng);
    const Vec3 err = vec3(p_.sigma[0] * g[0], p_.sigma[1] * g[1], p_.sigma[2] * g[2]);
    out = normalized(qTrue * fromRotVec(err));
    return true;
}

Vec3 Magnetometer::measure(const Vec3& bBody, std::mt19937_64& rng) const {
    return bBody + bias_ + sigma_ * gauss3(rng);
}

}  // namespace adcs
