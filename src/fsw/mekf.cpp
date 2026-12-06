#include "adcs/fsw/mekf.hpp"

namespace adcs {

void Mekf::initialize(const Quat& q, const Vec3& bias, const Vec3& attSigma) {
    q_ = normalized(q);
    b_ = bias;
    P_ = Mat6::zeros();
    for (int i = 0; i < 3; ++i) {
        const double sa = attSigma[i] + p_.initAttSigma;
        P_(i, i) = sa * sa;
        P_(i + 3, i + 3) = p_.initBiasSigma * p_.initBiasSigma;
    }
    init_ = true;
}

void Mekf::propagate(const Vec3& gyro, double dt) {
    const Vec3 w = gyro - b_;
    q_ = normalized(q_ * fromRotVec(w * dt));

    // Error-state Jacobian F = [-[w x], -I; 0, 0], discretized to second order.
    Mat6 F = Mat6::zeros();
    setBlock(F, 0, 0, -skew(w));
    setBlock(F, 0, 3, -Mat3::identity());
    const Mat6 Fdt = F * dt;
    const Mat6 Phi = Mat6::identity() + Fdt + 0.5 * (Fdt * Fdt);

    // Process noise for the ARW + bias random-walk gyro model.
    const double sv2 = p_.gyroArw * p_.gyroArw;
    const double su2 = p_.gyroRrw * p_.gyroRrw;
    Mat6 Qd = Mat6::zeros();
    for (int i = 0; i < 3; ++i) {
        Qd(i, i) = sv2 * dt + su2 * dt * dt * dt / 3.0;
        Qd(i, i + 3) = Qd(i + 3, i) = -su2 * dt * dt / 2.0;
        Qd(i + 3, i + 3) = su2 * dt;
    }
    P_ = Phi * P_ * transpose(Phi) + Qd;
    P_ = 0.5 * (P_ + transpose(P_));
}

MekfUpdateResult Mekf::update(const Vec3& z, const Mat<3, 6>& H, const Mat3& R) {
    const Mat<6, 3> PHt = P_ * transpose(H);
    const Mat3 S = H * PHt + R;
    Mat3 Sinv;
    if (!inverse3(S, Sinv)) return {false, 0.0};
    const double chi2 = dot(z, Sinv * z);
    if (p_.gateChi2 > 0.0 && chi2 > p_.gateChi2) return {false, chi2};

    const Mat<6, 3> K = PHt * Sinv;
    const Vec6 dx = K * z;
    // Joseph form keeps P symmetric positive definite.
    const Mat6 IKH = Mat6::identity() - K * H;
    P_ = IKH * P_ * transpose(IKH) + K * R * transpose(K);
    P_ = 0.5 * (P_ + transpose(P_));

    // Fold the error into the reference quaternion and bias, then reset dx to 0.
    q_ = normalized(q_ * fromRotVec(vec3(dx[0], dx[1], dx[2])));
    b_ += vec3(dx[3], dx[4], dx[5]);
    return {true, chi2};
}

MekfUpdateResult Mekf::updateAttitude(const Quat& qMeas, const Vec3& sigma) {
    const Vec3 z = toRotVec(conj(q_) * qMeas);
    Mat<3, 6> H = Mat<3, 6>::zeros();
    setBlock(H, 0, 0, Mat3::identity());
    const Mat3 R = Mat3::diag(vec3(sigma[0] * sigma[0], sigma[1] * sigma[1], sigma[2] * sigma[2]));
    return update(z, H, R);
}

MekfUpdateResult Mekf::updateVector(const Vec3& measBody, const Vec3& refInertial, double sigma) {
    const Vec3 predicted = transpose(dcm(q_)) * normalized(refInertial);
    const Vec3 z = normalized(measBody) - predicted;
    // b_B = R(q)^T b_I with R(q) = R(q_est)(I + [dtheta x])  =>  d b_B / d dtheta = [b_B x].
    Mat<3, 6> H = Mat<3, 6>::zeros();
    setBlock(H, 0, 0, skew(predicted));
    const Mat3 R = Mat3::identity() * (sigma * sigma);
    return update(z, H, R);
}

}  // namespace adcs
