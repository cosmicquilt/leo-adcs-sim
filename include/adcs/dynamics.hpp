// Truth model: rigid spacecraft with three orthogonal reaction wheels and
// three magnetorquers, plus gravity-gradient and residual-dipole torques.
#pragma once

#include "adcs/math.hpp"

namespace adcs {

struct SpacecraftParams {
    Mat3 J = Mat3::diag(vec3(2.5, 3.0, 2.0));  // kg m^2, about the CM in body axes
    Vec3 residualDipole = vec3(0.02, -0.02, 0.03);  // A m^2
    double wheelTorqueMax = 0.01;   // N m, per wheel
    double wheelMomentumMax = 0.2;  // N m s, per wheel
    double mtqDipoleMax = 5.0;      // A m^2, per torquer
    bool gravityGradient = true;
};

struct AttitudeState {
    Quat q;  // q_IB, body to inertial
    Vec3 w;  // body rate relative to inertial, in body frame, rad/s
    Vec3 h;  // wheel angular momentum, in body frame, N m s
};

struct Actuation {
    Vec3 wheelTorque;  // commanded dh/dt of the wheels, N m (torque on the body is the negative)
    Vec3 mtqDipole;    // commanded magnetic dipole, A m^2
};

// Apply hardware limits: per-axis torque and dipole saturation, and stop a
// wheel from being driven further past its momentum limit.
Actuation saturate(const SpacecraftParams& p, const AttitudeState& s, const Actuation& cmd);

// External torque on the body (body frame) from the environment and torquers.
Vec3 externalTorque(const SpacecraftParams& p, const Quat& q, const Vec3& rEci, const Vec3& bEci,
                    const Vec3& mtqDipole);

// One RK4 step of attitude + wheel dynamics. Actuation is held constant over
// the step (zero-order hold); r and B are taken as constant over dt.
AttitudeState propagateAttitude(const SpacecraftParams& p, const AttitudeState& s, const Actuation& act,
                                const Vec3& rEci, const Vec3& bEci, double dt);

}  // namespace adcs
