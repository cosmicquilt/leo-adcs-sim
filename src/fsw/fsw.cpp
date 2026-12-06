#include "adcs/fsw/fsw.hpp"

namespace adcs {

Fsw::Fsw(const FswConfig& cfg) : cfg_(cfg) {
    bdot_.configure(cfg_.bdotGain, cfg_.bdotFilterTau, cfg_.mtqDipoleMax);
    mekf_.configure(cfg_.mekf);
    gains_ = PointingGains::fromBandwidth(cfg_.J, cfg_.pointWn, cfg_.pointZeta, cfg_.slewRateLimit);
}

void Fsw::step(const FswInputs& in, FswOutputs& out) {
    const double dt = cfg_.dt;
    out.wheelTorque = Vec3::zeros();
    out.mtqDipole = Vec3::zeros();

    switch (mode_) {
        case Mode::Detumble: {
            out.mtqDipole = bdot_.step(in.mag, dt);
            lowRateTime_ = norm(in.gyro) < cfg_.detumbleExitRate ? lowRateTime_ + dt : 0.0;
            if (lowRateTime_ >= cfg_.detumbleExitTime) mode_ = Mode::Acquire;
            break;
        }
        case Mode::Acquire: {
            // Hold rates near zero with the wheels until a star-tracker fix arrives.
            const Vec3 w = in.gyro;
            const Vec3 tau = -(2.0 * cfg_.acquireDampWn) * (cfg_.J * w);
            out.wheelTorque = clampUniform(-tau - cross(w, cfg_.J * w + in.wheelMomentum), cfg_.wheelTorqueMax);
            if (in.stValid) {
                mekf_.initialize(in.st, Vec3::zeros(), cfg_.stSigma);
                lastStTime_ = in.t;
                mode_ = Mode::Point;
            }
            break;
        }
        case Mode::Point:
        case Mode::Track: {
            mekf_.propagate(in.gyro, dt);
            if (in.stValid) {
                if (mekf_.updateAttitude(in.st, cfg_.stSigma).accepted) {
                    stRejectRun_ = 0;
                    lastStTime_ = in.t;
                } else {
                    ++stRejected_;
                    // A run of rejections means the filter, not the sensor, is
                    // more likely wrong: re-initialize attitude from the star
                    // tracker and keep the bias estimate.
                    if (++stRejectRun_ >= cfg_.stRejectReset) {
                        mekf_.initialize(in.st, mekf_.bias(), cfg_.stSigma);
                        stRejectRun_ = 0;
                        lastStTime_ = in.t;
                        ++resets_;
                    }
                }
            }
            // Magnetometer as a backup: its reference comes from an onboard
            // field model whose error is correlated, not white, so it is only
            // used when star-tracker data is stale.
            const bool stStale = in.t - lastStTime_ > cfg_.magOnlyAfter;
            if (stStale && cfg_.magUpdateEvery > 0 &&
                cycle_ % static_cast<std::uint32_t>(cfg_.magUpdateEvery) == 0) {
                const Vec3 bRef = dipoleFieldEci(cfg_.fieldModel, in.rEci, in.t);
                if (!mekf_.updateVector(in.mag, bRef, cfg_.magSigmaUnit).accepted) ++magRejected_;
            }
            // Guidance: nadir, or the ground target while it is close enough to nadir.
            bool track = false;
            Vec3 tEci = Vec3::zeros();
            if (cfg_.trackMaxOffNadir > 0.0) {
                tEci = ecefToEci(cfg_.fieldModel.epochJd + in.t / 86400.0) * cfg_.targetEcef;
                const double off = offNadirAngle(in.rEci, tEci);
                const double limit = cfg_.trackMaxOffNadir + (mode_ == Mode::Track ? cfg_.trackHysteresis : 0.0);
                // Only targets on the near side of the Earth (line of sight above the horizon).
                track = off < limit && dot(tEci - in.rEci, tEci) < 0.0;
            }
            if (track) {
                const Quat q = targetReference(in.rEci, in.vEci, tEci);
                ref_.qIR = q;
                ref_.wR = havePrevTrackRef_ ? toRotVec(conj(prevTrackRef_) * q) / dt : Vec3::zeros();
                prevTrackRef_ = q;
                havePrevTrackRef_ = true;
                mode_ = Mode::Track;
            } else {
                ref_ = nadirReference(in.rEci, in.vEci);
                havePrevTrackRef_ = false;
                mode_ = Mode::Point;
            }
            const Vec3 w = mekf_.rate(in.gyro);
            out.mtqDipole = momentumDump(in.wheelMomentum, cfg_.dumpTarget, in.mag, cfg_.dumpGain, cfg_.mtqDipoleMax);
            const Vec3 tauMtq = cross(out.mtqDipole, in.mag);
            out.wheelTorque = pointingControl(gains_, cfg_.J, mekf_.attitude(), w, in.wheelMomentum, ref_, tauMtq,
                                              cfg_.wheelTorqueMax, nullptr);
            break;
        }
    }

    ++cycle_;
    out.mode = mode_;
    out.estValid = mekf_.initialized();
    out.qEst = mekf_.attitude();
    out.biasEst = mekf_.bias();
    out.P = mekf_.covariance();
    out.qRef = ref_.qIR;
    out.stRejected = stRejected_;
    out.magRejected = magRejected_;
    out.mekfResets = resets_;
}

}  // namespace adcs
