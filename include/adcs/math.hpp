// Fixed-size linear algebra and quaternions.
//
// Everything here lives on the stack: no heap allocation, no exceptions,
// no virtual dispatch. Sizes are template parameters so mismatched
// dimensions fail at compile time.
//
// Quaternion convention: Hamilton, scalar first, q = [w, x, y, z].
// An attitude quaternion q_IB maps body-frame vectors into the inertial
// frame: v_I = R(q_IB) v_B, and the kinematics are q_dot = 0.5 q (x) [0, w_B].
#pragma once

#include <cmath>
#include <cstddef>

namespace adcs {

template <std::size_t R, std::size_t C>
struct Mat {
    double m[R * C];  // row-major

    double& operator()(std::size_t i, std::size_t j) { return m[i * C + j]; }
    double operator()(std::size_t i, std::size_t j) const { return m[i * C + j]; }
    // Flat indexing, mainly for column vectors.
    double& operator[](std::size_t i) { return m[i]; }
    double operator[](std::size_t i) const { return m[i]; }

    static Mat zeros() {
        Mat r{};
        return r;
    }
    static Mat identity() {
        Mat r{};
        for (std::size_t i = 0; i < (R < C ? R : C); ++i) r(i, i) = 1.0;
        return r;
    }
    static Mat diag(const Mat<R, 1>& d) {
        static_assert(R == C, "diag needs a square matrix");
        Mat r{};
        for (std::size_t i = 0; i < R; ++i) r(i, i) = d[i];
        return r;
    }
};

using Vec3 = Mat<3, 1>;
using Mat3 = Mat<3, 3>;
using Vec6 = Mat<6, 1>;
using Mat6 = Mat<6, 6>;

inline Vec3 vec3(double x, double y, double z) { return Vec3{{x, y, z}}; }

template <std::size_t R, std::size_t C>
Mat<R, C> operator+(const Mat<R, C>& a, const Mat<R, C>& b) {
    Mat<R, C> r;
    for (std::size_t i = 0; i < R * C; ++i) r.m[i] = a.m[i] + b.m[i];
    return r;
}
template <std::size_t R, std::size_t C>
Mat<R, C> operator-(const Mat<R, C>& a, const Mat<R, C>& b) {
    Mat<R, C> r;
    for (std::size_t i = 0; i < R * C; ++i) r.m[i] = a.m[i] - b.m[i];
    return r;
}
template <std::size_t R, std::size_t C>
Mat<R, C> operator-(const Mat<R, C>& a) {
    Mat<R, C> r;
    for (std::size_t i = 0; i < R * C; ++i) r.m[i] = -a.m[i];
    return r;
}
template <std::size_t R, std::size_t C>
Mat<R, C> operator*(double s, const Mat<R, C>& a) {
    Mat<R, C> r;
    for (std::size_t i = 0; i < R * C; ++i) r.m[i] = s * a.m[i];
    return r;
}
template <std::size_t R, std::size_t C>
Mat<R, C> operator*(const Mat<R, C>& a, double s) {
    return s * a;
}
template <std::size_t R, std::size_t C>
Mat<R, C> operator/(const Mat<R, C>& a, double s) {
    return (1.0 / s) * a;
}
template <std::size_t R, std::size_t C>
Mat<R, C>& operator+=(Mat<R, C>& a, const Mat<R, C>& b) {
    for (std::size_t i = 0; i < R * C; ++i) a.m[i] += b.m[i];
    return a;
}
template <std::size_t R, std::size_t C>
Mat<R, C>& operator-=(Mat<R, C>& a, const Mat<R, C>& b) {
    for (std::size_t i = 0; i < R * C; ++i) a.m[i] -= b.m[i];
    return a;
}

template <std::size_t R, std::size_t K, std::size_t C>
Mat<R, C> operator*(const Mat<R, K>& a, const Mat<K, C>& b) {
    Mat<R, C> r{};
    for (std::size_t i = 0; i < R; ++i)
        for (std::size_t k = 0; k < K; ++k) {
            const double aik = a(i, k);
            for (std::size_t j = 0; j < C; ++j) r(i, j) += aik * b(k, j);
        }
    return r;
}

template <std::size_t R, std::size_t C>
Mat<C, R> transpose(const Mat<R, C>& a) {
    Mat<C, R> r;
    for (std::size_t i = 0; i < R; ++i)
        for (std::size_t j = 0; j < C; ++j) r(j, i) = a(i, j);
    return r;
}

// Copy a sub-block out of / into a larger matrix.
template <std::size_t BR, std::size_t BC, std::size_t R, std::size_t C>
Mat<BR, BC> block(const Mat<R, C>& a, std::size_t i0, std::size_t j0) {
    Mat<BR, BC> r;
    for (std::size_t i = 0; i < BR; ++i)
        for (std::size_t j = 0; j < BC; ++j) r(i, j) = a(i0 + i, j0 + j);
    return r;
}
template <std::size_t BR, std::size_t BC, std::size_t R, std::size_t C>
void setBlock(Mat<R, C>& a, std::size_t i0, std::size_t j0, const Mat<BR, BC>& b) {
    for (std::size_t i = 0; i < BR; ++i)
        for (std::size_t j = 0; j < BC; ++j) a(i0 + i, j0 + j) = b(i, j);
}

inline double dot(const Vec3& a, const Vec3& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
inline double norm(const Vec3& a) { return std::sqrt(dot(a, a)); }
inline Vec3 normalized(const Vec3& a) {
    const double n = norm(a);
    return n > 0.0 ? a / n : a;
}
inline Vec3 cross(const Vec3& a, const Vec3& b) {
    return vec3(a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]);
}
// skew(a) * b == cross(a, b)
inline Mat3 skew(const Vec3& a) {
    return Mat3{{0.0, -a[2], a[1], a[2], 0.0, -a[0], -a[1], a[0], 0.0}};
}

// Inverse of a 3x3 matrix by the adjugate. Returns false if near-singular.
inline bool inverse3(const Mat3& a, Mat3& out) {
    const double c00 = a(1, 1) * a(2, 2) - a(1, 2) * a(2, 1);
    const double c01 = a(1, 2) * a(2, 0) - a(1, 0) * a(2, 2);
    const double c02 = a(1, 0) * a(2, 1) - a(1, 1) * a(2, 0);
    const double det = a(0, 0) * c00 + a(0, 1) * c01 + a(0, 2) * c02;
    if (std::fabs(det) < 1e-300) return false;
    const double s = 1.0 / det;
    out(0, 0) = c00 * s;
    out(0, 1) = (a(0, 2) * a(2, 1) - a(0, 1) * a(2, 2)) * s;
    out(0, 2) = (a(0, 1) * a(1, 2) - a(0, 2) * a(1, 1)) * s;
    out(1, 0) = c01 * s;
    out(1, 1) = (a(0, 0) * a(2, 2) - a(0, 2) * a(2, 0)) * s;
    out(1, 2) = (a(0, 2) * a(1, 0) - a(0, 0) * a(1, 2)) * s;
    out(2, 0) = c02 * s;
    out(2, 1) = (a(0, 1) * a(2, 0) - a(0, 0) * a(2, 1)) * s;
    out(2, 2) = (a(0, 0) * a(1, 1) - a(0, 1) * a(1, 0)) * s;
    return true;
}

// Scale a vector down (keeping its direction) so no component exceeds limit.
inline Vec3 clampUniform(const Vec3& v, double limit) {
    double maxAbs = 0.0;
    for (int i = 0; i < 3; ++i) maxAbs = std::fmax(maxAbs, std::fabs(v[i]));
    return maxAbs > limit ? v * (limit / maxAbs) : v;
}

// ---------------------------------------------------------------- quaternions

struct Quat {
    double w = 1.0, x = 0.0, y = 0.0, z = 0.0;
    Vec3 vec() const { return vec3(x, y, z); }
};

inline Quat operator*(const Quat& a, const Quat& b) {
    return Quat{a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
                a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
                a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
                a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w};
}
inline Quat conj(const Quat& q) { return Quat{q.w, -q.x, -q.y, -q.z}; }
inline Quat normalized(const Quat& q) {
    const double n = std::sqrt(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z);
    return Quat{q.w / n, q.x / n, q.y / n, q.z / n};
}
// Pick the representative with w >= 0 (q and -q are the same attitude).
inline Quat positive(const Quat& q) { return q.w < 0.0 ? Quat{-q.w, -q.x, -q.y, -q.z} : q; }

// Rotation matrix R(q): v_I = R(q_IB) v_B.
inline Mat3 dcm(const Quat& q) {
    const double w = q.w, x = q.x, y = q.y, z = q.z;
    return Mat3{{1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                 2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)}};
}

// Quaternion from a rotation vector (axis * angle).
inline Quat fromRotVec(const Vec3& th) {
    const double a = norm(th);
    if (a < 1e-8) return normalized(Quat{1.0, 0.5 * th[0], 0.5 * th[1], 0.5 * th[2]});
    const double s = std::sin(0.5 * a) / a;
    return Quat{std::cos(0.5 * a), s * th[0], s * th[1], s * th[2]};
}

// Rotation vector of q, angle in [0, pi].
inline Vec3 toRotVec(const Quat& qIn) {
    const Quat q = positive(qIn);
    const Vec3 v = q.vec();
    const double s = norm(v);
    if (s < 1e-12) return 2.0 * v;
    const double angle = 2.0 * std::atan2(s, q.w);
    return v * (angle / s);
}

// Quaternion from a rotation matrix (Shepperd's method).
inline Quat fromDcm(const Mat3& R) {
    const double tr = R(0, 0) + R(1, 1) + R(2, 2);
    Quat q;
    if (tr >= R(0, 0) && tr >= R(1, 1) && tr >= R(2, 2)) {
        const double s = 2.0 * std::sqrt(1.0 + tr);
        q = Quat{0.25 * s, (R(2, 1) - R(1, 2)) / s, (R(0, 2) - R(2, 0)) / s, (R(1, 0) - R(0, 1)) / s};
    } else if (R(0, 0) >= R(1, 1) && R(0, 0) >= R(2, 2)) {
        const double s = 2.0 * std::sqrt(1.0 + R(0, 0) - R(1, 1) - R(2, 2));
        q = Quat{(R(2, 1) - R(1, 2)) / s, 0.25 * s, (R(0, 1) + R(1, 0)) / s, (R(0, 2) + R(2, 0)) / s};
    } else if (R(1, 1) >= R(2, 2)) {
        const double s = 2.0 * std::sqrt(1.0 + R(1, 1) - R(0, 0) - R(2, 2));
        q = Quat{(R(0, 2) - R(2, 0)) / s, (R(0, 1) + R(1, 0)) / s, 0.25 * s, (R(1, 2) + R(2, 1)) / s};
    } else {
        const double s = 2.0 * std::sqrt(1.0 + R(2, 2) - R(0, 0) - R(1, 1));
        q = Quat{(R(1, 0) - R(0, 1)) / s, (R(0, 2) + R(2, 0)) / s, (R(1, 2) + R(2, 1)) / s, 0.25 * s};
    }
    return positive(normalized(q));
}

// Angle (rad) of the rotation taking attitude a to attitude b.
inline double angleBetween(const Quat& a, const Quat& b) { return norm(toRotVec(conj(a) * b)); }

constexpr double kPi = 3.14159265358979323846;
constexpr double kDeg = kPi / 180.0;
constexpr double kArcsec = kDeg / 3600.0;

}  // namespace adcs
