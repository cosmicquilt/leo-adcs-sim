"""Time, frame and geometry helpers shared by the OpenSpace scripts.

The simulation's inertial frame is J2000 (see ecefToEci in src/env.cpp), which
is OpenSpace's "EarthInertial" node. Camera keyframes in a session recording
are in OpenSpace's world frame (GALACTIC), so camera math converts with
J2000_TO_GAL.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

import numpy as np

R_EQ = 6378137.0
R_POL = 6356752.314245
ARCSEC = math.pi / 180 / 3600
TT_MINUS_UTC = 69.184  # s, 37 leap seconds + 32.184 (valid 2017 onward)
J2000_JD = 2451545.0

# Rotation from J2000 equatorial to galactic coordinates (rows: galactic axes).
J2000_TO_GAL = np.array([
    [-0.0548755604162154, -0.8734370902348850, -0.4838350155487132],
    [+0.4941094278755837, -0.4448296299600112, +0.7469822444972189],
    [-0.8676661490190047, -0.1980763734312015, +0.4559837761750669],
])


def jd_from_utc(dt: datetime) -> float:
    return J2000_JD + (dt - datetime(2000, 1, 1, 12, tzinfo=timezone.utc)).total_seconds() / 86400.0


def utc_from_jd(jd: float) -> datetime:
    return datetime(2000, 1, 1, 12, tzinfo=timezone.utc) + timedelta(days=jd - J2000_JD)


def et_from_jd(jd_utc: float) -> float:
    """SPICE ephemeris time (TDB seconds past J2000), with TDB ~ TT."""
    return (jd_utc - J2000_JD) * 86400.0 + TT_MINUS_UTC


def utc_string(jd: float) -> str:
    """Keyframe key for OpenSpace timelines: YYYY-MM-DDTHH:MM:SS.sss (UTC)."""
    ms = round((jd - J2000_JD) * 86400.0 * 1000.0)  # whole milliseconds, so keys don't drift
    d = datetime(2000, 1, 1, 12, tzinfo=timezone.utc) + timedelta(milliseconds=ms)
    return d.strftime("%Y-%m-%dT%H:%M:%S.") + f"{d.microsecond // 1000:03d}"


def _rot2(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])


def _rot3(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])


def ecef_to_eci(jd_utc: float) -> np.ndarray:
    """Same model as ecefToEci in src/env.cpp: GMST (IAU 1982) + precession (IAU 1976)."""
    T = (jd_utc - J2000_JD) / 36525.0
    gmst_s = 67310.54841 + (876600.0 * 3600 + 8640184.812866) * T + 0.093104 * T**2 - 6.2e-6 * T**3
    gmst = math.fmod(gmst_s, 86400.0) / 86400.0 * 2 * math.pi
    zeta = (2306.2181 * T + 0.30188 * T**2 + 0.017998 * T**3) * ARCSEC
    z = (2306.2181 * T + 1.09468 * T**2 + 0.018203 * T**3) * ARCSEC
    theta = (2004.3109 * T - 0.42665 * T**2 - 0.041833 * T**3) * ARCSEC
    P = _rot3(-z) @ _rot2(theta) @ _rot3(-zeta)
    return P.T @ _rot3(-gmst)


def geocentric_lat(lat_deg):
    """Geocentric latitude of a point on the WGS-84 surface."""
    e2 = (1 / 298.257223563) * (2 - 1 / 298.257223563)
    return math.degrees(math.atan((1 - e2) * math.tan(math.radians(lat_deg))))


def geodetic_to_ecef(lat_deg, lon_deg, h=0.0):
    f = 1 / 298.257223563
    e2 = f * (2 - f)
    lat, lon = math.radians(lat_deg), math.radians(lon_deg)
    N = R_EQ / math.sqrt(1 - e2 * math.sin(lat) ** 2)
    return np.array([(N + h) * math.cos(lat) * math.cos(lon), (N + h) * math.cos(lat) * math.sin(lon),
                     (N * (1 - e2) + h) * math.sin(lat)])


def dipole_eci(r_eci, jd_utc, b0=2.98e-5, pole_lat=80.65, pole_lon=-72.68):
    """Truth dipole field (T), same as dipoleFieldEci in src/env.cpp with the default model."""
    lat, lon = math.radians(pole_lat), math.radians(pole_lon)
    m = ecef_to_eci(jd_utc) @ -np.array([math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat)])
    rn = np.linalg.norm(r_eci)
    rh = r_eci / rn
    return b0 * (6378137.0 / rn) ** 3 * (3 * (m @ rh) * rh - m)


def quat_to_dcm(q):
    """Hamilton (w, x, y, z), body -> inertial, same as dcm() in math.hpp. q: (..., 4)."""
    q = np.asarray(q, dtype=float)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = np.empty(q.shape[:-1] + (3, 3))
    R[..., 0, 0] = 1 - 2 * (y * y + z * z)
    R[..., 0, 1] = 2 * (x * y - w * z)
    R[..., 0, 2] = 2 * (x * z + w * y)
    R[..., 1, 0] = 2 * (x * y + w * z)
    R[..., 1, 1] = 1 - 2 * (x * x + z * z)
    R[..., 1, 2] = 2 * (y * z - w * x)
    R[..., 2, 0] = 2 * (x * z - w * y)
    R[..., 2, 1] = 2 * (y * z + w * x)
    R[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def ray_ellipsoid(r_eci, d_eci, jd_utc, radii=(R_EQ, R_EQ, R_POL)):
    """First intersection of the ray r + s d (s > 0) with the WGS-84 ellipsoid,
    in J2000, or None if it misses. Works in the Earth-fixed frame, where the
    ellipsoid's axes are known."""
    R = ecef_to_eci(jd_utc)
    p, d = R.T @ r_eci, R.T @ d_eci
    sc = 1.0 / np.asarray(radii, dtype=float)
    ps, ds = p * sc, d * sc
    a, b, c = ds @ ds, 2 * ps @ ds, ps @ ps - 1
    disc = b * b - 4 * a * c
    if disc < 0:
        return None
    s = (-b - math.sqrt(disc)) / (2 * a)
    if s <= 0:
        return None
    return R @ (p + s * d)


def look_quat(forward, up):
    """Camera orientation quaternion (w, x, y, z), camera -z along forward and
    +y toward up, in whatever frame forward/up are given (here: galactic)."""
    f = forward / np.linalg.norm(forward)
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    m = np.column_stack([r, u, -f])
    tr = np.trace(m)
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(m)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = math.sqrt(1.0 + m[i, i] - m[j, j] - m[k, k]) * 2
        q = [0.0] * 4
        q[0] = (m[k, j] - m[j, k]) / s
        q[1 + i] = 0.25 * s
        q[1 + j] = (m[j, i] + m[i, j]) / s
        q[1 + k] = (m[k, i] + m[i, k]) / s
    q = np.array(q)
    return q / np.linalg.norm(q)


def smooth(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)
