#include "cssrlib/models/frames.hpp"
#include "cssrlib/core/constants.hpp"

#include <cmath>

namespace cssrlib::models {

using namespace core;
using namespace domain;

Eigen::Matrix3d Rx(double t) {
    const double ct = std::cos(t), st = std::sin(t);
    Eigen::Matrix3d M;
    M << 1.0, 0.0, 0.0,
        0.0, ct, st,
        0.0, -st, ct;
    return M;
}

Eigen::Matrix3d Ry(double t) {
    const double ct = std::cos(t), st = std::sin(t);
    Eigen::Matrix3d M;
    M << ct, 0.0, -st,
        0.0, 1.0, 0.0,
        st, 0.0, ct;
    return M;
}

Eigen::Matrix3d Rz(double t) {
    const double ct = std::cos(t), st = std::sin(t);
    Eigen::Matrix3d M;
    M << ct, st, 0.0,
        -st, ct, 0.0,
        0.0, 0.0, 1.0;
    return M;
}

std::pair<double, double> nut_iau1980(double t,
                                      const std::array<double, 5>& f) {
    static constexpr double nut[106][10] = {
        {0, 0, 0, 0, 1, -6798.4, -171996, -174.2, 92025, 8.9},
        {0, 0, 2, -2, 2, 182.6, -13187, -1.6, 5736, -3.1},
        {0, 0, 2, 0, 2, 13.7, -2274, -0.2, 977, -0.5},
        {0, 0, 0, 0, 2, -3399.2, 2062, 0.2, -895, 0.5},
        {0, -1, 0, 0, 0, -365.3, -1426, 3.4, 54, -0.1},
        {1, 0, 0, 0, 0, 27.6, 712, 0.1, -7, 0.0},
        {0, 1, 2, -2, 2, 121.7, -517, 1.2, 224, -0.6},
        {0, 0, 2, 0, 1, 13.6, -386, -0.4, 200, 0.0},
        {1, 0, 2, 0, 2, 9.1, -301, 0.0, 129, -0.1},
        {0, -1, 2, -2, 2, 365.2, 217, -0.5, -95, 0.3},
        {-1, 0, 0, 2, 0, 31.8, 158, 0.0, -1, 0.0},
        {0, 0, 2, -2, 1, 177.8, 129, 0.1, -70, 0.0},
        {-1, 0, 2, 0, 2, 27.1, 123, 0.0, -53, 0.0},
        {1, 0, 0, 0, 1, 27.7, 63, 0.1, -33, 0.0},
        {0, 0, 0, 2, 0, 14.8, 63, 0.0, -2, 0.0},
        {-1, 0, 2, 2, 2, 9.6, -59, 0.0, 26, 0.0},
        {-1, 0, 0, 0, 1, -27.4, -58, -0.1, 32, 0.0},
        {1, 0, 2, 0, 1, 9.1, -51, 0.0, 27, 0.0},
        {-2, 0, 0, 2, 0, -205.9, -48, 0.0, 1, 0.0},
        {-2, 0, 2, 0, 1, 1305.5, 46, 0.0, -24, 0.0},
        {0, 0, 2, 2, 2, 7.1, -38, 0.0, 16, 0.0},
        {2, 0, 2, 0, 2, 6.9, -31, 0.0, 13, 0.0},
        {2, 0, 0, 0, 0, 13.8, 29, 0.0, -1, 0.0},
        {1, 0, 2, -2, 2, 23.9, 29, 0.0, -12, 0.0},
        {0, 0, 2, 0, 0, 13.6, 26, 0.0, -1, 0.0},
        {0, 0, 2, -2, 0, 173.3, -22, 0.0, 0, 0.0},
        {-1, 0, 2, 0, 1, 27.0, 21, 0.0, -10, 0.0},
        {0, 2, 0, 0, 0, 182.6, 17, -0.1, 0, 0.0},
        {0, 2, 2, -2, 2, 91.3, -16, 0.1, 7, 0.0},
        {-1, 0, 0, 2, 1, 32.0, 16, 0.0, -8, 0.0},
        {0, 1, 0, 0, 1, 386.0, -15, 0.0, 9, 0.0},
        {1, 0, 0, -2, 1, -31.7, -13, 0.0, 7, 0.0},
        {0, -1, 0, 0, 1, -346.6, -12, 0.0, 6, 0.0},
        {2, 0, -2, 0, 0, -1095.2, 11, 0.0, 0, 0.0},
        {-1, 0, 2, 2, 1, 9.5, -10, 0.0, 5, 0.0},
        {1, 0, 2, 2, 2, 5.6, -8, 0.0, 3, 0.0},
        {0, -1, 2, 0, 2, 14.2, -7, 0.0, 3, 0.0},
        {0, 0, 2, 2, 1, 7.1, -7, 0.0, 3, 0.0},
        {1, 1, 0, -2, 0, -34.8, -7, 0.0, 0, 0.0},
        {0, 1, 2, 0, 2, 13.2, 7, 0.0, -3, 0.0},
        {-2, 0, 0, 2, 1, -199.8, -6, 0.0, 3, 0.0},
        {0, 0, 0, 2, 1, 14.8, -6, 0.0, 3, 0.0},
        {2, 0, 2, -2, 2, 12.8, 6, 0.0, -3, 0.0},
        {1, 0, 0, 2, 0, 9.6, 6, 0.0, 0, 0.0},
        {1, 0, 2, -2, 1, 23.9, 6, 0.0, -3, 0.0},
        {0, 0, 0, -2, 1, -14.7, -5, 0.0, 3, 0.0},
        {0, -1, 2, -2, 1, 346.6, -5, 0.0, 3, 0.0},
        {2, 0, 2, 0, 1, 6.9, -5, 0.0, 3, 0.0},
        {1, -1, 0, 0, 0, 29.8, 5, 0.0, 0, 0.0},
        {1, 0, 0, -1, 0, 411.8, -4, 0.0, 0, 0.0},
        {0, 0, 0, 1, 0, 29.5, -4, 0.0, 0, 0.0},
        {0, 1, 0, -2, 0, -15.4, -4, 0.0, 0, 0.0},
        {1, 0, -2, 0, 0, -26.9, 4, 0.0, 0, 0.0},
        {2, 0, 0, -2, 1, 212.3, 4, 0.0, -2, 0.0},
        {0, 1, 2, -2, 1, 119.6, 4, 0.0, -2, 0.0},
        {1, 1, 0, 0, 0, 25.6, -3, 0.0, 0, 0.0},
        {1, -1, 0, -1, 0, -3232.9, -3, 0.0, 0, 0.0},
        {-1, -1, 2, 2, 2, 9.8, -3, 0.0, 1, 0.0},
        {0, -1, 2, 2, 2, 7.2, -3, 0.0, 1, 0.0},
        {1, -1, 2, 0, 2, 9.4, -3, 0.0, 1, 0.0},
        {3, 0, 2, 0, 2, 5.5, -3, 0.0, 1, 0.0},
        {-2, 0, 2, 0, 2, 1615.7, -3, 0.0, 1, 0.0},
        {1, 0, 2, 0, 0, 9.1, 3, 0.0, 0, 0.0},
        {-1, 0, 2, 4, 2, 5.8, -2, 0.0, 1, 0.0},
        {1, 0, 0, 0, 2, 27.8, -2, 0.0, 1, 0.0},
        {-1, 0, 2, -2, 1, -32.6, -2, 0.0, 1, 0.0},
        {0, -2, 2, -2, 1, 6786.3, -2, 0.0, 1, 0.0},
        {-2, 0, 0, 0, 1, -13.7, -2, 0.0, 1, 0.0},
        {2, 0, 0, 0, 1, 13.8, 2, 0.0, -1, 0.0},
        {3, 0, 0, 0, 0, 9.2, 2, 0.0, 0, 0.0},
        {1, 1, 2, 0, 2, 8.9, 2, 0.0, -1, 0.0},
        {0, 0, 2, 1, 2, 9.3, 2, 0.0, -1, 0.0},
        {1, 0, 0, 2, 1, 9.6, -1, 0.0, 0, 0.0},
        {1, 0, 2, 2, 1, 5.6, -1, 0.0, 1, 0.0},
        {1, 1, 0, -2, 1, -34.7, -1, 0.0, 0, 0.0},
        {0, 1, 0, 2, 0, 14.2, -1, 0.0, 0, 0.0},
        {0, 1, 2, -2, 0, 117.5, -1, 0.0, 0, 0.0},
        {0, 1, -2, 2, 0, -329.8, -1, 0.0, 0, 0.0},
        {1, 0, -2, 2, 0, 23.8, -1, 0.0, 0, 0.0},
        {1, 0, -2, -2, 0, -9.5, -1, 0.0, 0, 0.0},
        {1, 0, 2, -2, 0, 32.8, -1, 0.0, 0, 0.0},
        {1, 0, 0, -4, 0, -10.1, -1, 0.0, 0, 0.0},
        {2, 0, 0, -4, 0, -15.9, -1, 0.0, 0, 0.0},
        {0, 0, 2, 4, 2, 4.8, -1, 0.0, 0, 0.0},
        {0, 0, 2, -1, 2, 25.4, -1, 0.0, 0, 0.0},
        {-2, 0, 2, 4, 2, 7.3, -1, 0.0, 1, 0.0},
        {2, 0, 2, 2, 2, 4.7, -1, 0.0, 0, 0.0},
        {0, -1, 2, 0, 1, 14.2, -1, 0.0, 0, 0.0},
        {0, 0, -2, 0, 1, -13.6, -1, 0.0, 0, 0.0},
        {0, 0, 4, -2, 2, 12.7, 1, 0.0, 0, 0.0},
        {0, 1, 0, 0, 2, 409.2, 1, 0.0, 0, 0.0},
        {1, 1, 2, -2, 2, 22.5, 1, 0.0, -1, 0.0},
        {3, 0, 2, -2, 2, 8.7, 1, 0.0, 0, 0.0},
        {-2, 0, 2, 2, 2, 14.6, 1, 0.0, -1, 0.0},
        {-1, 0, 0, 0, 2, -27.3, 1, 0.0, -1, 0.0},
        {0, 0, -2, 2, 1, -169.0, 1, 0.0, 0, 0.0},
        {0, 1, 2, 0, 1, 13.1, 1, 0.0, 0, 0.0},
        {-1, 0, 4, 0, 2, 9.1, 1, 0.0, 0, 0.0},
        {2, 1, 0, -2, 0, 131.7, 1, 0.0, 0, 0.0},
        {2, 0, 0, 2, 0, 7.1, 1, 0.0, 0, 0.0},
        {2, 0, 2, -2, 1, 12.8, 1, 0.0, -1, 0.0},
        {2, 0, -2, 0, 1, -943.2, 1, 0.0, 0, 0.0},
        {1, -1, 0, -2, 0, -29.3, 1, 0.0, 0, 0.0},
        {-1, 0, 0, 1, 1, -388.3, 1, 0.0, 0, 0.0},
        {-1, -1, 0, 2, 1, 35.0, 1, 0.0, 0, 0.0},
        {0, 1, 0, 1, 0, 27.3, 1, 0.0, 0, 0.0},
    };
    double dpsi = 0.0, deps = 0.0;
    for (int i = 0; i < 106; ++i) {
        double ang = 0.0;
        for (int j = 0; j < 5; ++j) ang += nut[i][j] * f[j];
        dpsi += (nut[i][6] + nut[i][7] * t) * std::sin(ang);
        deps += (nut[i][8] + nut[i][9] * t) * std::cos(ang);
    }
    dpsi *= 1e-4 * AS2R;
    deps *= 1e-4 * AS2R;
    return {dpsi, deps};
}

std::pair<double, gtime_t> time2sec(const gtime_t& time) {
    Epoch ep = time2epoch(time);
    const double sec = ep.hour * 3600.0 + ep.minute * 60.0 + ep.second;
    ep.hour = 0;
    ep.minute = 0;
    ep.second = 0.0;
    return {sec, epoch2time(ep)};
}

double utc2gmst(const gtime_t& t, double ut1_utc) {
    static const gtime_t t2000 = epoch2time(std::array<int, 6>{2000, 1, 1, 12, 0, 0});
    const gtime_t tut = timeadd(t, ut1_utc);
    const auto [ut, tut0] = time2sec(tut);
    const double t1 = timediff(tut0, t2000) / 86400.0 / 36525.0;
    const double t2 = t1 * t1;
    const double t3 = t2 * t1;
    const double gmst0 =
        24110.54841 + 8640184.812866 * t1 + 0.093104 * t2 - 6.2e-6 * t3;
    const double gmst = gmst0 + 1.002737909350795 * ut;
    return std::fmod(gmst, 86400.0) * M_PI / 43200.0;
}

Eigen::Matrix3d orb2ecef(const gtime_t& time, const Eigen::Vector3d& rs) {
    const auto [rsun, rmoon, gmst] = sunmoonpos(gpst2utc(time));
    (void)rmoon;
    (void)gmst;
    const Eigen::Vector3d ez = (-rs).normalized();
    const Eigen::Vector3d es = (rsun - rs).normalized();
    const Eigen::Vector3d ey = ez.cross(es).normalized();
    const Eigen::Vector3d ex = ey.cross(ez);
    Eigen::Matrix3d A;
    A.row(0) = ex.transpose();
    A.row(1) = ey.transpose();
    A.row(2) = ez.transpose();
    return A;
}

std::array<double, 5> ast_args(double t) {
    static constexpr double fc[5][5] = {
        {134.96340251, 1717915923.2178, 31.8792, 0.051635, -0.00024470},
        {357.52910918, 129596581.0481, -0.5532, 0.000136, -0.00001149},
        {93.27209062, 1739527262.8478, -12.7512, -0.001037, 0.00000417},
        {297.85019547, 1602961601.2090, -6.3706, 0.006593, -0.00003169},
        {125.04455501, -6962890.2665, 7.4722, 0.007702, -0.00005939},
    };
    const double tt[4] = {t, t * t, t * t * t, t * t * t * t};
    std::array<double, 5> f{};
    for (int i = 0; i < 5; ++i) {
        double v = fc[i][0] * 3600.0;
        for (int j = 0; j < 4; ++j) v += fc[i][j + 1] * tt[j];
        f[i] = std::fmod(v * AS2R, 2.0 * M_PI);
    }
    return f;
}

std::pair<Eigen::Matrix3d, double> eci2ecef(
    const gtime_t& tutc, const std::array<double, 5>& erpv) {
    static const gtime_t t2000 = epoch2time(std::array<int, 6>{2000, 1, 1, 12, 0, 0});
    const gtime_t tgps = utc2gpst(tutc);
    const double t = (timediff(tgps, t2000) + 19.0 + 32.184) / 86400.0 / 36525.0;
    const double t2 = t * t;
    const double t3 = t2 * t;
    const auto f = ast_args(t);

    const double ze = (2306.2181 * t + 0.30188 * t2 + 0.017998 * t3) * AS2R;
    const double th = (2004.3109 * t - 0.42665 * t2 - 0.041833 * t3) * AS2R;
    const double z = (2306.2181 * t + 1.09468 * t2 + 0.018203 * t3) * AS2R;
    const double eps = (84381.448 - 46.8150 * t - 0.00059 * t2 + 0.001813 * t3) * AS2R;
    const Eigen::Matrix3d P = Rz(-z) * Ry(th) * Rz(-ze);

    const auto [dpsi, deps] = nut_iau1980(t, f);
    const Eigen::Matrix3d N = Rx(-eps - deps) * Rz(-dpsi) * Rx(eps);

    const double gmst_ = utc2gmst(tutc, erpv[2]);
    double gast = gmst_ + dpsi * std::cos(eps);
    gast += (0.00264 * std::sin(f[4]) + 0.000063 * std::sin(2.0 * f[4])) * AS2R;

    const Eigen::Matrix3d W = Ry(-erpv[0]) * Rx(-erpv[1]);
    const Eigen::Matrix3d U = W * Rz(gast) * N * P;
    return {U, gmst_};
}

std::pair<Eigen::Vector3d, Eigen::Vector3d> sunmoonpos_eci(const gtime_t& tut) {
    static const gtime_t t2000 = epoch2time(std::array<int, 6>{2000, 1, 1, 12, 0, 0});
    const double t = timediff(tut, t2000) / 86400.0 / 36525.0;
    const auto f = ast_args(t);
    const double eps = 23.439291 - 0.0130042 * t;
    const double sine = std::sin(eps * D2R), cose = std::cos(eps * D2R);

    const double Ms = 357.5277233 + 35999.05034 * t;
    const double ls = 280.460 + 36000.770 * t +
                      1.914666471 * std::sin(Ms * D2R) +
                      0.019994643 * std::sin(2.0 * Ms * D2R);
    const double rs = AU * (1.000140612 - 0.016708617 * std::cos(Ms * D2R) -
                            0.000139589 * std::cos(2.0 * Ms * D2R));
    const double sinls = std::sin(ls * D2R), cosls = std::cos(ls * D2R);
    const Eigen::Vector3d rsun =
        rs * Eigen::Vector3d(cosls, cose * sinls, sine * sinls);

    const double lm = 218.32 + 481267.883 * t + 6.29 * std::sin(f[0]) -
                      1.27 * std::sin(f[0] - 2.0 * f[3]) +
                      0.66 * std::sin(2.0 * f[3]) + 0.21 * std::sin(2.0 * f[0]) -
                      0.19 * std::sin(f[1]) - 0.11 * std::sin(2.0 * f[2]);
    const double pm = 5.13 * std::sin(f[2]) + 0.28 * std::sin(f[0] + f[2]) -
                      0.28 * std::sin(f[2] - f[0]) -
                      0.17 * std::sin(f[2] - 2.0 * f[3]);
    const double rm =
        RE_WGS84 /
        std::sin((0.9508 + 0.0518 * std::cos(f[0]) +
                  0.0095 * std::cos(f[0] - 2.0 * f[3]) +
                  0.0078 * std::cos(2.0 * f[3]) + 0.0028 * std::cos(2.0 * f[0])) *
                 D2R);
    const double sinlm = std::sin(lm * D2R), coslm = std::cos(lm * D2R);
    const double sinpm = std::sin(pm * D2R), cospm = std::cos(pm * D2R);
    const Eigen::Vector3d rmoon =
        rm * Eigen::Vector3d(cospm * coslm,
                             cose * cospm * sinlm - sine * sinpm,
                             sine * cospm * sinlm + cose * sinpm);
    return {rsun, rmoon};
}

std::tuple<Eigen::Vector3d, Eigen::Vector3d, double> sunmoonpos(
    const gtime_t& tutc, const std::array<double, 5>& erpv) {
    const auto [rs, rm] = sunmoonpos_eci(timeadd(tutc, erpv[2]));
    const auto [U, gmst] = eci2ecef(tutc, erpv);
    return {U * rs, U * rm, gmst};
}

}  // namespace cssrlib::models
