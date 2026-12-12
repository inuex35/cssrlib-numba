#include "cssrlib/models/tides.hpp"
#include "cssrlib/core/constants.hpp"
#include "cssrlib/domain/coords.hpp"
#include "cssrlib/models/frames.hpp"

#include <algorithm>
#include <cmath>

namespace cssrlib::models {

using namespace core;
using namespace domain;

double shapiro(const Eigen::Vector3d& rsat, const Eigen::Vector3d& rrcv) {
    const double rs = rsat.norm();
    const double rr = rrcv.norm();
    const double rrs = (rsat - rrcv).norm();
    return (2.0 * GME / (CLIGHT * CLIGHT)) * std::log((rs + rr + rrs) / (rs + rr - rrs));
}

double windupcorr(const gtime_t& time, const Eigen::Vector3d& rs,
                  const Eigen::Vector3d& vs, const Eigen::Vector3d& rr,
                  double phw, bool full) {
    const Eigen::Vector3d ek = vnorm(rr - rs);
    Eigen::Vector3d exs, eys;
    if (full) {
        const auto [rsun, rmoon, gmst] = sunmoonpos(gpst2utc(time));
        (void)rmoon;
        (void)gmst;
        const Eigen::Vector3d ezs = (-rs).normalized();
        const Eigen::Vector3d ess = (rsun - rs).normalized();
        eys = ezs.cross(ess).normalized();
        exs = eys.cross(ezs);
    } else {
        const Eigen::Vector3d we(0.0, 0.0, OMGE);
        const Eigen::Vector3d ezs = vnorm(-rs);
        const Eigen::Vector3d ess = vnorm(vs + we.cross(rs));
        eys = vnorm(ezs.cross(ess));
        exs = eys.cross(ezs);
    }

    const Eigen::Vector3d pos = ecef2pos(rr);
    const Eigen::Matrix3d E = xyz2enu(pos);
    const Eigen::Vector3d exr = E.row(0).transpose();
    const Eigen::Vector3d eyr = E.row(1).transpose();
    const Eigen::Vector3d eks = ek.cross(eys);
    const Eigen::Vector3d ekr = ek.cross(eyr);
    const Eigen::Vector3d ds = exs - ek * ek.dot(exs) - eks;
    const Eigen::Vector3d dr = exr - ek * ek.dot(exr) + ekr;
    double c_p = ds.dot(dr) / (ds.norm() * dr.norm());
    c_p = std::clamp(c_p, -1.0, 1.0);
    double ph = std::acos(c_p) / (2.0 * M_PI);
    const Eigen::Vector3d drs = ds.cross(dr);
    if (ek.dot(drs) < 0.0) {
        ph = -ph;
    }
    return ph + std::floor(phw - ph + 0.5);
}

Eigen::Vector3d tide_pl(const Eigen::Vector3d& eu, const Eigen::Vector3d& rp,
                        double GMp, const Eigen::Vector3d& pos) {
    constexpr double H3 = 0.293;
    constexpr double L3 = 0.0156;
    const double r = rp.norm();
    const Eigen::Vector3d ep = rp / r;
    const double K2 = GMp / GME * std::pow(RE_WGS84, 4) / (r * r * r);
    const double K3 = K2 * RE_WGS84 / r;
    const double latp = std::asin(ep[2]);
    const double lonp = std::atan2(ep[1], ep[0]);
    const double c_p = std::cos(latp);
    const double c_l = std::cos(pos[0]);
    const double s_l = std::sin(pos[0]);

    const double p = (3.0 * s_l * s_l - 1.0) / 2.0;
    const double H2 = 0.6078 - 0.0006 * p;
    const double L2 = 0.0847 + 0.0002 * p;
    const double a = ep.dot(eu);
    const double a2 = a * a;
    double dp = K2 * 3.0 * L2 * a;
    double du = K2 * (H2 * (1.5 * a2 - 0.5) - 3.0 * L2 * a2);

    dp += K3 * L3 * (7.5 * a2 - 1.5);
    du += K3 * a * (H3 * (2.5 * a2 - 1.5) - L3 * (7.5 * a2 - 1.5));
    const double dlon = pos[1] - lonp;
    du += 0.75 * 0.0025 * K2 * std::sin(2.0 * latp) * std::sin(2.0 * pos[0]) *
          std::sin(dlon);
    du += 0.75 * 0.0022 * K2 * (c_p * c_l) * (c_p * c_l) * std::sin(2.0 * dlon);

    return dp * ep + du * eu;
}

Eigen::Vector3d solid_tide(const Eigen::Vector3d& rsun,
                           const Eigen::Vector3d& rmoon,
                           const Eigen::Vector3d& pos,
                           const Eigen::Matrix3d& E, double gmst, bool flag) {
    const Eigen::Vector3d eu = E.row(2).transpose();
    const Eigen::Vector3d dr1 = tide_pl(eu, rsun, GMS, pos);
    const Eigen::Vector3d dr2 = tide_pl(eu, rmoon, GMM, pos);
    const double s_2l = std::sin(2.0 * pos[0]);
    const double du = -0.012 * s_2l * std::sin(gmst + pos[1]);
    Eigen::Vector3d dr = dr1 + dr2 + du * eu;

    if (flag) {
        const double s_l = std::sin(pos[0]);
        const double du0 = 0.1196 * (1.5 * s_l * s_l - 0.5);
        const double dn0 = 0.0247 * s_2l;
        dr += du0 * E.row(2).transpose() + dn0 * E.row(1).transpose();
    }
    return dr;
}

Eigen::Vector3d tidedisp(const gtime_t& tutc, const Eigen::Vector3d& pos,
                         const std::array<double, 5>& erpv) {
    const auto [rs, rm, gmst] = sunmoonpos(tutc, erpv);
    const Eigen::Matrix3d E = xyz2enu(pos);
    return solid_tide(rs, rm, pos, E, gmst);
}

Eigen::Vector3d tidedispIERS2010(const gtime_t& tutc,
                                 const Eigen::Vector3d& pos,
                                 const std::array<double, 5>& erpv) {
    return tidedisp(tutc, pos, erpv);
}

}  // namespace cssrlib::models
