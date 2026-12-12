#include "cssrlib/core/orbit.hpp"
#include "cssrlib/core/constants.hpp"

#include <cmath>

namespace cssrlib::core {

BroadcastOrbitResult broadcast_orbit(
    double dt, double dtc, double n, double nd, double Ak, double Akd, double M,
    double ecc, double omg, double cuc, double cus, double crc, double crs,
    double cic, double cis, double i0, double idot, double OMG0, double OMGd,
    double omge, double toes, bool is_bds_geo, double sqrt_mu_A, double af0,
    double af1, double af2, bool compute_vel) {
    double E = M;
    for (int iter = 0; iter < MAX_ITER_KEPLER; ++iter) {
        const double E_prev = E;
        E = M + ecc * std::sin(E);
        if (std::abs(E - E_prev) < RTOL_KEPLER) {
            break;
        }
    }

    const double sE = std::sin(E);
    const double cE = std::cos(E);
    const double nue = 1.0 - ecc * cE;
    const double e_sqrt = std::sqrt(1.0 - ecc * ecc);
    const double nu = std::atan2(e_sqrt * sE, cE - ecc);

    const double phi = nu + omg;
    const double cos2 = std::cos(2.0 * phi);
    const double sin2 = std::sin(2.0 * phi);

    const double u = phi + cuc * cos2 + cus * sin2;
    const double r = Ak * nue + crc * cos2 + crs * sin2;
    const double inc = i0 + idot * dt + cic * cos2 + cis * sin2;
    const double si = std::sin(inc);
    const double ci = std::cos(inc);

    const double sin_u = std::sin(u);
    const double cos_u = std::cos(u);
    const double xo0 = r * cos_u;
    const double xo1 = r * sin_u;

    const double Omg = is_bds_geo ? (OMG0 + OMGd * dt - omge * toes)
                                  : (OMG0 + OMGd * dt - omge * (toes + dt));
    const double sOmg = std::sin(Omg);
    const double cOmg = std::cos(Omg);
    const Eigen::Vector3d p(cOmg, sOmg, 0.0);
    const Eigen::Vector3d q(-ci * sOmg, ci * cOmg, si);

    BroadcastOrbitResult out;
    out.rs = xo0 * p + xo1 * q;
    out.dts = af0 + af1 * dtc + af2 * dtc * dtc -
              2.0 * sqrt_mu_A * ecc * sE / (CLIGHT * CLIGHT);

    if (compute_vel) {
        const double Ed = (n + nd) / nue;
        const double nud = e_sqrt / nue * Ed;
        const double h2d0 = -2.0 * nud * sin2;
        const double h2d1 = 2.0 * nud * cos2;

        const double ud = nud + cuc * h2d0 + cus * h2d1;
        const double rd = Akd * nue + Ak * ecc * sE * Ed + crc * h2d0 + crs * h2d1;
        const double xod0 = rd * cos_u - (r * ud) * sin_u;
        const double xod1 = rd * sin_u + (r * ud) * cos_u;

        const double incd = idot + cic * h2d0 + cis * h2d1;
        const double omegd = is_bds_geo ? OMGd : (OMGd - omge);
        const Eigen::Vector3d pd(-p[1] * omegd, p[0] * omegd, 0.0);
        const Eigen::Vector3d qd =
            Eigen::Vector3d(-q[1], q[0], 0.0) * omegd +
            Eigen::Vector3d(si * sOmg, -si * cOmg, ci) * incd;
        out.vs = pd * xo0 + qd * xo1 + p * xod0 + q * xod1;
    }

    if (is_bds_geo) {
        const double so = std::sin(omge * dt);
        const double co = std::cos(omge * dt);
        Eigen::Matrix3d Mo;
        Mo << co, so * COS_5, so * SIN_5,
            -so, co * COS_5, co * SIN_5,
            0.0, -SIN_5, COS_5;
        if (compute_vel) {
            Eigen::Matrix3d dMo;
            dMo << -so, co * COS_5, co * SIN_5,
                -co, -so * COS_5, -so * SIN_5,
                0.0, 0.0, 0.0;
            dMo *= omge;
            out.vs = Mo * out.vs + dMo * out.rs;
        }
        out.rs = Mo * out.rs;
    }

    return out;
}

}  // namespace cssrlib::core
