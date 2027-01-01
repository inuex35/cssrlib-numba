#include "cssrlib/core/geometry.hpp"
#include "cssrlib/core/constants.hpp"

#include <cmath>

namespace cssrlib::core {

Eigen::Vector3d ecef2llh(const Eigen::Vector3d& ecef) {
    const double e2 = FE_WGS84 * (2.0 - FE_WGS84);
    const double r2 = ecef[0] * ecef[0] + ecef[1] * ecef[1];
    double v = RE_WGS84;
    double z = ecef[2];
    for (int iter = 0; iter < 1000; ++iter) {
        const double zk = z;
        const double sp = z / std::sqrt(r2 + z * z);
        v = RE_WGS84 / std::sqrt(1.0 - e2 * sp * sp);
        z = ecef[2] + v * e2 * sp;
        if (std::abs(z - zk) < 1e-4) {
            break;
        }
    }
    const double lat = std::atan(z / std::sqrt(r2));
    const double lon = std::atan2(ecef[1], ecef[0]);
    const double h = std::sqrt(r2 + z * z) - v;
    return Eigen::Vector3d(lat, lon, h);
}

Eigen::Matrix3d xyz2enu_matrix(const Eigen::Vector3d& llh) {
    const double sp = std::sin(llh[0]);
    const double cp = std::cos(llh[0]);
    const double sl = std::sin(llh[1]);
    const double cl = std::cos(llh[1]);
    Eigen::Matrix3d E;
    E << -sl, cl, 0.0,
        -sp * cl, -sp * sl, cp,
        cp * cl, cp * sl, sp;
    return E;
}

Eigen::Matrix3d enu2xyz_matrix(const Eigen::Vector3d& llh) {
    return xyz2enu_matrix(llh).transpose();
}

Eigen::Vector3d ecef2enu(const Eigen::Vector3d& llh,
                         const Eigen::Vector3d& delta_ecef) {
    return xyz2enu_matrix(llh) * delta_ecef;
}

std::pair<double, Eigen::Vector3d> geodist(const Eigen::Vector3d& rs,
                                           const Eigen::Vector3d& rr) {
    Eigen::Vector3d los = rs - rr;
    const double rng = los.norm();
    if (rng <= 0.0) {
        return {0.0, Eigen::Vector3d::Zero()};
    }
    los /= rng;
    const double earth_rot = OMGE * (rs[0] * rr[1] - rs[1] * rr[0]) / CLIGHT;
    return {rng + earth_rot, los};
}

std::pair<double, double> satazel(const Eigen::Vector3d& llh,
                                  const Eigen::Vector3d& los_ecef) {
    const Eigen::Vector3d enu = ecef2enu(llh, los_ecef);
    const double az = std::atan2(enu[0], enu[1]);
    const double el = std::asin(enu[2] / enu.norm());
    return {az, el};
}

}  // namespace cssrlib::core
