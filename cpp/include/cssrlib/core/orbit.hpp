#pragma once

#include <Eigen/Dense>

namespace cssrlib::core {

inline constexpr int MAX_ITER_KEPLER = 30;
inline constexpr double RTOL_KEPLER = 1e-13;

struct BroadcastOrbitResult {
    Eigen::Vector3d rs = Eigen::Vector3d::Zero();
    Eigen::Vector3d vs = Eigen::Vector3d::Zero();
    double dts = 0.0;
};

BroadcastOrbitResult broadcast_orbit(
    double dt, double dtc, double n, double nd, double Ak, double Akd, double M,
    double ecc, double omg, double cuc, double cus, double crc, double crs,
    double cic, double cis, double i0, double idot, double OMG0, double OMGd,
    double omge, double toes, bool is_bds_geo, double sqrt_mu_A, double af0,
    double af1, double af2, bool compute_vel);

}  // namespace cssrlib::core
