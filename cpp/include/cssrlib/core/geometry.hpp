#pragma once

#include <Eigen/Dense>
#include <utility>

namespace cssrlib::core {

Eigen::Vector3d ecef2llh(const Eigen::Vector3d& ecef);
Eigen::Matrix3d xyz2enu_matrix(const Eigen::Vector3d& llh);
Eigen::Matrix3d enu2xyz_matrix(const Eigen::Vector3d& llh);
Eigen::Vector3d ecef2enu(const Eigen::Vector3d& llh,
                         const Eigen::Vector3d& delta_ecef);
std::pair<double, Eigen::Vector3d> geodist(const Eigen::Vector3d& rs,
                                           const Eigen::Vector3d& rr);
std::pair<double, double> satazel(const Eigen::Vector3d& llh,
                                  const Eigen::Vector3d& los_ecef);

}  // namespace cssrlib::core
