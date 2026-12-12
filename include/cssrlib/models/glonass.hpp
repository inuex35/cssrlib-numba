#pragma once

#include <Eigen/Dense>
#include <tuple>

namespace cssrlib::models {

std::tuple<Eigen::Vector3d, Eigen::Vector3d, double> propagate_glonass(
    double dt, const Eigen::Vector3d& pos, const Eigen::Vector3d& vel,
    const Eigen::Vector3d& acc, double taun, double gamn, double step = 1.0);

}  // namespace cssrlib::models
