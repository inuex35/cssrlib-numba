#pragma once

#include "cssrlib/domain/timescale.hpp"

#include <Eigen/Dense>
#include <array>

namespace cssrlib::models {

double shapiro(const Eigen::Vector3d& rsat, const Eigen::Vector3d& rrcv);

double windupcorr(const domain::gtime_t& time, const Eigen::Vector3d& rs,
                  const Eigen::Vector3d& vs, const Eigen::Vector3d& rr,
                  double phw, bool full = false);

Eigen::Vector3d tide_pl(const Eigen::Vector3d& eu, const Eigen::Vector3d& rp,
                        double GMp, const Eigen::Vector3d& pos);

Eigen::Vector3d solid_tide(const Eigen::Vector3d& rsun,
                           const Eigen::Vector3d& rmoon,
                           const Eigen::Vector3d& pos,
                           const Eigen::Matrix3d& E, double gmst,
                           bool flag = true);

Eigen::Vector3d tidedisp(
    const domain::gtime_t& tutc, const Eigen::Vector3d& pos,
    const std::array<double, 5>& erpv = {0.0, 0.0, 0.0, 0.0, 0.0});

Eigen::Vector3d tidedispIERS2010(
    const domain::gtime_t& tutc, const Eigen::Vector3d& pos,
    const std::array<double, 5>& erpv = {0.0, 0.0, 0.0, 0.0, 0.0});

}  // namespace cssrlib::models
