#pragma once

#include "cssrlib/domain/timescale.hpp"

#include <Eigen/Dense>
#include <array>
#include <tuple>
#include <utility>

namespace cssrlib::models {

Eigen::Matrix3d Rx(double t);
Eigen::Matrix3d Ry(double t);
Eigen::Matrix3d Rz(double t);

std::pair<double, double> nut_iau1980(double t,
                                      const std::array<double, 5>& f);
std::pair<double, domain::gtime_t> time2sec(const domain::gtime_t& time);
double utc2gmst(const domain::gtime_t& t, double ut1_utc);
Eigen::Matrix3d orb2ecef(const domain::gtime_t& time,
                         const Eigen::Vector3d& rs);
std::pair<Eigen::Matrix3d, double> eci2ecef(
    const domain::gtime_t& tutc, const std::array<double, 5>& erpv);
std::array<double, 5> ast_args(double t);
std::pair<Eigen::Vector3d, Eigen::Vector3d> sunmoonpos_eci(
    const domain::gtime_t& tut);
std::tuple<Eigen::Vector3d, Eigen::Vector3d, double> sunmoonpos(
    const domain::gtime_t& tutc,
    const std::array<double, 5>& erpv = {0.0, 0.0, 0.0, 0.0, 0.0});

}  // namespace cssrlib::models
