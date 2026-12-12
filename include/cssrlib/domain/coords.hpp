#pragma once

#include "cssrlib/core/geometry.hpp"
#include "cssrlib/domain/enums.hpp"
#include "cssrlib/domain/timescale.hpp"

#include <Eigen/Dense>
#include <cstdint>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

namespace cssrlib::domain {

Eigen::Vector3d vnorm(const Eigen::Vector3d& r);
std::pair<double, Eigen::Vector3d> geodist(const Eigen::Vector3d& rs,
                                           const Eigen::Vector3d& rr);
Eigen::Vector4d dops_h(const Eigen::MatrixXd& H);
std::optional<Eigen::Vector4d> dops(const Eigen::VectorXd& az,
                                    const Eigen::VectorXd& el,
                                    double elmin = 0.0);
Eigen::Matrix3d xyz2enu(const Eigen::Vector3d& pos);
Eigen::Matrix3d enu2xyz(const Eigen::Vector3d& pos);
Eigen::Vector3d ecef2pos(const Eigen::Vector3d& r);
Eigen::Vector3d pos2ecef(const Eigen::Vector3d& pos, bool isdeg = false);
Eigen::Vector3d ecef2enu(const Eigen::Vector3d& pos, const Eigen::Vector3d& r);
std::pair<double, double> satazel(const Eigen::Vector3d& pos,
                                  const Eigen::Vector3d& e);
Eigen::VectorXd interpc(const Eigen::MatrixXd& coef, double lat);

std::pair<double, double> tropmapf(const gtime_t& t, const Eigen::Vector3d& pos,
                                   double el,
                                   uTropoModel model = uTropoModel::SAAST);
std::tuple<double, double, double> tropmodel(
    const gtime_t& t, const Eigen::Vector3d& pos,
    double el = core::HALFPI, double humi = 0.7,
    uTropoModel model = uTropoModel::SAAST);
std::tuple<double, double, double> meteo(double hgt, double humi);
double mapf(double el, double a, double b, double c);
std::pair<double, double> tropmapfNiell(const gtime_t& t,
                                        const Eigen::Vector3d& pos, double el);
std::tuple<double, double, double> tropmodelSaast(const gtime_t& t,
                                                  const Eigen::Vector3d& pos,
                                                  double el = core::HALFPI,
                                                  double humi = 0.7);
std::tuple<double, double, double> meteoHpf();
std::pair<double, double> tropmapfHpf(double el);
std::tuple<double, double, double> tropmodelHpf();

void copy_buff(const std::vector<std::uint8_t>& src,
               std::vector<std::uint8_t>& dst, std::size_t ofst_s,
               std::size_t ofst_d, std::size_t blen);

}  // namespace cssrlib::domain
