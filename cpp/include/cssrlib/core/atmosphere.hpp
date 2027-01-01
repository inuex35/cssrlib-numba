#pragma once

#include <Eigen/Dense>
#include <tuple>
#include <utility>

namespace cssrlib::core {

std::tuple<double, double, double> meteo(double hgt, double humi);
double mapf(double el, double a, double b, double c);
std::pair<double, double> tropmapf_niell(double doy, const Eigen::Vector3d& pos,
                                         double el);
std::tuple<double, double, double> tropmodel_saast(const Eigen::Vector3d& pos,
                                                   double el, double humi);

}  // namespace cssrlib::core
