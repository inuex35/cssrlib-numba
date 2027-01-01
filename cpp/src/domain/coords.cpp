#include "cssrlib/domain/coords.hpp"
#include "cssrlib/core/atmosphere.hpp"
#include "cssrlib/core/constants.hpp"

#include <cmath>
#include <limits>

namespace cssrlib::domain {

Eigen::Vector3d vnorm(const Eigen::Vector3d& r) { return r / r.norm(); }

std::pair<double, Eigen::Vector3d> geodist(const Eigen::Vector3d& rs,
                                           const Eigen::Vector3d& rr) {
    return core::geodist(rs, rr);
}

Eigen::Vector4d dops_h(const Eigen::MatrixXd& H) {
    const Eigen::Matrix4d Qinv = (H.transpose() * H).inverse();
    const Eigen::Vector4d d = Qinv.diagonal();
    const double hdop = std::sqrt(d(0) + d(1));
    const double vdop = std::sqrt(d(2));
    const double pdop = std::sqrt(d(0) + d(1) + d(2));
    const double gdop = std::sqrt(d(0) + d(1) + d(2) + d(3));
    return Eigen::Vector4d(gdop, pdop, hdop, vdop);
}

std::optional<Eigen::Vector4d> dops(const Eigen::VectorXd& az,
                                    const Eigen::VectorXd& el, double elmin) {
    const Eigen::Index nm = az.size();
    Eigen::MatrixXd H = Eigen::MatrixXd::Zero(nm, 4);
    Eigen::Index n = 0;
    for (Eigen::Index i = 0; i < nm; ++i) {
        if (el(i) < elmin) continue;
        const double cel = std::cos(el(i));
        const double sel = std::sin(el(i));
        H(n, 0) = cel * std::sin(az(i));
        H(n, 1) = cel * std::cos(az(i));
        H(n, 2) = sel;
        H(n, 3) = 1.0;
        ++n;
    }
    if (n < 4) return std::nullopt;
    return dops_h(H.topRows(n));
}

Eigen::Matrix3d xyz2enu(const Eigen::Vector3d& pos) {
    return core::xyz2enu_matrix(pos);
}

Eigen::Matrix3d enu2xyz(const Eigen::Vector3d& pos) {
    return core::enu2xyz_matrix(pos);
}

Eigen::Vector3d ecef2pos(const Eigen::Vector3d& r) {
    return core::ecef2llh(r);
}

Eigen::Vector3d pos2ecef(const Eigen::Vector3d& pos_in, bool isdeg) {
    Eigen::Vector3d pos = pos_in;
    if (isdeg) {
        pos[0] *= M_PI / 180.0;
        pos[1] *= M_PI / 180.0;
    }
    const double s_p = std::sin(pos[0]);
    const double c_p = std::cos(pos[0]);
    const double s_l = std::sin(pos[1]);
    const double c_l = std::cos(pos[1]);
    const double e2 = core::FE_WGS84 * (2.0 - core::FE_WGS84);
    const double v = core::RE_WGS84 / std::sqrt(1.0 - e2 * s_p * s_p);
    return Eigen::Vector3d((v + pos[2]) * c_p * c_l,
                           (v + pos[2]) * c_p * s_l,
                           (v * (1.0 - e2) + pos[2]) * s_p);
}

Eigen::Vector3d ecef2enu(const Eigen::Vector3d& pos, const Eigen::Vector3d& r) {
    return core::ecef2enu(pos, r);
}

std::pair<double, double> satazel(const Eigen::Vector3d& pos,
                                  const Eigen::Vector3d& e) {
    return core::satazel(pos, e);
}

Eigen::VectorXd interpc(const Eigen::MatrixXd& coef, double lat) {
    const int i = static_cast<int>(lat / 15.0);
    const Eigen::Index m = coef.cols() - 1;
    if (i < 1) return coef.col(0);
    if (i > m) return coef.col(m);
    const double d = lat / 15.0 - i;
    return coef.col(i - 1) * (1.0 - d) + coef.col(i) * d;
}

std::pair<double, double> tropmapf(const gtime_t& t, const Eigen::Vector3d& pos,
                                   double el, uTropoModel model) {
    if (model == uTropoModel::SAAST) return tropmapfNiell(t, pos, el);
    if (model == uTropoModel::HOPF) return tropmapfHpf(el);
    return {0.0, 0.0};
}

std::tuple<double, double, double> tropmodel(const gtime_t& t,
                                             const Eigen::Vector3d& pos,
                                             double el, double humi,
                                             uTropoModel model) {
    if (model == uTropoModel::SAAST) return tropmodelSaast(t, pos, el, humi);
    if (model == uTropoModel::HOPF) return tropmodelHpf();
    return {0.0, 0.0, 0.0};
}

std::tuple<double, double, double> meteo(double hgt, double humi) {
    return core::meteo(hgt, humi);
}

double mapf(double el, double a, double b, double c) {
    return core::mapf(el, a, b, c);
}

std::pair<double, double> tropmapfNiell(const gtime_t& t,
                                        const Eigen::Vector3d& pos, double el) {
    return core::tropmapf_niell(time2doy(t), pos, el);
}

std::tuple<double, double, double> tropmodelSaast(const gtime_t&,
                                                  const Eigen::Vector3d& pos,
                                                  double el, double humi) {
    return core::tropmodel_saast(pos, el, humi);
}

std::tuple<double, double, double> meteoHpf() {
    return {1010.0, 291.1, 10.4};
}

std::pair<double, double> tropmapfHpf(double el) {
    const double mapfh =
        1.0 / std::sin(std::sqrt(el * el + std::pow(M_PI / 72.0, 2)));
    const double mapfw =
        1.0 / std::sin(std::sqrt(el * el + std::pow(M_PI / 120.0, 2)));
    return {mapfh, mapfw};
}

std::tuple<double, double, double> tropmodelHpf() {
    const auto [pres, temp, e] = meteoHpf();
    const double trop_dry =
        (77.6e-6 * (-613.3768 / temp + 148.98) * pres) / 5.0;
    const double trop_wet =
        (77.6e-6 * 11000.0 * 4810.0 * e / (temp * temp)) / 5.0;
    return {trop_dry, trop_wet, std::numeric_limits<double>::quiet_NaN()};
}

void copy_buff(const std::vector<std::uint8_t>& src,
               std::vector<std::uint8_t>& dst, std::size_t ofst_s,
               std::size_t ofst_d, std::size_t blen) {
    for (std::size_t k = 0; k < blen; ++k) {
        const std::size_t sb = ofst_s + k;
        const std::size_t db = ofst_d + k;
        const std::uint8_t bit = (src[sb >> 3] >> (7 - (sb & 7))) & 1U;
        if (bit) {
            dst[db >> 3] |= static_cast<std::uint8_t>(1U << (7 - (db & 7)));
        } else {
            dst[db >> 3] &= static_cast<std::uint8_t>(~(1U << (7 - (db & 7))));
        }
    }
}

}  // namespace cssrlib::domain
