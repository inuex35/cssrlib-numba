#include "cssrlib/core/atmosphere.hpp"
#include "cssrlib/core/constants.hpp"

#include <array>
#include <cmath>

namespace cssrlib::core {

std::tuple<double, double, double> meteo(double hgt, double humi) {
    const double pres = 1013.25 * std::pow(1.0 - 2.2557e-5 * hgt, 5.2568);
    const double temp = 15.0 - 6.5e-3 * hgt + 273.16;
    const double e =
        6.108 * humi * std::exp((17.15 * temp - 4684.0) / (temp - 38.45));
    return {pres, temp, e};
}

double mapf(double el, double a, double b, double c) {
    const double sinel = std::sin(el);
    return (1.0 + a / (1.0 + b / (1.0 + c))) /
           (sinel + (a / (sinel + b / (sinel + c))));
}

std::pair<double, double> tropmapf_niell(double doy, const Eigen::Vector3d& pos,
                                         double el) {
    if (pos[2] < -1e3 || pos[2] > 20e3 || el <= 0.0) {
        return {0.0, 0.0};
    }
    static constexpr double coef[9][5] = {
        {1.2769934e-3, 1.2683230e-3, 1.2465397e-3, 1.2196049e-3, 1.2045996e-3},
        {2.9153695e-3, 2.9152299e-3, 2.9288445e-3, 2.9022565e-3, 2.9024912e-3},
        {62.610505e-3, 62.837393e-3, 63.721774e-3, 63.824265e-3, 64.258455e-3},
        {0.0, 1.2709626e-5, 2.6523662e-5, 3.4000452e-5, 4.1202191e-5},
        {0.0, 2.1414979e-5, 3.0160779e-5, 7.2562722e-5, 11.723375e-5},
        {0.0, 9.01284e-5, 4.3497037e-5, 84.795348e-5, 170.37206e-5},
        {5.8021897e-4, 5.6794847e-4, 5.8118019e-4, 5.9727542e-4, 6.1641693e-4},
        {1.4275268e-3, 1.5138625e-3, 1.4572752e-3, 1.5007428e-3, 1.7599082e-3},
        {4.3472961e-2, 4.6729510e-2, 4.3908931e-2, 4.4626982e-2, 5.4736038e-2},
    };
    static constexpr double aht[3] = {2.53e-5, 5.49e-3, 1.14e-3};

    const double lat_deg = pos[0] * 180.0 / M_PI;
    const double hgt = pos[2];
    double y = (doy - 28.0) / 365.25;
    if (lat_deg < 0.0) {
        y += 0.5;
    }
    const double cosy = std::cos(2.0 * M_PI * y);
    const double lat_abs = std::abs(lat_deg);
    const int i = static_cast<int>(lat_abs / 15.0);
    std::array<double, 9> c{};
    if (i < 1) {
        for (int r = 0; r < 9; ++r) c[r] = coef[r][0];
    } else if (i > 4) {
        for (int r = 0; r < 9; ++r) c[r] = coef[r][4];
    } else {
        const double d = lat_abs / 15.0 - i;
        for (int r = 0; r < 9; ++r) {
            c[r] = coef[r][i - 1] * (1.0 - d) + coef[r][i] * d;
        }
    }
    const double ah0 = c[0] - c[3] * cosy;
    const double ah1 = c[1] - c[4] * cosy;
    const double ah2 = c[2] - c[5] * cosy;
    const double dm =
        (1.0 / std::sin(el) - mapf(el, aht[0], aht[1], aht[2])) * hgt * 1e-3;
    const double mapfh = mapf(el, ah0, ah1, ah2) + dm;
    const double mapfw = mapf(el, c[6], c[7], c[8]);
    return {mapfh, mapfw};
}

std::tuple<double, double, double> tropmodel_saast(const Eigen::Vector3d& pos,
                                                   double el, double humi) {
    const double hgt = pos[2];
    const auto [pres, temp, e] = meteo(hgt, humi);
    const double z = HALFPI - el;
    const double trop_hs =
        0.0022768 * pres /
        (1.0 - 0.00266 * std::cos(2.0 * pos[0]) - 0.00028e-3 * hgt);
    const double trop_wet = 0.002277 * (1255.0 / temp + 0.05) * e;
    return {trop_hs, trop_wet, z};
}

}  // namespace cssrlib::core
