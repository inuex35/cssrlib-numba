#pragma once

#include "cssrlib/domain/structs.hpp"
#include "cssrlib/domain/timescale.hpp"

#include <Eigen/Dense>
#include <optional>
#include <vector>

namespace cssrlib::models {

inline constexpr int PEPH_NMAX = 10;
inline constexpr double PEPH_MAXDTE = 900.0;
inline constexpr double EXTERR_CLK = 1e-3;
inline constexpr double EXTERR_EPH = 5e-7;

struct PephPosResult {
    Eigen::Vector3d rs = Eigen::Vector3d::Zero();
    Eigen::Vector2d dts = Eigen::Vector2d::Zero();
    double vare = 0.0;
    double varc = 0.0;
};

struct PephClkResult {
    Eigen::Vector2d dts = Eigen::Vector2d::Zero();
    double varc = 0.0;
};

struct Peph2PosResult {
    Eigen::Matrix<double, 6, 1> rs = Eigen::Matrix<double, 6, 1>::Zero();
    Eigen::Vector2d dts = Eigen::Vector2d::Zero();
    double var = 0.0;
};

class peph {
public:
    static double interppol(const std::vector<double>& x,
                            std::vector<double> y, int n);

    std::optional<PephPosResult> pephpos(const domain::gtime_t& time, int sat,
                                         const domain::Nav& nav,
                                         bool want_vare = false,
                                         bool want_varc = false) const;

    std::optional<PephClkResult> pephclk(const domain::gtime_t& time, int sat,
                                         const domain::Nav& nav,
                                         bool want_varc = false) const;

    static double pephrel(const Eigen::Matrix<double, 6, 1>& rs);

    std::optional<Peph2PosResult> peph2pos(const domain::gtime_t& time, int sat,
                                           const domain::Nav& nav,
                                           bool want_var = false) const;
};

}  // namespace cssrlib::models
