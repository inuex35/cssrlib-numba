#include "cssrlib/models/precise.hpp"
#include "cssrlib/core/constants.hpp"

#include <cmath>
#include <limits>

namespace cssrlib::models {

using namespace core;
using namespace domain;

double peph::interppol(const std::vector<double>& x, std::vector<double> y,
                       int n) {
    for (int j = 1; j < n; ++j) {
        for (int i = 0; i < n - j; ++i) {
            y[i] = (x[i + j] * y[i] - x[i] * y[i + 1]) / (x[i + j] - x[i]);
        }
    }
    return y[0];
}

std::optional<PephPosResult> peph::pephpos(const gtime_t& time, int sat,
                                           const Nav& nav, bool want_vare,
                                           bool want_varc) const {
    const int ne = nav.data.ne;
    if (ne < PEPH_NMAX + 1 ||
        timediff(time, nav.data.peph[0].time) < -PEPH_MAXDTE ||
        timediff(time, nav.data.peph[ne - 1].time) > PEPH_MAXDTE) {
        return std::nullopt;
    }

    int i = 0, j = ne - 1;
    while (i < j) {
        const int k = (i + j) / 2;
        if (timediff(nav.data.peph[k].time, time) < 0.0) {
            i = k + 1;
        } else {
            j = k;
        }
    }
    int index = (i <= 0) ? 0 : i - 1;

    i = index - (PEPH_NMAX + 1) / 2;
    if (i < 0) {
        i = 0;
    } else if (i + PEPH_NMAX >= ne) {
        i = ne - PEPH_NMAX - 1;
    }

    std::vector<double> t(PEPH_NMAX + 1, 0.0);
    std::vector<double> px(PEPH_NMAX + 1), py(PEPH_NMAX + 1), pz(PEPH_NMAX + 1);
    for (int k = 0; k <= PEPH_NMAX; ++k) {
        t[k] = timediff(nav.data.peph[i + k].time, time);
        const Eigen::Vector4d pos = nav.data.peph[i + k].pos.row(sat - 1).transpose();
        if (pos.hasNaN() || pos.norm() <= 0.0) {
            return std::nullopt;
        }
        const double sinl = std::sin(OMGE * t[k]);
        const double cosl = std::cos(OMGE * t[k]);
        px[k] = cosl * pos[0] - sinl * pos[1];
        py[k] = sinl * pos[0] + cosl * pos[1];
        pz[k] = pos[2];
    }

    PephPosResult out;
    out.rs[0] = interppol(t, px, PEPH_NMAX + 1);
    out.rs[1] = interppol(t, py, PEPH_NMAX + 1);
    out.rs[2] = interppol(t, pz, PEPH_NMAX + 1);

    if (index + 1 >= ne) index = ne - 2;
    const auto& p0 = nav.data.peph[index];
    const auto& p1 = nav.data.peph[index + 1];

    if (want_vare) {
        Eigen::Vector3d s = p0.std.row(sat - 1).head<3>().transpose();
        double std_v = s.norm();
        if (t[0] > 0.0) {
            std_v += EXTERR_EPH * t[0] * t[0] / 2.0;
        } else if (t[PEPH_NMAX] < 0.0) {
            std_v += EXTERR_EPH * t[PEPH_NMAX] * t[PEPH_NMAX] / 2.0;
        }
        out.vare = std_v * std_v;
    }

    const double t0 = timediff(time, p0.time);
    const double t1 = timediff(time, p1.time);
    const double c0 = p0.pos(sat - 1, 3);
    const double c1 = p1.pos(sat - 1, 3);

    double std_c = 0.0;
    if (t0 <= 0.0) {
        out.dts[0] = c0;
        if (out.dts[0] != 0.0) std_c = p0.std(sat - 1, 3) * CLIGHT - EXTERR_CLK * t0;
    } else if (t1 >= 0.0) {
        out.dts[0] = c1;
        if (out.dts[0] != 0.0) std_c = p1.std(sat - 1, 3) * CLIGHT - EXTERR_CLK * t1;
    } else if (!std::isnan(c0) && !std::isnan(c1)) {
        out.dts[0] = (c1 * t0 - c0 * t1) / (t0 - t1);
        const bool use0 = (t0 < -t1);
        std_c = (use0 ? p0.std(sat - 1, 3) : p1.std(sat - 1, 3)) +
                EXTERR_CLK * std::abs(use0 ? t0 : t1);
    } else {
        out.dts[0] = std::numeric_limits<double>::quiet_NaN();
    }

    if (want_varc) out.varc = std_c * std_c;
    return out;
}

std::optional<PephClkResult> peph::pephclk(const gtime_t& time, int sat,
                                           const Nav& nav,
                                           bool want_varc) const {
    const int nc = nav.data.nc;
    if (nc < 2 || timediff(time, nav.data.pclk[0].time) < -PEPH_MAXDTE ||
        timediff(time, nav.data.pclk[nc - 1].time) > PEPH_MAXDTE) {
        return std::nullopt;
    }
    int i = 0, j = nc - 1;
    while (i < j) {
        const int k = (i + j) / 2;
        if (timediff(nav.data.pclk[k].time, time) < 0.0) {
            i = k + 1;
        } else {
            j = k;
        }
    }
    int index = (i <= 0) ? 0 : i - 1;
    if (index + 1 >= nc) index = nc - 2;

    const auto& p0 = nav.data.pclk[index];
    const auto& p1 = nav.data.pclk[index + 1];
    const double t0 = timediff(time, p0.time);
    const double t1 = timediff(time, p1.time);
    const double c0 = p0.clk(sat - 1);
    const double c1 = p1.clk(sat - 1);

    PephClkResult out;
    double std_c = 0.0;
    if (t0 <= 0.0) {
        out.dts[0] = c0;
        if (out.dts[0] == 0.0 || std::isnan(out.dts[0])) return std::nullopt;
        std_c = p0.std(sat - 1) * CLIGHT - EXTERR_CLK * t0;
    } else if (t1 >= 0.0) {
        out.dts[0] = c1;
        if (out.dts[0] == 0.0 || std::isnan(out.dts[0])) return std::nullopt;
        std_c = p1.std(sat - 1) * CLIGHT - EXTERR_CLK * t1;
    } else if (c0 != 0.0 && c1 != 0.0 && !std::isnan(c0) && !std::isnan(c1)) {
        out.dts[0] = (c1 * t0 - c0 * t1) / (t0 - t1);
        const bool use0 = (t0 < -t1);
        std_c = (use0 ? p0.std(sat - 1) : p1.std(sat - 1)) +
                EXTERR_CLK * std::abs(use0 ? t0 : t1);
    } else {
        return std::nullopt;
    }

    if (want_varc) out.varc = std_c * std_c;
    return out;
}

double peph::pephrel(const Eigen::Matrix<double, 6, 1>& rs) {
    return -2.0 * rs.head<3>().dot(rs.tail<3>()) / (CLIGHT * CLIGHT);
}

std::optional<Peph2PosResult> peph::peph2pos(const gtime_t& time, int sat,
                                             const Nav& nav,
                                             bool want_var) const {
    constexpr double tt = 1e-3;
    auto p0 = pephpos(time, sat, nav, want_var, want_var);
    if (!p0) return std::nullopt;
    Eigen::Vector2d dtss = p0->dts;
    double varc = p0->varc;

    if (nav.data.nc >= 2) {
        auto c0 = pephclk(time, sat, nav, want_var);
        if (!c0) return std::nullopt;
        dtss = c0->dts;
        varc = c0->varc;
    }

    const gtime_t time_tt = timeadd(time, tt);
    auto p1 = pephpos(time_tt, sat, nav);
    if (!p1) return std::nullopt;
    Eigen::Vector2d dtst = p1->dts;

    if (nav.data.nc >= 2) {
        auto c1 = pephclk(time_tt, sat, nav);
        if (!c1) return std::nullopt;
        dtst = c1->dts;
    }

    Peph2PosResult out;
    out.rs.head<3>() = p0->rs;
    out.rs.tail<3>() = (p1->rs - p0->rs) / tt;
    if (dtss[0] != 0.0 && !std::isnan(dtss[0])) {
        out.dts[0] = dtss[0] + pephrel(out.rs);
        out.dts[1] = (dtst[0] - dtss[0]) / tt;
    } else {
        out.dts = dtss;
    }
    if (want_var) out.var = p0->vare + varc;
    return out;
}

}  // namespace cssrlib::models
