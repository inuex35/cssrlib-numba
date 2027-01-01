#pragma once

#include "cssrlib/core/ssr_types.hpp"
#include "cssrlib/domain/structs.hpp"
#include "cssrlib/domain/timescale.hpp"
#include "cssrlib/models/precise.hpp"

#include <Eigen/Dense>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

namespace cssrlib::models {

struct SsrOrbitClock {
    int iode = -1;
    int nav_mode = 0;
    Eigen::Vector3d dorb = Eigen::Vector3d::Zero();
    double dclk = 0.0;
    core::sCSSRTYPE cssrmode = core::sCSSRTYPE::QZS_CLAS;
    domain::gtime_t t_orb;
};

class ISsrOrbitProvider {
public:
    virtual ~ISsrOrbitProvider() = default;
    virtual std::optional<SsrOrbitClock> resolve_orbit_clock(
        const domain::gtime_t& obs_t, int sat, domain::uGNSS sys) const = 0;
    virtual std::optional<domain::gtime_t> orbit_epoch(int sat) const = 0;
};

double max_dtoe(domain::uGNSS sys);

const domain::Eph* findeph(const std::vector<domain::Eph>& ephs,
                           const domain::gtime_t& t, int sat, int iode = -1,
                           int mode = 0);
const domain::Geph* findeph(const std::vector<domain::Geph>& gephs,
                            const domain::gtime_t& t, int sat, int iode = -1,
                            int mode = 0);

double dtadjust(const domain::gtime_t& t1, const domain::gtime_t& t2,
                double tw = 604800.0);

std::tuple<Eigen::Vector3d, Eigen::Vector3d, double> geph2pos(
    const domain::gtime_t& time, const domain::Geph& geph,
    double TSTEP = 1.0);
double geph2clk(const domain::gtime_t& time, const domain::Geph& geph);

std::pair<double, double> sys2MuOmega(domain::uGNSS sys);

std::tuple<Eigen::Vector3d, Eigen::Vector3d, double> eph2pos(
    const domain::gtime_t& t, const domain::Eph& eph, bool flg_v = false);
double eph2clk(const domain::gtime_t& time, const domain::Eph& eph);

struct SatPossResult {
    Eigen::MatrixXd rs;
    Eigen::MatrixXd vs;
    Eigen::VectorXd dts;
    Eigen::VectorXi svh;
    int nsat = 0;
};

SatPossResult satposs(const domain::Obs& obs, domain::Nav& nav,
                      const ISsrOrbitProvider* cs = nullptr,
                      const peph* orb = nullptr);

}  // namespace cssrlib::models
