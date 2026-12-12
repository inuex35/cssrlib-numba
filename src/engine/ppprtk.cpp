#include "cssrlib/engine/ppprtk.hpp"
#include "cssrlib/domain/coords.hpp"
#include "cssrlib/domain/sat.hpp"
#include "cssrlib/estimation/config.hpp"
#include "cssrlib/models/ephemeris.hpp"

#include <cmath>
#include <limits>

namespace cssrlib::engine {

using namespace domain;
using namespace estimation;
using namespace models;

ppprtkpos::ppprtkpos(Nav& nav_in, const Eigen::Vector3d& pos0,
                     const std::string& logfile, std::optional<ProcConfig> cfg)
    : gnssobs(nav_in, pos0, logfile,
              cfg.has_value()
                  ? cfg
                  : ppprtk_config(nav_in.cfg.nf, nav_in.cfg.pmode)) {}

std::optional<PPPMeasurements> ppprtkpos::prepare_ppp_measurements(
    const Obs& obs, ssr::cssr* cs, const biasdec* bsx,
    const Eigen::Vector3d* pos_pred) {
    if (obs.sat.empty()) return std::nullopt;

    const auto sp = satposs(obs, nav, cs);
    if (sp.nsat < 4) return std::nullopt;

    const Eigen::Vector3d pp =
        (pos_pred != nullptr) ? *pos_pred : Eigen::Vector3d(nav.flt.x.head<3>());
    const auto zd = zdres(obs, cs, bsx, sp.rs, sp.vs, sp.dts, pp);

    const int n = static_cast<int>(obs.sat.size());
    const int nf = nav.cfg.nf;
    const Eigen::Vector3d pos = ecef2pos(pp);

    PPPMeasurements out;
    out.rs = sp.rs;
    out.vs = sp.vs;
    out.dts = sp.dts;
    out.svh = sp.svh;
    out.sat = obs.sat;
    out.el = zd.el;
    out.y = zd.y;
    out.e = zd.e;
    out.pos_pred = pp;
    out.mapfw = Eigen::VectorXd::Zero(n);
    out.mu = Eigen::MatrixXd::Zero(n, nf);
    out.lam = Eigen::MatrixXd::Zero(n, nf);
    out.iono_sig = Eigen::VectorXd::Constant(
        n, std::numeric_limits<double>::quiet_NaN());

    for (int i = 0; i < n; ++i) {
        if (zd.el(i) <= 0.0) continue;
        const auto [mh, mw] = tropmapf(obs.t, pos, zd.el(i), nav.cfg.trpModel);
        (void)mh;
        out.mapfw(i) = mw;
        const uGNSS sys = sat2prn(obs.sat[static_cast<std::size_t>(i)]).first;
        auto it = obs.sig.find(sys);
        if (it == obs.sig.end()) continue;
        const auto& sigL = it->second.at(uTYP::L);
        if (sigL.empty()) continue;
        const double f0 = sigL[0].frequency().value_or(0.0);
        const int nsf = std::min(nf, static_cast<int>(sigL.size()));
        for (int f = 0; f < nsf; ++f) {
            const double ff = sigL[static_cast<std::size_t>(f)].frequency().value_or(0.0);
            if (ff > 0.0) out.mu(i, f) = (f0 / ff) * (f0 / ff);
            out.lam(i, f) = sigL[static_cast<std::size_t>(f)].wavelength().value_or(0.0);
        }
    }

    if (cs != nullptr) {
        const int inet = cs->find_grid_index(pos);
        if (inet >= 0 && static_cast<std::size_t>(inet) < cs->lc.size()) {
            const auto& l = cs->lc[static_cast<std::size_t>(inet)];
            for (int i = 0; i < n; ++i) {
                auto it = l.stec_quality.find(obs.sat[static_cast<std::size_t>(i)]);
                if (it != l.stec_quality.end() && std::isfinite(it->second) &&
                    it->second > 0.0) {
                    out.iono_sig(i) = it->second;
                }
            }
            if (std::isfinite(l.trop_quality) && l.trop_quality > 0.0) {
                out.ztd_sig = l.trop_quality;
            }
        }
    }
    return out;
}

}  // namespace cssrlib::engine
