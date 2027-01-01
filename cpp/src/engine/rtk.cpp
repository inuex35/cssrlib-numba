#include "cssrlib/engine/rtk.hpp"
#include "cssrlib/core/constants.hpp"
#include "cssrlib/domain/sat.hpp"
#include "cssrlib/estimation/config.hpp"
#include "cssrlib/models/ephemeris.hpp"

#include <algorithm>
#include <unordered_map>
#include <unordered_set>

namespace cssrlib::engine {

using namespace core;
using namespace domain;
using namespace estimation;
using namespace models;

rtkpos::rtkpos(Nav& nav_in, const Eigen::Vector3d& pos0,
               const std::string& logfile, std::optional<ProcConfig> cfg)
    : gnssobs(nav_in, pos0, logfile,
              cfg.has_value() ? cfg : rtk_config(nav_in.cfg.nf, nav_in.cfg.pmode)),
      base_rcv(nav.cfg.nf) {}

namespace {

std::pair<Eigen::MatrixXd, Eigen::MatrixXd> mask_rejected_bands(
    const Obs& obs, const ReceiverState& rcv, int nf) {
    Eigen::MatrixXd L = obs.L;
    Eigen::MatrixXd P = obs.P;
    const int n_bands = std::min(nf, static_cast<int>(obs.L.cols()));
    for (std::size_t r = 0; r < obs.sat.size(); ++r) {
        const int s = obs.sat[r] - 1;
        for (int f = 0; f < n_bands; ++f) {
            if (rcv.edt(s, f) > 0) {
                L(static_cast<Eigen::Index>(r), f) = 0.0;
                P(static_cast<Eigen::Index>(r), f) = 0.0;
            }
        }
    }
    return {L, P};
}

Eigen::MatrixXd gather_rows(const Eigen::MatrixXd& M,
                            const std::vector<int>& idx) {
    if (M.cols() == 0) return Eigen::MatrixXd(static_cast<Eigen::Index>(idx.size()), 0);
    Eigen::MatrixXd out(static_cast<Eigen::Index>(idx.size()), M.cols());
    for (std::size_t k = 0; k < idx.size(); ++k) {
        out.row(static_cast<Eigen::Index>(k)) = M.row(idx[k]);
    }
    return out;
}

Eigen::MatrixXi gather_rows_i(const Eigen::MatrixXi& M,
                              const std::vector<int>& idx) {
    if (M.cols() == 0) return Eigen::MatrixXi(static_cast<Eigen::Index>(idx.size()), 0);
    Eigen::MatrixXi out(static_cast<Eigen::Index>(idx.size()), M.cols());
    for (std::size_t k = 0; k < idx.size(); ++k) {
        out.row(static_cast<Eigen::Index>(k)) = M.row(idx[k]);
    }
    return out;
}

}  // namespace

Eigen::MatrixXd rtkpos::build_frequency_diff(
    const Eigen::MatrixXd& rover, const Eigen::MatrixXd& base) const {
    const int nf = nav.cfg.nf;
    Eigen::MatrixXd res = Eigen::MatrixXd::Zero(rover.rows(), nf);
    const int cols = std::min(
        {nf, static_cast<int>(rover.cols()), static_cast<int>(base.cols())});
    for (Eigen::Index r = 0; r < rover.rows(); ++r) {
        for (int c = 0; c < cols; ++c) {
            if (rover(r, c) != 0.0 && base(r, c) != 0.0) {
                res(r, c) = rover(r, c) - base(r, c);
            }
        }
    }
    return res;
}

std::pair<std::vector<int>, std::vector<int>>
rtkpos::select_common_satellites(const Obs& obs, const Obs& obsb,
                                   const Eigen::MatrixXd& rs,
                                   const Eigen::VectorXd& dts,
                                   const Eigen::VectorXi& svh,
                                   const Eigen::MatrixXd& rsb,
                                   const Eigen::VectorXd& dtsb,
                                   const Eigen::VectorXi& svhb) {
    const auto sat_ed_r = qcedit(obsb, rsb, dtsb, svhb, &nav.cfg.rb, &base_rcv);
    const auto sat_ed_u = qcedit(obs, rs, dts, svh, nullptr, &nav.rcv);

    nav.rcv.slip = nav.rcv.slip.cwiseMax(base_rcv.slip);

    std::unordered_set<int> set_r(sat_ed_r.begin(), sat_ed_r.end());
    std::vector<int> sat_ed;
    for (int s : sat_ed_u) {
        if (set_r.count(s)) sat_ed.push_back(s);
    }
    std::sort(sat_ed.begin(), sat_ed.end());

    std::unordered_map<int, int> u_map, r_map;
    for (std::size_t i = 0; i < obs.sat.size(); ++i) u_map[obs.sat[i]] = static_cast<int>(i);
    for (std::size_t i = 0; i < obsb.sat.size(); ++i) r_map[obsb.sat[i]] = static_cast<int>(i);

    std::vector<int> iu, ir;
    for (int s : sat_ed) {
        iu.push_back(u_map.at(s));
        ir.push_back(r_map.at(s));
    }

    return {iu, ir};
}

Obs rtkpos::build_single_differences(const Obs& obs, const Obs& obsb,
    const std::vector<int>& iu, const std::vector<int>& ir) const {
    const auto [Lu, Pu] = mask_rejected_bands(obs, nav.rcv, nav.cfg.nf);
    const auto [Lr, Pr] = mask_rejected_bands(obsb, base_rcv, nav.cfg.nf);
    Obs obs_sd = obs;
    obs_sd.sat.clear();
    for (int i : iu) obs_sd.sat.push_back(obs.sat[i]);
    obs_sd.L = build_frequency_diff(gather_rows(Lu, iu), gather_rows(Lr, ir));
    obs_sd.P = build_frequency_diff(gather_rows(Pu, iu), gather_rows(Pr, ir));
    if (obs.S.rows() == static_cast<Eigen::Index>(obs.sat.size())) {
        obs_sd.S = gather_rows(obs.S, iu);
    }
    if (obs.D.rows() == static_cast<Eigen::Index>(obs.sat.size())) {
        obs_sd.D = gather_rows(obs.D, iu);
    }
    if (obs.lli.rows() == static_cast<Eigen::Index>(obs.sat.size())) {
        obs_sd.lli = gather_rows_i(obs.lli, iu);
    }
    return obs_sd;
}

std::pair<std::vector<int>, Obs> rtkpos::single_differences(
    const Obs& obs, const Obs& obsb, const Eigen::MatrixXd& rs,
    const Eigen::VectorXd& dts, const Eigen::VectorXi& svh) {
    const auto spb = satposs(obsb, nav);
    auto [iu, ir] = select_common_satellites(
        obs, obsb, rs, dts, svh, spb.rs, spb.dts, spb.svh);
    return {iu, build_single_differences(obs, obsb, iu, ir)};
}

void rtkpos::update_ambiguities(const Obs& obs) {
    const int ns = static_cast<int>(obs.sat.size());
    for (int f = 0; f < nav.cfg.nf; ++f) {
        for (int i = 0; i < MAXSAT; ++i) {
            ++nav.rcv.outc(i, f);
            const int sat_ = i + 1;
            const auto [sys_i, prn_i] = sat2prn(sat_);
            (void)prn_i;
            const bool reset = (nav.rcv.outc(i, f) > nav.cfg.maxout) ||
                               (nav.rcv.edt(i, f) > 0) ||
                               (nav.rcv.slip(i, f) > 0);
            if (!obs.sig.count(sys_i)) continue;
            const int j = IB(sat_, f, nav.flt.na);
            if (reset && nav.flt.x(j) != 0.0) {
                initx(0.0, 0.0, j);
                nav.rcv.outc(i, f) = 0;
                nav.rcv.slip(i, f) = 0;
            }
        }
        for (int i = 0; i < ns; ++i) {
            const int sat_i = obs.sat[static_cast<std::size_t>(i)];
            if (nav.rcv.edt(sat_i - 1, f) > 0) continue;
            const auto [sys_i, prn_i] = sat2prn(sat_i);
            (void)prn_i;
            if (!obs.sig.count(sys_i)) continue;
            const auto& sigsL = obs.sig.at(sys_i).at(uTYP::L);
            if (f >= static_cast<int>(sigsL.size())) continue;
            const auto& sig = sigsL[static_cast<std::size_t>(f)];
            double fi = 0.0;
            if (sys_i == uGNSS::GLO) {
                auto it = nav.data.glo_ch.find(sat_i);
                fi = sig.frequency(it != nav.data.glo_ch.end() ? it->second : 0)
                         .value_or(0.0);
            } else {
                fi = sig.frequency().value_or(0.0);
            }
            const double lam = (fi > 0.0) ? (CLIGHT / fi) : 0.0;
            const double cp = obs.L(i, f);
            const double pr = obs.P(i, f);
            if (cp == 0.0 || pr == 0.0 || lam == 0.0) continue;
            nav.rcv.outc(sat_i - 1, f) = 0;
            const int j = IB(sat_i, f, nav.flt.na);
            if (nav.flt.x(j) == 0.0) {
                initx(cp - pr / lam, nav.cfg.sig_n0 * nav.cfg.sig_n0, j);
            }
        }
    }
    nav.rcv.slip.setZero();
}

std::optional<CommonObservations> rtkpos::prepare_common_observations(
    const Obs& obs, const Obs& obsb, const Eigen::Vector3d* pos_pred) {
    if (obs.sat.empty() || obsb.sat.empty()) return std::nullopt;

    const auto sp = satposs(obs, nav);
    nav.rcv.nsat[0] = static_cast<int>(obs.sat.size());
    nav.rcv.nsat[1] = sp.nsat;
    if (sp.nsat < 4) return std::nullopt;

    const auto spb = satposs(obsb, nav);
    auto [iu, ir] = select_common_satellites(
        obs, obsb, sp.rs, sp.dts, sp.svh, spb.rs, spb.dts, spb.svh);
    const int ns = static_cast<int>(iu.size());
    nav.rcv.nsat[2] = ns;
    if (ns < 4) return std::nullopt;

    CommonObservations out;
    out.rs = sp.rs;
    out.vs = sp.vs;
    out.dts = sp.dts;
    out.svh = sp.svh;
    out.rsb = spb.rs;
    out.vsb = spb.vs;
    out.dtsb = spb.dts;
    out.svhb = spb.svh;
    out.iu = iu;
    out.ir = ir;
    for (int i : iu) out.sat.push_back(obs.sat[i]);
    out.pos_pred = (pos_pred != nullptr) ? *pos_pred : Eigen::Vector3d(nav.flt.x.head<3>());

    const int nf = nav.cfg.nf;
    out.el.resize(ns);
    out.edt.resize(ns, nf);
    out.edtb.resize(ns, nf);
    for (int k = 0; k < ns; ++k) {
        const int s = out.sat[static_cast<std::size_t>(k)] - 1;
        out.el(k) = nav.rcv.el(s);
        for (int f = 0; f < nf; ++f) {
            out.edt(k, f) = nav.rcv.edt(s, f) > 0;
            out.edtb(k, f) = base_rcv.edt(s, f) > 0;
        }
    }
    nav.rcv.sat = out.sat;
    return out;
}

std::optional<DDMeasurements> rtkpos::prepare_double_difference_measurements(
    const Obs& obs, const Obs& obsb, const Eigen::Vector3d* pos_pred) {
    auto common = prepare_common_observations(obs, obsb, pos_pred);
    if (!common) return std::nullopt;
    DDMeasurements out;
    static_cast<CommonObservations&>(out) = std::move(*common);
    out.obs_sd = build_single_differences(obs, obsb, out.iu, out.ir);
    return out;
}

}  // namespace cssrlib::engine
