#include "cssrlib/engine/gnssobs.hpp"
#include "cssrlib/core/constants.hpp"
#include "cssrlib/domain/coords.hpp"
#include "cssrlib/domain/sat.hpp"
#include "cssrlib/models/tides.hpp"

#include <algorithm>
#include <cmath>

namespace cssrlib::engine {

using namespace core;
using namespace domain;
using namespace models;

Eigen::Vector3d gnssobs::predict_receiver_ecef(const Obs& obs,
                                               const Eigen::Vector3d* rr) const {
    const double tt = timediff(obs.t, nav.rcv.t);
    Eigen::Vector3d rr_ = Eigen::Vector3d::Zero();
    if (rr == nullptr) {
        if (nav.flt.x.size() >= 3) rr_ = nav.flt.x.head<3>();
        if (nav.cfg.pmode > 0 && nav.flt.x.size() >= 6) {
            rr_ += nav.flt.x.segment<3>(3) * tt;
        }
    } else {
        rr_ = *rr;
    }

    Eigen::Vector3d disp = Eigen::Vector3d::Zero();
    if (nav.cfg.tidecorr == uTideModel::SIMPLE) {
        disp = tidedisp(gpst2utc(obs.t), ecef2pos(rr_));
    } else if (nav.cfg.tidecorr == uTideModel::IERS2010) {
        disp = tidedispIERS2010(gpst2utc(obs.t), ecef2pos(rr_));
    }
    return rr_ + disp;
}

std::vector<int> gnssobs::qcedit(const Obs& obs, const Eigen::MatrixXd& rs,
                                 const Eigen::VectorXd& dts,
                                 const Eigen::VectorXi& svh,
                                 const Eigen::Vector3d* rr,
                                 ReceiverState* rcv_ptr) {
    ReceiverState& rcv = (rcv_ptr == nullptr) ? nav.rcv : *rcv_ptr;
    const Eigen::Vector3d rr_ = predict_receiver_ecef(obs, rr);
    const Eigen::Vector3d pos = ecef2pos(rr_);

    const int nf = nav.cfg.nf;
    rcv.edt = Eigen::MatrixXi::Zero(MAXSAT, nf);
    rcv.slip.setZero();

    std::unordered_map<int, int> sat_to_row;
    for (std::size_t j = 0; j < obs.sat.size(); ++j) {
        sat_to_row[obs.sat[j]] = static_cast<int>(j);
    }

    std::vector<int> admitted;
    for (int i = 0; i < MAXSAT; ++i) {
        const int sat_i = i + 1;
        const auto [sys_i, prn_i] = sat2prn(sat_i);
        (void)prn_i;

        auto it_row = sat_to_row.find(sat_i);
        if (it_row == sat_to_row.end()) {
            rcv.edt.row(i).setOnes();
            continue;
        }
        if (std::find(nav.cfg.excl_sat.begin(), nav.cfg.excl_sat.end(), sat_i) !=
            nav.cfg.excl_sat.end()) {
            rcv.edt.row(i).setOnes();
            continue;
        }

        const int j = it_row->second;
        if (rs.row(j).hasNaN() || std::isnan(dts(j))) {
            rcv.edt.row(i).setOnes();
            continue;
        }
        if (svh(j) > 0) {
            rcv.edt.row(i).setOnes();
            continue;
        }

        const auto [rng, e] = domain::geodist(rs.row(j).transpose(), rr_);
        (void)rng;
        const auto [az, el] = domain::satazel(pos, e);
        (void)az;
        rcv.el(i) = el;
        if (el < nav.cfg.elmin) {
            rcv.edt.row(i).setOnes();
            continue;
        }

        auto it_sys = obs.sig.find(sys_i);
        if (it_sys == obs.sig.end()) {
            rcv.edt.row(i).setOnes();
            continue;
        }
        const auto& sigsPR = it_sys->second.at(uTYP::C);
        const auto& sigsCP = it_sys->second.at(uTYP::L);
        const auto& sigsCN = it_sys->second.at(uTYP::S);

        const int n_seen =
            std::min(nf, static_cast<int>(obs.L.cols()));
        for (int f = 0; f < n_seen; ++f) {
            if (obs.L(j, f) != 0.0 && obs.P(j, f) != 0.0) {
                rcv.band_seen(i, f) = true;
            }
        }

        for (int f = 0; f < nf; ++f) {
            if (f >= static_cast<int>(sigsCP.size())) {
                rcv.edt(i, f) = 1;
                continue;
            }
            if (f < obs.lli.cols() && (obs.lli(j, f) & 1)) {
                rcv.slip(i, f) = 1;
            }
            if (f >= obs.P.cols() || obs.P(j, f) == 0.0) {
                rcv.edt(i, f) = 1;
                continue;
            }
            if (f >= obs.L.cols() || obs.L(j, f) == 0.0) {
                rcv.edt(i, f) = 1;
                continue;
            }
            const double cnr_min =
                (f < static_cast<int>(sigsCN.size()) && sigsCN[static_cast<std::size_t>(f)].isGPS_PY())
                    ? nav.cfg.cnr_min_gpy
                    : nav.cfg.cnr_min;
            if (f < obs.S.cols() && obs.S(j, f) < cnr_min) {
                rcv.edt(i, f) = 1;
            }
        }

        // Geometry-free L1-L2 slip check
        if (obs.L.cols() > 1 && sigsCP.size() > 1) {
            const double L1R = obs.L(j, 0);
            const double L2R = obs.L(j, 1);
            if (L1R != 0.0 && L2R != 0.0) {
                double lam1 = 0.0, lam2 = 0.0;
                if (sys_i == uGNSS::GLO) {
                    auto it_ch = nav.data.glo_ch.find(sat_i);
                    if (it_ch != nav.data.glo_ch.end()) {
                        lam1 = sigsCP[0].wavelength(it_ch->second).value_or(0.0);
                        lam2 = sigsCP[1].wavelength(it_ch->second).value_or(0.0);
                    }
                } else {
                    lam1 = sigsCP[0].wavelength().value_or(0.0);
                    lam2 = sigsCP[1].wavelength().value_or(0.0);
                }
                const double gf1 = L1R * lam1 - L2R * lam2;
                const double gf0 = rcv.gf(i);
                if (gf1 != 0.0) rcv.gf(i) = gf1;
                if (gf0 != 0.0 && gf1 != 0.0 &&
                    std::abs(gf1 - gf0) > nav.cfg.thresslip) {
                    rcv.slip(i, 0) = 1;
                    rcv.slip(i, 1) = 1;
                }
            }
        }

        const int nf_sys = std::min({nf, static_cast<int>(sigsCP.size()),
                                     static_cast<int>(sigsPR.size())});
        if (nf_sys <= 0) {
            rcv.edt.row(i).setOnes();
            continue;
        }
        bool any_judged = false;
        bool any_bad = false;
        for (int f = 0; f < nf_sys; ++f) {
            const bool j_f = nav.cfg.sat_band_plan ? rcv.band_seen(i, f) : true;
            if (!j_f) {
                rcv.edt(i, f) = 1;
            } else {
                any_judged = true;
                if (rcv.edt(i, f) > 0) any_bad = true;
            }
        }
        if (!any_judged || any_bad) {
            rcv.edt.row(i).setOnes();
            continue;
        }
        admitted.push_back(sat_i);
    }

    return admitted;
}

}  // namespace cssrlib::engine
