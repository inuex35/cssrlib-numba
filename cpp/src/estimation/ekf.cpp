#include "cssrlib/engine/gnssobs.hpp"
#include "cssrlib/core/constants.hpp"
#include "cssrlib/domain/sat.hpp"
#include "cssrlib/models/ephemeris.hpp"

#include <algorithm>
#include <cmath>
#include <unordered_set>

namespace cssrlib::engine {

using namespace core;
using namespace domain;
using namespace models;

int gnssobs::udstate(const Obs& obs) {
    const double tt = timediff(obs.t, nav.rcv.t);
    const int ns = static_cast<int>(obs.sat.size());
    const int nx = nav.flt.nx;

    if (nav.cfg.pmode > 0 && nx >= 6) {
        nav.flt.x.head<3>() += nav.flt.x.segment<3>(3) * tt;
        // Apply Phi * P * Phi^T in-place without O(nx^3) dense multiply:
        // Phi = I + tt * E_{0:3, 3:6}
        nav.flt.P.topRows<3>() += tt * nav.flt.P.middleRows<3>(3);
        nav.flt.P.leftCols<3>() += tt * nav.flt.P.middleCols<3>(3);
    }

    const double abs_tt = std::abs(tt);
    for (int k = 0; k < nav.flt.nq; ++k) {
        nav.flt.P(k, k) += q(k) * abs_tt;
    }

    for (int f = 0; f < nav.cfg.nf; ++f) {
        for (int i = 0; i < MAXSAT; ++i) {
            const int sat_ = i + 1;
            const auto [sys_i, prn_i] = sat2prn(sat_);
            (void)prn_i;
            ++nav.rcv.outc(i, f);
            const bool reset = (nav.rcv.outc(i, f) > nav.cfg.maxout) ||
                               (nav.rcv.edt(i, f) > 0) ||
                               (nav.rcv.slip(i, f) > 0);
            if (!obs.sig.count(sys_i)) continue;
            if (f >= nsig_sys(obs, sys_i)) continue;

            const int jb = IB(sat_, f, nav.flt.na);
            if (reset && nav.flt.x(jb) != 0.0) {
                initx(0.0, 0.0, jb);
                nav.rcv.outc(i, f) = 0;
                nav.rcv.slip(i, f) = 0;
            }
            if (nav.flt.niono > 0) {
                const int ji = II(sat_, nav.flt.na);
                if (reset && nav.flt.x(ji) != 0.0) {
                    initx(0.0, 0.0, ji);
                }
            }
        }

        Eigen::VectorXd bias = Eigen::VectorXd::Zero(ns);
        Eigen::VectorXd ion = Eigen::VectorXd::Zero(ns);
        double f1 = 0.0;

        for (int i = 0; i < ns; ++i) {
            const int sat_i = obs.sat[static_cast<std::size_t>(i)];
            if (nav.rcv.edt(sat_i - 1, f) > 0) continue;
            const auto [sys_i, prn_i] = sat2prn(sat_i);
            (void)prn_i;
            if (f >= nsig_sys(obs, sys_i)) continue;

            if (nav.cfg.nf > 1 && nav.flt.niono > 0) {
                const auto& sigsC = obs.sig.at(sys_i).at(uTYP::C);
                const double pr1 = obs.P(i, 0);
                const double pr2 = obs.P(i, 1);
                if (pr1 == 0.0 || pr2 == 0.0) continue;
                std::optional<double> of1, of2;
                if (sys_i == uGNSS::GLO) {
                    auto it = nav.data.glo_ch.find(sat_i);
                    if (it == nav.data.glo_ch.end()) continue;
                    of1 = sigsC[0].frequency(it->second);
                    of2 = sigsC[1].frequency(it->second);
                } else {
                    of1 = sigsC[0].frequency();
                    of2 = sigsC[1].frequency();
                }
                if (!of1 || !of2) continue;
                f1 = *of1;
                const double f2 = *of2;
                ion(i) = (pr1 - pr2) / (1.0 - (f1 / f2) * (f1 / f2));
            }

            const auto& sig = obs.sig.at(sys_i).at(uTYP::L)[static_cast<std::size_t>(f)];
            std::optional<double> ofi;
            if (sys_i == uGNSS::GLO) {
                auto it = nav.data.glo_ch.find(sat_i);
                if (it == nav.data.glo_ch.end()) continue;
                ofi = sig.frequency(it->second);
            } else {
                ofi = sig.frequency();
            }
            if (!ofi || *ofi <= 0.0) continue;
            const double fi = *ofi;
            const double lam = CLIGHT / fi;
            const double cp = obs.L(i, f);
            const double pr = obs.P(i, f);
            if (cp == 0.0 || pr == 0.0) continue;
            bias(i) = cp - pr / lam + 2.0 * ion(i) / lam * (f1 / fi) * (f1 / fi);
        }

        for (int i = 0; i < ns; ++i) {
            const int sat_i = obs.sat[static_cast<std::size_t>(i)];
            const int jb = IB(sat_i, f, nav.flt.na);
            if (bias(i) != 0.0 && nav.flt.x(jb) == 0.0) {
                initx(bias(i), nav.cfg.sig_n0 * nav.cfg.sig_n0, jb);
            }
            if (nav.flt.niono > 0) {
                const int ji = II(sat_i, nav.flt.na);
                if (ion(i) != 0.0 && nav.flt.x(ji) == 0.0) {
                    initx(ion(i), nav.cfg.sig_ion0 * nav.cfg.sig_ion0, ji);
                }
            }
        }
    }
    return 0;
}

std::tuple<Eigen::VectorXd, Eigen::MatrixXd, Eigen::MatrixXd>
gnssobs::kfupdate(Eigen::VectorXd x, Eigen::MatrixXd P,
                  const Eigen::MatrixXd& H, const Eigen::VectorXd& v,
                  const Eigen::MatrixXd& R) {
    std::vector<Eigen::Index> act;
    act.reserve(static_cast<std::size_t>(P.rows()));
    for (Eigen::Index i = 0; i < P.rows(); ++i) {
        if (P(i, i) > 0.0) act.push_back(i);
    }

    if (static_cast<Eigen::Index>(act.size()) < P.rows()) {
        const Eigen::Index na = static_cast<Eigen::Index>(act.size());
        Eigen::MatrixXd H_(H.rows(), na);
        Eigen::MatrixXd P_(na, na);
        for (Eigen::Index c = 0; c < na; ++c) {
            H_.col(c) = H.col(act[static_cast<std::size_t>(c)]);
            for (Eigen::Index r = 0; r < na; ++r) {
                P_(r, c) = P(act[static_cast<std::size_t>(r)],
                             act[static_cast<std::size_t>(c)]);
            }
        }
        const Eigen::MatrixXd PHt = P_ * H_.transpose();
        const Eigen::MatrixXd S = H_ * PHt + R;
        const Eigen::MatrixXd K = PHt * S.inverse();
        const Eigen::VectorXd dx = K * v;
        for (Eigen::Index r = 0; r < na; ++r) {
            x(act[static_cast<std::size_t>(r)]) += dx(r);
        }
        const Eigen::MatrixXd IKH = Eigen::MatrixXd::Identity(na, na) - K * H_;
        const Eigen::MatrixXd Pn = IKH * P_ * IKH.transpose() + K * R * K.transpose();
        for (Eigen::Index c = 0; c < na; ++c) {
            for (Eigen::Index r = 0; r < na; ++r) {
                P(act[static_cast<std::size_t>(r)],
                  act[static_cast<std::size_t>(c)]) = Pn(r, c);
            }
        }
        return {std::move(x), std::move(P), S};
    }

    const Eigen::MatrixXd PHt = P * H.transpose();
    const Eigen::MatrixXd S = H * PHt + R;
    const Eigen::MatrixXd K = PHt * S.inverse();
    x += K * v;
    const Eigen::MatrixXd IKH =
        Eigen::MatrixXd::Identity(P.rows(), P.rows()) - K * H;
    P = IKH * P * IKH.transpose() + K * R * K.transpose();
    return {std::move(x), std::move(P), S};
}

bool gnssobs::valpos(const Eigen::VectorXd&, const Eigen::MatrixXd&,
                     double) const {
    return true;
}

void gnssobs::initx(double x0, double v0, int i) {
    nav.flt.x(i) = x0;
    nav.flt.P.row(i).setZero();
    nav.flt.P.col(i).setZero();
    nav.flt.P(i, i) = v0;
}

int gnssobs::process(const Obs& obs, ssr::cssr* cs, const peph* orb,
                     const biasdec* bsx) {
    if (obs.sat.empty()) return 0;
    nav.rcv.nsat[0] = static_cast<int>(obs.sat.size());

    const auto sp = satposs(obs, nav, cs, orb);
    nav.rcv.nsat[1] = sp.nsat;
    if (sp.nsat < 6) return 0;

    const auto sat_ed = qcedit(obs, sp.rs, sp.dts, sp.svh);
    std::unordered_set<int> ed_set(sat_ed.begin(), sat_ed.end());
    std::vector<int> iu;
    for (std::size_t i = 0; i < obs.sat.size(); ++i) {
        if (ed_set.count(obs.sat[i])) iu.push_back(static_cast<int>(i));
    }
    const int ns = static_cast<int>(iu.size());
    nav.rcv.nsat[2] = ns;
    if (ns < 6) return 0;

    udstate(obs);
    Eigen::VectorXd xp = nav.flt.x;

    auto zd = zdres(obs, cs, bsx, sp.rs, sp.vs, sp.dts, xp.head<3>());
    std::vector<int> sat(static_cast<std::size_t>(ns));
    Eigen::MatrixXd y(ns, nav.cfg.nf * 2);
    Eigen::MatrixXd e(ns, 3);
    Eigen::VectorXd el(ns);
    for (int k = 0; k < ns; ++k) {
        const int r = iu[static_cast<std::size_t>(k)];
        sat[static_cast<std::size_t>(k)] = obs.sat[static_cast<std::size_t>(r)];
        y.row(k) = zd.y.row(r);
        e.row(k) = zd.e.row(r);
        el(k) = zd.el(r);
        nav.rcv.el(sat[static_cast<std::size_t>(k)] - 1) = el(k);
    }
    nav.rcv.sat = sat;

    auto sd1 = sdres(obs, xp, y, e, sat, el);
    auto [xp2, Pp2, S1] = kfupdate(xp, nav.flt.P, sd1.H, sd1.v, sd1.R);
    (void)S1;

    auto zd2 = zdres(obs, cs, bsx, sp.rs, sp.vs, sp.dts, xp2.head<3>());
    for (int k = 0; k < ns; ++k) {
        const int r = iu[static_cast<std::size_t>(k)];
        y.row(k) = zd2.y.row(r);
        e.row(k) = zd2.e.row(r);
    }
    auto sd2 = sdres(obs, xp2, y, e, sat, el);
    if (valpos(sd2.v, sd2.R)) {
        nav.flt.x = xp2;
        nav.flt.P = Pp2;
        for (int k = 0; k < ns; ++k) {
            const int j = sat[static_cast<std::size_t>(k)] - 1;
            for (int f = 0; f < nav.cfg.nf; ++f) {
                if (nav.rcv.vsat(j, f) != 0) nav.rcv.outc(j, f) = 0;
            }
        }
        nav.rcv.smode = 5;
    } else {
        nav.rcv.smode = 0;
    }

    if (nav.cfg.armode > 0) {
        const auto res = resolve_ambiguities(sat);
        if (res.nb > 0) {
            auto zd3 = zdres(obs, cs, bsx, sp.rs, sp.vs, sp.dts, res.xa.head<3>());
            for (int k = 0; k < ns; ++k) {
                const int r = iu[static_cast<std::size_t>(k)];
                y.row(k) = zd3.y.row(r);
                e.row(k) = zd3.e.row(r);
            }
            auto sd3 = sdres(obs, res.xa, y, e, sat, el);
            if (valpos(sd3.v, sd3.R)) {
                if (nav.cfg.armode == 3) holdamb(res.xa);
                nav.rcv.smode = 4;
            }
        }
    }

    nav.rcv.t = obs.t;
    return 0;
}

}  // namespace cssrlib::engine
