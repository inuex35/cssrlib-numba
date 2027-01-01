#include "cssrlib/estimation/ambiguity.hpp"
#include "cssrlib/core/mlambda.hpp"
#include "cssrlib/domain/sat.hpp"
#include "cssrlib/engine/gnssobs.hpp"

#include <algorithm>
#include <set>
#include <unordered_set>

namespace cssrlib::estimation {

using namespace core;
using namespace domain;

std::pair<std::vector<std::pair<int, int>>, Eigen::MatrixXi> ddidx_core(
    const std::vector<int>& sat_arr, const Eigen::VectorXd& nav_x,
    const Eigen::MatrixXi& nav_vsat, const Eigen::VectorXd& nav_el, int na,
    int nf, double elmaskar) {
    std::vector<bool> sat_present(static_cast<std::size_t>(MAXSAT + 2), false);
    for (int s : sat_arr) {
        if (s > 0 && s <= MAXSAT) sat_present[static_cast<std::size_t>(s)] = true;
    }

    Eigen::MatrixXi fix = Eigen::MatrixXi::Zero(MAXSAT, nf);
    std::vector<std::pair<int, int>> ix;

    for (int m = 0; m < static_cast<int>(uGNSS::GNSSMAX); ++m) {
        int k = na;
        for (int f = 0; f < nf; ++f) {
            int i_ref = -1;
            for (int i = k; i < k + MAXSAT; ++i) {
                const int sat_i = i - k + 1;
                if (static_cast<int>(sat2prn(sat_i).first) != m) continue;
                if (!sat_present[static_cast<std::size_t>(sat_i)] ||
                    nav_x(i) == 0.0 || nav_vsat(sat_i - 1, f) == 0) {
                    continue;
                }
                if (nav_el(sat_i - 1) >= elmaskar) {
                    fix(sat_i - 1, f) = 2;
                    i_ref = i;
                    break;
                } else {
                    fix(sat_i - 1, f) = 1;
                }
            }
            if (i_ref >= 0) {
                for (int j = k; j < k + MAXSAT; ++j) {
                    const int sat_j = j - k + 1;
                    if (static_cast<int>(sat2prn(sat_j).first) != m) continue;
                    if (j == i_ref ||
                        !sat_present[static_cast<std::size_t>(sat_j)] ||
                        nav_x(j) == 0.0 || nav_vsat(sat_j - 1, f) == 0) {
                        continue;
                    }
                    if (nav_el(sat_j - 1) >= elmaskar) {
                        ix.emplace_back(i_ref, j);
                        fix(sat_j - 1, f) = 2;
                    }
                }
            }
            k += MAXSAT;
        }
    }
    return {ix, fix};
}

DdSolution solve_dd_ambiguities(const Eigen::VectorXd& x,
                                const Eigen::MatrixXd& P,
                                const std::vector<std::pair<int, int>>& ix,
                                int na, int nx, int parmode, double P0,
                                double thresar) {
    const Eigen::Index nb = static_cast<Eigen::Index>(ix.size());
    const Eigen::Index namb = nx - na;
    Eigen::VectorXd y(nb);
    Eigen::MatrixXd DP(nb, namb);
    Eigen::MatrixXd Qab(na, nb);

    for (Eigen::Index k = 0; k < nb; ++k) {
        const int i0 = ix[static_cast<std::size_t>(k)].first;
        const int i1 = ix[static_cast<std::size_t>(k)].second;
        y(k) = x(i0) - x(i1);
        DP.row(k) = P.row(i0).segment(na, namb) - P.row(i1).segment(na, namb);
        Qab.col(k) = P.col(i0).head(na) - P.col(i1).head(na);
    }
    Eigen::MatrixXd Qb(nb, nb);
    for (Eigen::Index k = 0; k < nb; ++k) {
        const int i0 = ix[static_cast<std::size_t>(k)].first - na;
        const int i1 = ix[static_cast<std::size_t>(k)].second - na;
        Qb.col(k) = DP.col(i0) - DP.col(i1);
    }

    const auto res = mlambda(y, Qb, 2, parmode, P0);
    const double s0 = (res.sqnorm.size() > 0) ? res.sqnorm(0) : 0.0;
    const double s1 = (res.sqnorm.size() > 1) ? res.sqnorm(1) : 0.0;
    const bool accepted =
        (res.nfix > 0) &&
        (parmode == 2 || s0 <= 0.0 || (s1 / s0) >= thresar);

    DdSolution sol;
    sol.accepted = accepted;
    sol.s0 = s0;
    sol.s1 = s1;
    sol.nfix = res.nfix;
    sol.ps = res.Ps;
    sol.bias = (res.afix.cols() > 0) ? Eigen::VectorXd(res.afix.col(0))
                                     : Eigen::VectorXd();
    if (accepted) {
        const Eigen::VectorXd y_res = y - sol.bias;
        const Eigen::MatrixXd K = Qab * Qb.inverse();
        sol.xa_corr = K * y_res;
        sol.Pa_corr = K * Qab.transpose();
    }
    return sol;
}

}  // namespace cssrlib::estimation

namespace cssrlib::engine {

using namespace core;
using namespace domain;
using namespace estimation;

std::vector<std::pair<int, int>> gnssobs::ddidx(const std::vector<int>& sat) {
    auto [ix, fix] = ddidx_core(sat, nav.flt.x, nav.rcv.vsat, nav.rcv.el,
                                nav.flt.na, nav.cfg.nf, nav.cfg.elmaskar);
    nav.rcv.fix = std::move(fix);
    return ix;
}

Eigen::VectorXd gnssobs::restamb(
    const Eigen::VectorXd& bias,
    const std::vector<std::pair<int, int>>& ix) const {
    Eigen::VectorXd xa = nav.flt.x;
    xa.head(nav.flt.na) = nav.flt.xa.head(nav.flt.na);
    for (std::size_t k = 0; k < ix.size(); ++k) {
        xa(ix[k].second) = xa(ix[k].first) - bias(static_cast<Eigen::Index>(k));
    }
    return xa;
}

ArResult gnssobs::resolve_ambiguities(const std::vector<int>& sat) {
    std::pair<int, Eigen::VectorXd> r =
        nav.cfg.rtklib_mode
            ? resamb_lambda_rtklib(sat)
            : resamb_lambda(sat, nav.cfg.parmode, nav.cfg.par_P0);
    return ArResult{r.first, std::move(r.second), last_s0, last_s1};
}

std::pair<int, Eigen::VectorXd> gnssobs::resamb_lambda(
    const std::vector<int>& sat, int parmode, double P0) {
    last_s0 = 0.0;
    last_s1 = 0.0;
    const auto ix = ddidx(sat);
    int nb = static_cast<int>(ix.size());
    if (nb <= 0) return {0, Eigen::VectorXd()};

    DdSolution sol;
    try {
        sol = solve_dd_ambiguities(nav.flt.x, nav.flt.P, ix, nav.flt.na,
                                   nav.flt.nx, parmode, P0, nav.cfg.thresar);
    } catch (const LambdaError&) {
        return {0, Eigen::VectorXd()};
    }

    last_s0 = sol.s0;
    last_s1 = sol.s1;
    Eigen::VectorXd xa;
    if (sol.accepted) {
        nav.flt.xa = nav.flt.x.head(nav.flt.na) - sol.xa_corr;
        nav.flt.Pa = nav.flt.P.topLeftCorner(nav.flt.na, nav.flt.na) - sol.Pa_corr;
        xa = restamb(sol.bias, ix);
    } else {
        nb = 0;
    }
    return {nb, xa};
}

std::pair<int, Eigen::VectorXd> gnssobs::resamb_lambda_rtklib(
    const std::vector<int>& sat) {
    std::unordered_set<int> valid(sat.begin(), sat.end());
    for (int i = 0; i < MAXSAT; ++i) {
        const int sv = i + 1;
        for (int f = 0; f < nav.cfg.nf; ++f) {
            if (valid.count(sv) && nav.rcv.vsat(i, f) != 0) {
                ++nav.rcv.lock(i, f);
            } else {
                nav.rcv.lock(i, f) = 0;
            }
        }
    }

    auto [nb, xa] = resamb_lambda(sat, 1, nav.cfg.par_P0);
    const double ratio = guarded_ratio(last_s0, last_s1);
    if (nb > 0) {
        nav.rcv.prev_ratio1 = ratio;
        nav.rcv.prev_ratio2 = ratio;
        nav.rcv.excsat = 0;
        return {nb, xa};
    }
    nav.rcv.prev_ratio1 = ratio;
    if (static_cast<int>(sat.size()) < nav.cfg.minfixsats) return {0, xa};

    std::size_t start = 0;
    auto it = std::find(sat.begin(), sat.end(), nav.rcv.excsat);
    if (it != sat.end()) start = static_cast<std::size_t>(it - sat.begin()) + 1;
    std::vector<int> order;
    for (std::size_t k = start; k < sat.size(); ++k) order.push_back(sat[k]);
    for (std::size_t k = 0; k < start; ++k) order.push_back(sat[k]);

    int exc = 0;
    if (nav.cfg.arfilter && ratio < nav.cfg.thresar &&
        nav.rcv.prev_ratio2 > 0.0 && ratio < 1.1 * nav.rcv.prev_ratio2) {
        for (int s : order) {
            for (int f = 0; f < nav.cfg.nf; ++f) {
                if (nav.rcv.lock(s - 1, f) == 1) {
                    exc = s;
                    break;
                }
            }
            if (exc != 0) break;
        }
    }
    if (exc == 0) {
        for (int s : order) {
            if ((nav.rcv.vsat.row(s - 1).array() != 0).any()) {
                exc = s;
                break;
            }
        }
    }
    if (exc == 0) return {0, xa};

    const Eigen::RowVectorXi vsat_row = nav.rcv.vsat.row(exc - 1);
    nav.rcv.vsat.row(exc - 1).setZero();
    std::vector<int> sat2;
    for (int s : sat) {
        if (s != exc) sat2.push_back(s);
    }
    std::tie(nb, xa) = resamb_lambda(sat2, 1, nav.cfg.par_P0);
    nav.rcv.vsat.row(exc - 1) = vsat_row;

    if (nb > 0) {
        nav.rcv.prev_ratio2 = guarded_ratio(last_s0, last_s1);
        nav.rcv.excsat = exc;
        return {nb, xa};
    }
    nav.rcv.excsat = 0;
    return {0, xa};
}

std::pair<int, Eigen::VectorXd> gnssobs::resamb_lambda_subsets(
    const std::vector<int>& sat) {
    auto [nb_full, xa_full] = resamb_lambda_rtklib(sat);
    const double ratio_full = guarded_ratio(last_s0, last_s1);
    if (nb_full > 0 && ratio_full >= nav.cfg.thresar + 0.5) {
        return {nb_full, xa_full};
    }

    int best_nb = nb_full;
    Eigen::VectorXd best_xa = xa_full;
    double best_ratio = ratio_full;
    Eigen::MatrixXi best_fix = nav.rcv.fix;
    Eigen::VectorXd best_nav_xa = nav.flt.xa;
    Eigen::MatrixXd best_nav_Pa = nav.flt.Pa;

    const std::vector<std::set<uGNSS>> subsets = {
        {uGNSS::GPS, uGNSS::GAL, uGNSS::QZS},
        {uGNSS::GPS, uGNSS::GAL, uGNSS::QZS, uGNSS::BDS},
        {uGNSS::GPS, uGNSS::GAL, uGNSS::QZS, uGNSS::GLO},
    };

    const Eigen::MatrixXi vsat_snap = nav.rcv.vsat;
    for (const auto& keep : subsets) {
        nav.rcv.vsat = vsat_snap;
        std::vector<int> sub_sat;
        for (int s : sat) {
            if (keep.count(sat2prn(s).first)) {
                sub_sat.push_back(s);
            } else {
                nav.rcv.vsat.row(s - 1).setZero();
            }
        }
        if (static_cast<int>(sub_sat.size()) < nav.cfg.minfixsats) continue;
        auto [nb_s, xa_s] = resamb_lambda(sub_sat, 1, nav.cfg.par_P0);
        if (nb_s <= 0) continue;
        const double ratio_s = guarded_ratio(last_s0, last_s1);
        if (ratio_s < nav.cfg.thresar) continue;
        if (ratio_s > best_ratio) {
            best_nb = nb_s;
            best_xa = xa_s;
            best_ratio = ratio_s;
            best_fix = nav.rcv.fix;
            best_nav_xa = nav.flt.xa;
            best_nav_Pa = nav.flt.Pa;
        }
    }
    nav.rcv.vsat = vsat_snap;
    nav.rcv.fix = best_fix;
    nav.flt.xa = best_nav_xa;
    nav.flt.Pa = best_nav_Pa;

    if (best_nb > 0) {
        last_s0 = 1.0;
        last_s1 = best_ratio;
    }
    return {best_nb, best_xa};
}

int gnssobs::holdamb(const Eigen::VectorXd& xa) {
    const int nb = nav.flt.nx - nav.flt.na;
    Eigen::VectorXd v = Eigen::VectorXd::Zero(nb);
    Eigen::MatrixXd H = Eigen::MatrixXd::Zero(nb, nav.flt.nx);
    int nv = 0;

    for (int m = 0; m < static_cast<int>(uGNSS::GNSSMAX); ++m) {
        for (int f = 0; f < nav.cfg.nf; ++f) {
            std::vector<int> idx;
            for (int i = 0; i < MAXSAT; ++i) {
                if (static_cast<int>(sat2prn(i + 1).first) != m ||
                    nav.rcv.fix(i, f) != 2) {
                    continue;
                }
                idx.push_back(IB(i + 1, f, nav.flt.na));
                nav.rcv.fix(i, f) = 3;
            }
            for (std::size_t i = 1; i < idx.size(); ++i) {
                v(nv) = (xa(idx[0]) - xa(idx[i])) -
                        (nav.flt.x(idx[0]) - nav.flt.x(idx[i]));
                H(nv, idx[0]) = 1.0;
                H(nv, idx[i]) = -1.0;
                ++nv;
            }
        }
    }
    if (nv > 0) {
        const Eigen::MatrixXd R = Eigen::MatrixXd::Identity(nv, nv) * VAR_HOLDAMB;
        auto [xn, Pn, S] = kfupdate(nav.flt.x, nav.flt.P, H.topRows(nv), v.head(nv), R);
        (void)S;
        nav.flt.x = std::move(xn);
        nav.flt.P = std::move(Pn);
    }
    return 0;
}

int gnssobs::holdamb_flags() {
    int n_held = 0;
    for (int i = 0; i < MAXSAT; ++i) {
        for (int f = 0; f < nav.cfg.nf; ++f) {
            if (nav.rcv.fix(i, f) == 2) {
                nav.rcv.fix(i, f) = 3;
                ++n_held;
            }
        }
    }
    return n_held;
}

}  // namespace cssrlib::engine
