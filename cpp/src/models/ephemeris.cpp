#include "cssrlib/models/ephemeris.hpp"
#include "cssrlib/core/constants.hpp"
#include "cssrlib/core/orbit.hpp"
#include "cssrlib/domain/coords.hpp"
#include "cssrlib/domain/sat.hpp"
#include "cssrlib/models/glonass.hpp"

#include <cmath>

namespace cssrlib::models {

using namespace core;
using namespace domain;

double max_dtoe(uGNSS sys) {
    switch (sys) {
        case uGNSS::GPS: return 7201.0;
        case uGNSS::GAL: return 14400.0;
        case uGNSS::QZS: return 7201.0;
        case uGNSS::BDS: return 7201.0;
        case uGNSS::IRN: return 7201.0;
        case uGNSS::GLO: return 1800.0;
        case uGNSS::SBS: return 360.0;
        default: return 7201.0;
    }
}

const Eph* findeph(const std::vector<Eph>& ephs, const gtime_t& t, int sat,
                   int iode, int mode) {
    const auto [sys, prn] = sat2prn(sat);
    (void)prn;
    const double tmax = max_dtoe(sys);

    if (iode >= 0) {
        for (const auto& e : ephs) {
            if (e.sat == sat && e.mode == mode && e.iode == iode &&
                std::abs(timediff(t, e.toe)) <= tmax) {
                return &e;
            }
        }
        return nullptr;
    }

    const Eph* best = nullptr;
    double tmin = tmax + 1.0;
    for (const auto& e : ephs) {
        if (e.sat != sat || e.mode != mode) continue;
        const double dt = std::abs(timediff(t, e.toe));
        if (dt <= tmax && dt <= tmin) {
            best = &e;
            tmin = dt;
        }
    }

    if (!best && mode == 0) {
        tmin = tmax + 1.0;
        for (const auto& e : ephs) {
            if (e.sat != sat) continue;
            const double dt = std::abs(timediff(t, e.toe));
            if (dt <= tmax && dt <= tmin) {
                best = &e;
                tmin = dt;
            }
        }
    }
    return best;
}

const Geph* findeph(const std::vector<Geph>& gephs, const gtime_t& t, int sat,
                    int iode, int mode) {
    const auto [sys, prn] = sat2prn(sat);
    (void)prn;
    const double tmax = max_dtoe(sys);

    if (iode >= 0) {
        for (const auto& e : gephs) {
            if (e.sat == sat && e.mode == mode && e.iode == iode &&
                std::abs(timediff(t, e.toe)) <= tmax) {
                return &e;
            }
        }
        return nullptr;
    }

    const Geph* best = nullptr;
    double tmin = tmax + 1.0;
    for (const auto& e : gephs) {
        if (e.sat != sat || e.mode != mode) continue;
        const double dt = std::abs(timediff(t, e.toe));
        if (dt <= tmax && dt <= tmin) {
            best = &e;
            tmin = dt;
        }
    }
    if (!best && mode == 0) {
        tmin = tmax + 1.0;
        for (const auto& e : gephs) {
            if (e.sat != sat) continue;
            const double dt = std::abs(timediff(t, e.toe));
            if (dt <= tmax && dt <= tmin) {
                best = &e;
                tmin = dt;
            }
        }
    }
    return best;
}

double dtadjust(const gtime_t& t1, const gtime_t& t2, double tw) {
    double dt = timediff(t1, t2);
    if (dt > tw) dt -= tw;
    else if (dt < -tw) dt += tw;
    return dt;
}

std::tuple<Eigen::Vector3d, Eigen::Vector3d, double> geph2pos(
    const gtime_t& time, const Geph& geph, double TSTEP) {
    const double t = timediff(time, geph.toe);
    return propagate_glonass(t, geph.pos, geph.vel, geph.acc, geph.taun,
                             geph.gamn, TSTEP);
}

double geph2clk(const gtime_t& time, const Geph& geph) {
    const double ts = timediff(time, geph.toe);
    double t = ts;
    for (int i = 0; i < 2; ++i) {
        t = ts - (-geph.taun + geph.gamn * t);
    }
    return -geph.taun + geph.gamn * t;
}

std::pair<double, double> sys2MuOmega(uGNSS sys) {
    if (sys == uGNSS::GAL) return {MU_GAL, OMGE_GAL};
    if (sys == uGNSS::BDS) return {MU_BDS, OMGE_BDS};
    return {MU_GPS, OMGE};
}

std::tuple<Eigen::Vector3d, Eigen::Vector3d, double> eph2pos(
    const gtime_t& t, const Eph& eph, bool flg_v) {
    const auto [sys, prn] = sat2prn(eph.sat);
    const auto [mu, omge] = sys2MuOmega(sys);
    const double dt = dtadjust(t, eph.toe);

    double dna = eph.deln;
    double Ak = eph.A;
    double nd = 0.0;
    double Akd = 0.0;
    if (eph.mode > 0) {
        dna += 0.5 * dt * eph.delnd;
        Ak += dt * eph.Adot;
        nd = 0.5 * eph.delnd * dt;
        Akd = eph.Adot;
    }
    const double n = std::sqrt(mu / (eph.A * eph.A * eph.A)) + dna;
    const bool is_geo = (sys == uGNSS::BDS && (prn <= 5 || prn >= 59));

    const auto res = broadcast_orbit(
        dt, dtadjust(t, eph.toc), n, nd, Ak, Akd, eph.M0 + n * dt, eph.e,
        eph.omg, eph.cuc, eph.cus, eph.crc, eph.crs, eph.cic, eph.cis,
        eph.i0, eph.idot, eph.OMG0, eph.OMGd, omge, eph.toes, is_geo,
        std::sqrt(mu * eph.A), eph.af0, eph.af1, eph.af2, flg_v);
    return {res.rs, res.vs, res.dts};
}

double eph2clk(const gtime_t& time, const Eph& eph) {
    double t = timediff(time, eph.toc);
    for (int i = 0; i < 2; ++i) {
        t -= eph.af0 + eph.af1 * t + eph.af2 * t * t;
    }
    return eph.af0 + eph.af1 * t + eph.af2 * t * t;
}

SatPossResult satposs(const Obs& obs, Nav& nav, const ISsrOrbitProvider* cs,
                      const peph* orb) {
    const int n = static_cast<int>(obs.sat.size());
    SatPossResult out;
    out.rs = Eigen::MatrixXd::Zero(n, 3);
    out.vs = Eigen::MatrixXd::Zero(n, 3);
    out.dts = Eigen::VectorXd::Zero(n);
    out.svh = Eigen::VectorXi::Zero(n);
    out.nsat = 0;

    for (int i = 0; i < n; ++i) {
        const int sat = obs.sat[static_cast<std::size_t>(i)];
        const auto [sys, prn] = sat2prn(sat);
        (void)prn;
        if (!obs.sig.count(sys)) continue;

        double pr0 = 0.0;
        for (Eigen::Index f = 0; f < obs.P.cols(); ++f) {
            if (obs.P(i, f) != 0.0) {
                pr0 = obs.P(i, f);
                break;
            }
        }
        if (pr0 == 0.0) continue;
        gtime_t t = timeadd(obs.t, -pr0 / CLIGHT);

        if (nav.cfg.ephopt == 4 && orb != nullptr) {
            auto r0 = orb->peph2pos(t, sat, nav);
            if (!r0 || std::isnan(r0->dts[0])) continue;
            const double dt = r0->dts[0];
            if (sys == uGNSS::GLO && !nav.data.geph.empty()) {
                const Geph* g = findeph(nav.data.geph, t, sat);
                if (!g) {
                    out.svh(i) = 1;
                    continue;
                }
                if (!nav.data.glo_ch.count(sat)) nav.data.glo_ch[sat] = g->frq;
                out.svh(i) = g->svh;
            } else if (!nav.data.eph.empty()) {
                const Eph* e = findeph(nav.data.eph, t, sat);
                if (!e) {
                    out.svh(i) = 1;
                    continue;
                }
                out.svh(i) = e->svh;
            } else {
                out.svh(i) = 0;
            }
            t = timeadd(t, -dt);
            auto r1 = orb->peph2pos(t, sat, nav);
            if (!r1) continue;
            out.rs.row(i) = r1->rs.head<3>().transpose();
            out.vs.row(i) = r1->rs.tail<3>().transpose();
            out.dts(i) = r1->dts[0];
            ++out.nsat;
            continue;
        }

        int iode = -1;
        int mode = 0;
        std::optional<SsrOrbitClock> ssr;
        if (cs != nullptr) {
            ssr = cs->resolve_orbit_clock(obs.t, sat, sys);
            if (!ssr) continue;
            iode = ssr->iode;
            mode = ssr->nav_mode;
        }

        Eigen::Vector3d rs_i = Eigen::Vector3d::Zero();
        Eigen::Vector3d vs_i = Eigen::Vector3d::Zero();
        double dts_i = 0.0;
        double eph_tgd = 0.0;

        if (sys == uGNSS::GLO) {
            const Geph* g = findeph(nav.data.geph, t, sat, iode, mode);
            if (!g) {
                out.svh(i) = 1;
                continue;
            }
            if (!nav.data.glo_ch.count(sat)) nav.data.glo_ch[sat] = g->frq;
            out.svh(i) = g->svh;
            const double dt = geph2clk(t, *g);
            t = timeadd(t, -dt);
            std::tie(rs_i, vs_i, dts_i) = geph2pos(t, *g);
        } else {
            const Eph* e = findeph(nav.data.eph, t, sat, iode, mode);
            if (!e) {
                out.svh(i) = 1;
                continue;
            }
            out.svh(i) = e->svh;
            eph_tgd = e->tgd;
            const double dt = eph2clk(t, *e);
            t = timeadd(t, -dt);
            std::tie(rs_i, vs_i, dts_i) = eph2pos(t, *e, true);
        }

        if (ssr.has_value()) {
            Eigen::Vector3d er, ea, ec;
            if (ssr->cssrmode == sCSSRTYPE::BDS_PPP) {
                er = vnorm(rs_i);
                ec = vnorm(rs_i.cross(vs_i));
                ea = ec.cross(er);
            } else {
                ea = vnorm(vs_i);
                ec = vnorm(rs_i.cross(vs_i));
                er = ea.cross(ec);
            }
            Eigen::Matrix3d A;
            A.row(0) = er.transpose();
            A.row(1) = ea.transpose();
            A.row(2) = ec.transpose();

            const bool is_ecef_dorb =
                (ssr->cssrmode == sCSSRTYPE::PVS_PPP ||
                 ssr->cssrmode == sCSSRTYPE::SBAS_L1 ||
                 ssr->cssrmode == sCSSRTYPE::SBAS_L5);
            const Eigen::Vector3d dorb_e =
                is_ecef_dorb ? ssr->dorb : (A.transpose() * ssr->dorb);
            rs_i -= dorb_e;
            dts_i += ssr->dclk / CLIGHT;

            if ((is_ecef_dorb || ssr->cssrmode == sCSSRTYPE::DGPS) &&
                sys == uGNSS::GPS) {
                dts_i -= eph_tgd;
            }

            if (nav.flt.x.size() >= 3) {
                const Eigen::Vector3d ers = vnorm(rs_i - nav.flt.x.head<3>());
                const double dorb_ = -ers.dot(dorb_e);
                const double sis = ssr->dclk - dorb_;
                if (ssr->t_orb.time % 30 == 0 &&
                    timediff(ssr->t_orb, nav.rcv.time_p) > 0.0) {
                    if (std::abs(nav.data.sis(sat - 1)) > 0.0) {
                        nav.data.dsis(sat - 1) = sis - nav.data.sis(sat - 1);
                    }
                    nav.data.sis(sat - 1) = sis;
                }
                nav.data.dorb(sat - 1) = dorb_;
                nav.data.dclk(sat - 1) = ssr->dclk;
            }
        } else if (nav.rcv.smode == 1 && nav.cfg.nf == 1 && sys != uGNSS::GLO) {
            dts_i -= eph_tgd;
        }

        out.rs.row(i) = rs_i.transpose();
        out.vs.row(i) = vs_i.transpose();
        out.dts(i) = dts_i;
        ++out.nsat;
    }

    if (cs != nullptr && n > 0) {
        const int last_sat = obs.sat.back();
        if (auto to = cs->orbit_epoch(last_sat)) {
            nav.rcv.time_p = *to;
        }
    }
    return out;
}

}  // namespace cssrlib::models
