#include "cssrlib/estimation/residuals.hpp"
#include "cssrlib/core/atmosphere.hpp"
#include "cssrlib/core/constants.hpp"
#include "cssrlib/domain/coords.hpp"
#include "cssrlib/domain/sat.hpp"
#include "cssrlib/engine/gnssobs.hpp"
#include "cssrlib/models/antenna.hpp"
#include "cssrlib/models/tides.hpp"

#include <algorithm>
#include <cmath>

namespace cssrlib::estimation {

using namespace core;
using namespace domain;

double sdres_variance(double el, int col_idx, int nf,
                      const Eigen::VectorXd& eratio,
                      const std::array<double, 3>& err) {
    constexpr double MIN_SIN_EL = 0.1 * D2R;
    double s_el = std::sin(el);
    if (s_el < MIN_SIN_EL) s_el = MIN_SIN_EL;
    double fact = 1.0;
    if (col_idx >= nf) {
        const int freq_idx = col_idx - nf;
        if (freq_idx < eratio.size()) fact = eratio(freq_idx);
        else if (eratio.size() > 0) fact = eratio(eratio.size() - 1);
    }
    const double a = fact * err[1];
    const double b = fact * err[2];
    return a * a + (b / s_el) * (b / s_el);
}

Eigen::MatrixXd ddcov_eigen(const std::vector<int>& nb,
                            const Eigen::VectorXd& Ri,
                            const Eigen::VectorXd& Rj, int nv) {
    Eigen::MatrixXd R = Eigen::MatrixXd::Zero(nv, nv);
    if (nv == 0 || nb.empty()) return R;
    int offset = 0;
    for (int count : nb) {
        if (count <= 0) continue;
        const int end = std::min(offset + count, nv);
        const int n_blk = end - offset;
        for (int r = 0; r < n_blk; ++r) {
            for (int c = 0; c < n_blk; ++c) {
                R(offset + r, offset + c) =
                    Ri(offset + r) + ((r == c) ? Rj(offset + r) : 0.0);
            }
        }
        offset = end;
    }
    return R;
}

std::vector<rSigRnx> select_apc_ref_signals(sCSSRTYPE mode, uGNSS sys) {
    auto mk = [](std::initializer_list<const char*> names) {
        std::vector<rSigRnx> v;
        for (const char* n : names) v.emplace_back(n);
        return v;
    };
    if (mode == sCSSRTYPE::QZS_MADOCA) {
        if (sys == uGNSS::GPS) return mk({"GC1W", "GC2W"});
        if (sys == uGNSS::GLO) return mk({"RC1C", "RC2C"});
        if (sys == uGNSS::GAL) return mk({"EC1C", "EC5Q"});
        if (sys == uGNSS::QZS) return mk({"JC1C", "JC2S"});
    } else if (mode == sCSSRTYPE::GAL_HAS_SIS) {
        if (sys == uGNSS::GPS) return mk({"GC1W", "GC2W"});
        if (sys == uGNSS::GAL) return mk({"EC1C", "EC7Q"});
    } else if (mode == sCSSRTYPE::BDS_PPP) {
        if (sys == uGNSS::GPS) return mk({"GC1W", "GC2W"});
        if (sys == uGNSS::BDS) return mk({"CC6I"});
    } else if (mode == sCSSRTYPE::GAL_HAS_IDD || mode == sCSSRTYPE::IGS_SSR ||
               mode == sCSSRTYPE::RTCM3_SSR) {
        if (sys == uGNSS::GPS) return mk({"GC1C"});
        if (sys == uGNSS::GLO) return mk({"RC1C"});
        if (sys == uGNSS::GAL) return mk({"EC1C"});
        if (sys == uGNSS::BDS) return mk({"CC2I"});
        if (sys == uGNSS::QZS) return mk({"JC1C"});
    } else if (mode == sCSSRTYPE::PVS_PPP || mode == sCSSRTYPE::SBAS_L1 ||
               mode == sCSSRTYPE::SBAS_L5) {
        if (sys == uGNSS::GPS) return mk({"GC1C", "GC5Q"});
        if (sys == uGNSS::GAL) return mk({"EC1C", "EC5Q"});
        if (sys == uGNSS::SBS) return mk({"SC1C", "SC5Q"});
    }
    return {};
}

}  // namespace cssrlib::estimation

namespace cssrlib::engine {

using namespace core;
using namespace domain;
using namespace estimation;
using namespace models;

Eigen::VectorXd gnssobs::find_bias(const ssr::cssr& cs,
                                   const std::vector<rSigRnx>& sigref, int sat,
                                   int inet) {
    const Eigen::Index nf = static_cast<Eigen::Index>(sigref.size());
    Eigen::VectorXd v = Eigen::VectorXd::Zero(nf);
    if (nf == 0) return v;

    const uTYP ctype = sigref[0].typ;
    const auto& l = cs.lc[static_cast<std::size_t>(inet)];
    const auto& tbl = (ctype == uTYP::C) ? l.cbias : l.pbias;
    auto it = tbl.find(sat);
    if (it == tbl.end()) return v;

    std::map<rSigRnx, double> sigc = it->second;
    if (cs.cssrmode == sCSSRTYPE::GAL_HAS_SIS ||
        cs.cssrmode == sCSSRTYPE::GAL_HAS_IDD) {
        if (ctype == uTYP::C && sigc.count(rSigRnx("GC2P"))) {
            sigc[rSigRnx("GC2W")] = sigc[rSigRnx("GC2P")];
        }
        if (ctype == uTYP::L && sigc.count(rSigRnx("GL2P"))) {
            sigc[rSigRnx("GL2W")] = sigc[rSigRnx("GL2P")];
        }
    }
    for (Eigen::Index k = 0; k < nf; ++k) {
        const auto& s = sigref[static_cast<std::size_t>(k)];
        if (sigc.count(s)) v(k) = sigc.at(s);
        else {
            try {
                const rSigRnx sx = s.toAtt("X");
                if (sigc.count(sx)) v(k) = sigc.at(sx);
            } catch (...) {
            }
        }
    }
    return v;
}

gnssobs::ZdResResult gnssobs::zdres(const Obs& obs, ssr::cssr* cs,
                                    const biasdec* bsx,
                                    const Eigen::MatrixXd& rs,
                                    const Eigen::MatrixXd& vs,
                                    const Eigen::VectorXd& dts,
                                    const Eigen::Vector3d& rr) {
    const double ns2m = CLIGHT * 1e-9;
    const int nf = nav.cfg.nf;
    const int n = static_cast<int>(obs.sat.size());

    ZdResResult out;
    out.y = Eigen::MatrixXd::Zero(n, nf * 2);
    out.e = Eigen::MatrixXd::Zero(n, 3);
    out.el = Eigen::VectorXd::Zero(n);

    Eigen::Vector3d rr_ = rr;
    if (nav.cfg.tidecorr == uTideModel::SIMPLE) {
        rr_ += tidedisp(gpst2utc(obs.t), ecef2pos(rr_));
    } else if (nav.cfg.tidecorr == uTideModel::IERS2010) {
        rr_ += tidedispIERS2010(gpst2utc(obs.t), ecef2pos(rr_));
    }

    const Eigen::Vector3d pos = ecef2pos(rr_);
    const auto [trop_hs, trop_wet, z_] =
        tropmodel(obs.t, pos, HALFPI, 0.7, nav.cfg.trpModel);
    (void)z_;

    int inet = -1;
    double dlat = 0.0, dlon = 0.0;
    double trph = 0.0, trpw = 0.0, r_hs = 1.0, r_wet = 1.0;
    Eigen::VectorXd stec;

    if ((nav.cfg.trop_opt == 2 || nav.cfg.iono_opt == 2) && cs != nullptr) {
        inet = cs->find_grid_index(pos);
        std::tie(dlat, dlon) = cs->get_dpos(pos);
        cs->inet = inet;
    }
    if (nav.cfg.trop_opt == 2 && cs != nullptr) {
        std::tie(trph, trpw) = cs->get_trop(dlat, dlon);
        const auto [ths0, tw0, z0] =
            tropmodel(obs.t, Eigen::Vector3d(pos[0], pos[1], 0.0), HALFPI, 0.7,
                      nav.cfg.trpModel);
        (void)z0;
        r_hs = trop_hs / ths0;
        r_wet = trop_wet / tw0;
    }
    if (nav.cfg.iono_opt == 2 && cs != nullptr) {
        stec = cs->get_stec(dlat, dlon);
    }

    for (int i = 0; i < n; ++i) {
        const int sat = obs.sat[static_cast<std::size_t>(i)];
        const auto [sys, prn] = sat2prn(sat);
        (void)prn;
        if ((nav.rcv.edt.row(sat - 1).array() > 0).all()) continue;
        if (inet > 0 && cs != nullptr) {
            const auto& ls = cs->lc[static_cast<std::size_t>(inet)].sat_n;
            if (std::find(ls.begin(), ls.end(), sat) == ls.end()) continue;
        }

        const auto& sigsPR = obs.sig.at(sys).at(uTYP::C);
        const auto& sigsCP = obs.sig.at(sys).at(uTYP::L);
        const int nsf = static_cast<int>(sigsCP.size());

        Eigen::VectorXd lam(nsf), frq(nsf);
        bool ok_frq = true;
        for (int f = 0; f < nsf; ++f) {
            std::optional<double> fi, li;
            if (sys == uGNSS::GLO) {
                auto it_ch = nav.data.glo_ch.find(sat);
                if (it_ch == nav.data.glo_ch.end()) {
                    ok_frq = false;
                    break;
                }
                fi = sigsCP[static_cast<std::size_t>(f)].frequency(it_ch->second);
                li = sigsCP[static_cast<std::size_t>(f)].wavelength(it_ch->second);
            } else {
                fi = sigsCP[static_cast<std::size_t>(f)].frequency();
                li = sigsCP[static_cast<std::size_t>(f)].wavelength();
            }
            if (!fi || !li) {
                ok_frq = false;
                break;
            }
            frq(f) = *fi;
            lam(f) = *li;
        }
        if (!ok_frq) continue;

        Eigen::VectorXd cbias = Eigen::VectorXd::Zero(nsf);
        Eigen::VectorXd pbias = Eigen::VectorXd::Zero(nsf);
        if (nav.cfg.ephopt == 4 && bsx != nullptr) {
            for (int f = 0; f < nsf; ++f) {
                cbias(f) = -bsx->getosb(sat, obs.t, sigsPR[static_cast<std::size_t>(f)]) * ns2m;
                if (sys != uGNSS::GLO) {
                    pbias(f) = -bsx->getosb(sat, obs.t, sigsCP[static_cast<std::size_t>(f)]) * ns2m;
                }
            }
        } else if (cs != nullptr) {
            if (cs->lc[0].cstat & (1 << static_cast<int>(sCType::CBIAS))) {
                cbias = find_bias(*cs, sigsPR, sat, 0);
            }
            if (inet > 0 &&
                (cs->lc[static_cast<std::size_t>(inet)].cstat &
                 (1 << static_cast<int>(sCType::CBIAS)))) {
                cbias += find_bias(*cs, sigsPR, sat, inet);
            }
            if (cs->lc[0].cstat & (1 << static_cast<int>(sCType::PBIAS))) {
                pbias = find_bias(*cs, sigsCP, sat, 0);
            }
            if (inet > 0 &&
                (cs->lc[static_cast<std::size_t>(inet)].cstat &
                 (1 << static_cast<int>(sCType::PBIAS)))) {
                pbias += find_bias(*cs, sigsCP, sat, inet);
            }
            if (cs->cssrmode == sCSSRTYPE::QZS_CLAS ||
                cs->cssrmode == sCSSRTYPE::BDS_PPP ||
                cs->cssrmode == sCSSRTYPE::PVS_PPP) {
                pbias = -pbias;
                cbias = -cbias;
            }
        }
        if (cbias.hasNaN() || pbias.hasNaN()) continue;

        auto [r, ei] = domain::geodist(rs.row(i).transpose(), rr_);
        out.e.row(i) = ei.transpose();
        const auto [az, el_i] = domain::satazel(pos, ei);
        (void)az;
        out.el(i) = el_i;
        if (el_i < nav.cfg.elmin) continue;

        const double relatv = shapiro(rs.row(i).transpose(), rr_);
        const auto [mapfh, mapfw] = tropmapf(obs.t, pos, el_i, nav.cfg.trpModel);
        const double trop = (nav.cfg.trop_opt == 2)
                                ? (mapfh * trph * r_hs + mapfw * trpw * r_wet)
                                : (mapfh * trop_hs + mapfw * trop_wet);

        Eigen::VectorXd iono = Eigen::VectorXd::Zero(nsf);
        if (nav.cfg.iono_opt == 2 && inet > 0 && cs != nullptr) {
            const auto& ls = cs->lc[static_cast<std::size_t>(inet)].sat_n;
            auto it_l = std::find(ls.begin(), ls.end(), sat);
            if (it_l != ls.end()) {
                const Eigen::Index idx_l = static_cast<Eigen::Index>(it_l - ls.begin());
                for (int f = 0; f < nsf; ++f) {
                    iono(f) = 40.3e16 / (frq(f) * frq(f)) * stec(idx_l);
                }
            }
        }

        Eigen::VectorXd phw = Eigen::VectorXd::Zero(nsf);
        if (nav.cfg.phw_opt > 0) {
            const bool full = (nav.cfg.phw_opt != 2);
            nav.rcv.phw(sat - 1) =
                windupcorr(obs.t, rs.row(i).transpose(), vs.row(i).transpose(),
                           rr_, nav.rcv.phw(sat - 1), full);
            phw = lam * nav.rcv.phw(sat - 1);
        }

        Eigen::VectorXd antrPR = Eigen::VectorXd::Zero(nsf);
        Eigen::VectorXd antrCP = Eigen::VectorXd::Zero(nsf);
        if (nav.data.rcv_ant.has_value()) {
            antrPR = antModelRx(*nav.data.rcv_ant, pos, ei, sigsPR);
            antrCP = antModelRx(*nav.data.rcv_ant, pos, ei, sigsCP);
        }

        Eigen::VectorXd antsPR = Eigen::VectorXd::Zero(nsf);
        Eigen::VectorXd antsCP = Eigen::VectorXd::Zero(nsf);
        if (nav.cfg.ephopt == 4) {
            auto aP = antModelTx(nav, ei, sigsPR, sat, obs.t, rs.row(i).transpose());
            auto aC = antModelTx(nav, ei, sigsCP, sat, obs.t, rs.row(i).transpose());
            if (!aP || !aC) continue;
            antsPR = *aP;
            antsCP = *aC;
        } else if (cs != nullptr &&
                   (cs->cssrmode == sCSSRTYPE::QZS_MADOCA ||
                    cs->cssrmode == sCSSRTYPE::GAL_HAS_SIS ||
                    cs->cssrmode == sCSSRTYPE::GAL_HAS_IDD ||
                    cs->cssrmode == sCSSRTYPE::IGS_SSR ||
                    cs->cssrmode == sCSSRTYPE::RTCM3_SSR ||
                    cs->cssrmode == sCSSRTYPE::BDS_PPP ||
                    cs->cssrmode == sCSSRTYPE::PVS_PPP)) {
            const auto sig0 = select_apc_ref_signals(cs->cssrmode, sys);
            const auto* s0p = sig0.empty() ? nullptr : &sig0;
            auto aP = antModelTx(nav, ei, sigsPR, sat, obs.t, rs.row(i).transpose(), s0p);
            auto aC = antModelTx(nav, ei, sigsCP, sat, obs.t, rs.row(i).transpose(), s0p);
            if (!aP || !aC) continue;
            antsPR = *aP;
            antsCP = *aC;
        }
        if (antrPR.hasNaN() || antrCP.hasNaN()) continue;

        const Eigen::VectorXd prc = trop + antrPR.array() + antsPR.array() + iono.array() - cbias.array();
        const Eigen::VectorXd cpc = trop + antrCP.array() + antsCP.array() - iono.array() - pbias.array() + phw.array();
        r += relatv - CLIGHT * dts(i);

        for (int f = 0; f < nsf; ++f) {
            if (nav.rcv.edt(sat - 1, f) > 0) continue;
            out.y(i, f) = obs.L(i, f) * lam(f) - (r + cpc(f));
            out.y(i, f + nf) = obs.P(i, f) - (r + prc(f));
        }
    }
    return out;
}

gnssobs::SdResResult gnssobs::sdres(const Obs& obs, const Eigen::VectorXd& x,
                                    const Eigen::MatrixXd& y,
                                    const Eigen::MatrixXd& e,
                                    const std::vector<int>& sat,
                                    const Eigen::VectorXd& el) {
    const int nf = nav.cfg.nf;
    const int ns = static_cast<int>(el.size());
    const int mode = (y.rows() == ns) ? 1 : 0;

    const Eigen::Vector3d pos = ecef2pos(x.head<3>());
    Eigen::VectorXd mapfw_sd = Eigen::VectorXd::Zero(ns);
    for (int k = 0; k < ns; ++k) {
        if (el(k) <= 0.0) continue;
        auto [mh, mw] = tropmapf(obs.t, pos, el(k), nav.cfg.trpModel);
        (void)mh;
        mapfw_sd(k) = mw;
    }

    struct MeasPlan {
        int ri, sj, freq_idx, col, blk;
        double mu, lam_ref, lam_sat;
        bool is_phase;
    };
    std::vector<MeasPlan> plan;
    const int block_stride = nf * 2;
    int sys_idx = 0;

    for (const auto& [sys, by_typ] : obs.sig) {
        std::vector<int> sat_idx_list;
        for (int k = 0; k < ns; ++k) {
            if (sat2prn(sat[static_cast<std::size_t>(k)]).first == sys) {
                sat_idx_list.push_back(k);
            }
        }
        if (sat_idx_list.empty()) {
            ++sys_idx;
            continue;
        }
        int ref_pos = sat_idx_list[0];
        for (int k : sat_idx_list) {
            if (el(k) > el(ref_pos)) ref_pos = k;
        }
        const auto& sigL = by_typ.at(uTYP::L);
        const auto& sigC = by_typ.at(uTYP::C);
        const double freq0 =
            (sys == uGNSS::GLO) ? sigL[0].frequency(0).value_or(1.0)
                                : sigL[0].frequency().value_or(1.0);

        for (int f = 0; f < block_stride; ++f) {
            const bool is_phase = (f < nf);
            const int freq_idx = is_phase ? f : (f - nf);
            const auto& grp = is_phase ? sigL : sigC;
            if (freq_idx >= static_cast<int>(grp.size())) continue;
            const auto& sig = grp[static_cast<std::size_t>(freq_idx)];
            const int blk = sys_idx * block_stride + f;

            for (int sat_pos : sat_idx_list) {
                if (sat_pos == ref_pos) continue;
                const int sat_id = sat[static_cast<std::size_t>(sat_pos)];
                const int ref_id = sat[static_cast<std::size_t>(ref_pos)];
                if (sat_id <= 0 || sat_id > MAXSAT) continue;
                if (nav.rcv.edt(sat_id - 1, freq_idx) > 0 ||
                    nav.rcv.edt(ref_id - 1, freq_idx) > 0) {
                    continue;
                }
                if (y(ref_pos, f) == 0.0 || y(sat_pos, f) == 0.0) continue;

                double freq = 0.0;
                double lam_ref = 0.0, lam_sat = 0.0;
                if (sys == uGNSS::GLO) {
                    auto it_s = nav.data.glo_ch.find(sat_id);
                    if (it_s == nav.data.glo_ch.end()) continue;
                    freq = sig.frequency(it_s->second).value_or(0.0);
                    if (is_phase) {
                        auto it_r = nav.data.glo_ch.find(ref_id);
                        if (it_r == nav.data.glo_ch.end()) continue;
                        lam_ref = sig.wavelength(it_r->second).value_or(0.0);
                        lam_sat = sig.wavelength(it_s->second).value_or(0.0);
                    }
                } else {
                    freq = sig.frequency().value_or(0.0);
                    if (is_phase) {
                        lam_ref = sig.wavelength().value_or(0.0);
                        lam_sat = lam_ref;
                    }
                }
                if (freq == 0.0) continue;
                const double mu =
                    (is_phase ? -1.0 : 1.0) * (freq0 / freq) * (freq0 / freq);
                plan.push_back(
                    {ref_pos, sat_pos, freq_idx, f, blk, mu, lam_ref, lam_sat, is_phase});
            }
        }
        ++sys_idx;
    }

    const int m = static_cast<int>(plan.size());
    SdResResult out;
    out.v = Eigen::VectorXd::Zero(m);
    out.H = Eigen::MatrixXd::Zero(m, nav.flt.nx);
    if (m == 0) {
        out.R = Eigen::MatrixXd::Zero(0, 0);
        return out;
    }

    const bool use_trop = (nav.flt.ntrop > 0);
    const int trop_idx = use_trop ? IT(nav.flt.na) : -1;
    const bool use_iono = (nav.flt.niono > 0);

    Eigen::VectorXd Ri = Eigen::VectorXd::Zero(m);
    Eigen::VectorXd Rj = Eigen::VectorXd::Zero(m);
    std::vector<int> nb(static_cast<std::size_t>(sys_idx * block_stride), 0);

    for (int k = 0; k < m; ++k) {
        const auto& p = plan[static_cast<std::size_t>(k)];
        if (mode == 0) {
            out.v(k) = (y(p.ri, p.col) - y(p.ri + ns, p.col)) -
                       (y(p.sj, p.col) - y(p.sj + ns, p.col));
        } else {
            out.v(k) = y(p.ri, p.col) - y(p.sj, p.col);
        }
        out.H.row(k).head<3>() = -e.row(p.ri) + e.row(p.sj);

        if (use_trop && trop_idx >= 0) {
            const double dm = mapfw_sd(p.ri) - mapfw_sd(p.sj);
            out.H(k, trop_idx) = dm;
            out.v(k) -= dm * x(trop_idx);
        }
        if (use_iono) {
            const int ii = II(sat[static_cast<std::size_t>(p.ri)], nav.flt.na);
            const int ij = II(sat[static_cast<std::size_t>(p.sj)], nav.flt.na);
            out.H(k, ii) = p.mu;
            out.H(k, ij) = -p.mu;
            out.v(k) -= p.mu * (x(ii) - x(ij));
        }
        if (p.is_phase) {
            const int sat_i = sat[static_cast<std::size_t>(p.ri)];
            const int sat_j = sat[static_cast<std::size_t>(p.sj)];
            const int bi = IB(sat_i, p.freq_idx, nav.flt.na);
            const int bj = IB(sat_j, p.freq_idx, nav.flt.na);
            out.H(k, bi) = p.lam_ref;
            out.H(k, bj) = -p.lam_sat;
            out.v(k) -= p.lam_ref * (x(bi) - x(bj));
            nav.rcv.vsat(sat_i - 1, p.freq_idx) = 1;
            nav.rcv.vsat(sat_j - 1, p.freq_idx) = 1;
        }
        Ri(k) = sdres_variance(el(p.ri), p.col, nf, nav.cfg.eratio, nav.cfg.err);
        Rj(k) = sdres_variance(el(p.sj), p.col, nf, nav.cfg.eratio, nav.cfg.err);
        ++nb[static_cast<std::size_t>(p.blk)];
    }

    out.R = ddcov_eigen(nb, Ri, Rj, m);
    return out;
}

}  // namespace cssrlib::engine
