#include "cssrlib/ssr/base.hpp"
#include "cssrlib/core/constants.hpp"
#include "cssrlib/domain/coords.hpp"
#include "cssrlib/domain/sat.hpp"
#include "cssrlib/ssr/bitreader.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <numeric>
#include <sstream>

namespace cssrlib::ssr {

using namespace core;
using namespace domain;

local_corr::local_corr() {
    for (sCType sc : {sCType::CLOCK, sCType::ORBIT, sCType::CBIAS,
                      sCType::PBIAS, sCType::HCLOCK}) {
        t0s[sc] = gtime_t();
    }
}

cssr::cssr(const std::string& foutname)
    : buff(250 * 10, 0), sinfo(160, 0), netmask(33, 0) {
    iodssr_c.fill(-1);
    lc.resize(static_cast<std::size_t>(MAXNET + 1));
    for (int k = 0; k <= MAXNET; ++k) {
        lc[static_cast<std::size_t>(k)].inet = k;
    }
    tmax = {
        {sCType::CLOCK, 30.0}, {sCType::ORBIT, 120.0},
        {sCType::CBIAS, 120.0}, {sCType::PBIAS, 120.0},
        {sCType::TROP, 120.0}, {sCType::STEC, 120.0},
    };
    nav_mode = {
        {uGNSS::GPS, 0}, {uGNSS::QZS, 0}, {uGNSS::GAL, 0},
        {uGNSS::BDS, 1}, {uGNSS::GLO, 0},
    };
    if (!foutname.empty()) {
        fh.open(foutname);
    }
}

namespace {

bool contains_sat(const std::vector<int>& v, int sat) {
    return std::find(v.begin(), v.end(), sat) != v.end();
}

}  // namespace

std::optional<models::SsrOrbitClock> cssr::resolve_orbit_clock(
    const gtime_t& obs_t, int sat, uGNSS sys) const {
    const auto& l0 = lc[0];
    if (iodssr >= 0 && iodssr_c[static_cast<std::size_t>(sCType::ORBIT)] == iodssr) {
        if (!contains_sat(sat_n, sat)) return std::nullopt;
    } else if (iodssr_p >= 0 &&
               iodssr_c[static_cast<std::size_t>(sCType::ORBIT)] == iodssr_p) {
        if (!contains_sat(sat_n_p, sat)) return std::nullopt;
    } else {
        return std::nullopt;
    }

    auto it_iode = l0.iode.find(sat);
    auto it_dorb = l0.dorb.find(sat);
    if (it_iode == l0.iode.end() || it_dorb == l0.dorb.end()) {
        return std::nullopt;
    }

    models::SsrOrbitClock out;
    out.iode = it_iode->second;
    out.dorb = it_dorb->second;
    out.cssrmode = cssrmode;
    auto it_nm = nav_mode.find(sys);
    out.nav_mode = (it_nm != nav_mode.end()) ? it_nm->second : 0;

    if (auto to = orbit_epoch(sat)) out.t_orb = *to;

    if (cssrmode == sCSSRTYPE::PVS_PPP || cssrmode == sCSSRTYPE::SBAS_L1 ||
        cssrmode == sCSSRTYPE::SBAS_L5) {
        auto it_v = l0.dvel.find(sat);
        if (it_v != l0.dvel.end()) {
            out.dorb += it_v->second * timediff(obs_t, out.t_orb);
        }
    }

    if (cssrmode == sCSSRTYPE::BDS_PPP) {
        auto it_ic = l0.iodc.find(sat);
        auto it_icc = l0.iodc_c.find(sat);
        auto it_iccp = l0.iodc_c_p.find(sat);
        if (it_ic == l0.iodc.end()) return std::nullopt;
        if (it_icc != l0.iodc_c.end() && it_ic->second == it_icc->second) {
            auto it_dc = l0.dclk.find(sat);
            if (it_dc == l0.dclk.end()) return std::nullopt;
            out.dclk = it_dc->second;
        } else if (it_iccp != l0.iodc_c_p.end() &&
                   it_ic->second == it_iccp->second) {
            auto it_dc = l0.dclk_p.find(sat);
            if (it_dc == l0.dclk_p.end()) return std::nullopt;
            out.dclk = it_dc->second;
        } else {
            return std::nullopt;
        }
    } else {
        if (cssrmode == sCSSRTYPE::GAL_HAS_SIS) {
            if (mask_id != mask_id_clk && !contains_sat(sat_n_p, sat)) {
                return std::nullopt;
            }
        } else if (iodssr_c[static_cast<std::size_t>(sCType::CLOCK)] == iodssr) {
            if (!contains_sat(sat_n, sat)) return std::nullopt;
        } else if (iodssr_c[static_cast<std::size_t>(sCType::CLOCK)] == iodssr_p) {
            if (!contains_sat(sat_n_p, sat)) return std::nullopt;
        } else {
            return std::nullopt;
        }
        auto it_dc = l0.dclk.find(sat);
        if (it_dc == l0.dclk.end()) return std::nullopt;
        out.dclk = it_dc->second;

        if ((l0.cstat & (1 << static_cast<int>(sCType::HCLOCK)))) {
            auto it_hc = l0.hclk.find(sat);
            if (it_hc != l0.hclk.end() && !std::isnan(it_hc->second)) {
                out.dclk += it_hc->second;
            }
        }
        if (cssrmode == sCSSRTYPE::PVS_PPP || cssrmode == sCSSRTYPE::SBAS_L1 ||
            cssrmode == sCSSRTYPE::SBAS_L5) {
            auto it_dd = l0.ddft.find(sat);
            auto it_t0 = l0.t0.find(sat);
            if (it_dd != l0.ddft.end() && it_t0 != l0.t0.end()) {
                auto it_tc = it_t0->second.find(sCType::CLOCK);
                if (it_tc != it_t0->second.end()) {
                    out.dclk += it_dd->second * timediff(obs_t, it_tc->second);
                }
            }
        }
    }

    if (std::isnan(out.dclk) || out.dorb.hasNaN()) return std::nullopt;
    return out;
}

std::optional<gtime_t> cssr::orbit_epoch(int sat) const {
    auto it = lc[0].t0.find(sat);
    if (it == lc[0].t0.end()) return std::nullopt;
    auto it2 = it->second.find(sCType::ORBIT);
    if (it2 == it->second.end()) return std::nullopt;
    return it2->second;
}

rSigRnx cssr::ssig2rsig(uGNSS sys, uTYP utyp, int ssig) const {
    static const std::map<uGNSS, std::map<int, uSIG>> tbl = {
        {uGNSS::GPS, {{0, uSIG::L1C}, {1, uSIG::L1P}, {2, uSIG::L1W},
                      {3, uSIG::L1S}, {4, uSIG::L1L}, {5, uSIG::L1X},
                      {6, uSIG::L2S}, {7, uSIG::L2L}, {8, uSIG::L2X},
                      {9, uSIG::L2P}, {10, uSIG::L2W}, {11, uSIG::L5I},
                      {12, uSIG::L5Q}, {13, uSIG::L5X}}},
        {uGNSS::GLO, {{0, uSIG::L1C}, {1, uSIG::L1P}, {2, uSIG::L2C},
                      {3, uSIG::L2P}, {4, uSIG::L4A}, {5, uSIG::L4B},
                      {6, uSIG::L4X}, {7, uSIG::L6A}, {8, uSIG::L6B},
                      {9, uSIG::L6X}, {10, uSIG::L3I}, {11, uSIG::L3Q},
                      {12, uSIG::L3X}}},
        {uGNSS::GAL, {{0, uSIG::L1B}, {1, uSIG::L1C}, {2, uSIG::L1X},
                      {3, uSIG::L5I}, {4, uSIG::L5Q}, {5, uSIG::L5X},
                      {6, uSIG::L7I}, {7, uSIG::L7Q}, {8, uSIG::L7X},
                      {9, uSIG::L8I}, {10, uSIG::L8Q}, {11, uSIG::L8X},
                      {12, uSIG::L6B}, {13, uSIG::L6C}, {14, uSIG::L6X}}},
        {uGNSS::BDS, {{0, uSIG::L2I}, {1, uSIG::L2Q}, {2, uSIG::L2X},
                      {3, uSIG::L6I}, {4, uSIG::L6Q}, {5, uSIG::L6X},
                      {6, uSIG::L7I}, {7, uSIG::L7Q}, {8, uSIG::L7X},
                      {9, uSIG::L1D}, {10, uSIG::L1P}, {11, uSIG::L1X},
                      {12, uSIG::L5D}, {13, uSIG::L5P}, {14, uSIG::L5X}}},
        {uGNSS::QZS, {{0, uSIG::L1C}, {1, uSIG::L1S}, {2, uSIG::L1C},
                      {3, uSIG::L1X}, {4, uSIG::L2S}, {5, uSIG::L2L},
                      {6, uSIG::L2X}, {7, uSIG::L5I}, {8, uSIG::L5Q},
                      {9, uSIG::L5X}, {10, uSIG::L6D}, {11, uSIG::L6P},
                      {12, uSIG::L6E}, {13, uSIG::L1E}}},
        {uGNSS::SBS, {{0, uSIG::L1C}, {1, uSIG::L5I}, {2, uSIG::L5Q},
                      {3, uSIG::L5X}}},
        {uGNSS::IRN, {{0, uSIG::L1D}, {1, uSIG::L1P}, {2, uSIG::L1X},
                      {3, uSIG::L5X}, {6, uSIG::L9A}}},
    };
    return rSigRnx(sys, utyp, tbl.at(sys).at(ssig));
}

double cssr::sval(std::int64_t u, int n, double scl) const {
    const std::int64_t invalid = -(1LL << (n - 1));
    if (u == invalid) return std::numeric_limits<double>::quiet_NaN();
    return static_cast<double>(u) * scl;
}

bool cssr::isset(std::uint64_t mask, int nbit, int k) {
    return ((mask >> (nbit - k - 1)) & 1ULL) != 0ULL;
}

void cssr::set_t0(int inet_in, int sat, sCType ctype, const gtime_t& t) {
    auto& m = lc[static_cast<std::size_t>(inet_in)].t0;
    if (!m.count(sat)) {
        for (sCType sc : {sCType::CLOCK, sCType::ORBIT, sCType::CBIAS,
                          sCType::PBIAS, sCType::HCLOCK}) {
            m[sat][sc] = gtime_t();
        }
    }
    m[sat][ctype] = t;
}

double cssr::quality_idx(int cl, int val) {
    if (cl == 7 && val == 7) return 5.4665;
    if (cl == 0 && val == 0) return std::numeric_limits<double>::quiet_NaN();
    return (std::pow(3.0, cl) * (1.0 + val * 0.25) - 1.0) * 1e-3;
}

uGNSS cssr::gnss2sys(sGNSS gnss) {
    switch (gnss) {
        case sGNSS::GPS: return uGNSS::GPS;
        case sGNSS::GLO: return uGNSS::GLO;
        case sGNSS::GAL: return uGNSS::GAL;
        case sGNSS::BDS:
        case sGNSS::BDS3: return uGNSS::BDS;
        case sGNSS::QZS: return uGNSS::QZS;
        case sGNSS::SBS: return uGNSS::SBS;
        case sGNSS::IRN: return uGNSS::IRN;
        default: return uGNSS::NONE;
    }
}

std::vector<int> cssr::decode_local_sat(std::uint64_t mask) const {
    std::vector<int> out;
    for (int k = 0; k < nsat_n; ++k) {
        if (isset(mask, nsat_n, k)) out.push_back(sat_n[static_cast<std::size_t>(k)]);
    }
    return out;
}

std::pair<std::vector<int>, int> cssr::decode_mask(std::uint64_t din,
                                                   int bitlen, int ofst) {
    std::vector<int> v;
    for (int k = 0; k < bitlen; ++k) {
        if (din & (1ULL << (bitlen - k - 1))) v.push_back(k + ofst);
    }
    return {v, static_cast<int>(v.size())};
}

std::pair<CssrHead, int> cssr::decode_head(std::span<const std::uint8_t> msg,
                                           int i, int st) {
    if (st == static_cast<int>(sCSSR::MASK)) {
        tow = static_cast<double>(getbitu(msg, static_cast<std::size_t>(i), 20));
        i += 20;
        tow0 = (static_cast<int>(tow) / 3600) * 3600;
    } else {
        const int dtow = static_cast<int>(getbitu(msg, static_cast<std::size_t>(i), 12));
        i += 12;
        if (tow >= 0) tow = static_cast<double>(tow0 + dtow);
    }
    if (week >= 0) time = gpst2time(week, tow);

    CssrHead head;
    head.uint_val = static_cast<int>(getbitu(msg, static_cast<std::size_t>(i), 4));
    head.mi = static_cast<int>(getbitu(msg, static_cast<std::size_t>(i + 4), 1));
    head.iodssr = static_cast<int>(getbitu(msg, static_cast<std::size_t>(i + 5), 4));
    i += 9;
    return {head, i};
}

int cssr::decode_cssr_mask(std::span<const std::uint8_t> msg, int i) {
    auto [head, i1] = decode_head(msg, i, static_cast<int>(sCSSR::MASK));
    i = i1;
    ngnss = static_cast<int>(getbitu(msg, static_cast<std::size_t>(i), 4));
    flg_net = false;
    i += 4;

    if (iodssr != head.iodssr) {
        sat_n_p = sat_n;
        iodssr_p = iodssr;
        sig_n_p = sig_n;
    }
    iodssr = head.iodssr;

    nsat_n = 0;
    nsig_n.clear();
    sys_n.clear();
    gnss_n.clear();
    sat_n.clear();
    nsig_total = 0;
    sig_n.clear();
    nsig_max = 0;
    nm_idx.fill(0);
    nsat_g.fill(0);
    gnss_idx.assign(static_cast<std::size_t>(ngnss), uGNSS::NONE);

    for (int j = 0; j < ngnss; ++j) {
        const auto gnss = static_cast<sGNSS>(getbitu(msg, static_cast<std::size_t>(i), 4));
        const std::uint64_t svmask = getbitu(msg, static_cast<std::size_t>(i + 4), 40);
        const std::uint64_t sigmask = getbitu(msg, static_cast<std::size_t>(i + 44), 16);
        const int cma = static_cast<int>(getbitu(msg, static_cast<std::size_t>(i + 60), 1));
        i += 61;

        const uGNSS sys = gnss2sys(gnss);
        gnss_idx[static_cast<std::size_t>(j)] = sys;
        auto [prn, nsat] = decode_mask(svmask, 40, 1);
        auto [sig, nsig] = decode_mask(sigmask, 16, 0);
        nsat_g[static_cast<std::size_t>(gnss)] = nsat;
        nsat_n += nsat;

        std::vector<std::uint64_t> vc;
        if (cma == 1) {
            vc.resize(static_cast<std::size_t>(nsat));
            for (int k = 0; k < nsat; ++k) {
                vc[static_cast<std::size_t>(k)] =
                    getbitu(msg, static_cast<std::size_t>(i), nsig);
                i += nsig;
            }
        }
        nsig_max = std::max(nsig_max, nsig);

        std::vector<rSigRnx> sig_r;
        sig_r.reserve(sig.size());
        for (int s : sig) sig_r.push_back(ssig2rsig(sys, uTYP::L, s));

        for (int k = 0; k < nsat; ++k) {
            int p = prn[static_cast<std::size_t>(k)];
            if (gnss == sGNSS::QZS) p += 192;
            else if (gnss == sGNSS::BDS3) p += 18;
            const int sat = prn2sat(sys, p);
            sys_n.push_back(sys);
            sat_n.push_back(sat);
            gnss_n.push_back(gnss);
            if (cma == 1) {
                auto [sig_s, nsig_s] = decode_mask(vc[static_cast<std::size_t>(k)], nsig, 0);
                std::vector<rSigRnx> sn;
                for (int idx : sig_s) sn.push_back(sig_r[static_cast<std::size_t>(idx)]);
                nsig_n.push_back(nsig_s);
                nsig_total += nsig_s;
                sig_n[sat] = std::move(sn);
            } else {
                nsig_n.push_back(nsig);
                nsig_total += nsig;
                sig_n[sat] = sig_r;
            }
        }

        if (cssrmode == sCSSRTYPE::GAL_HAS_SIS) {
            nm_idx[static_cast<std::size_t>(gnss)] =
                static_cast<int>(getbitu(msg, static_cast<std::size_t>(i), 3));
            i += 3;
        }
    }

    if (cssrmode == sCSSRTYPE::GAL_HAS_SIS) i += 6;

    lc[0].cstat |= (1 << static_cast<int>(sCType::MASK));
    set_t0(0, 0, sCType::MASK, time);
    return i;
}

int cssr::decode_orb_sat(std::span<const std::uint8_t> msg, int i, int sat,
                         uGNSS sys, int inet_in) {
    const int n = (sys == uGNSS::GAL) ? 10 : 8;
    const int iode = static_cast<int>(getbitu(msg, static_cast<std::size_t>(i), n));
    i += n;
    const std::int64_t dx = getbits(msg, static_cast<std::size_t>(i), dorb_blen[0]);
    i += dorb_blen[0];
    const std::int64_t dy = getbits(msg, static_cast<std::size_t>(i), dorb_blen[1]);
    i += dorb_blen[1];
    const std::int64_t dz = getbits(msg, static_cast<std::size_t>(i), dorb_blen[2]);
    i += dorb_blen[2];

    Eigen::Vector3d dorb(sval(dx, dorb_blen[0], dorb_scl[0]),
                         sval(dy, dorb_blen[1], dorb_scl[1]),
                         sval(dz, dorb_blen[2], dorb_scl[2]));
    if (cssrmode == sCSSRTYPE::GAL_HAS_SIS) dorb *= -1.0;

    auto& l = lc[static_cast<std::size_t>(inet_in)];
    l.iode[sat] = iode;
    l.dorb[sat] = dorb;
    return i;
}

int cssr::decode_clk_sat(std::span<const std::uint8_t> msg, int i, int sat,
                         int inet_in) {
    const std::int64_t dc = getbits(msg, static_cast<std::size_t>(i), dclk_blen);
    i += dclk_blen;
    double v = sval(dc, dclk_blen, dclk_scl);
    if (cssrmode == sCSSRTYPE::GAL_HAS_SIS) {
        const auto [sys, prn] = sat2prn(sat);
        (void)prn;
        auto it = dcm.find(sys);
        if (it != dcm.end()) v *= it->second;
    }
    lc[static_cast<std::size_t>(inet_in)].dclk[sat] = v;
    return i;
}

int cssr::decode_cbias_sat(std::span<const std::uint8_t> msg, int i, int sat,
                           const rSigRnx& rsig, int inet_in) {
    const std::int64_t cb = getbits(msg, static_cast<std::size_t>(i), cb_blen);
    i += cb_blen;
    lc[static_cast<std::size_t>(inet_in)].cbias[sat][rsig] =
        sval(cb, cb_blen, cb_scl);
    return i;
}

int cssr::decode_pbias_sat(std::span<const std::uint8_t> msg, int i, int sat,
                           const rSigRnx& rsig, int inet_in) {
    const std::int64_t pb = getbits(msg, static_cast<std::size_t>(i), pb_blen);
    const int di = static_cast<int>(
        getbitu(msg, static_cast<std::size_t>(i + pb_blen), 2));
    i += pb_blen + 2;
    auto& l = lc[static_cast<std::size_t>(inet_in)];
    l.pbias[sat][rsig] = sval(pb, pb_blen, pb_scl);
    l.di[sat][rsig] = di;
    return i;
}

int cssr::decode_cssr_orb(std::span<const std::uint8_t> msg, int i,
                          int inet_in) {
    auto [head, i1] = decode_head(msg, i);
    i = i1;
    flg_net = false;
    auto& l = lc[static_cast<std::size_t>(inet_in)];
    l.dorb.clear();
    l.iode.clear();
    for (int k = 0; k < nsat_n; ++k) {
        i = decode_orb_sat(msg, i, sat_n[static_cast<std::size_t>(k)],
                           sys_n[static_cast<std::size_t>(k)], inet_in);
        set_t0(inet_in, sat_n[static_cast<std::size_t>(k)], sCType::ORBIT, time);
    }
    iodssr_c[static_cast<std::size_t>(sCType::ORBIT)] = head.iodssr;
    l.cstat |= (1 << static_cast<int>(sCType::ORBIT));
    return i;
}

int cssr::decode_cssr_clk(std::span<const std::uint8_t> msg, int i,
                          int inet_in) {
    auto [head, i1] = decode_head(msg, i);
    i = i1;
    flg_net = false;
    if ((lc[0].cstat & (1 << static_cast<int>(sCType::MASK))) == 0) return -1;

    if (cssrmode == sCSSRTYPE::GAL_HAS_SIS) {
        dcm.clear();
        for (int k = 0; k < ngnss; ++k) {
            dcm[gnss_idx[static_cast<std::size_t>(k)]] =
                static_cast<double>(getbitu(msg, static_cast<std::size_t>(i), 2)) + 1.0;
            i += 2;
        }
    }
    auto& l = lc[static_cast<std::size_t>(inet_in)];
    l.dclk.clear();
    for (int k = 0; k < nsat_n; ++k) {
        i = decode_clk_sat(msg, i, sat_n[static_cast<std::size_t>(k)], inet_in);
        set_t0(inet_in, sat_n[static_cast<std::size_t>(k)], sCType::CLOCK, time);
    }
    if (cssrmode == sCSSRTYPE::GAL_HAS_SIS) sat_n_p = sat_n;
    iodssr_c[static_cast<std::size_t>(sCType::CLOCK)] = head.iodssr;
    l.cstat |= (1 << static_cast<int>(sCType::CLOCK));
    return i;
}

int cssr::decode_cssr_cbias(std::span<const std::uint8_t> msg, int i,
                            int inet_in) {
    auto [head, i1] = decode_head(msg, i);
    i = i1;
    flg_net = false;
    auto& l = lc[static_cast<std::size_t>(inet_in)];
    l.cbias.clear();
    for (int k = 0; k < nsat_n; ++k) {
        const int sat = sat_n[static_cast<std::size_t>(k)];
        for (const auto& s : sig_n[sat]) {
            i = decode_cbias_sat(msg, i, sat, s.toTyp(uTYP::C), inet_in);
            set_t0(inet_in, sat, sCType::CBIAS, time);
        }
    }
    iodssr_c[static_cast<std::size_t>(sCType::CBIAS)] = head.iodssr;
    l.cstat |= (1 << static_cast<int>(sCType::CBIAS));
    return i;
}

int cssr::decode_cssr_pbias(std::span<const std::uint8_t> msg, int i,
                            int inet_in) {
    auto [head, i1] = decode_head(msg, i);
    i = i1;
    flg_net = false;
    auto& l = lc[static_cast<std::size_t>(inet_in)];
    l.pbias.clear();
    l.di.clear();
    for (int k = 0; k < nsat_n; ++k) {
        const int sat = sat_n[static_cast<std::size_t>(k)];
        for (const auto& s : sig_n[sat]) {
            i = decode_pbias_sat(msg, i, sat, s.toTyp(uTYP::L), inet_in);
            set_t0(inet_in, sat, sCType::PBIAS, time);
        }
    }
    iodssr_c[static_cast<std::size_t>(sCType::PBIAS)] = head.iodssr;
    l.cstat |= (1 << static_cast<int>(sCType::PBIAS));
    return i;
}

int cssr::decode_cssr_bias(std::span<const std::uint8_t> msg, int i,
                           int inet_in) {
    auto [head, i1] = decode_head(msg, i);
    i = i1;
    const bool cb = getbitu(msg, static_cast<std::size_t>(i), 1) != 0;
    const bool pb = getbitu(msg, static_cast<std::size_t>(i + 1), 1) != 0;
    const bool net = getbitu(msg, static_cast<std::size_t>(i + 2), 1) != 0;
    flg_net = net;
    i += 3;

    std::uint64_t svmaskn = ~0ULL;
    if (net) {
        inet = inet_in = static_cast<int>(getbitu(msg, static_cast<std::size_t>(i), 5));
        svmaskn = getbitu(msg, static_cast<std::size_t>(i + 5), nsat_n);
        i += 5 + nsat_n;
        lc[static_cast<std::size_t>(inet_in)].sat_n = decode_local_sat(svmaskn);
        lc[static_cast<std::size_t>(inet_in)].nsat_n =
            static_cast<int>(lc[static_cast<std::size_t>(inet_in)].sat_n.size());
    }

    auto& l = lc[static_cast<std::size_t>(inet_in)];
    if (cb) l.cbias.clear();
    if (pb) {
        l.pbias.clear();
        l.di.clear();
    }

    for (int k = 0; k < nsat_n; ++k) {
        if (net && !isset(svmaskn, nsat_n, k)) continue;
        const int sat = sat_n[static_cast<std::size_t>(k)];
        for (int j = 0; j < nsig_n[static_cast<std::size_t>(k)]; ++j) {
            const auto& s = sig_n[sat][static_cast<std::size_t>(j)];
            if (cb) {
                i = decode_cbias_sat(msg, i, sat, s.toTyp(uTYP::C), inet_in);
                set_t0(inet_in, sat, sCType::CBIAS, time);
            }
            if (pb) {
                i = decode_pbias_sat(msg, i, sat, s.toTyp(uTYP::L), inet_in);
                set_t0(inet_in, sat, sCType::PBIAS, time);
            }
        }
    }
    if (cb) {
        iodssr_c[static_cast<std::size_t>(sCType::CBIAS)] = head.iodssr;
        l.cstat |= (1 << static_cast<int>(sCType::CBIAS));
    }
    if (pb) {
        iodssr_c[static_cast<std::size_t>(sCType::PBIAS)] = head.iodssr;
        l.cstat |= (1 << static_cast<int>(sCType::PBIAS));
    }
    return i;
}

int cssr::decode_cssr_ura(std::span<const std::uint8_t> msg, int i) {
    auto [head, i1] = decode_head(msg, i);
    i = i1;
    if (iodssr != head.iodssr) return -1;
    ura.clear();
    for (int k = 0; k < nsat_n; ++k) {
        const int sat = sat_n[static_cast<std::size_t>(k)];
        const int cl = static_cast<int>(getbitu(msg, static_cast<std::size_t>(i), 3));
        const int val = static_cast<int>(getbitu(msg, static_cast<std::size_t>(i + 3), 3));
        ura[sat] = quality_idx(cl, val);
        i += 6;
    }
    lc[0].cstat |= (1 << static_cast<int>(sCType::URA));
    set_t0(0, 0, sCType::URA, time);
    return i;
}

std::pair<Eigen::Matrix<double, 6, 1>, int> cssr::decode_cssr_stec_coeff(
    std::span<const std::uint8_t> msg, int stype, int i) const {
    Eigen::Matrix<double, 6, 1> ci = Eigen::Matrix<double, 6, 1>::Zero();
    ci[0] = sval(getbits(msg, static_cast<std::size_t>(i), 14), 14, 0.05);
    i += 14;
    if (stype > 0) {
        ci[1] = sval(getbits(msg, static_cast<std::size_t>(i), 12), 12, 0.02);
        ci[2] = sval(getbits(msg, static_cast<std::size_t>(i + 12), 12), 12, 0.02);
        i += 24;
    }
    if (stype > 1) {
        ci[3] = sval(getbits(msg, static_cast<std::size_t>(i), 10), 10, 0.02);
        i += 10;
    }
    if (stype > 2) {
        ci[4] = sval(getbits(msg, static_cast<std::size_t>(i), 8), 8, 0.005);
        ci[5] = sval(getbits(msg, static_cast<std::size_t>(i + 8), 8), 8, 0.005);
        i += 16;
    }
    return {ci, i};
}

int cssr::decode_cssr_stec(std::span<const std::uint8_t> msg, int i) {
    auto [head, i1] = decode_head(msg, i);
    i = i1;
    if (iodssr != head.iodssr) return -1;
    flg_net = true;
    const int stype = static_cast<int>(getbitu(msg, static_cast<std::size_t>(i), 2));
    const int inet_in = static_cast<int>(getbitu(msg, static_cast<std::size_t>(i + 2), 5));
    const std::uint64_t mask = getbitu(msg, static_cast<std::size_t>(i + 7), nsat_n);
    i += 7 + nsat_n;

    netmask[static_cast<std::size_t>(inet_in)] = mask;
    auto& l = lc[static_cast<std::size_t>(inet_in)];
    l.sat_n = decode_local_sat(mask);
    l.nsat_n = static_cast<int>(l.sat_n.size());
    l.stec_quality.clear();
    l.ci.clear();
    for (int sat : l.sat_n) {
        const int cl = static_cast<int>(getbitu(msg, static_cast<std::size_t>(i), 3));
        const int val = static_cast<int>(getbitu(msg, static_cast<std::size_t>(i + 3), 3));
        i += 6;
        l.stec_quality[sat] = quality_idx(cl, val);
        auto [ci, i2] = decode_cssr_stec_coeff(msg, stype, i);
        i = i2;
        l.ci[sat] = ci;
        set_t0(inet_in, sat, sCType::STEC, time);
    }
    l.cstat |= (1 << static_cast<int>(sCType::STEC));
    return i;
}

int cssr::decode_cssr_grid(std::span<const std::uint8_t> msg, int i) {
    auto [head, i1] = decode_head(msg, i);
    i = i1;
    if (iodssr != head.iodssr) return -1;
    const int ttype = static_cast<int>(getbitu(msg, static_cast<std::size_t>(i), 2));
    const int range = static_cast<int>(getbitu(msg, static_cast<std::size_t>(i + 2), 1));
    const int inet_in = static_cast<int>(getbitu(msg, static_cast<std::size_t>(i + 3), 5));
    const std::uint64_t mask = getbitu(msg, static_cast<std::size_t>(i + 8), nsat_n);
    const int cl = static_cast<int>(getbitu(msg, static_cast<std::size_t>(i + 8 + nsat_n), 3));
    const int val = static_cast<int>(getbitu(msg, static_cast<std::size_t>(i + 11 + nsat_n), 3));
    const int ng = static_cast<int>(getbitu(msg, static_cast<std::size_t>(i + 14 + nsat_n), 6));
    i += 20 + nsat_n;

    flg_net = true;
    netmask[static_cast<std::size_t>(inet_in)] = mask;
    auto& l = lc[static_cast<std::size_t>(inet_in)];
    l.sat_n = decode_local_sat(mask);
    l.nsat_n = static_cast<int>(l.sat_n.size());
    l.ng = ng;
    l.trop_quality = quality_idx(cl, val);

    const int sz = (range == 0) ? 7 : 16;
    l.stec.assign(static_cast<std::size_t>(ng), {});
    l.dtd = Eigen::VectorXd::Zero(ng);
    l.dtw = Eigen::VectorXd::Zero(ng);
    for (int j = 0; j < ng; ++j) {
        if (ttype > 0) {
            l.dtd(j) = sval(getbits(msg, static_cast<std::size_t>(i), 9), 9, 0.004) + 2.3;
            l.dtw(j) = sval(getbits(msg, static_cast<std::size_t>(i + 9), 8), 8, 0.004);
            i += 17;
        }
        for (int sat : l.sat_n) {
            const std::int64_t ds = getbits(msg, static_cast<std::size_t>(i), sz);
            i += sz;
            l.stec[static_cast<std::size_t>(j)][sat] = sval(ds, sz, 0.04);
        }
    }
    l.cstat |= (1 << static_cast<int>(sCType::TROP));
    for (int sat : l.sat_n) set_t0(inet_in, sat, sCType::TROP, time);
    return i;
}

int cssr::decode_cssr_sinfo(std::span<const std::uint8_t> msg, int i) {
    const int cnt = static_cast<int>(getbitu(msg, static_cast<std::size_t>(i + 1), 3));
    const int dsize = static_cast<int>(getbitu(msg, static_cast<std::size_t>(i + 4), 2));
    flg_net = false;
    i += 6;
    const int n = dsize + 1;
    std::size_t j = static_cast<std::size_t>(n * 40 * cnt);
    for (int k = 0; k < n; ++k) {
        const std::uint64_t d = getbitu(msg, static_cast<std::size_t>(i), 40);
        i += 40;
        setbitu(sinfo, j, 40, d);
        j += 40;
    }
    return i;
}

int cssr::decode_cssr_comb(std::span<const std::uint8_t> msg, int i,
                           int inet_in) {
    auto [head, i1] = decode_head(msg, i);
    i = i1;
    if (iodssr != head.iodssr) return -1;
    const bool orb = getbitu(msg, static_cast<std::size_t>(i), 1) != 0;
    const bool clk = getbitu(msg, static_cast<std::size_t>(i + 1), 1) != 0;
    const bool net = getbitu(msg, static_cast<std::size_t>(i + 2), 1) != 0;
    i += 3;
    flg_net = net;
    std::uint64_t svmask = ~0ULL;
    if (net) {
        inet = inet_in = static_cast<int>(getbitu(msg, static_cast<std::size_t>(i), 5));
        svmask = getbitu(msg, static_cast<std::size_t>(i + 5), nsat_n);
        lc[static_cast<std::size_t>(inet_in)].svmask = svmask;
        i += 5 + nsat_n;
    }
    auto& l = lc[static_cast<std::size_t>(inet_in)];
    if (orb) {
        l.dorb.clear();
        l.iode.clear();
    }
    if (clk) l.dclk.clear();
    for (int k = 0; k < nsat_n; ++k) {
        if (net && !isset(svmask, nsat_n, k)) continue;
        const int sat = sat_n[static_cast<std::size_t>(k)];
        if (orb) {
            i = decode_orb_sat(msg, i, sat, sys_n[static_cast<std::size_t>(k)], inet_in);
            set_t0(inet_in, sat, sCType::ORBIT, time);
        }
        if (clk) {
            i = decode_clk_sat(msg, i, sat, inet_in);
            set_t0(inet_in, sat, sCType::CLOCK, time);
        }
    }
    if (clk) l.cstat |= (1 << static_cast<int>(sCType::CLOCK));
    if (orb) l.cstat |= (1 << static_cast<int>(sCType::ORBIT));
    return i;
}

int cssr::decode_cssr_atmos(std::span<const std::uint8_t> msg, int i) {
    static constexpr int stec_sz_t[4] = {4, 4, 5, 7};
    static constexpr double stec_scl_t[4] = {0.04, 0.12, 0.16, 0.24};

    auto [head, i1] = decode_head(msg, i);
    i = i1;
    if (iodssr != head.iodssr) return -1;
    const int trop = static_cast<int>(getbitu(msg, static_cast<std::size_t>(i), 2));
    const int stec = static_cast<int>(getbitu(msg, static_cast<std::size_t>(i + 2), 2));
    const int inet_in = static_cast<int>(getbitu(msg, static_cast<std::size_t>(i + 4), 5));
    const int ng = static_cast<int>(getbitu(msg, static_cast<std::size_t>(i + 9), 6));
    i += 15;

    flg_net = true;
    auto& l = lc[static_cast<std::size_t>(inet_in)];
    l.ng = ng;
    l.flg_trop = trop;
    l.flg_stec = stec;

    if (trop > 0) {
        const int cl = static_cast<int>(getbitu(msg, static_cast<std::size_t>(i), 3));
        const int val = static_cast<int>(getbitu(msg, static_cast<std::size_t>(i + 3), 3));
        l.trop_quality = quality_idx(cl, val);
        i += 6;
    }
    if (trop & 2) {
        const int ttype = static_cast<int>(getbitu(msg, static_cast<std::size_t>(i), 2));
        l.ttype = ttype;
        i += 2;
        l.ct.setZero();
        l.ct[0] = sval(getbits(msg, static_cast<std::size_t>(i), 9), 9, 0.004);
        i += 9;
        if (ttype > 0) {
            l.ct[1] = sval(getbits(msg, static_cast<std::size_t>(i), 7), 7, 0.002);
            l.ct[2] = sval(getbits(msg, static_cast<std::size_t>(i + 7), 7), 7, 0.002);
            i += 14;
        }
        if (ttype > 1) {
            l.ct[3] = sval(getbits(msg, static_cast<std::size_t>(i), 7), 7, 0.001);
            i += 7;
        }
    }
    if (trop & 1) {
        const int sz_flag = static_cast<int>(getbitu(msg, static_cast<std::size_t>(i), 1));
        const int ofst = static_cast<int>(getbitu(msg, static_cast<std::size_t>(i + 1), 4));
        i += 5;
        const double trop_ofst = ofst * 0.02;
        const int sz = (sz_flag == 0) ? 6 : 8;
        l.dtw = Eigen::VectorXd::Zero(ng);
        for (int k = 0; k < ng; ++k) {
            l.dtw(k) = sval(getbits(msg, static_cast<std::size_t>(i), sz), sz, 0.004) +
                       trop_ofst;
            i += sz;
        }
    }

    const std::uint64_t mask = getbitu(msg, static_cast<std::size_t>(i), nsat_n);
    i += nsat_n;
    l.netmask = mask;
    l.sat_n = decode_local_sat(mask);
    l.nsat_n = static_cast<int>(l.sat_n.size());
    l.stec_quality.clear();
    if (stec & 2) {
        l.ci.clear();
        l.stype.clear();
    }
    if (stec & 1) {
        l.dstec.clear();
        l.s_sz.clear();
    }

    for (int sat : l.sat_n) {
        set_t0(inet_in, sat, sCType::STEC, time);
        if (stec > 0) {
            const int cl = static_cast<int>(getbitu(msg, static_cast<std::size_t>(i), 3));
            const int val = static_cast<int>(getbitu(msg, static_cast<std::size_t>(i + 3), 3));
            i += 6;
            l.stec_quality[sat] = quality_idx(cl, val);
        }
        if (stec & 2) {
            const int st_s = static_cast<int>(getbitu(msg, static_cast<std::size_t>(i), 2));
            i += 2;
            l.stype[sat] = st_s;
            auto [ci, i2] = decode_cssr_stec_coeff(msg, st_s, i);
            i = i2;
            l.ci[sat] = ci;
        }
        if (stec & 1) {
            const int sz_idx = static_cast<int>(getbitu(msg, static_cast<std::size_t>(i), 2));
            i += 2;
            l.s_sz[sat] = sz_idx;
            const int sz = stec_sz_t[sz_idx];
            const double scl = stec_scl_t[sz_idx];
            Eigen::VectorXd ds = Eigen::VectorXd::Zero(ng);
            for (int j = 0; j < ng; ++j) {
                ds(j) = sval(getbits(msg, static_cast<std::size_t>(i), sz), sz, scl);
                i += sz;
            }
            l.dstec[sat] = ds;
        }
    }

    if (trop > 0) {
        l.cstat |= (1 << static_cast<int>(sCType::TROP));
        set_t0(inet_in, 0, sCType::TROP, time);
    }
    if (stec > 0) l.cstat |= (1 << static_cast<int>(sCType::STEC));
    return i;
}

int cssr::decode_cssr(std::span<const std::uint8_t> msg, int i) {
    while (static_cast<std::size_t>(i + 16) <= msg.size() * 8) {
        const int mt = static_cast<int>(getbitu(msg, static_cast<std::size_t>(i), 12));
        const int st = static_cast<int>(getbitu(msg, static_cast<std::size_t>(i + 12), 4));
        i += 16;
        if (mt != 4073) return -1;
        subtype = st;
        switch (static_cast<sCSSR>(st)) {
            case sCSSR::MASK: i = decode_cssr_mask(msg, i); break;
            case sCSSR::ORBIT: i = decode_cssr_orb(msg, i); break;
            case sCSSR::CLOCK: i = decode_cssr_clk(msg, i); break;
            case sCSSR::CBIAS: i = decode_cssr_cbias(msg, i); break;
            case sCSSR::PBIAS: i = decode_cssr_pbias(msg, i); break;
            case sCSSR::BIAS: i = decode_cssr_bias(msg, i); break;
            case sCSSR::URA: i = decode_cssr_ura(msg, i); break;
            case sCSSR::STEC: i = decode_cssr_stec(msg, i); break;
            case sCSSR::GRID: i = decode_cssr_grid(msg, i); break;
            case sCSSR::SI: i = decode_cssr_sinfo(msg, i); break;
            case sCSSR::COMBINED: i = decode_cssr_comb(msg, i); break;
            case sCSSR::ATMOS: i = decode_cssr_atmos(msg, i); break;
            default: return 0;
        }
        if (i <= 0) return 0;
    }
    return 0;
}

bool cssr::chk_stat() const {
    if (inet_ref < 0 || static_cast<std::size_t>(inet_ref) >= lc.size()) {
        return false;
    }
    const int cs_global = lc[0].cstat;
    const int cs_local = lc[static_cast<std::size_t>(inet_ref)].cstat;
    if ((cs_global & 0x0f) != 0x0f) return false;
    if ((cs_local & 0x60) != 0x60) return false;
    if (local_pbias && (cs_local & 0x10) != 0x10) return false;
    return true;
}

void cssr::check_validity(const gtime_t& t) {
    for (int sat : sat_n) {
        auto it_t0 = lc[0].t0.find(sat);
        if (it_t0 == lc[0].t0.end()) continue;
        if (timediff(t, it_t0->second[sCType::CLOCK]) > tmax[sCType::CLOCK]) {
            lc[0].dclk[sat] = 0.0;
        }
        if (timediff(t, it_t0->second[sCType::ORBIT]) > tmax[sCType::ORBIT]) {
            lc[0].iode[sat] = -1;
            lc[0].dorb[sat] = Eigen::Vector3d::Zero();
        }
    }
}

void cssr::read_griddef(const std::string& file) {
    grid.clear();
    std::ifstream in(file);
    std::string line;
    std::getline(in, line);  // skip header
    while (std::getline(in, line)) {
        std::istringstream iss(line);
        GridPoint gp;
        if (iss >> gp.nid >> gp.gid >> gp.lat >> gp.lon >> gp.alt) {
            grid.push_back(gp);
        }
    }
}

int cssr::find_grid_index(const Eigen::Vector3d& pos) {
    if (grid.empty()) return -1;
    rngmin = 5e3;
    const double clat = std::cos(pos[0]);
    std::vector<double> dlat(grid.size()), dlon(grid.size()), r(grid.size());
    std::size_t best = 0;
    for (std::size_t k = 0; k < grid.size(); ++k) {
        dlat[k] = grid[k].lat * D2R - pos[0];
        dlon[k] = (grid[k].lon * D2R - pos[1]) * clat;
        r[k] = std::hypot(dlat[k], dlon[k]) * RE_WGS84;
        if (r[k] < r[best]) best = k;
    }
    inet_ref = grid[best].nid;
    if (r[best] < rngmin) {
        ngrid = 1;
        grid_index = {grid[best].gid};
        grid_weight = Eigen::VectorXd::Ones(1);
    } else {
        std::vector<std::size_t> idn;
        for (std::size_t k = 0; k < grid.size(); ++k) {
            if (grid[k].nid == inet_ref) idn.push_back(k);
        }
        std::sort(idn.begin(), idn.end(),
                  [&](std::size_t a, std::size_t b) { return r[a] < r[b]; });
        const int n = std::min<int>(static_cast<int>(idn.size()), 4);
        ngrid = n;
        std::vector<std::size_t> sel;
        if (n < 4) {
            sel.assign(idn.begin(), idn.begin() + n);
        } else {
            sel.assign(idn.begin(), idn.begin() + 3);
            const Eigen::Vector2d v0(dlat[idn[0]], dlon[idn[0]]);
            const Eigen::Vector2d vp = -v0;
            const Eigen::Vector2d vn0(dlat[idn[1]] + vp[0], dlon[idn[1]] + vp[1]);
            const Eigen::Vector2d vn1_v(dlat[idn[2]] + vp[0], dlon[idn[2]] + vp[1]);
            const Eigen::Vector2d n1(-vn0[1], vn0[0]);
            const Eigen::Vector2d n2(-vn1_v[1], vn1_v[0]);
            const double s1 = n1.dot(vp);
            const double s2 = n2.dot(vp);
            for (std::size_t k = 3; k < idn.size(); ++k) {
                const Eigen::Vector2d vk(dlat[idn[k]] + vp[0], dlon[idn[k]] + vp[1]);
                if (s1 * n1.dot(vk) >= 0.0 && s2 * n2.dot(vk) >= 0.0) {
                    sel.push_back(idn[k]);
                    break;
                }
            }
        }
        ngrid = static_cast<int>(sel.size());
        grid_index.resize(sel.size());
        grid_weight.resize(static_cast<Eigen::Index>(sel.size()));
        double sum_rp = 0.0;
        for (std::size_t k = 0; k < sel.size(); ++k) {
            grid_index[k] = grid[sel[k]].gid;
            grid_weight(static_cast<Eigen::Index>(k)) = 1.0 / r[sel[k]];
            sum_rp += grid_weight(static_cast<Eigen::Index>(k));
        }
        grid_weight /= sum_rp;
    }
    return inet_ref;
}

std::pair<double, double> cssr::get_dpos(const Eigen::Vector3d& pos) const {
    for (const auto& gp : grid) {
        if (gp.nid == inet_ref) {
            return {pos[0] * R2D - gp.lat, pos[1] * R2D - gp.lon};
        }
    }
    return {0.0, 0.0};
}

std::pair<double, double> cssr::get_trop(double dlat, double dlon) const {
    const auto& l = lc[static_cast<std::size_t>(inet_ref)];
    double trph = 0.0, trpw = 0.0;
    if (l.flg_trop & 2) {
        const Eigen::Vector4d v(1.0, dlat, dlon, dlat * dlon);
        trph = 2.3 + l.ct.dot(v);
    }
    if (l.flg_trop & 1) {
        for (std::size_t k = 0; k < grid_index.size(); ++k) {
            const int gidx = grid_index[k] - 1;
            if (gidx >= 0 && gidx < l.dtw.size()) {
                trpw += l.dtw(gidx) * grid_weight(static_cast<Eigen::Index>(k));
            }
        }
    }
    return {trph, trpw};
}

Eigen::VectorXd cssr::get_stec(double dlat, double dlon) const {
    const auto& l = lc[static_cast<std::size_t>(inet_ref)];
    Eigen::VectorXd stec = Eigen::VectorXd::Zero(l.nsat_n);
    const Eigen::Matrix<double, 6, 1> v =
        (Eigen::Matrix<double, 6, 1>() << 1.0, dlat, dlon, dlat * dlon,
         dlat * dlat, dlon * dlon)
            .finished();
    for (int i = 0; i < l.nsat_n; ++i) {
        const int sat = l.sat_n[static_cast<std::size_t>(i)];
        if (l.flg_stec & 2) {
            auto it = l.ci.find(sat);
            if (it != l.ci.end()) stec(i) = v.dot(it->second);
        }
        if (l.flg_stec & 1) {
            auto it = l.dstec.find(sat);
            if (it != l.dstec.end()) {
                double ds = 0.0;
                for (std::size_t k = 0; k < grid_index.size(); ++k) {
                    const int gidx = grid_index[k] - 1;
                    if (gidx >= 0 && gidx < it->second.size()) {
                        ds += it->second(gidx) *
                              grid_weight(static_cast<Eigen::Index>(k));
                    }
                }
                stec(i) += ds;
            }
        }
    }
    return stec;
}

int cssr::decode_l6msg(std::span<const std::uint8_t> msg, int ofst) {
    static constexpr int facility_t[2][4] = {{0, 2, 1, 3}, {2, 0, 3, 1}};
    std::size_t i = static_cast<std::size_t>(ofst) * 8;
    const std::uint32_t preamble =
        static_cast<std::uint32_t>(getbitu(msg, i, 32));
    if (preamble != 0x1acffc1dU) return -1;
    const int vendor = static_cast<int>(getbitu(msg, i + 40, 3));
    const int fac_raw = static_cast<int>(getbitu(msg, i + 43, 2));
    const int pt = static_cast<int>(getbitu(msg, i + 45, 2));
    const int sid_v = static_cast<int>(getbitu(msg, i + 47, 1));
    i += 49;

    if (sid_v == 1) {
        fcnt = 0;
        buff_p = buff;
        buff.assign(250 * 10, 0);
    }
    const int fac = (vendor == 5) ? facility_t[pt & 1][fac_raw & 3] : fac_raw;
    if (facility >= 0 && fac != facility) fcnt = -1;
    facility = fac;
    pattern = pt;
    sid = sid_v;
    if (fcnt < 0) return -1;

    std::vector<std::uint8_t> src(msg.begin(), msg.end());
    copy_buff(src, buff, i, static_cast<std::size_t>(1695 * fcnt), 1695);
    ++fcnt;
    return 0;
}

}  // namespace cssrlib::ssr
