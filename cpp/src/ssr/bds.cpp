#include "cssrlib/ssr/bds.hpp"
#include "cssrlib/domain/sat.hpp"
#include "cssrlib/ssr/bitreader.hpp"

#include <algorithm>
#include <limits>
#include <map>

namespace cssrlib::ssr {

using namespace core;
using namespace domain;

cssr_bds::cssr_bds(const std::string& foutname) : cssr(foutname) {
    MAXNET = 1;
    cssrmode = sCSSRTYPE::BDS_PPP;
    nsig_max = 8;
    cb_blen = 12;
    cb_scl = 0.017;
}

rSigRnx cssr_bds::ssig2rsig(uGNSS sys, uTYP utyp, int ssig) const {
    static const std::map<uGNSS, std::map<int, uSIG>> tbl = {
        {uGNSS::GPS, {{0, uSIG::L1C}, {1, uSIG::L1P}, {4, uSIG::L1L},
                      {5, uSIG::L1X}, {7, uSIG::L2L}, {8, uSIG::L2X},
                      {11, uSIG::L5I}, {12, uSIG::L5Q}, {13, uSIG::L5X}}},
        {uGNSS::GLO, {{0, uSIG::L1C}, {1, uSIG::L1P}, {2, uSIG::L2C}}},
        {uGNSS::GAL, {{1, uSIG::L1B}, {2, uSIG::L1C}, {4, uSIG::L5Q},
                      {5, uSIG::L5I}, {7, uSIG::L7I}, {8, uSIG::L7Q},
                      {11, uSIG::L6C}}},
        {uGNSS::BDS, {{0, uSIG::L2I}, {1, uSIG::L1D}, {2, uSIG::L1P},
                      {4, uSIG::L5D}, {5, uSIG::L5P}, {7, uSIG::L7D},
                      {8, uSIG::L7P}, {12, uSIG::L6I}}},
    };
    return rSigRnx(sys, utyp, tbl.at(sys).at(ssig));
}

double cssr_bds::sval(std::int64_t u, int n, double scl) const {
    const std::int64_t invalid = -(1LL << (n - 1));
    const std::int64_t dnu = -((1LL << (n - 1)) - 1);
    if (u == invalid || u == dnu) return std::numeric_limits<double>::quiet_NaN();
    return static_cast<double>(u) * scl;
}

std::pair<uGNSS, int> cssr_bds::slot2prn(int slot) {
    if (slot >= 1 && slot <= 63) return {uGNSS::BDS, slot};
    if (slot <= 100) return {uGNSS::GPS, slot - 63};
    if (slot <= 137) return {uGNSS::GAL, slot - 100};
    if (slot <= 174) return {uGNSS::GLO, slot - 137};
    return {uGNSS::NONE, 0};
}

std::pair<CssrHead, int> cssr_bds::decode_head(std::span<const std::uint8_t> msg,
                                               int i, int st) {
    tod = static_cast<int>(getbitu(msg, static_cast<std::size_t>(i), 17));
    const int iod = static_cast<int>(getbitu(msg, static_cast<std::size_t>(i + 21), 2));
    i += 23;
    if (st == static_cast<int>(sCSSR::MASK)) iodssr = iod;
    if (tow0 >= 0) {
        tow = static_cast<double>(tow0 + tod);
        if (week >= 0) time = bdt2gpst(bdt2time(week, tow));
    }
    return {CssrHead{0, 0, iod}, i};
}

void cssr_bds::add_gnss(std::uint64_t mask, int blen, sGNSS gnss) {
    auto [prn, nsat] = decode_mask(mask, blen, 1);
    nsat_g[static_cast<std::size_t>(gnss)] = nsat;
    nsat_n += nsat;
    if (nsat > 0) ++ngnss;
    const uGNSS sys = gnss2sys(gnss);
    for (int k = 0; k < nsat; ++k) {
        const int sat = prn2sat(sys, prn[static_cast<std::size_t>(k)]);
        sys_n.push_back(sys);
        sat_n.push_back(sat);
        gnss_n.push_back(gnss);
    }
}

int cssr_bds::decode_cssr_mask(std::span<const std::uint8_t> msg, int i) {
    auto [head, i1] = decode_head(msg, i, static_cast<int>(sCSSR::MASK));
    i = i1;
    iodp = static_cast<int>(getbitu(msg, static_cast<std::size_t>(i), 4));
    i += 4;
    const std::uint64_t mask_bds = getbitu(msg, static_cast<std::size_t>(i), 63);
    const std::uint64_t mask_gps = getbitu(msg, static_cast<std::size_t>(i + 63), 37);
    const std::uint64_t mask_gal = getbitu(msg, static_cast<std::size_t>(i + 100), 37);
    const std::uint64_t mask_glo = getbitu(msg, static_cast<std::size_t>(i + 137), 37);
    i += 174;

    if (iodp != iodp_p) {
        sat_n_p = sat_n;
        iodssr_p = iodssr;
        sig_n_p = sig_n;
        iodp_p = iodp;

        nsat_n = 0;
        nsig_n.clear();
        sys_n.clear();
        gnss_n.clear();
        sat_n.clear();
        nsig_total = 0;
        sig_n.clear();
        nm_idx.fill(0);
        ngnss = 0;
        nsat_g.fill(0);

        add_gnss(mask_bds, 63, sGNSS::BDS);
        add_gnss(mask_gps, 37, sGNSS::GPS);
        add_gnss(mask_gal, 37, sGNSS::GAL);
        add_gnss(mask_glo, 37, sGNSS::GLO);

        auto& l = lc[0];
        l.dclk.clear();
        l.dorb.clear();
        l.iode.clear();
        l.iodc.clear();
        l.iodc_c.clear();
        l.cbias.clear();
        l.dclk_p.clear();
        l.iodc_c_p.clear();
        nsig_n.assign(static_cast<std::size_t>(nsat_n), nsig_max);
        ura.clear();
    }
    iodssr = head.iodssr;
    lc[0].cstat |= (1 << static_cast<int>(sCType::MASK));
    return i;
}

int cssr_bds::decode_cssr_orb_sat(std::span<const std::uint8_t> msg, int i,
                                  int inet_in) {
    const int slot = static_cast<int>(getbitu(msg, static_cast<std::size_t>(i), 9));
    int iodn = static_cast<int>(getbitu(msg, static_cast<std::size_t>(i + 9), 10));
    const int iodc = static_cast<int>(getbitu(msg, static_cast<std::size_t>(i + 19), 3));
    i += 22;
    const auto dx = getbits(msg, static_cast<std::size_t>(i), dorb_blen[0]);
    const auto dy = getbits(msg, static_cast<std::size_t>(i + dorb_blen[0]), dorb_blen[1]);
    const auto dz = getbits(msg, static_cast<std::size_t>(i + dorb_blen[0] + dorb_blen[1]), dorb_blen[2]);
    i += dorb_blen[0] + dorb_blen[1] + dorb_blen[2];
    const int ucls = static_cast<int>(getbitu(msg, static_cast<std::size_t>(i), 3));
    const int uval = static_cast<int>(getbitu(msg, static_cast<std::size_t>(i + 3), 3));
    i += 6;

    const auto [sys, prn] = slot2prn(slot);
    if (sys == uGNSS::NONE) return i;
    const int sat = prn2sat(sys, prn);
    if (std::find(sat_n.begin(), sat_n.end(), sat) == sat_n.end()) return i;
    if (sys == uGNSS::GPS || sys == uGNSS::BDS) iodn &= 0xff;

    auto& l = lc[static_cast<std::size_t>(inet_in)];
    l.iode[sat] = iodn;
    l.iodc[sat] = iodc;
    l.dorb[sat] = Eigen::Vector3d(sval(dx, dorb_blen[0], dorb_scl[0]),
                                  sval(dy, dorb_blen[1], dorb_scl[1]),
                                  sval(dz, dorb_blen[2], dorb_scl[2]));
    ura[sat] = quality_idx(ucls, uval);
    l.t0[sat][sCType::ORBIT] = time;
    return i;
}

int cssr_bds::decode_cssr_orb(std::span<const std::uint8_t> msg, int i,
                              int inet_in) {
    auto [head, i1] = decode_head(msg, i);
    i = i1;
    if (iodssr != head.iodssr) return -1;
    for (int k = 0; k < 6; ++k) i = decode_cssr_orb_sat(msg, i, inet_in);
    iodssr_c[static_cast<std::size_t>(sCType::ORBIT)] = head.iodssr;
    lc[static_cast<std::size_t>(inet_in)].cstat |= (1 << static_cast<int>(sCType::ORBIT));
    i += 19;
    return i;
}

int cssr_bds::decode_cssr_cbias(std::span<const std::uint8_t> msg, int i,
                                int inet_in) {
    auto [head, i1] = decode_head(msg, i);
    i = i1;
    flg_net = false;
    if (iodssr != head.iodssr) return -1;

    const int nsat = static_cast<int>(getbitu(msg, static_cast<std::size_t>(i), 5));
    i += 5;
    auto& l = lc[static_cast<std::size_t>(inet_in)];
    for (int k = 0; k < nsat; ++k) {
        const int slot = static_cast<int>(getbitu(msg, static_cast<std::size_t>(i), 9));
        const int nsig = static_cast<int>(getbitu(msg, static_cast<std::size_t>(i + 9), 4));
        i += 13;
        const auto [sys, prn] = slot2prn(slot);
        const int sat = prn2sat(sys, prn);
        if (std::find(sat_n.begin(), sat_n.end(), sat) == sat_n.end()) {
            i += nsig * (4 + cb_blen);
            continue;
        }
        l.t0[sat][sCType::CBIAS] = time;
        l.cbias[sat].clear();
        for (int j = 0; j < nsig; ++j) {
            const int sig = static_cast<int>(getbitu(msg, static_cast<std::size_t>(i), 4));
            const auto cb = getbits(msg, static_cast<std::size_t>(i + 4), cb_blen);
            i += 4 + cb_blen;
            l.cbias[sat][ssig2rsig(sys, uTYP::C, sig)] = sval(cb, cb_blen, cb_scl);
        }
    }
    iodssr_c[static_cast<std::size_t>(sCType::CBIAS)] = head.iodssr;
    l.cstat |= (1 << static_cast<int>(sCType::CBIAS));
    return i;
}

int cssr_bds::decode_cssr_clk_sat(std::span<const std::uint8_t> msg, int i,
                                  int inet_in, int sat) {
    const int iodc = static_cast<int>(getbitu(msg, static_cast<std::size_t>(i), 3));
    const auto dc = getbits(msg, static_cast<std::size_t>(i + 3), dclk_blen);
    i += 3 + dclk_blen;
    auto& l = lc[static_cast<std::size_t>(inet_in)];
    if (l.iodc_c.count(sat) && iodc != l.iodc_c[sat]) {
        l.iodc_c_p[sat] = l.iodc_c[sat];
        l.dclk_p[sat] = l.dclk[sat];
    }
    l.iodc_c[sat] = iodc;
    l.dclk[sat] = -sval(dc, dclk_blen, dclk_scl);
    return i;
}

int cssr_bds::decode_cssr_clk(std::span<const std::uint8_t> msg, int i,
                              int inet_in) {
    auto [head, i1] = decode_head(msg, i);
    i = i1;
    if (iodssr != head.iodssr) return -1;
    const int iodp_v = static_cast<int>(getbitu(msg, static_cast<std::size_t>(i), 4));
    const int st1 = static_cast<int>(getbitu(msg, static_cast<std::size_t>(i + 4), 5));
    i += 9;
    if (iodp_v != iodp) return i + 23 * 18 + 10;
    auto& l = lc[static_cast<std::size_t>(inet_in)];
    for (int k = 0; k < 23; ++k) {
        const int idx = st1 * 23 + k;
        if (idx < nsat_n) {
            const int sat = sat_n[static_cast<std::size_t>(idx)];
            i = decode_cssr_clk_sat(msg, i, inet_in, sat);
            l.t0[sat][sCType::CLOCK] = time;
        }
    }
    iodssr_c[static_cast<std::size_t>(sCType::CLOCK)] = head.iodssr;
    l.cstat |= (1 << static_cast<int>(sCType::CLOCK));
    i += 10;
    return i;
}

int cssr_bds::decode_cssr_ura(std::span<const std::uint8_t> msg, int i) {
    auto [head, i1] = decode_head(msg, i);
    i = i1;
    if (iodssr != head.iodssr) return -1;
    const int st2 = static_cast<int>(getbitu(msg, static_cast<std::size_t>(i + 4), 3));
    i += 7;
    for (int k = 0; k < 70; ++k) {
        const int cl = static_cast<int>(getbitu(msg, static_cast<std::size_t>(i), 3));
        const int val = static_cast<int>(getbitu(msg, static_cast<std::size_t>(i + 3), 3));
        i += 6;
        const int idx = st2 * 70 + k;
        if (idx < nsat_n) ura[sat_n[static_cast<std::size_t>(idx)]] = quality_idx(cl, val);
    }
    lc[0].cstat |= (1 << static_cast<int>(sCType::URA));
    return i;
}

int cssr_bds::decode_cssr_comb1(std::span<const std::uint8_t> msg, int i,
                                int inet_in) {
    const int numc = static_cast<int>(getbitu(msg, static_cast<std::size_t>(i), 5));
    const int numo = static_cast<int>(getbitu(msg, static_cast<std::size_t>(i + 5), 3));
    i += 8;
    if (numc > 0) {
        const int slot_s = static_cast<int>(getbitu(msg, static_cast<std::size_t>(i + 27), 9));
        i += 36;
        for (int k = 0; k < numc; ++k) {
            const int idx = slot_s + k;
            if (idx < nsat_n) {
                i = decode_cssr_clk_sat(msg, i, inet_in, sat_n[static_cast<std::size_t>(idx)]);
            }
        }
    }
    if (numo > 0) {
        i += 23;
        for (int k = 0; k < numo; ++k) i = decode_cssr_orb_sat(msg, i, inet_in);
    }
    return i;
}

int cssr_bds::decode_cssr_comb2(std::span<const std::uint8_t> msg, int i,
                                int inet_in) {
    const int numc = static_cast<int>(getbitu(msg, static_cast<std::size_t>(i), 5));
    const int numo = static_cast<int>(getbitu(msg, static_cast<std::size_t>(i + 5), 3));
    i += 8;
    if (numc > 0) {
        i += 23;
        for (int k = 0; k < numc; ++k) {
            const int slot = static_cast<int>(getbitu(msg, static_cast<std::size_t>(i), 9));
            i += 9;
            const auto [sys, prn] = slot2prn(slot);
            i = decode_cssr_clk_sat(msg, i, inet_in, prn2sat(sys, prn));
        }
    }
    if (numo > 0) {
        i += 23;
        for (int k = 0; k < numo; ++k) i = decode_cssr_orb_sat(msg, i, inet_in);
    }
    return i;
}

int cssr_bds::decode_cssr(std::span<const std::uint8_t> msg, int i) {
    const int mt = static_cast<int>(getbitu(msg, static_cast<std::size_t>(i), 6));
    i += 6;
    switch (mt) {
        case 1: subtype = static_cast<int>(sCSSR::MASK); return decode_cssr_mask(msg, i);
        case 2: subtype = static_cast<int>(sCSSR::ORBIT); return decode_cssr_orb(msg, i);
        case 3: subtype = static_cast<int>(sCSSR::CBIAS); return decode_cssr_cbias(msg, i);
        case 4: subtype = static_cast<int>(sCSSR::CLOCK); return decode_cssr_clk(msg, i);
        case 5: subtype = static_cast<int>(sCSSR::URA); return decode_cssr_ura(msg, i);
        case 6: return decode_cssr_comb1(msg, i);
        case 7: return decode_cssr_comb2(msg, i);
        default: return i;
    }
}

}  // namespace cssrlib::ssr
