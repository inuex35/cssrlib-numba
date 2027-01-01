#include "cssrlib/ssr/mdc.hpp"
#include "cssrlib/core/constants.hpp"
#include "cssrlib/domain/sat.hpp"
#include "cssrlib/ssr/bitreader.hpp"

#include <cmath>

namespace cssrlib::ssr {

using namespace core;
using namespace domain;

cssr_mdc::cssr_mdc(const std::string& foutname) : cssr(foutname) {
    cssrmode = sCSSRTYPE::QZS_MADOCA;
    int sum = 0;
    for (const auto& [r, cnt] : narea_t) {
        (void)r;
        sum += cnt;
    }
    MAXNET = sum;
    lc.resize(static_cast<std::size_t>(MAXNET + 1));
    for (int k = 0; k <= MAXNET; ++k) lc[static_cast<std::size_t>(k)].inet = k;
}

int cssr_mdc::get_inet(int reg_in, int area_in) const {
    if (reg_in < 0 || area_in < 0) return -1;
    int idx = 0;
    for (const auto& [r, cnt] : narea_t) {
        if (r >= reg_in) break;
        idx += cnt;
    }
    return idx + area_in;
}

int cssr_mdc::find_grid_index(const Eigen::Vector3d& pos) {
    const double latd = pos[0] * R2D;
    const double lond = pos[1] * R2D;
    reg = -1;
    area = -1;

    for (const auto& [r_id, areas] : pnt) {
        for (const auto& [a_id, p] : areas) {
            if (p.sid == 0) {
                if (p.latr - p.lats <= latd && latd <= p.latr + p.lats &&
                    p.lonr - p.lons <= lond && lond <= p.lonr + p.lons) {
                    reg = r_id;
                    area = a_id;
                    break;
                }
            } else if (p.sid == 1) {
                const double dn = (latd - p.latr) * D2R * RE_WGS84;
                const double de =
                    (lond - p.lonr) * D2R * RE_WGS84 * std::cos(p.lonr * D2R);
                if (std::hypot(dn, de) <= p.rng) {
                    reg = r_id;
                    area = a_id;
                    break;
                }
            }
        }
    }
    return get_inet(reg, area);
}

std::pair<double, double> cssr_mdc::get_dpos(const Eigen::Vector3d& pos) const {
    if (reg < 0 || area < 0) return {0.0, 0.0};
    const auto& p = pnt.at(reg).at(area);
    return {pos[0] * R2D - p.latr, pos[1] * R2D - p.lonr};
}

Eigen::VectorXd cssr_mdc::get_stec(double dlat, double dlon) const {
    if (inet < 0) return Eigen::VectorXd::Zero(nsat_n);
    const auto& p = lc[static_cast<std::size_t>(inet)];
    Eigen::VectorXd stec = Eigen::VectorXd::Zero(p.nsat_n);
    const Eigen::Matrix<double, 6, 1> v =
        (Eigen::Matrix<double, 6, 1>() << 1.0, dlat, dlon, dlat * dlon,
         dlat * dlat, dlon * dlon)
            .finished();
    for (int i = 0; i < p.nsat_n; ++i) {
        const int sat = p.sat_n[static_cast<std::size_t>(i)];
        auto it = p.ci.find(sat);
        if (it != p.ci.end()) stec(i) = v.dot(it->second);
    }
    return stec;
}

int cssr_mdc::decode_mdc_stec_area(std::span<const std::uint8_t> buf, int i) {
    const int tow_v = static_cast<int>(getbitu(buf, static_cast<std::size_t>(i), 20));
    i += 29;
    tow0 = (tow_v / 3600) * 3600;
    const int reg_v = static_cast<int>(getbitu(buf, static_cast<std::size_t>(i), 8));
    const int alrt_v = static_cast<int>(getbitu(buf, static_cast<std::size_t>(i + 8), 1));
    const int narea = static_cast<int>(getbitu(buf, static_cast<std::size_t>(i + 25), 5));
    i += 30;
    reg = reg_v;
    alrt = alrt_v;

    for (int k = 0; k < narea; ++k) {
        const int area_v = static_cast<int>(getbitu(buf, static_cast<std::size_t>(i), 5));
        const int sid_v = static_cast<int>(getbitu(buf, static_cast<std::size_t>(i + 5), 1));
        i += 6;
        if (sid_v == 0) {
            const auto latr = getbits(buf, static_cast<std::size_t>(i), 11);
            const auto lonr = getbitu(buf, static_cast<std::size_t>(i + 11), 12);
            const auto lats = getbitu(buf, static_cast<std::size_t>(i + 23), 8);
            const auto lons = getbitu(buf, static_cast<std::size_t>(i + 31), 8);
            pnt[reg_v][area_v] = areaInfo(sid_v, latr * 0.1, lonr * 0.1,
                                          lats * 0.1, lons * 0.1);
        } else {
            const auto latr = getbits(buf, static_cast<std::size_t>(i), 15);
            const auto lonr = getbitu(buf, static_cast<std::size_t>(i + 15), 16);
            const auto rng = getbitu(buf, static_cast<std::size_t>(i + 31), 8);
            pnt[reg_v][area_v] =
                areaInfo(sid_v, latr * 0.01, lonr * 0.01, rng * 10.0);
        }
        i += 39;
    }
    return i;
}

int cssr_mdc::decode_mdc_stec_corr(std::span<const std::uint8_t> buf, int i) {
    const int dtow = static_cast<int>(getbitu(buf, static_cast<std::size_t>(i), 12));
    const int iodssr_v = static_cast<int>(getbitu(buf, static_cast<std::size_t>(i + 17), 4));
    i += 21;
    const int reg_v = static_cast<int>(getbitu(buf, static_cast<std::size_t>(i), 8));
    const int area_v = static_cast<int>(getbitu(buf, static_cast<std::size_t>(i + 8), 5));
    const int stype_v = static_cast<int>(getbitu(buf, static_cast<std::size_t>(i + 13), 2));
    i += 15;
    reg = reg_v;
    area = area_v;

    std::array<int, 5> nsat{};
    int total = 0;
    for (int g = 0; g < 5; ++g) {
        nsat[static_cast<std::size_t>(g)] =
            static_cast<int>(getbitu(buf, static_cast<std::size_t>(i), 5));
        total += nsat[static_cast<std::size_t>(g)];
        i += 5;
    }

    static constexpr std::array<uGNSS, 5> sys_t = {
        uGNSS::GPS, uGNSS::GLO, uGNSS::GAL, uGNSS::BDS, uGNSS::QZS};
    const int inet_v = get_inet(reg_v, area_v);
    auto& l = lc[static_cast<std::size_t>(inet_v)];
    l.nsat_n = total;
    l.ci.clear();
    l.stec_quality.clear();
    l.stype.clear();
    l.sat_n.clear();

    for (int g = 0; g < 5; ++g) {
        const uGNSS sys = sys_t[static_cast<std::size_t>(g)];
        for (int k = 0; k < nsat[static_cast<std::size_t>(g)]; ++k) {
            int prn = static_cast<int>(getbitu(buf, static_cast<std::size_t>(i), 6));
            const int qi = static_cast<int>(getbitu(buf, static_cast<std::size_t>(i + 6), 6));
            const auto c00 = getbits(buf, static_cast<std::size_t>(i + 12), 14);
            i += 26;
            if (sys == uGNSS::QZS) prn += 192;
            const int sat = prn2sat(sys, prn);
            double c01 = 0, c10 = 0, c11 = 0, c02 = 0, c20 = 0;
            if (stype_v > 0) {
                c01 = static_cast<double>(getbits(buf, static_cast<std::size_t>(i), 12));
                c10 = static_cast<double>(getbits(buf, static_cast<std::size_t>(i + 12), 12));
                i += 24;
            }
            if (stype_v > 1) {
                c11 = static_cast<double>(getbits(buf, static_cast<std::size_t>(i), 10));
                i += 10;
            }
            if (stype_v > 2) {
                c02 = static_cast<double>(getbits(buf, static_cast<std::size_t>(i), 8));
                c20 = static_cast<double>(getbits(buf, static_cast<std::size_t>(i + 8), 8));
                i += 16;
            }
            l.sat_n.push_back(sat);
            l.stype[sat] = stype_v;
            l.stec_quality[sat] = static_cast<double>(qi);
            l.ci[sat] << c00 * 0.05, c01 * 0.02, c10 * 0.02, c11 * 0.02,
                c02 * 5e-3, c20 * 5e-3;
        }
    }
    const gtime_t t0 = gpst2time(week, static_cast<double>(tow0 + dtow));
    set_t0(inet_v, 0, sCType::STEC, t0);
    l.cstat |= (1 << static_cast<int>(sCType::STEC));
    l.inet_ref = iodssr_v;
    return i;
}

int cssr_mdc::decode_cssr(std::span<const std::uint8_t> msg, int i) {
    while (static_cast<std::size_t>(i + 16) <= msg.size() * 8) {
        const int mt = static_cast<int>(getbitu(msg, static_cast<std::size_t>(i), 12));
        const int st = static_cast<int>(getbitu(msg, static_cast<std::size_t>(i + 12), 4));
        i += 16;
        if (mt != 1 && mt != 2 && mt != 4073) return -1;
        msgtype = mt;
        subtype = st;
        if (mt == 4073) {
            switch (static_cast<sCSSR>(st)) {
                case sCSSR::MASK: i = decode_cssr_mask(msg, i); break;
                case sCSSR::ORBIT: i = decode_cssr_orb(msg, i); break;
                case sCSSR::CLOCK: i = decode_cssr_clk(msg, i); break;
                case sCSSR::CBIAS: i = decode_cssr_cbias(msg, i); break;
                case sCSSR::PBIAS: i = decode_cssr_pbias(msg, i); break;
                case sCSSR::BIAS: i = decode_cssr_bias(msg, i); break;
                case sCSSR::URA: i = decode_cssr_ura(msg, i); break;
                default: return 0;
            }
        } else if (st == 0) {
            if (mt == 1) i = decode_mdc_stec_area(msg, i);
            else if (mt == 2) i = decode_mdc_stec_corr(msg, i);
        }
        if (i <= 0) return 0;
    }
    return 0;
}

}  // namespace cssrlib::ssr
