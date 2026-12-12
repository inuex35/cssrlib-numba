#include "cssrlib/ssr/pvs.hpp"
#include "cssrlib/core/constants.hpp"
#include "cssrlib/domain/sat.hpp"
#include "cssrlib/ssr/bitreader.hpp"

#include <algorithm>

namespace cssrlib::ssr {

using namespace core;
using namespace domain;

cssr_pvs::cssr_pvs(const std::string& foutname) : cssr(foutname) {
    MAXNET = 1;
    cssrmode = sCSSRTYPE::PVS_PPP;
    nsig_max = 0;
    tmax = {{sCType::CLOCK, 120.0}, {sCType::ORBIT, 120.0}};
    nav_mode = {{uGNSS::GPS, 0}, {uGNSS::GAL, 1}};
}

int cssr_pvs::slot2sat(int slot) {
    if (slot >= 1 && slot <= 32) return prn2sat(uGNSS::GPS, slot);
    if (slot >= 38 && slot <= 69) return prn2sat(uGNSS::GLO, slot - 37);
    if (slot >= 75 && slot <= 110) return prn2sat(uGNSS::GAL, slot - 74);
    if (slot >= 120 && slot <= 158) return prn2sat(uGNSS::SBS, slot);
    if (slot >= 159 && slot <= 195) return prn2sat(uGNSS::BDS, slot - 158);
    return 0;
}

gtime_t cssr_pvs::adjust_time_week(const gtime_t& t, const gtime_t& t0) {
    const double dt = timediff(t, t0);
    if (dt > DAY_SEC / 2.0) return timeadd(t, -DAY_SEC);
    if (dt < -DAY_SEC / 2.0) return timeadd(t, DAY_SEC);
    return t;
}

void cssr_pvs::check_validity(const gtime_t& t) {
    cssr::check_validity(t);
}

int cssr_pvs::decode_cssr_orb(std::span<const std::uint8_t> msg, int i,
                              int) {
    const int slot = static_cast<int>(getbitu(msg, static_cast<std::size_t>(i), 8));
    const int iodn = static_cast<int>(getbitu(msg, static_cast<std::size_t>(i + 8), 10));
    i += 18;
    const auto dx = getbits(msg, static_cast<std::size_t>(i), 11);
    const auto dy = getbits(msg, static_cast<std::size_t>(i + 11), 11);
    const auto dz = getbits(msg, static_cast<std::size_t>(i + 22), 11);
    const auto db = getbits(msg, static_cast<std::size_t>(i + 33), 12);
    i += 45;
    const auto dxd = getbits(msg, static_cast<std::size_t>(i), 8);
    const auto dyd = getbits(msg, static_cast<std::size_t>(i + 8), 8);
    const auto dzd = getbits(msg, static_cast<std::size_t>(i + 16), 8);
    const auto dbd = getbits(msg, static_cast<std::size_t>(i + 24), 9);
    const int t0_v = static_cast<int>(getbitu(msg, static_cast<std::size_t>(i + 33), 13));
    i += 46 + 99 + 8;

    const int sat = slot2sat(slot);
    if (sat == 0 || (t0_v % 2) == 0) return i;
    if (std::find(sat_n.begin(), sat_n.end(), sat) == sat_n.end()) {
        sat_n.push_back(sat);
    }

    const double tow_v = static_cast<double>(tow0) + t0_v * 16.0;
    time = adjust_time_week(gpst2time(week, tow_v), time0);

    auto& l = lc[0];
    l.iode[sat] = iodn;
    l.dorb[sat] = Eigen::Vector3d(-sval(dx, 11, 0.0625), -sval(dy, 11, 0.0625),
                                  -sval(dz, 11, 0.0625));
    l.dclk[sat] = sval(db, 12, 0.03125);
    l.dvel[sat] = Eigen::Vector3d(-sval(dxd, 8, P2_11), -sval(dyd, 8, P2_11),
                                  -sval(dzd, 8, P2_11));
    l.ddft[sat] = sval(dbd, 9, P2_12);

    iodssr = 0;
    l.cstat |= (1 << static_cast<int>(sCType::CLOCK)) |
               (1 << static_cast<int>(sCType::ORBIT));
    l.t0[sat][sCType::CLOCK] = time0;
    l.t0[sat][sCType::ORBIT] = time0;
    iodssr_c[static_cast<std::size_t>(sCType::CLOCK)] = iodssr;
    iodssr_c[static_cast<std::size_t>(sCType::ORBIT)] = iodssr;
    return i;
}

int cssr_pvs::decode_cssr(std::span<const std::uint8_t> msg, int i) {
    const int mt = static_cast<int>(getbitu(msg, static_cast<std::size_t>(i + 4), 6));
    i += 10;
    if (mt == 32) {
        subtype = static_cast<int>(sCSSR::ORBIT);
        i = decode_cssr_orb(msg, i);
    }
    return i;
}

}  // namespace cssrlib::ssr
