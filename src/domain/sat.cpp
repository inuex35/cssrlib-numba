#include "cssrlib/domain/sat.hpp"

#include <array>
#include <cstdio>

namespace cssrlib::domain {

namespace {

struct SatSysInfo {
    uGNSS sys;
    char ch;
    int sat_min;
    int prn_off;
    int id_off;
};

inline constexpr std::array<SatSysInfo, 7> SAT_SYSTEMS = {{
    {uGNSS::IRN, 'I', IRNMIN, 0, 0},
    {uGNSS::SBS, 'S', SBSMIN, 119, 100},
    {uGNSS::GLO, 'R', GLOMIN, 0, 0},
    {uGNSS::BDS, 'C', BDSMIN, 0, 0},
    {uGNSS::QZS, 'J', QZSMIN, 192, 192},
    {uGNSS::GAL, 'E', GALMIN, 0, 0},
    {uGNSS::GPS, 'G', 0, 0, 0},
}};

const SatSysInfo* find_sys(uGNSS sys) {
    for (const auto& info : SAT_SYSTEMS) {
        if (info.sys == sys) return &info;
    }
    return nullptr;
}

}  // namespace

int prn2sat(uGNSS sys, int prn) {
    const auto* info = find_sys(sys);
    if (!info) return 0;
    return prn - info->prn_off + info->sat_min;
}

std::pair<uGNSS, int> sat2prn(int sat) {
    if (sat < 1 || sat > MAXSAT) return {uGNSS::NONE, 0};
    for (const auto& info : SAT_SYSTEMS) {
        if (sat > info.sat_min) {
            return {info.sys, sat + info.prn_off - info.sat_min};
        }
    }
    return {uGNSS::NONE, 0};
}

std::string sat2id(int sat) {
    const auto [sys, prn] = sat2prn(sat);
    const auto* info = find_sys(sys);
    if (!info) return "???";
    char buf[8];
    std::snprintf(buf, sizeof(buf), "%c%02d", info->ch, prn - info->id_off);
    return std::string(buf);
}

int id2sat(const std::string& id) {
    if (id.size() < 3) return -1;
    const uGNSS sys = char2sys(id[0]);
    if (sys == uGNSS::NONE) return -1;
    const auto* info = find_sys(sys);
    const int prn = std::stoi(id.substr(1, 2)) + info->id_off;
    return prn2sat(sys, prn);
}

uGNSS char2sys(char c) {
    for (const auto& info : SAT_SYSTEMS) {
        if (info.ch == c) return info.sys;
    }
    return uGNSS::NONE;
}

char sys2char(uGNSS sys) {
    const auto* info = find_sys(sys);
    return info ? info->ch : '?';
}

}  // namespace cssrlib::domain
