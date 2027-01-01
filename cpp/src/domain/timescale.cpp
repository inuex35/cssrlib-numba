#include "cssrlib/domain/timescale.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <sstream>
#include <vector>

namespace cssrlib::domain {

namespace {

inline constexpr std::array<std::array<int, 7>, 18> LEAPS = {{
    {2017, 1, 1, 0, 0, 0, -18},
    {2015, 7, 1, 0, 0, 0, -17},
    {2012, 7, 1, 0, 0, 0, -16},
    {2009, 1, 1, 0, 0, 0, -15},
    {2006, 1, 1, 0, 0, 0, -14},
    {1999, 1, 1, 0, 0, 0, -13},
    {1997, 7, 1, 0, 0, 0, -12},
    {1996, 1, 1, 0, 0, 0, -11},
    {1994, 7, 1, 0, 0, 0, -10},
    {1993, 7, 1, 0, 0, 0, -9},
    {1992, 7, 1, 0, 0, 0, -8},
    {1991, 1, 1, 0, 0, 0, -7},
    {1990, 1, 1, 0, 0, 0, -6},
    {1988, 1, 1, 0, 0, 0, -5},
    {1985, 7, 1, 0, 0, 0, -4},
    {1983, 7, 1, 0, 0, 0, -3},
    {1982, 7, 1, 0, 0, 0, -2},
    {1981, 7, 1, 0, 0, 0, -1},
}};

}  // namespace

gtime_t epoch2time(const std::array<double, 6>& ep) {
    static constexpr int doy[12] = {1,   32,  60,  91,  121, 152,
                                    182, 213, 244, 274, 305, 335};
    gtime_t t;
    const int year = static_cast<int>(ep[0]);
    const int mon = static_cast<int>(ep[1]);
    const int day = static_cast<int>(ep[2]);
    if (year < 1970 || year > 2099 || mon < 1 || mon > 12) {
        return t;
    }
    std::int64_t days =
        static_cast<std::int64_t>(year - 1970) * 365 + (year - 1969) / 4 +
        doy[mon - 1] + day - 2;
    if (year % 4 == 0 && mon >= 3) {
        days += 1;
    }
    const int sec = static_cast<int>(ep[5]);
    t.time = days * 86400 + static_cast<std::int64_t>(ep[3]) * 3600 +
             static_cast<std::int64_t>(ep[4]) * 60 + sec;
    t.sec = ep[5] - static_cast<double>(sec);
    return t;
}

gtime_t epoch2time(const std::array<int, 6>& ep) {
    return epoch2time(std::array<double, 6>{
        static_cast<double>(ep[0]), static_cast<double>(ep[1]),
        static_cast<double>(ep[2]), static_cast<double>(ep[3]),
        static_cast<double>(ep[4]), static_cast<double>(ep[5])});
}

gtime_t epoch2time(const Epoch& ep) {
    return epoch2time(std::array<double, 6>{
        static_cast<double>(ep.year), static_cast<double>(ep.month),
        static_cast<double>(ep.day), static_cast<double>(ep.hour),
        static_cast<double>(ep.minute), ep.second});
}

gtime_t timeget() {
    const auto now = std::chrono::system_clock::now();
    const std::time_t tt = std::chrono::system_clock::to_time_t(now);
    std::tm utc{};
    gmtime_r(&tt, &utc);
    return epoch2time(std::array<int, 6>{
        utc.tm_year + 1900, utc.tm_mon + 1, utc.tm_mday,
        utc.tm_hour, utc.tm_min, utc.tm_sec});
}

gtime_t gpst2utc(const gtime_t& t) {
    for (const auto& lp : LEAPS) {
        const gtime_t tu = timeadd(t, static_cast<double>(lp[6]));
        const gtime_t tl = epoch2time(
            std::array<int, 6>{lp[0], lp[1], lp[2], lp[3], lp[4], lp[5]});
        if (timediff(tu, tl) >= 0.0) {
            return tu;
        }
    }
    return t;
}

gtime_t utc2gpst(const gtime_t& t) {
    for (const auto& lp : LEAPS) {
        const gtime_t tl = epoch2time(
            std::array<int, 6>{lp[0], lp[1], lp[2], lp[3], lp[4], lp[5]});
        if (timediff(t, tl) >= 0.0) {
            return timeadd(t, static_cast<double>(-lp[6]));
        }
    }
    return t;
}

gtime_t timeadd(const gtime_t& t, double sec) {
    const double new_sec = t.sec + sec;
    const double tt = std::floor(new_sec);
    return gtime_t{t.time + static_cast<std::int64_t>(tt), new_sec - tt};
}

double timediff(const gtime_t& t1, const gtime_t& t2) {
    return static_cast<double>(t1.time - t2.time) + (t1.sec - t2.sec);
}

gtime_t gpst2time(int week, double tow) {
    gtime_t t = epoch2time(gpst0);
    if (tow < -1e9 || tow > 1e9) tow = 0.0;
    const std::int64_t itow = static_cast<std::int64_t>(tow);
    t.time += 86400LL * 7 * week + itow;
    t.sec = tow - static_cast<double>(itow);
    return t;
}

std::pair<int, double> time2gpst(const gtime_t& t) {
    const gtime_t t0 = epoch2time(gpst0);
    const std::int64_t sec = t.time - t0.time;
    const int week = static_cast<int>(sec / (86400LL * 7));
    const double tow =
        static_cast<double>(sec - static_cast<std::int64_t>(week) * 86400LL * 7) +
        t.sec;
    return {week, tow};
}

gtime_t gst2time(int week, double tow) {
    gtime_t t = epoch2time(gst0);
    if (tow < -1e9 || tow > 1e9) tow = 0.0;
    const std::int64_t itow = static_cast<std::int64_t>(tow);
    t.time += 86400LL * 7 * week + itow;
    t.sec = tow - static_cast<double>(itow);
    return t;
}

std::pair<int, double> time2gst(const gtime_t& t) {
    const gtime_t t0 = epoch2time(gst0);
    const std::int64_t sec = t.time - t0.time;
    const int week = static_cast<int>(sec / (86400LL * 7));
    const double tow =
        static_cast<double>(sec - static_cast<std::int64_t>(week) * 86400LL * 7) +
        t.sec;
    return {week, tow};
}

gtime_t bdt2time(int week, double tow) {
    gtime_t t = epoch2time(bdt0);
    if (tow < -1e9 || tow > 1e9) tow = 0.0;
    const std::int64_t itow = static_cast<std::int64_t>(tow);
    t.time += 86400LL * 7 * week + itow;
    t.sec = tow - static_cast<double>(itow);
    return t;
}

gtime_t bdt2gpst(const gtime_t& t) { return timeadd(t, 14.0); }
gtime_t gpst2bdt(const gtime_t& t) { return timeadd(t, -14.0); }

std::pair<int, double> time2bdt(const gtime_t& t) {
    const gtime_t t0 = epoch2time(bdt0);
    const std::int64_t sec = t.time - t0.time;
    const int week = static_cast<int>(sec / (86400LL * 7));
    const double tow =
        static_cast<double>(sec - static_cast<std::int64_t>(week) * 86400LL * 7) +
        t.sec;
    return {week, tow};
}

Epoch time2epoch(const gtime_t& t) {
    static constexpr int mday[48] = {
        31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31,
        31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31,
        31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31,
        31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};

    const std::int64_t days = t.time / 86400;
    const int sec = static_cast<int>(t.time - days * 86400);
    int day = static_cast<int>(days % 1461);
    int mon = 0;
    for (; mon < 48; ++mon) {
        if (day >= mday[mon]) {
            day -= mday[mon];
        } else {
            break;
        }
    }
    Epoch ep;
    ep.year = static_cast<int>(1970 + (days / 1461) * 4 + mon / 12);
    ep.month = (mon % 12) + 1;
    ep.day = day + 1;
    ep.hour = sec / 3600;
    ep.minute = (sec % 3600) / 60;
    ep.second = static_cast<double>(sec % 60) + t.sec;
    return ep;
}

double time2doy(const gtime_t& t) {
    Epoch ep = time2epoch(t);
    ep.month = 1;
    ep.day = 1;
    ep.hour = 0;
    ep.minute = 0;
    ep.second = 0.0;
    return timediff(t, epoch2time(ep)) / 86400.0 + 1.0;
}

std::optional<gtime_t> str2time(const std::string& s, std::size_t pos,
                                std::size_t len) {
    if (pos >= s.size()) return std::nullopt;
    std::istringstream iss(s.substr(pos, len));
    std::array<double, 6> ep{};
    for (int k = 0; k < 6; ++k) {
        if (!(iss >> ep[k])) return std::nullopt;
    }
    if (ep[0] < 100.0) {
        ep[0] += (ep[0] < 80.0) ? 2000.0 : 1900.0;
    }
    return epoch2time(ep);
}

std::string time2str(const gtime_t& t) {
    const Epoch e = time2epoch(t);
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%04d-%02d-%02d %02d:%02d:%02d",
                  e.year, e.month, e.day, e.hour, e.minute,
                  static_cast<int>(e.second));
    return std::string(buf);
}

gtime_t adjtime(const gtime_t& t, const gtime_t& tref, double dt) {
    const double tt = timediff(t, tref);
    if (tt < -dt / 2.0) return timeadd(t, dt);
    if (tt > dt / 2.0) return timeadd(t, -dt);
    return t;
}

}  // namespace cssrlib::domain
