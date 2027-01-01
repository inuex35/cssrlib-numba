#pragma once

#include "cssrlib/core/constants.hpp"
#include "cssrlib/domain/enums.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>

namespace cssrlib::domain {

struct gtime_t {
    std::int64_t time = 0;
    double sec = 0.0;

    bool operator==(const gtime_t& o) const {
        return time == o.time && sec == o.sec;
    }
    bool operator>(const gtime_t& o) const {
        return time > o.time || (time == o.time && sec > o.sec);
    }
    bool operator<(const gtime_t& o) const {
        return time < o.time || (time == o.time && sec < o.sec);
    }
    bool operator>=(const gtime_t& o) const { return !(*this < o); }
    bool operator<=(const gtime_t& o) const { return !(*this > o); }
};

struct Epoch {
    int year = 0;
    int month = 0;
    int day = 0;
    int hour = 0;
    int minute = 0;
    double second = 0.0;
};

gtime_t epoch2time(const std::array<double, 6>& ep);
gtime_t epoch2time(const std::array<int, 6>& ep);
gtime_t epoch2time(const Epoch& ep);
gtime_t timeget();
gtime_t gpst2utc(const gtime_t& t);
gtime_t utc2gpst(const gtime_t& t);
gtime_t timeadd(const gtime_t& t, double sec);
double timediff(const gtime_t& t1, const gtime_t& t2);
gtime_t gpst2time(int week, double tow);
std::pair<int, double> time2gpst(const gtime_t& t);
gtime_t gst2time(int week, double tow);
std::pair<int, double> time2gst(const gtime_t& t);
gtime_t bdt2time(int week, double tow);
gtime_t bdt2gpst(const gtime_t& t);
gtime_t gpst2bdt(const gtime_t& t);
std::pair<int, double> time2bdt(const gtime_t& t);
Epoch time2epoch(const gtime_t& t);
double time2doy(const gtime_t& t);
std::optional<gtime_t> str2time(const std::string& s, std::size_t pos,
                                std::size_t len);
std::string time2str(const gtime_t& t);
gtime_t adjtime(const gtime_t& t, const gtime_t& tref,
                double dt = core::WEEK_SEC);

}  // namespace cssrlib::domain
