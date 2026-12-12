#pragma once

#include "cssrlib/domain/signal.hpp"
#include "cssrlib/domain/timescale.hpp"

#include <array>
#include <string>
#include <vector>

namespace cssrlib::models {

struct bias_t {
    int sat = 0;
    domain::gtime_t tst;
    domain::gtime_t ted;
    domain::rSigRnx sig1;
    domain::rSigRnx sig2;
    double bias = 0.0;
    double std = 0.0;
};

class biasdec {
public:
    std::vector<bias_t> dcb;
    std::vector<bias_t> osb;

    static domain::gtime_t doy2time(const std::array<int, 3>& ep);
    double getosb(int sat, const domain::gtime_t& time,
                  const domain::rSigRnx& sig) const;
    int parse(const std::string& fname, const std::string& siteID = "");
};

}  // namespace cssrlib::models
