#pragma once

#include "cssrlib/domain/enums.hpp"
#include "cssrlib/domain/signal.hpp"
#include "cssrlib/domain/structs.hpp"
#include "cssrlib/fileio/reader.hpp"

#include <functional>
#include <optional>
#include <set>
#include <utility>
#include <vector>

namespace cssrlib::fileio {

bool obs_is_eof(const domain::Obs& obs);

std::pair<domain::Obs, domain::Obs> sync_obs(rnxdec& dec, rnxdec& decb,
                                             double dt_th = 0.1);

struct SyncedEpoch {
    domain::Obs obs;
    std::optional<domain::Obs> obsb;
    double dt = 0.0;
};

void sync_obs_hold(
    rnxdec& dec, rnxdec& decb,
    const std::function<bool(const SyncedEpoch&)>& callback,
    double maxage = 30.0, std::optional<double> dt_fill = std::nullopt);

std::pair<std::vector<domain::rSigRnx>, std::vector<domain::rSigRnx>>
auto_detect_signals(
    const SigMap& sig_map_rov, const SigMap* sig_map_base = nullptr,
    int max_freq = 2,
    const std::vector<domain::uTYP>& required = {domain::uTYP::C,
                                                 domain::uTYP::L,
                                                 domain::uTYP::S},
    const std::optional<std::set<domain::uGNSS>>& systems = std::nullopt,
    bool strict_freq = false);

}  // namespace cssrlib::fileio
