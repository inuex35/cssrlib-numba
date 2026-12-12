#include "cssrlib/fileio/sync.hpp"
#include "cssrlib/domain/timescale.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>

namespace cssrlib::fileio {

using namespace domain;

bool obs_is_eof(const Obs& obs) {
    return obs.t.time == 0 && obs.t.sec == 0.0;
}

std::pair<Obs, Obs> sync_obs(rnxdec& dec, rnxdec& decb, double dt_th) {
    Obs obs = dec.decode_obs();
    Obs obsb = decb.decode_obs();
    while (!(obs_is_eof(obs) || obs_is_eof(obsb))) {
        const double dt = timediff(obs.t, obsb.t);
        if (std::abs(dt) <= dt_th) break;
        if (dt > dt_th) {
            obsb = decb.decode_obs();
        } else {
            obs = dec.decode_obs();
        }
    }
    return {obs, obsb};
}

void sync_obs_hold(rnxdec& dec, rnxdec& decb,
                   const std::function<bool(const SyncedEpoch&)>& callback,
                   double maxage, std::optional<double> dt_fill) {
    std::optional<Obs> obsb_curr;
    std::optional<Obs> obsb_next;
    {
        Obs first = decb.decode_obs();
        if (!obs_is_eof(first)) {
            obsb_curr = std::move(first);
            Obs second = decb.decode_obs();
            if (!obs_is_eof(second)) obsb_next = std::move(second);
        }
    }

    std::optional<gtime_t> prev_t;
    while (true) {
        Obs obs = dec.decode_obs();
        if (obs_is_eof(obs)) return;

        if (dt_fill.has_value() && prev_t.has_value()) {
            gtime_t t_fill = timeadd(*prev_t, *dt_fill);
            while (timediff(obs.t, t_fill) > 0.5 * (*dt_fill)) {
                Obs empty;
                empty.t = t_fill;
                SyncedEpoch ep{std::move(empty), std::nullopt,
                               std::numeric_limits<double>::quiet_NaN()};
                if (!callback(ep)) return;
                t_fill = timeadd(t_fill, *dt_fill);
            }
        }
        prev_t = obs.t;

        while (obsb_next.has_value()) {
            if (!obsb_curr.has_value()) {
                obsb_curr = std::move(obsb_next);
                Obs nxt = decb.decode_obs();
                obsb_next = obs_is_eof(nxt) ? std::nullopt
                                            : std::optional<Obs>(std::move(nxt));
                continue;
            }
            const double dt_curr = std::abs(timediff(obs.t, obsb_curr->t));
            const double dt_next = std::abs(timediff(obs.t, obsb_next->t));
            if (dt_next < dt_curr) {
                obsb_curr = std::move(obsb_next);
                Obs nxt = decb.decode_obs();
                obsb_next = obs_is_eof(nxt) ? std::nullopt
                                            : std::optional<Obs>(std::move(nxt));
            } else {
                break;
            }
        }

        if (!obsb_curr.has_value()) {
            SyncedEpoch ep{std::move(obs), std::nullopt,
                           std::numeric_limits<double>::quiet_NaN()};
            if (!callback(ep)) return;
            continue;
        }

        const double dt = timediff(obs.t, obsb_curr->t);
        if (std::abs(dt) <= maxage) {
            SyncedEpoch ep{std::move(obs), obsb_curr, dt};
            if (!callback(ep)) return;
        } else {
            SyncedEpoch ep{std::move(obs), std::nullopt, dt};
            if (!callback(ep)) return;
        }
    }
}

namespace {

std::map<int, rSigRnx> group_by_band(const std::map<int, rSigRnx>& sigs,
                                     uTYP typ) {
    std::map<int, rSigRnx> out;
    for (const auto& [col, s] : sigs) {
        (void)col;
        if (s.typ != typ) continue;
        const int band = static_cast<int>(s.sig) / 100;
        out.emplace(band, s);
    }
    return out;
}

}  // namespace

std::pair<std::vector<rSigRnx>, std::vector<rSigRnx>> auto_detect_signals(
    const SigMap& sig_map_rov, const SigMap* sig_map_base, int max_freq,
    const std::vector<uTYP>& required,
    const std::optional<std::set<uGNSS>>& systems_filter, bool strict_freq) {
    static constexpr std::array<int, 9> BAND_PRIORITY = {1, 2, 5, 7, 6,
                                                         8, 3, 4, 9};

    std::set<uGNSS> systems;
    for (const auto& [sys, m] : sig_map_rov) {
        (void)m;
        if (sig_map_base && !sig_map_base->count(sys)) continue;
        if (systems_filter && !systems_filter->count(sys)) continue;
        systems.insert(sys);
    }

    std::vector<rSigRnx> sigs, sigsb;
    if (required.empty()) return {sigs, sigsb};

    for (uGNSS sys : systems) {
        std::map<uTYP, std::map<int, rSigRnx>> rov_by_typ, base_by_typ;
        for (uTYP t : required) {
            rov_by_typ[t] = group_by_band(sig_map_rov.at(sys), t);
            if (sig_map_base) {
                base_by_typ[t] = group_by_band(sig_map_base->at(sys), t);
            }
        }

        std::set<int> common_bands;
        for (const auto& [b, s] : rov_by_typ[required[0]]) {
            (void)s;
            common_bands.insert(b);
        }
        auto intersect = [&](const std::map<int, rSigRnx>& m) {
            for (auto it = common_bands.begin(); it != common_bands.end();) {
                if (!m.count(*it)) it = common_bands.erase(it);
                else ++it;
            }
        };
        for (std::size_t i = 1; i < required.size(); ++i) {
            intersect(rov_by_typ[required[i]]);
        }
        if (sig_map_base) {
            for (uTYP t : required) intersect(base_by_typ[t]);
        }
        if (common_bands.empty()) continue;
        if (strict_freq && static_cast<int>(common_bands.size()) < max_freq) {
            continue;
        }

        std::vector<int> ordered;
        for (int b : BAND_PRIORITY) {
            if (common_bands.count(b)) ordered.push_back(b);
        }
        for (int b : common_bands) {
            if (std::find(ordered.begin(), ordered.end(), b) == ordered.end()) {
                ordered.push_back(b);
            }
        }

        const int take = std::min(max_freq, static_cast<int>(ordered.size()));
        for (int idx = 0; idx < take; ++idx) {
            const int band = ordered[static_cast<std::size_t>(idx)];
            for (uTYP t : required) {
                sigs.push_back(rov_by_typ[t].at(band));
                if (sig_map_base) sigsb.push_back(base_by_typ[t].at(band));
            }
        }
    }
    return {sigs, sigsb};
}

}  // namespace cssrlib::fileio
