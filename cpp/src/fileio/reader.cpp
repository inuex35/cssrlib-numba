#include "cssrlib/fileio/reader.hpp"
#include "cssrlib/fileio/sync.hpp"

#include <algorithm>
#include <stdexcept>

namespace cssrlib::fileio {

using namespace domain;

void rnxdec::setSignals(const std::vector<rSigRnx>& sigList) {
    for (const auto& sig : sigList) {
        auto& vec = sig_tab[sig.sys][sig.typ];
        if (std::find(vec.begin(), vec.end(), sig) != vec.end()) {
            throw std::invalid_argument("duplicate signal specified: " +
                                        sig.repr());
        }
        vec.push_back(sig);
    }
    for (const auto& [sys, by_typ] : sig_tab) {
        (void)sys;
        for (const auto& [typ, vec] : by_typ) {
            nsig[typ] = std::max(nsig[typ], static_cast<int>(vec.size()));
        }
    }
    rebuild_signal_index();
}

void rnxdec::rebuild_signal_index() {
    sig_index.clear();
    for (const auto& [sys, by_typ] : sig_tab) {
        for (const auto& [typ, vec] : by_typ) {
            for (std::size_t i = 0; i < vec.size(); ++i) {
                sig_index[sys][typ][vec[i].str()] = static_cast<int>(i);
            }
        }
    }
}

std::vector<rSigRnx> rnxdec::autoSignals(int max_freq) {
    auto [sigs, sigsb] = auto_detect_signals(sig_map, nullptr, max_freq);
    (void)sigsb;
    setSignals(sigs);
    return sigs;
}

std::pair<std::vector<rSigRnx>, std::vector<rSigRnx>> rnxdec::autoSignals(
    rnxdec& decb, int max_freq) {
    auto [sigs, sigsb] = auto_detect_signals(sig_map, &decb.sig_map, max_freq);
    setSignals(sigs);
    decb.setSignals(sigsb);
    return {sigs, sigsb};
}

void rnxdec::autoSubstituteSignals() {
    auto has_sig = [&](uGNSS sys, const rSigRnx& target) {
        auto it = sig_map.find(sys);
        if (it == sig_map.end()) return false;
        for (const auto& [col, s] : it->second) {
            (void)col;
            if (s == target) return true;
        }
        return false;
    };

    for (auto& [sys, by_typ] : sig_tab) {
        if (!sig_map.count(sys)) continue;
        for (auto& [typ, vec] : by_typ) {
            (void)typ;
            for (auto& sig : vec) {
                if (has_sig(sys, sig)) continue;
                const std::string s = sig.str();
                std::string atts;
                if (sys == uGNSS::GPS && (s[1] == '1' || s[1] == '2')) {
                    atts = (s[2] == 'C' || s[2] == 'W') ? "CW" : "SLX";
                } else if (sys == uGNSS::GPS && s[1] == '5') {
                    atts = "IQX";
                } else if (sys == uGNSS::GAL &&
                           (s[1] == '5' || s[1] == '7' || s[1] == '8')) {
                    atts = "IQX";
                } else if (sys == uGNSS::GAL && (s[1] == '1' || s[1] == '6')) {
                    atts = "BCX";
                } else if (sys == uGNSS::QZS &&
                           (s[1] == '1' || s[1] == '2' || s[1] == '6')) {
                    atts = "SLX";
                } else if (sys == uGNSS::QZS && s[1] == '5') {
                    atts = "IQX";
                } else if (sys == uGNSS::BDS &&
                           (s[1] == '1' || s[1] == '5' || s[1] == '7')) {
                    atts = "PX";
                }
                for (char a : atts) {
                    const rSigRnx cand = sig.toAtt(std::string(1, a));
                    if (has_sig(sys, cand)) {
                        sig = cand;
                    }
                }
            }
        }
    }
    rebuild_signal_index();
}

double rnxdec::flt(const std::string& u, int c) {
    std::string sub;
    if (c >= 0) {
        const std::size_t start = static_cast<std::size_t>(19 * c + 4);
        if (start >= u.size()) return 0.0;
        sub = u.substr(start, 19);
    } else {
        sub = u;
    }
    const auto a = sub.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return 0.0;
    const auto b = sub.find_last_not_of(" \t\r\n");
    sub = sub.substr(a, b - a + 1);
    for (char& ch : sub) {
        if (ch == 'D' || ch == 'd') ch = 'E';
    }
    return std::stod(sub);
}

gtime_t rnxdec::adjday(const gtime_t& t, const gtime_t& t0) {
    const double tt = timediff(t, t0);
    if (tt < -43200.0) return timeadd(t, 86400.0);
    if (tt > 43200.0) return timeadd(t, -86400.0);
    return t;
}

gtime_t rnxdec::decode_time(const std::string& s, std::size_t ofst,
                            std::size_t slen) {
    const int year = std::stoi(s.substr(ofst + 0, 4));
    const int month = std::stoi(s.substr(ofst + 5, 2));
    const int day = std::stoi(s.substr(ofst + 8, 2));
    const int hour = std::stoi(s.substr(ofst + 11, 2));
    const int minute = std::stoi(s.substr(ofst + 14, 2));
    const double sec = std::stod(s.substr(ofst + 17, slen));
    return epoch2time(std::array<double, 6>{
        static_cast<double>(year), static_cast<double>(month),
        static_cast<double>(day), static_cast<double>(hour),
        static_cast<double>(minute), sec});
}

}  // namespace cssrlib::fileio
