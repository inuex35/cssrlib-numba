#pragma once

#include "cssrlib/domain/enums.hpp"

#include <cstddef>
#include <functional>
#include <optional>
#include <string>

namespace cssrlib::domain {

class rSigRnx {
public:
    uGNSS sys = uGNSS::NONE;
    uTYP typ = uTYP::NONE;
    uSIG sig = uSIG::NONE;

    rSigRnx() = default;
    explicit rSigRnx(const std::string& code);
    rSigRnx(uGNSS sys_in, const std::string& code);
    rSigRnx(uGNSS sys_in, uTYP typ_in, uSIG sig_in);

    bool operator==(const rSigRnx& o) const {
        return sys == o.sys && typ == o.typ && sig == o.sig;
    }
    bool operator!=(const rSigRnx& o) const { return !(*this == o); }
    bool operator<(const rSigRnx& o) const {
        if (sys != o.sys) return static_cast<int>(sys) < static_cast<int>(o.sys);
        if (typ != o.typ) return static_cast<int>(typ) < static_cast<int>(o.typ);
        return static_cast<int>(sig) < static_cast<int>(o.sig);
    }

    rSigRnx toTyp(uTYP t) const;
    rSigRnx toAtt(const std::string& att = "") const;
    bool isGPS_PY() const;
    void str2sig(uGNSS sys_in, const std::string& s);
    std::string str() const;
    std::string repr() const;
    uSIG band() const;
    std::optional<double> frequency(std::optional<int> k = std::nullopt) const;
    std::optional<double> wavelength(std::optional<int> k = std::nullopt) const;
};

}  // namespace cssrlib::domain

namespace std {
template <>
struct hash<cssrlib::domain::rSigRnx> {
    std::size_t operator()(const cssrlib::domain::rSigRnx& s) const noexcept {
        const std::size_t h1 = std::hash<int>{}(static_cast<int>(s.sys));
        const std::size_t h2 = std::hash<int>{}(static_cast<int>(s.typ));
        const std::size_t h3 = std::hash<int>{}(static_cast<int>(s.sig));
        return h1 ^ (h2 << 8) ^ (h3 << 16);
    }
};
}  // namespace std
