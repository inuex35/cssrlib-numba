#include "cssrlib/domain/signal.hpp"
#include "cssrlib/core/constants.hpp"
#include "cssrlib/domain/sat.hpp"

#include <stdexcept>
#include <string_view>

namespace cssrlib::domain {

namespace {

bool in_chars(char c, std::string_view allowed) {
    return allowed.find(c) != std::string_view::npos;
}

std::string trim(const std::string& s) {
    const auto first = s.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return "";
    const auto last = s.find_last_not_of(" \t\r\n");
    return s.substr(first, last - first + 1);
}

}  // namespace

rSigRnx::rSigRnx(const std::string& code) {
    if (code.size() < 3 || code.size() > 4) {
        throw std::invalid_argument("Invalid RINEX signal code: " + code);
    }
    str2sig(char2sys(code[0]), code.substr(1));
}

rSigRnx::rSigRnx(uGNSS sys_in, const std::string& code) {
    if (code.size() < 2 || code.size() > 3) {
        throw std::invalid_argument("Invalid RINEX signal code: " + code);
    }
    str2sig(sys_in, code);
}

rSigRnx::rSigRnx(uGNSS sys_in, uTYP typ_in, uSIG sig_in)
    : sys(sys_in), typ(typ_in), sig(sig_in) {}

rSigRnx rSigRnx::toTyp(uTYP t) const { return rSigRnx(sys, t, sig); }

rSigRnx rSigRnx::toAtt(const std::string& att) const {
    return rSigRnx(sys, str().substr(0, 2) + att);
}

bool rSigRnx::isGPS_PY() const {
    return sys == uGNSS::GPS && (sig == uSIG::L1W || sig == uSIG::L2W);
}

void rSigRnx::str2sig(uGNSS sys_in, const std::string& raw) {
    sys = sys_in;
    const std::string s = trim(raw);
    if (s.size() < 2) {
        throw std::invalid_argument("Signal string too short: " + raw);
    }

    switch (s[0]) {
        case 'C': typ = uTYP::C; break;
        case 'L': typ = uTYP::L; break;
        case 'D': typ = uTYP::D; break;
        case 'S': typ = uTYP::S; break;
        default: throw std::invalid_argument("Unknown obs type: " + raw);
    }

    if (s[1] < '0' || s[1] > '9') {
        throw std::invalid_argument("Invalid frequency digit: " + raw);
    }
    int sig_val = (s[1] - '0') * 100;

    if (s.size() == 3) {
        const char b = s[1];
        const char a = s[2];
        bool ok = true;
        if (sys == uGNSS::GPS) {
            if ((b == '1' && !in_chars(a, "CSLXPWYM")) ||
                (b == '2' && !in_chars(a, "CDSLXPWYMN")) ||
                (b == '5' && !in_chars(a, "IQX"))) {
                ok = false;
            }
        } else if (sys == uGNSS::GLO) {
            if ((b == '1' && !in_chars(a, "CPX")) ||
                (b == '2' && !in_chars(a, "CPX")) ||
                (b == '3' && !in_chars(a, "IQX")) ||
                (b == '4' && !in_chars(a, "ABX")) ||
                (b == '6' && !in_chars(a, "ABX"))) {
                ok = false;
            }
        } else if (sys == uGNSS::GAL) {
            if ((b == '1' && !in_chars(a, "ABCXZ")) ||
                (b == '5' && !in_chars(a, "IQX")) ||
                (b == '6' && !in_chars(a, "ABCXZ")) ||
                (b == '7' && !in_chars(a, "IQX")) ||
                (b == '8' && !in_chars(a, "IQX"))) {
                ok = false;
            }
        } else if (sys == uGNSS::SBS) {
            if ((b == '1' && !in_chars(a, "C")) ||
                (b == '5' && !in_chars(a, "IQX"))) {
                ok = false;
            }
        } else if (sys == uGNSS::QZS) {
            if ((b == '1' && !in_chars(a, "CESLXZB")) ||
                (b == '2' && !in_chars(a, "SLX")) ||
                (b == '5' && !in_chars(a, "IQXDPZ")) ||
                (b == '6' && !in_chars(a, "SLXEZ"))) {
                ok = false;
            }
        } else if (sys == uGNSS::BDS) {
            if ((b == '2' && !in_chars(a, "IQX")) ||
                (b == '1' && !in_chars(a, "DPXSLZ")) ||
                (b == '5' && !in_chars(a, "DPX")) ||
                (b == '7' && !in_chars(a, "IQXDPZ")) ||
                (b == '8' && !in_chars(a, "DPX")) ||
                (b == '6' && !in_chars(a, "IQXDPZ"))) {
                ok = false;
            }
        } else if (sys == uGNSS::IRN) {
            if ((b == '1' && !in_chars(a, "DPX")) ||
                (b == '5' && !in_chars(a, "ABCX")) ||
                (b == '9' && !in_chars(a, "ABCX"))) {
                ok = false;
            }
        }
        if (!ok) {
            throw std::invalid_argument("Invalid signal attribute: " + raw);
        }
        sig_val += (a - 'A') + 1;
    }

    sig = static_cast<uSIG>(sig_val);
}

std::string rSigRnx::str() const {
    std::string out;
    switch (typ) {
        case uTYP::C: out.push_back('C'); break;
        case uTYP::L: out.push_back('L'); break;
        case uTYP::D: out.push_back('D'); break;
        case uTYP::S: out.push_back('S'); break;
        default: return "???";
    }
    const int sv = static_cast<int>(sig);
    out.push_back(static_cast<char>('0' + sv / 100));
    if (sv % 100 == 0) {
        out.push_back(' ');
    } else {
        out.push_back(static_cast<char>((sv % 100) + 'A' - 1));
    }
    return out;
}

std::string rSigRnx::repr() const { return std::string(1, sys2char(sys)) + str(); }

uSIG rSigRnx::band() const {
    const int sv = static_cast<int>(sig);
    return static_cast<uSIG>((sv / 100) * 100);
}

std::optional<double> rSigRnx::frequency(std::optional<int> k) const {
    const int b = static_cast<int>(sig) / 100;
    using namespace core;
    switch (sys) {
        case uGNSS::GPS:
            if (b == 1) return FREQ_G1;
            if (b == 2) return FREQ_G2;
            if (b == 5) return FREQ_G5;
            return std::nullopt;
        case uGNSS::GLO:
            if (b == 1 && k.has_value()) return FREQ_R1 + (*k) * FREQ_R1k;
            if (b == 2 && k.has_value()) return FREQ_R2 + (*k) * FREQ_R2k;
            if (b == 3) return FREQ_R3;
            if (b == 4) return FREQ_R1a;
            if (b == 5) return FREQ_R2a;
            return std::nullopt;
        case uGNSS::GAL:
            if (b == 1) return FREQ_E1;
            if (b == 5) return FREQ_E5a;
            if (b == 6) return FREQ_E6;
            if (b == 7) return FREQ_E5b;
            if (b == 8) return FREQ_E5;
            return std::nullopt;
        case uGNSS::BDS:
            if (b == 1) return FREQ_C1;
            if (b == 2) return FREQ_C12;
            if (b == 5) return FREQ_C2a;
            if (b == 6) return FREQ_C3;
            if (b == 7) return FREQ_C2b;
            if (b == 8) return FREQ_C2;
            return std::nullopt;
        case uGNSS::QZS:
            if (b == 1) return FREQ_J1;
            if (b == 2) return FREQ_J2;
            if (b == 5) return FREQ_J5;
            if (b == 6) return FREQ_J6;
            return std::nullopt;
        case uGNSS::SBS:
            if (b == 1) return FREQ_S1;
            if (b == 5) return FREQ_S5;
            return std::nullopt;
        case uGNSS::IRN:
            if (b == 1) return FREQ_I1;
            if (b == 5) return FREQ_I5;
            if (b == 9) return FREQ_IS;
            return std::nullopt;
        default:
            return std::nullopt;
    }
}

std::optional<double> rSigRnx::wavelength(std::optional<int> k) const {
    const auto frq = frequency(k);
    if (!frq.has_value()) return std::nullopt;
    return core::CLIGHT / (*frq);
}

}  // namespace cssrlib::domain
