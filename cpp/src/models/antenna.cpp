#include "cssrlib/models/antenna.hpp"
#include "cssrlib/core/constants.hpp"
#include "cssrlib/domain/coords.hpp"
#include "cssrlib/domain/sat.hpp"
#include "cssrlib/models/frames.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <sstream>

namespace cssrlib::models {

using namespace core;
using namespace domain;

namespace {

std::string trim(const std::string& s) {
    const auto a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return "";
    const auto b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

double interp1d(double x, const std::vector<double>& xp,
                const Eigen::VectorXd& fp) {
    const std::size_t n = std::min(xp.size(), static_cast<std::size_t>(fp.size()));
    if (n == 0) return 0.0;
    if (x <= xp[0]) return fp(0);
    if (x >= xp[n - 1]) return fp(static_cast<Eigen::Index>(n - 1));
    auto it = std::lower_bound(xp.begin(), xp.begin() + static_cast<std::ptrdiff_t>(n), x);
    const std::size_t idx = static_cast<std::size_t>(it - xp.begin());
    if (idx == 0) return fp(0);
    const double t = (x - xp[idx - 1]) / (xp[idx] - xp[idx - 1]);
    return fp(static_cast<Eigen::Index>(idx - 1)) * (1.0 - t) +
           fp(static_cast<Eigen::Index>(idx)) * t;
}

}  // namespace

void atxdec::readpcv(const std::string& fname, bool onlyReceiver) {
    std::ifstream fh(fname);
    if (!fh) return;

    bool state = false;
    uGNSS sys = uGNSS::NONE;
    rSigRnx sig;
    pcv_t pcv;

    std::string line;
    while (std::getline(fh, line)) {
        if (line.size() < 60) continue;
        const std::string hdr = line.substr(60);
        if (hdr.find("COMMENT") != std::string::npos) continue;

        if (hdr.find("START OF ANTENNA") != std::string::npos) {
            pcv = pcv_t();
            state = true;
            continue;
        }
        if (hdr.find("END OF ANTENNA") != std::string::npos) {
            if (pcv.sat < 0) {
                pcvr.push_back(pcv);
            } else if (!onlyReceiver) {
                pcvs.push_back(pcv);
            }
            state = false;
            continue;
        }
        if (!state) continue;

        if (hdr.find("TYPE / SERIAL NO") != std::string::npos) {
            pcv.type = line.substr(0, 20);
            pcv.code = trim(line.substr(20, 20));
            pcv.sat = pcv.code.empty() ? -1 : id2sat(pcv.code);
        } else if (hdr.find("VALID FROM") != std::string::npos) {
            if (auto t = str2time(line, 2, 40)) pcv.ts = *t;
        } else if (hdr.find("VALID UNTIL") != std::string::npos) {
            if (auto t = str2time(line, 2, 40)) pcv.te = *t;
        } else if (hdr.find("START OF FREQUENCY") != std::string::npos) {
            sys = char2sys(line[3]);
            sig = rSigRnx(sys, std::string("L") + line[5]);
        } else if (hdr.find("END OF FREQUENCY") != std::string::npos) {
            sys = uGNSS::NONE;
            sig = rSigRnx();
        } else if (hdr.find("NORTH / EAST / UP") != std::string::npos) {
            std::istringstream iss(line.substr(3, 27));
            double n = 0.0, e = 0.0, u = 0.0;
            iss >> n >> e >> u;
            Eigen::Vector3d off;
            off[0] = (pcv.sat >= 0) ? n : e;
            off[1] = (pcv.sat >= 0) ? e : n;
            off[2] = u;
            pcv.off[sig] = off;
        } else if (hdr.find("ZEN1 / ZEN2 / DZEN") != std::string::npos) {
            std::istringstream iss(line.substr(3, 17));
            iss >> pcv.zen[0] >> pcv.zen[1] >> pcv.zen[2];
            if (pcv.zen[2] > 0.0) {
                pcv.nv = static_cast<int>((pcv.zen[1] - pcv.zen[0]) / pcv.zen[2]) + 1;
            }
        } else if (line.size() >= 8 && line.substr(3, 5).find("NOAZI") != std::string::npos) {
            std::istringstream iss(line.substr(8));
            std::vector<double> vals;
            double v = 0.0;
            while (iss >> v) vals.push_back(v);
            if (pcv.nv > 0 && static_cast<int>(vals.size()) > pcv.nv) {
                vals.resize(static_cast<std::size_t>(pcv.nv));
            }
            Eigen::VectorXd vec(static_cast<Eigen::Index>(vals.size()));
            for (std::size_t i = 0; i < vals.size(); ++i) {
                vec(static_cast<Eigen::Index>(i)) = vals[i];
            }
            pcv.var[sig] = vec;
        }
    }
}

const pcv_t* searchpcv(const std::vector<pcv_t>& pcvs, const std::string& name,
                       const gtime_t& time) {
    for (const auto& pcv : pcvs) {
        if (pcv.type != name) continue;
        if (pcv.ts.time != 0 && timediff(pcv.ts, time) > 0.0) continue;
        if (pcv.te.time != 0 && timediff(pcv.te, time) < 0.0) continue;
        return &pcv;
    }
    return nullptr;
}

const pcv_t* searchpcv(const std::vector<pcv_t>& pcvs, int sat,
                       const gtime_t& time) {
    for (const auto& pcv : pcvs) {
        if (pcv.sat != sat) continue;
        if (pcv.ts.time != 0 && timediff(pcv.ts, time) > 0.0) continue;
        if (pcv.te.time != 0 && timediff(pcv.te, time) < 0.0) continue;
        return &pcv;
    }
    return nullptr;
}

rSigRnx substSigTx(const pcv_t& pcv, rSigRnx sig) {
    sig = sig.toTyp(uTYP::L).toAtt();
    if (pcv.off.count(sig)) return sig;
    if (sig.sys == uGNSS::GPS && sig.sig == uSIG::L5) {
        return rSigRnx(sig.sys, sig.typ, uSIG::L2);
    }
    if (sig.sys == uGNSS::GLO && sig.sig == uSIG::L3) {
        return rSigRnx(sig.sys, sig.typ, uSIG::L2);
    }
    if (sig.sys == uGNSS::BDS && sig.sig == uSIG::L8) {
        return rSigRnx(sig.sys, sig.typ, uSIG::L5);
    }
    return sig;
}

rSigRnx substSigRx(const pcv_t& pcv, rSigRnx sig) {
    sig = sig.toTyp(uTYP::L).toAtt();
    if (pcv.off.count(sig)) return sig;
    switch (sig.sys) {
        case uGNSS::GPS:
            if (sig.sig == uSIG::L5) return rSigRnx(sig.sys, sig.typ, uSIG::L2);
            break;
        case uGNSS::GLO:
            if (sig.sig == uSIG::L1) return rSigRnx(uGNSS::GPS, sig.typ, uSIG::L1);
            if (sig.sig == uSIG::L2 || sig.sig == uSIG::L3)
                return rSigRnx(uGNSS::GPS, sig.typ, uSIG::L2);
            break;
        case uGNSS::GAL:
            if (sig.sig == uSIG::L1) return rSigRnx(uGNSS::GPS, sig.typ, uSIG::L1);
            if (sig.sig == uSIG::L5 || sig.sig == uSIG::L6 ||
                sig.sig == uSIG::L7 || sig.sig == uSIG::L8)
                return rSigRnx(uGNSS::GPS, sig.typ, uSIG::L2);
            break;
        case uGNSS::BDS:
            if (sig.sig == uSIG::L1 || sig.sig == uSIG::L2)
                return rSigRnx(uGNSS::GPS, sig.typ, uSIG::L1);
            if (sig.sig == uSIG::L5 || sig.sig == uSIG::L6 ||
                sig.sig == uSIG::L7 || sig.sig == uSIG::L8)
                return rSigRnx(uGNSS::GPS, sig.typ, uSIG::L2);
            break;
        case uGNSS::QZS:
            if (sig.sig == uSIG::L1) return rSigRnx(uGNSS::GPS, sig.typ, uSIG::L1);
            if (sig.sig == uSIG::L2 || sig.sig == uSIG::L5 || sig.sig == uSIG::L6)
                return rSigRnx(uGNSS::GPS, sig.typ, uSIG::L2);
            break;
        case uGNSS::IRN:
            if (sig.sig == uSIG::L5) return rSigRnx(uGNSS::GPS, sig.typ, uSIG::L2);
            break;
        case uGNSS::SBS:
            if (sig.sig == uSIG::L1) return rSigRnx(uGNSS::GPS, sig.typ, uSIG::L1);
            if (sig.sig == uSIG::L5) return rSigRnx(uGNSS::GPS, sig.typ, uSIG::L2);
            break;
        default:
            break;
    }
    return sig;
}

std::optional<Eigen::VectorXd> antModelTx(
    const Nav& nav, const Eigen::Vector3d& e, const std::vector<rSigRnx>& sigs,
    int sat, const gtime_t& time, const Eigen::Vector3d& rs,
    const std::vector<rSigRnx>* sig0) {
    const auto [sys, prn] = sat2prn(sat);
    (void)prn;
    const pcv_t* ant = searchpcv(nav.data.sat_ant, sat, time);
    if (!ant) return std::nullopt;

    const Eigen::Matrix3d A = orb2ecef(time, rs);
    const Eigen::Vector3d ez = A.row(2).transpose();
    const double za = std::acos(std::clamp(ez.dot(-e), -1.0, 1.0)) * R2D;

    std::vector<double> za_t;
    if (ant->zen[2] > 0.0) {
        for (double z = ant->zen[0]; z <= ant->zen[1] + 0.5 * ant->zen[2];
             z += ant->zen[2]) {
            za_t.push_back(z);
        }
    }

    Eigen::Vector3d off0 = Eigen::Vector3d::Zero();
    if (sig0 != nullptr && !sig0->empty()) {
        std::vector<double> freq;
        for (const auto& s : *sig0) {
            std::optional<double> f;
            if (sys == uGNSS::GLO) {
                auto it = nav.data.glo_ch.find(sat);
                if (it != nav.data.glo_ch.end()) f = s.frequency(it->second);
            } else {
                f = s.frequency();
            }
            if (!f) return std::nullopt;
            freq.push_back(*f);
        }
        std::vector<double> fac0(sig0->size(), 1.0);
        if (freq.size() == 2) {
            const double f12 = freq[0] * freq[0] - freq[1] * freq[1];
            fac0[0] = freq[0] * freq[0] / f12;
            fac0[1] = -freq[1] * freq[1] / f12;
        }
        for (std::size_t i = 0; i < sig0->size(); ++i) {
            const rSigRnx s = substSigTx(*ant, (*sig0)[i]);
            auto it = ant->off.find(s);
            if (it == ant->off.end()) return std::nullopt;
            off0 += fac0[i] * it->second;
        }
    }

    Eigen::VectorXd dant(static_cast<Eigen::Index>(sigs.size()));
    for (std::size_t i = 0; i < sigs.size(); ++i) {
        const rSigRnx s = substSigTx(*ant, sigs[i]);
        auto ito = ant->off.find(s);
        auto itv = ant->var.find(s);
        if (ito == ant->off.end() || itv == ant->var.end()) {
            return std::nullopt;
        }
        const Eigen::Vector3d off = ito->second - off0;
        const Eigen::Vector3d pco_v = A.transpose() * off;
        const double pcv = interp1d(za, za_t, itv->second);
        const double pco = -pco_v.dot(-e);
        dant(static_cast<Eigen::Index>(i)) = (pco + pcv) * 1e-3;
    }
    return dant;
}

Eigen::VectorXd antModelRx(const pcv_t& ant, const Eigen::Vector3d& pos,
                           const Eigen::Vector3d& e_ecef,
                           const std::vector<rSigRnx>& sigs) {
    const Eigen::Vector3d e = domain::ecef2enu(pos, e_ecef);
    const double za = std::acos(std::clamp(e[2], -1.0, 1.0)) * R2D;

    std::vector<double> za_t;
    if (ant.zen[2] > 0.0) {
        for (double z = ant.zen[0]; z <= ant.zen[1] + 0.5 * ant.zen[2];
             z += ant.zen[2]) {
            za_t.push_back(z);
        }
    }

    Eigen::VectorXd dant(static_cast<Eigen::Index>(sigs.size()));
    for (std::size_t i = 0; i < sigs.size(); ++i) {
        const rSigRnx s = substSigRx(ant, sigs[i]);
        auto ito = ant.off.find(s);
        auto itv = ant.var.find(s);
        if (ito == ant.off.end() || itv == ant.var.end()) {
            dant(static_cast<Eigen::Index>(i)) =
                std::numeric_limits<double>::quiet_NaN();
        } else {
            const double pcv = interp1d(za, za_t, itv->second);
            const double pco = -ito->second.dot(e);
            dant(static_cast<Eigen::Index>(i)) = (pco + pcv) * 1e-3;
        }
    }
    return dant;
}

std::optional<Eigen::Vector3d> apc2com(const Nav& nav, int sat,
                                       const gtime_t& time,
                                       const Eigen::Vector3d& rs,
                                       const std::vector<rSigRnx>& sigs,
                                       std::optional<int> k) {
    const pcv_t* ant = searchpcv(nav.data.sat_ant, sat, time);
    if (!ant) return std::nullopt;
    const Eigen::Matrix3d A = orb2ecef(time, rs);

    std::vector<double> freq;
    for (const auto& s : sigs) {
        auto f = s.frequency(k);
        if (!f) return std::nullopt;
        freq.push_back(*f);
    }
    std::vector<double> facs;
    if (sigs.size() == 1) {
        facs = {1.0};
    } else if (sigs.size() == 2) {
        const double f12 = freq[0] * freq[0] - freq[1] * freq[1];
        facs = {freq[0] * freq[0] / f12, -freq[1] * freq[1] / f12};
    } else {
        return std::nullopt;
    }

    Eigen::Vector3d dr = Eigen::Vector3d::Zero();
    for (std::size_t i = 0; i < sigs.size(); ++i) {
        const rSigRnx s = substSigTx(*ant, sigs[i]);
        auto ito = ant->off.find(s);
        if (ito == ant->off.end()) return std::nullopt;
        const Eigen::Vector3d off = facs[i] * ito->second * 1e-3;
        dr -= A.transpose() * off;
    }
    return dr;
}

}  // namespace cssrlib::models
