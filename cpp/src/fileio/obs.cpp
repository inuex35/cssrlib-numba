#include "cssrlib/fileio/reader.hpp"
#include "cssrlib/domain/sat.hpp"

#include <algorithm>
#include <cctype>
#include <sstream>
#include <stdexcept>

namespace cssrlib::fileio {

using namespace domain;

namespace {

std::string upper_str(std::string s) {
    for (char& c : s) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    return s;
}

std::string safe_sub(const std::string& s, std::size_t pos, std::size_t len) {
    if (pos >= s.size()) return "";
    return s.substr(pos, len);
}

std::string trim(const std::string& s) {
    const auto a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return "";
    const auto b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

}  // namespace

int rnxdec::decode_obsh(const std::string& obsfile) {
    fobs.close();
    fobs.open(obsfile);
    if (!fobs) return -1;
    return decode_obsh_stream(fobs);
}

int rnxdec::decode_obsh_stream(std::istream& in) {
    std::string line;
    while (std::getline(in, line)) {
        const std::string lbl = safe_sub(line, 60, 20);
        if (lbl.find("END OF HEADER") != std::string::npos) break;
        if (lbl.find("RINEX VERSION / TYPE") != std::string::npos) {
            ver = std::stod(safe_sub(line, 4, 6));
            if (ver < 3.02) return -1;
        } else if (line.find("REC # / TYPE / VERS") != std::string::npos) {
            rcv = upper_str(safe_sub(line, 20, 20));
        } else if (line.find("ANT # / TYPE") != std::string::npos) {
            ant = upper_str(safe_sub(line, 20, 20));
        } else if (lbl.find("APPROX POSITION XYZ") != std::string::npos) {
            pos[0] = std::stod(safe_sub(line, 0, 14));
            pos[1] = std::stod(safe_sub(line, 14, 14));
            pos[2] = std::stod(safe_sub(line, 28, 14));
        } else if (lbl.find("ANTENNA: DELTA H/E/N") != std::string::npos) {
            ecc[0] = std::stod(safe_sub(line, 14, 14));
            ecc[1] = std::stod(safe_sub(line, 28, 14));
            ecc[2] = std::stod(safe_sub(line, 0, 14));
        } else if (lbl.find("SYS / # / OBS TYPES") != std::string::npos) {
            const uGNSS gns = char2sys(line[0]);
            const int n = std::stoi(safe_sub(line, 3, 3));
            std::vector<std::string> sigs;
            {
                std::istringstream iss(safe_sub(line, 7, 53));
                std::string tok;
                while (iss >> tok) sigs.push_back(tok);
            }
            while (static_cast<int>(sigs.size()) < n) {
                std::string line2;
                if (!std::getline(in, line2)) {
                    throw std::runtime_error(
                        "RINEX header ends mid-record: SYS / # / OBS TYPES");
                }
                std::istringstream iss(safe_sub(line2, 7, 53));
                std::string tok;
                while (iss >> tok) sigs.push_back(tok);
            }
            for (std::size_t i = 0; i < sigs.size(); ++i) {
                sig_map[gns][static_cast<int>(i)] = rSigRnx(gns, sigs[i]);
            }
        } else if (lbl.find("TIME OF FIRST OBS") != std::string::npos) {
            std::istringstream iss(safe_sub(line, 0, 44));
            std::array<double, 6> ep{};
            for (int k = 0; k < 6; ++k) iss >> ep[k];
            ts = epoch2time(ep);
        } else if (lbl.find("TIME OF LAST OBS") != std::string::npos) {
            std::istringstream iss(safe_sub(line, 0, 44));
            std::array<double, 6> ep{};
            for (int k = 0; k < 6; ++k) iss >> ep[k];
            te = epoch2time(ep);
        } else if (lbl.find("GLONASS SLOT / FRQ #") != std::string::npos) {
            const int nsat = std::stoi(safe_sub(line, 0, 3));
            for (int i = 0; i < nsat; ++i) {
                if (i > 0 && i % 8 == 0) {
                    if (!std::getline(in, line)) break;
                }
                const int j = i % 8;
                const int sat = id2sat(safe_sub(line, static_cast<std::size_t>(4 + 7 * j), 3));
                const int ch = std::stoi(safe_sub(line, static_cast<std::size_t>(8 + 7 * j), 2));
                glo_ch[sat] = ch;
            }
        }
    }
    return 0;
}

Obs rnxdec::decode_obs() {
    Obs obs;
    std::string line;
    while (std::getline(fobs, line)) {
        if (line.empty() || line[0] != '>') continue;
        const int nsat = std::stoi(safe_sub(line, 32, 3));
        const int flag = (line.size() > 31 && std::isdigit(static_cast<unsigned char>(line[31])))
                             ? (line[31] - '0')
                             : 0;
        if (flag >= 2) {
            for (int k = 0; k < nsat; ++k) std::getline(fobs, line);
            continue;
        }

        const int year = std::stoi(safe_sub(line, 2, 4));
        const int month = std::stoi(safe_sub(line, 7, 2));
        const int day = std::stoi(safe_sub(line, 10, 2));
        const int hour = std::stoi(safe_sub(line, 13, 2));
        const int minute = std::stoi(safe_sub(line, 16, 2));
        const double sec = std::stod(safe_sub(line, 19, 10));
        obs.t = epoch2time(std::array<double, 6>{
            static_cast<double>(year), static_cast<double>(month),
            static_cast<double>(day), static_cast<double>(hour),
            static_cast<double>(minute), sec});
        obs.sig = sig_tab;

        const int nc = nsig[uTYP::C];
        const int nl = nsig[uTYP::L];
        const int nd = nsig[uTYP::D];
        const int ns = nsig[uTYP::S];

        std::vector<int> sats;
        std::vector<Eigen::VectorXd> pr_rows, cp_rows, dp_rows, cn_rows;
        std::vector<Eigen::VectorXi> lli_rows;

        for (int k = 0; k < nsat; ++k) {
            if (!std::getline(fobs, line)) break;
            if (line.size() < 3) continue;
            const uGNSS sys = char2sys(line[0]);
            if (!sig_map.count(sys) || !sig_tab.count(sys)) continue;

            int prn = std::stoi(safe_sub(line, 1, 2));
            if (sys == uGNSS::QZS) prn += 192;
            else if (sys == uGNSS::SBS) prn += 100;
            const int sat = prn2sat(sys, prn);

            Eigen::VectorXd pr = Eigen::VectorXd::Zero(nc);
            Eigen::VectorXd cp = Eigen::VectorXd::Zero(nl);
            Eigen::VectorXi ll = Eigen::VectorXi::Zero(nl);
            Eigen::VectorXd dp = Eigen::VectorXd::Zero(nd);
            Eigen::VectorXd cn = Eigen::VectorXd::Zero(ns);

            const auto& sys_idx = sig_index[sys];
            for (const auto& [col, sig] : sig_map[sys]) {
                auto it_typ = sys_idx.find(sig.typ);
                if (it_typ == sys_idx.end()) continue;
                auto it_j = it_typ->second.find(sig.str());
                if (it_j == it_typ->second.end()) continue;

                const std::size_t base = static_cast<std::size_t>(16 * col + 3);
                const std::string sval = trim(safe_sub(line, base, 14));
                const double val = sval.empty() ? 0.0 : std::stod(sval);
                int lli = 0;
                if (line.size() > base + 14 &&
                    std::isdigit(static_cast<unsigned char>(line[base + 14]))) {
                    lli = (line[base + 14] - '0') & 3;
                }

                const int j = it_j->second;
                if (sig.typ == uTYP::C) pr(j) = val;
                else if (sig.typ == uTYP::L) {
                    cp(j) = val;
                    ll(j) = lli;
                } else if (sig.typ == uTYP::D) dp(j) = val;
                else if (sig.typ == uTYP::S) cn(j) = val;
            }

            sats.push_back(sat);
            pr_rows.push_back(std::move(pr));
            cp_rows.push_back(std::move(cp));
            dp_rows.push_back(std::move(dp));
            cn_rows.push_back(std::move(cn));
            lli_rows.push_back(std::move(ll));
        }

        const Eigen::Index nobs = static_cast<Eigen::Index>(sats.size());
        obs.sat = std::move(sats);
        obs.P.resize(nobs, nc);
        obs.L.resize(nobs, nl);
        obs.D.resize(nobs, nd);
        obs.S.resize(nobs, ns);
        obs.lli.resize(nobs, nl);
        for (Eigen::Index r = 0; r < nobs; ++r) {
            if (nc > 0) obs.P.row(r) = pr_rows[static_cast<std::size_t>(r)].transpose();
            if (nl > 0) {
                obs.L.row(r) = cp_rows[static_cast<std::size_t>(r)].transpose();
                obs.lli.row(r) = lli_rows[static_cast<std::size_t>(r)].transpose();
            }
            if (nd > 0) obs.D.row(r) = dp_rows[static_cast<std::size_t>(r)].transpose();
            if (ns > 0) obs.S.row(r) = cn_rows[static_cast<std::size_t>(r)].transpose();
        }
        break;
    }
    return obs;
}

}  // namespace cssrlib::fileio
