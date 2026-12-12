#include "cssrlib/models/bias.hpp"
#include "cssrlib/domain/sat.hpp"

#include <fstream>
#include <limits>
#include <string>

namespace cssrlib::models {

using namespace domain;

namespace {

std::string trim(const std::string& s) {
    const auto a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return "";
    const auto b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

}  // namespace

gtime_t biasdec::doy2time(const std::array<int, 3>& ep) {
    int year = ep[0];
    const int doy = ep[1];
    const int sec = ep[2];
    if (year == 0 && doy == 0 && sec == 0) year = 3000;
    const std::int64_t days =
        static_cast<std::int64_t>(year - 1970) * 365 + (year - 1969) / 4 +
        doy - 1;
    return gtime_t{days * 86400 + sec, 0.0};
}

double biasdec::getosb(int sat, const gtime_t& time, const rSigRnx& sig) const {
    for (const auto& o : osb) {
        if (o.sat == sat && o.sig1 == sig && timediff(time, o.tst) >= 0.0 &&
            timediff(time, o.ted) < 0.0) {
            return o.bias;
        }
    }
    return std::numeric_limits<double>::quiet_NaN();
}

int biasdec::parse(const std::string& fname, const std::string& siteID) {
    std::ifstream fh(fname);
    if (!fh) return -1;
    bool status = false;
    std::string line;
    while (std::getline(fh, line)) {
        if (line.empty() || line[0] == '*') continue;
        if (line.find("+BIAS/SOLUTION") != std::string::npos) {
            status = true;
            continue;
        }
        if (line.find("-BIAS/SOLUTION") != std::string::npos) {
            status = false;
            continue;
        }
        if (!status || line.size() < 103) continue;

        const std::string rec = line.substr(0, 5);
        if (rec == " DSB " || rec == " OSB ") {
            const uGNSS sys = char2sys(line[6]);
            const std::string prn = line.substr(11, 3);
            const std::string site = trim(line.substr(15, 9));
            if (!site.empty() && trim(prn.substr(1)).empty()) continue;
            if (sys == uGNSS::GLO && site != siteID) continue;

            const rSigRnx sig1(sys, line.substr(25, 3));
            rSigRnx sig2;
            if (rec == " DSB ") {
                sig2 = rSigRnx(sys, line.substr(30, 3));
                if (sig1.typ != sig2.typ) return -1;
            }
            const std::array<int, 3> ep1 = {std::stoi(line.substr(35, 4)),
                                            std::stoi(line.substr(40, 3)),
                                            std::stoi(line.substr(44, 5))};
            const std::array<int, 3> ep2 = {std::stoi(line.substr(50, 4)),
                                            std::stoi(line.substr(55, 3)),
                                            std::stoi(line.substr(59, 5))};
            const gtime_t tst = doy2time(ep1);
            const gtime_t ted = doy2time(ep2);
            const double val = std::stod(line.substr(70, 21));
            const double std_v = std::stod(line.substr(92, 11));
            bias_t b{id2sat(prn), tst, ted, sig1, sig2, val, std_v};
            if (rec == " DSB ") {
                dcb.push_back(b);
            } else {
                osb.push_back(b);
            }
        }
    }
    return 0;
}

}  // namespace cssrlib::models
