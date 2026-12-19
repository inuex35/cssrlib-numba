#include "cssrlib/fileio/reader.hpp"
#include "cssrlib/domain/sat.hpp"

#include <cmath>
#include <fstream>
#include <map>
#include <string>

namespace cssrlib::fileio {

using namespace domain;

namespace {

std::string safe_sub(const std::string& s, std::size_t pos, std::size_t len) {
    if (pos >= s.size()) return "";
    return s.substr(pos, len);
}

int eph_mode_from_tag(const std::string& tag) {
    if (tag == "CNAV" || tag == "CNV1" || tag == "FNAV" || tag == "L1OC") return 1;
    if (tag == "CNV2" || tag == "L1NV") return 2;
    if (tag == "CNV3" || tag == "L3OC") return 3;
    return 0;
}

int itype_from_tag(const std::string& tag) {
    static const std::map<std::string, int> tbl = {
        {"LNAV", 0}, {"FDMA", 1}, {"IFNV", 2}, {"D1D2", 3},
        {"SBAS", 4}, {"CNVX", 5}, {"L1NV", 6}, {"LXOC", 7},
    };
    auto it = tbl.find(tag);
    return it == tbl.end() ? -1 : it->second;
}

uGNSS ofst_src_from_tag(const std::string& tag) {
    if (tag == "GP") return uGNSS::GPS;
    if (tag == "GL") return uGNSS::GLO;
    if (tag == "GA") return uGNSS::GAL;
    if (tag == "BD") return uGNSS::BDS;
    if (tag == "QZ") return uGNSS::QZS;
    if (tag == "IR") return uGNSS::IRN;
    if (tag == "SB") return uGNSS::SBS;
    return uGNSS::NONE;
}

}  // namespace

int rnxdec::decode_nav(const std::string& navfile, Nav& nav, bool append) {
    std::ifstream fnav(navfile);
    if (!fnav) return -1;

    if (!append) {
        nav.data.eph.clear();
        nav.data.geph.clear();
        nav.data.seph.clear();
    }

    if (!decode_nav_header(fnav, nav)) return -1;

    std::string line;
    while (std::getline(fnav, line)) {
        if (line.empty()) continue;
        if (ver >= 4.0) {
            const std::string pfx = safe_sub(line, 0, 5);
            if (pfx == "> STO") {
                decode_sto(line, fnav, nav);
                continue;
            }
            if (pfx == "> EOP") {
                decode_eop(line, fnav, nav);
                continue;
            }
            if (pfx == "> ION") {
                decode_ion(line, fnav, nav);
                continue;
            }
            if (pfx == "> EPH") {
                line = decode_eph_type(line, fnav);
                if (line.empty()) continue;
            }
        } else if (ver >= 3.0) {
            mode_nav = 0;
        }

        const uGNSS sys = char2sys(line[0]);
        if (sys == uGNSS::GLO) {
            decode_geph(line, fnav, nav, sys);
        } else if (sys == uGNSS::SBS) {
            decode_seph(line, fnav, nav, sys);
        } else if (sys == uGNSS::GPS || sys == uGNSS::GAL ||
                   sys == uGNSS::QZS || sys == uGNSS::BDS ||
                   sys == uGNSS::IRN) {
            decode_eph(line, fnav, nav, sys);
        }
    }
    return 0;
}

bool rnxdec::decode_nav_header(std::istream& in, Nav& nav) {
    std::string line;
    while (std::getline(in, line)) {
        const std::string lbl = safe_sub(line, 60, 20);
        if (lbl.find("END OF HEADER") != std::string::npos) break;
        if (lbl.find("RINEX VERSION / TYPE") != std::string::npos) {
            ver = std::stod(safe_sub(line, 4, 6));
            if (ver < 3.02) return false;
        } else if (lbl.find("IONOSPHERIC CORR") != std::string::npos) {
            const std::string tag = safe_sub(line, 0, 4);
            if (tag == "GPSA" || tag == "QZSA") {
                for (int k = 0; k < 4; ++k) {
                    nav.data.ion(0, k) =
                        flt(safe_sub(line, static_cast<std::size_t>(5 + k * 12), 12));
                }
            } else if (tag == "GPSB" || tag == "QZSB") {
                for (int k = 0; k < 4; ++k) {
                    nav.data.ion(1, k) =
                        flt(safe_sub(line, static_cast<std::size_t>(5 + k * 12), 12));
                }
            }
        } else if (lbl.find("LEAP SECONDS") != std::string::npos) {
            nav.data.leaps = std::stoi(safe_sub(line, 0, 6));
        }
    }
    return true;
}

void rnxdec::decode_sto(const std::string& hdr, std::istream& in, Nav& nav) {
    const uGNSS sys = char2sys(hdr.size() > 6 ? hdr[6] : ' ');
    const std::string itype = safe_sub(hdr, 10, 4);
    const int im = itype_from_tag(itype);
    std::string l1, l2;
    std::getline(in, l1);
    std::getline(in, l2);
    if (im < 0) return;

    const std::string key = std::string(1, sys2char(sys)) + ":" + itype;
    auto& p = nav.data.sto_prm[key];
    p.t_ot = decode_time(l1, 4);
    const std::string mode = safe_sub(l1, 24, 4);
    if (mode.size() == 4) {
        p.prm[0] = static_cast<int>(ofst_src_from_tag(mode.substr(0, 2)));
        p.prm[1] = static_cast<int>(ofst_src_from_tag(mode.substr(2, 2)));
    }
    p.t_t = flt(l2, 0);
    for (int k = 0; k < 3; ++k) p.a[k] = flt(l2, k + 1);
}

void rnxdec::decode_eop(const std::string& hdr, std::istream& in, Nav& nav) {
    const uGNSS sys = char2sys(hdr.size() > 6 ? hdr[6] : ' ');
    const std::string itype = safe_sub(hdr, 10, 4);
    const int im = itype_from_tag(itype);
    std::string l1, l2, l3;
    std::getline(in, l1);
    std::getline(in, l2);
    std::getline(in, l3);
    if (im < 0) return;

    const std::string key = std::string(1, sys2char(sys)) + ":" + itype;
    auto& p = nav.data.eop_prm[key];
    p.t_ot = decode_time(l1, 4);
    for (int k = 0; k < 3; ++k) p.prm[k] = flt(l1, k + 1);
    for (int k = 0; k < 3; ++k) p.prm[k + 3] = flt(l2, k + 1);
    p.t_t = flt(l3, 0);
    for (int k = 0; k < 3; ++k) p.prm[k + 6] = flt(l3, k + 1);
}

void rnxdec::decode_ion(const std::string& hdr, std::istream& in, Nav& nav) {
    const uGNSS sys = char2sys(hdr.size() > 6 ? hdr[6] : ' ');
    const std::string itype = safe_sub(hdr, 10, 4);
    const std::string stype = safe_sub(hdr, 15, 4);
    const std::string key = std::string(1, sys2char(sys)) + ":" + itype;
    auto& p = nav.data.ion_prm[key];
    p = IONParam();

    std::string line;
    std::getline(in, line);
    p.t_tm = decode_time(line, 4);

    if (sys == uGNSS::GAL && itype == "IFNV") {
        for (int k = 0; k < 3; ++k) p.prm[k] = flt(line, k + 1);
        std::getline(in, line);
        p.prm[3] = static_cast<double>(static_cast<int>(flt(line, 0)));
    } else if (sys == uGNSS::BDS && itype == "CNVX") {
        for (int k = 0; k < 3; ++k) p.prm[k] = flt(line, k + 1);
        std::getline(in, line);
        for (int k = 0; k < 4; ++k) p.prm[k + 3] = flt(line, k);
        std::getline(in, line);
        for (int k = 0; k < 2; ++k) p.prm[k + 7] = flt(line, k);
    } else if (sys == uGNSS::IRN && itype == "L1NV") {
        if (stype == "KLOB") {
            p.iod = static_cast<int>(flt(line, 1));
            std::getline(in, line);
            for (int k = 0; k < 4; ++k) p.prm[k] = flt(line, k);
            std::getline(in, line);
            for (int k = 0; k < 4; ++k) p.prm[k + 4] = flt(line, k);
            std::getline(in, line);
        } else if (stype == "NEQN") {
            p.iod = static_cast<int>(flt(line, 1));
            for (int j = 0; j < 6; ++j) std::getline(in, line);
        }
    } else if (sys == uGNSS::GLO && itype == "LXOC") {
        p.prm[0] = flt(line, 1);
        p.prm[1] = flt(line, 2);
        p.prm[2] = flt(line, 3);
    } else {
        for (int k = 0; k < 3; ++k) p.prm[k] = flt(line, k + 1);
        std::getline(in, line);
        for (int k = 0; k < 4; ++k) p.prm[k + 3] = flt(line, k);
        std::getline(in, line);
        p.prm[7] = flt(line, 0);
        if (line.size() >= 42) p.prm[8] = static_cast<int>(flt(line, 1));
    }
}

std::string rnxdec::decode_eph_type(const std::string& hdr, std::istream& in) {
    mode_nav = eph_mode_from_tag(safe_sub(hdr, 10, 4));
    std::string next_line;
    std::getline(in, next_line);
    return next_line;
}

double rnxdec::decode_geph_cdma_ext(std::istream& in, Geph& geph) {
    std::string line;
    std::getline(in, line);
    geph.sattype = static_cast<int>(flt(line, 0));
    geph.src = static_cast<int>(flt(line, 1));
    geph.aode = static_cast<int>(flt(line, 2));
    geph.aodc = static_cast<int>(flt(line, 3));

    std::getline(in, line);
    geph.tin = flt(line, 1);
    geph.tau1 = flt(line, 2);
    geph.tau2 = flt(line, 3);

    std::getline(in, line);
    geph.psi = flt(line, 0);
    geph.sn = static_cast<int>(flt(line, 1));
    geph.win = flt(line, 2);
    geph.dw = flt(line, 3);

    std::getline(in, line);
    geph.wmax = flt(line, 0);
    for (int k = 0; k < 3; ++k) geph.dpos[k] = flt(line, k + 1);

    std::getline(in, line);
    geph.urai[0] = static_cast<int>(flt(line, 0));
    geph.urai[1] = static_cast<int>(flt(line, 1));
    return flt(line, 2);
}

void rnxdec::decode_geph(const std::string& first_line, std::istream& in,
                         Nav& nav, uGNSS sys) {
    const int prn = std::stoi(safe_sub(first_line, 1, 2));
    Geph geph(prn2sat(sys, prn));
    geph.mode = mode_nav;

    gtime_t toc = decode_time(first_line, 4);
    const auto [week, tocs] = time2gpst(toc);
    toc = gpst2time(week, std::floor((tocs + 450.0) / 900.0) * 900.0);
    const int dow = static_cast<int>(std::floor(tocs / 86400.0));

    geph.taun = -flt(first_line, 1);
    geph.gamn = flt(first_line, 2);
    const double t0 = flt(first_line, 3);

    std::string line;
    std::getline(in, line);
    geph.pos[0] = flt(line, 0) * 1e3;
    geph.vel[0] = flt(line, 1) * 1e3;
    geph.acc[0] = flt(line, 2) * 1e3;
    geph.svh = static_cast<int>(flt(line, 3));

    std::getline(in, line);
    geph.pos[1] = flt(line, 0) * 1e3;
    geph.vel[1] = flt(line, 1) * 1e3;
    geph.acc[1] = flt(line, 2) * 1e3;
    if (mode_nav == 0) {
        geph.frq = static_cast<int>(flt(line, 3));
        if (geph.frq > 128) geph.frq -= 256;
    }

    std::getline(in, line);
    geph.pos[2] = flt(line, 0) * 1e3;
    geph.vel[2] = flt(line, 1) * 1e3;
    geph.acc[2] = flt(line, 2) * 1e3;
    if (mode_nav == 0) geph.age = static_cast<double>(static_cast<int>(flt(line, 3)));

    double tot = t0;
    if (ver >= 3.05) {
        if (mode_nav == 0) {
            std::getline(in, line);
            geph.status = static_cast<int>(flt(line, 0));
            geph.dtaun = -flt(line, 1);
            geph.urai[0] = static_cast<int>(flt(line, 2));
            if (line.size() >= 80) geph.svh = static_cast<int>(flt(line, 3));
        } else {
            tot = decode_geph_cdma_ext(in, geph);
        }
    }

    const double tod = std::fmod((mode_nav == 0 ? t0 : tot), 86400.0);
    gtime_t tof = gpst2time(week, tod + dow * 86400.0);
    tof = adjday(tof, toc);

    geph.toe = utc2gpst(toc);
    geph.tof = utc2gpst(tof);
    geph.iode = static_cast<int>(std::fmod(tocs + 10800.0, 86400.0) / 900.0 + 0.5);

    nav.data.geph.push_back(geph);
}

void rnxdec::decode_seph(const std::string& first_line, std::istream& in,
                         Nav& nav, uGNSS sys) {
    const int prn = std::stoi(safe_sub(first_line, 1, 2)) + 100;
    Seph seph(prn2sat(sys, prn));
    seph.t0 = decode_time(first_line, 4);
    seph.af0 = flt(first_line, 1);
    seph.af1 = flt(first_line, 2);

    std::string line;
    std::getline(in, line);
    seph.pos[0] = flt(line, 0) * 1e3;
    seph.vel[0] = flt(line, 1) * 1e3;
    seph.acc[0] = flt(line, 2) * 1e3;
    seph.svh = static_cast<int>(flt(line, 3));

    std::getline(in, line);
    seph.pos[1] = flt(line, 0) * 1e3;
    seph.vel[1] = flt(line, 1) * 1e3;
    seph.acc[1] = flt(line, 2) * 1e3;
    seph.sva = static_cast<int>(flt(line, 3));

    std::getline(in, line);
    seph.pos[2] = flt(line, 0) * 1e3;
    seph.vel[2] = flt(line, 1) * 1e3;
    seph.acc[2] = flt(line, 2) * 1e3;
    seph.iodn = static_cast<int>(flt(line, 3));

    nav.data.seph.push_back(seph);
}

void rnxdec::decode_eph_kepler(std::istream& in, Eph& eph, uGNSS sys) {
    std::string line;
    std::getline(in, line);
    if (sys == uGNSS::GAL || (sys == uGNSS::IRN && mode_nav == 0)) {
        eph.iode = static_cast<int>(flt(line, 0));
        eph.iodc = eph.iode;
    } else if (mode_nav > 0) {
        eph.Adot = flt(line, 0);
    } else {
        eph.iode = static_cast<int>(flt(line, 0));
    }
    eph.crs = flt(line, 1);
    eph.deln = flt(line, 2);
    eph.M0 = flt(line, 3);

    std::getline(in, line);
    eph.cuc = flt(line, 0);
    eph.e = flt(line, 1);
    eph.cus = flt(line, 2);
    const double sqA = flt(line, 3);
    eph.A = sqA * sqA;

    std::getline(in, line);
    if (sys == uGNSS::IRN && mode_nav == 2) {
        eph.iode = eph.iodc;
    } else if ((sys == uGNSS::GPS || sys == uGNSS::QZS) && mode_nav > 0) {
        eph.tops = flt(line, 0);
        auto [w, toes] = time2gpst(eph.toc);
        eph.week = w;
        eph.toes = toes;
    } else {
        eph.toes = flt(line, 0);
    }
    eph.cic = flt(line, 1);
    eph.OMG0 = flt(line, 2);
    eph.cis = flt(line, 3);

    std::getline(in, line);
    eph.i0 = flt(line, 0);
    eph.crc = flt(line, 1);
    eph.omg = flt(line, 2);
    eph.OMGd = flt(line, 3);
}

double rnxdec::decode_eph_tail_gps_qzs(std::istream& in, Eph& eph, uGNSS sys) {
    std::string line;
    std::getline(in, line);
    eph.idot = flt(line, 0);
    if (mode_nav == 0) {
        eph.code = static_cast<int>(flt(line, 1));
        eph.week = static_cast<int>(flt(line, 2));
    } else {
        eph.delnd = flt(line, 1);
        eph.urai.assign(4, 0);
        eph.urai[0] = static_cast<int>(flt(line, 2));
        eph.urai[1] = static_cast<int>(flt(line, 3));
    }

    std::getline(in, line);
    eph.sva = static_cast<int>(flt(line, 0));
    eph.svh = static_cast<int>(flt(line, 1));
    eph.tgd = flt(line, 2);
    if (mode_nav == 0) {
        eph.iodc = static_cast<int>(flt(line, 3));
    } else {
        eph.urai[2] = static_cast<int>(flt(line, 3));
        eph.urai[3] = eph.sva;
    }
    if (sys == uGNSS::QZS) {
        eph.code = eph.svh & 0x11;
        eph.svh = eph.svh & 0xEE;
    }

    std::getline(in, line);
    if (mode_nav == 0) {
        const double tot = flt(line, 0);
        if (line.size() >= 42) eph.fit = static_cast<int>(flt(line, 1));
        return tot;
    }

    for (int k = 0; k < 4; ++k) eph.isc[static_cast<std::size_t>(k)] = flt(line, k);
    std::getline(in, line);
    if (mode_nav == 2) {
        eph.isc[4] = flt(line, 0);
        eph.isc[5] = flt(line, 1);
        std::getline(in, line);
    }
    const double tot = static_cast<double>(static_cast<int>(flt(line, 0)));
    eph.wn_op = static_cast<int>(flt(line, 1));
    if (line.size() >= 61) eph.integ = static_cast<int>(flt(line, 2));
    return tot;
}

double rnxdec::decode_eph_tail_gal(std::istream& in, Eph& eph) {
    std::string line;
    std::getline(in, line);
    eph.idot = flt(line, 0);
    eph.code = static_cast<int>(flt(line, 1));
    eph.week = static_cast<int>(flt(line, 2));
    if (ver < 4.0) eph.mode = (eph.code & 0x2) ? 1 : 0;

    std::getline(in, line);
    eph.sva = static_cast<int>(flt(line, 0));
    eph.svh = static_cast<int>(flt(line, 1));
    eph.tgd = flt(line, 2);
    const double tgd_b = flt(line, 3);
    if ((eph.code >> 9) & 1) {
        eph.tgd_b = eph.tgd;
        eph.tgd = tgd_b;
    } else {
        eph.tgd_b = tgd_b;
    }

    std::getline(in, line);
    return flt(line, 0);
}

double rnxdec::decode_eph_tail_bds(std::istream& in, Eph& eph) {
    std::string line;
    std::getline(in, line);
    eph.idot = flt(line, 0);
    if (mode_nav == 0) {
        eph.code = static_cast<int>(flt(line, 1));
        eph.week = static_cast<int>(flt(line, 2));

        std::getline(in, line);
        eph.sva = static_cast<int>(flt(line, 0));
        eph.svh = static_cast<int>(flt(line, 1));
        eph.tgd = flt(line, 2);
        eph.tgd_b = flt(line, 3);

        std::getline(in, line);
        const double tot = flt(line, 0);
        eph.iodc = static_cast<int>(flt(line, 1));
        return tot;
    }

    eph.delnd = flt(line, 1);
    eph.sattype = static_cast<int>(flt(line, 2));
    eph.tops = static_cast<double>(static_cast<int>(flt(line, 3)));

    std::getline(in, line);
    for (int k = 0; k < 4; ++k) {
        eph.sisai[static_cast<std::size_t>(k)] = static_cast<int>(flt(line, k));
    }

    if (mode_nav < 3) {
        std::getline(in, line);
        if (mode_nav == 1) eph.isc[0] = flt(line, 0);
        else if (mode_nav == 2) eph.isc[1] = flt(line, 1);
        eph.tgd = flt(line, 2);
        eph.tgd_b = flt(line, 3);
    }

    std::getline(in, line);
    eph.sismai = static_cast<int>(flt(line, 0));
    eph.svh = static_cast<int>(flt(line, 1));
    eph.integ = static_cast<int>(flt(line, 2));
    if (mode_nav < 3) {
        eph.iodc = static_cast<int>(flt(line, 3));
    } else {
        eph.tgd_b = flt(line, 3);
    }

    std::getline(in, line);
    const double tot = flt(line, 0);
    if (mode_nav < 3) eph.iode = static_cast<int>(flt(line, 3));
    return tot;
}

double rnxdec::decode_eph_tail_irn(std::istream& in, Eph& eph) {
    std::string line;
    std::getline(in, line);
    eph.idot = flt(line, 0);
    if (mode_nav == 0) {
        eph.code = static_cast<int>(flt(line, 1));
        eph.week = static_cast<int>(flt(line, 2));
    } else {
        eph.delnd = flt(line, 1);
        if (mode_nav == 2) eph.integ = static_cast<int>(flt(line, 3));
    }

    std::getline(in, line);
    if (mode_nav == 0) eph.sva = static_cast<int>(flt(line, 0));
    else eph.urai[0] = static_cast<int>(flt(line, 0));
    eph.svh = static_cast<int>(flt(line, 1));
    eph.tgd = (mode_nav == 2 && eph.integ == 1) ? flt(line, 3) : flt(line, 2);

    std::getline(in, line);
    if (mode_nav > 0) {
        if (eph.integ == 0) {
            eph.isc[5] = flt(line, 0);
            eph.isc[4] = flt(line, 1);
        } else {
            eph.isc[5] = flt(line, 2);
            eph.isc[4] = flt(line, 3);
        }
        std::getline(in, line);
    }
    return flt(line, 0);
}

void rnxdec::decode_eph(const std::string& first_line, std::istream& in,
                        Nav& nav, uGNSS sys) {
    int prn = std::stoi(safe_sub(first_line, 1, 2));
    if (sys == uGNSS::QZS) prn += 192;
    Eph eph(prn2sat(sys, prn));
    eph.urai.assign(4, 0);
    eph.sisai.assign(4, 0);
    eph.isc.assign(6, 0.0);
    eph.mode = mode_nav;

    eph.toc = decode_time(first_line, 4);
    eph.af0 = flt(first_line, 1);
    eph.af1 = flt(first_line, 2);
    eph.af2 = flt(first_line, 3);

    decode_eph_kepler(in, eph, sys);

    double tot = 0.0;
    if (sys == uGNSS::GPS || sys == uGNSS::QZS) {
        tot = decode_eph_tail_gps_qzs(in, eph, sys);
    } else if (sys == uGNSS::GAL) {
        tot = decode_eph_tail_gal(in, eph);
    } else if (sys == uGNSS::BDS) {
        tot = decode_eph_tail_bds(in, eph);
    } else if (sys == uGNSS::IRN) {
        tot = decode_eph_tail_irn(in, eph);
    }

    if (sys == uGNSS::BDS) {
        if (mode_nav > 0) {
            auto [w, s] = time2bdt(eph.toc);
            (void)s;
            eph.week = w;
        }
        eph.toc = bdt2gpst(eph.toc);
        eph.toe = bdt2gpst(bdt2time(eph.week, eph.toes));
        eph.tot = bdt2gpst(bdt2time(eph.week, tot));
    } else {
        eph.toe = gpst2time(eph.week, eph.toes);
        eph.tot = gpst2time(eph.week, tot);
    }
    nav.data.eph.push_back(eph);
}

}  // namespace cssrlib::fileio
