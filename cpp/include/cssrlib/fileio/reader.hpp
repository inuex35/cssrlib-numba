#pragma once

#include "cssrlib/domain/enums.hpp"
#include "cssrlib/domain/signal.hpp"
#include "cssrlib/domain/structs.hpp"
#include "cssrlib/domain/timescale.hpp"

#include <Eigen/Dense>
#include <fstream>
#include <map>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace cssrlib::fileio {

using SigMap = std::map<domain::uGNSS, std::map<int, domain::rSigRnx>>;
using SigTab =
    std::map<domain::uGNSS, std::map<domain::uTYP, std::vector<domain::rSigRnx>>>;

class rnxdec {
public:
    double ver = -1.0;
    std::ifstream fobs;

    SigMap sig_map;
    SigTab sig_tab;
    std::map<domain::uGNSS,
             std::map<domain::uTYP, std::unordered_map<std::string, int>>>
        sig_index;
    std::map<domain::uTYP, int> nsig = {
        {domain::uTYP::C, 0},
        {domain::uTYP::L, 0},
        {domain::uTYP::D, 0},
        {domain::uTYP::S, 0},
    };

    Eigen::Vector3d pos = Eigen::Vector3d::Zero();
    Eigen::Vector3d ecc = Eigen::Vector3d::Zero();
    std::string rcv;
    std::string ant;
    std::optional<domain::gtime_t> ts;
    std::optional<domain::gtime_t> te;
    int mode_nav = 0;
    std::unordered_map<int, int> glo_ch;

    void setSignals(const std::vector<domain::rSigRnx>& sigList);
    void autoSubstituteSignals();

    std::vector<domain::rSigRnx> autoSignals(int max_freq = 2);
    std::pair<std::vector<domain::rSigRnx>, std::vector<domain::rSigRnx>>
    autoSignals(rnxdec& decb, int max_freq = 2);

    int decode_obsh(const std::string& obsfile);
    domain::Obs decode_obs();

    int decode_nav(const std::string& navfile, domain::Nav& nav,
                   bool append = false);

    static double flt(const std::string& u, int c = -1);
    static domain::gtime_t adjday(const domain::gtime_t& t,
                                  const domain::gtime_t& t0);
    static domain::gtime_t decode_time(const std::string& s,
                                       std::size_t ofst = 0,
                                       std::size_t slen = 2);

private:
    void rebuild_signal_index();
    int decode_obsh_stream(std::istream& in);
    bool decode_nav_header(std::istream& in, domain::Nav& nav);
    void decode_sto(const std::string& line, std::istream& in,
                    domain::Nav& nav);
    void decode_eop(const std::string& line, std::istream& in,
                    domain::Nav& nav);
    void decode_ion(const std::string& line, std::istream& in,
                    domain::Nav& nav);
    std::string decode_eph_type(const std::string& line, std::istream& in);
    double decode_geph_cdma_ext(std::istream& in, domain::Geph& geph);
    void decode_geph(const std::string& line, std::istream& in,
                     domain::Nav& nav, domain::uGNSS sys);
    void decode_seph(const std::string& line, std::istream& in,
                     domain::Nav& nav, domain::uGNSS sys);
    void decode_eph_kepler(std::istream& in, domain::Eph& eph,
                           domain::uGNSS sys);
    double decode_eph_tail_gps_qzs(std::istream& in, domain::Eph& eph,
                                   domain::uGNSS sys);
    double decode_eph_tail_gal(std::istream& in, domain::Eph& eph);
    double decode_eph_tail_bds(std::istream& in, domain::Eph& eph);
    double decode_eph_tail_irn(std::istream& in, domain::Eph& eph);
    void decode_eph(const std::string& line, std::istream& in, domain::Nav& nav,
                    domain::uGNSS sys);
};

}  // namespace cssrlib::fileio
