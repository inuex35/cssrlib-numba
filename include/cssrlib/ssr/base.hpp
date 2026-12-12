#pragma once

#include "cssrlib/core/ssr_types.hpp"
#include "cssrlib/domain/enums.hpp"
#include "cssrlib/domain/signal.hpp"
#include "cssrlib/domain/timescale.hpp"
#include "cssrlib/models/ephemeris.hpp"

#include <Eigen/Dense>
#include <array>
#include <cstdint>
#include <fstream>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace cssrlib::ssr {

enum class sGNSS : int {
    GPS = 0,
    GLO = 1,
    GAL = 2,
    BDS = 3,
    QZS = 4,
    SBS = 5,
    IRN = 6,
    BDS3 = 7,
};

enum class sCSSR : int {
    MASK = 1,
    ORBIT = 2,
    CLOCK = 3,
    CBIAS = 4,
    PBIAS = 5,
    BIAS = 6,
    URA = 7,
    STEC = 8,
    GRID = 9,
    SI = 10,
    COMBINED = 11,
    ATMOS = 12,
    AUTH = 13,
    VTEC = 16,
};

struct GridPoint {
    int nid = 0;
    int gid = 0;
    double lat = 0.0;
    double lon = 0.0;
    double alt = 0.0;
};

struct CssrHead {
    int uint_val = 0;
    int mi = 0;
    int iodssr = 0;
};

struct local_corr {
    int inet = -1;
    int inet_ref = -1;
    int ng = -1;
    int flg_trop = 0;
    int flg_stec = 0;
    int nsat_n = 0;
    int ttype = 0;
    std::uint64_t netmask = 0;
    std::uint64_t svmask = 0;
    double trop_quality = 0.0;
    int cstat = 0;

    std::vector<int> sat_n;
    std::unordered_map<int, std::map<domain::rSigRnx, double>> pbias;
    std::unordered_map<int, std::map<domain::rSigRnx, int>> di;
    std::unordered_map<int, std::map<domain::rSigRnx, double>> cbias;
    std::unordered_map<int, int> iode;
    std::unordered_map<int, int> iodc;
    std::unordered_map<int, int> iodc_c;
    std::unordered_map<int, int> iodc_c_p;
    std::unordered_map<int, Eigen::Vector3d> dorb;
    std::unordered_map<int, Eigen::Vector3d> dvel;
    std::unordered_map<int, double> dclk;
    std::unordered_map<int, double> dclk_p;
    std::unordered_map<int, double> ddft;
    std::unordered_map<int, double> hclk;
    std::unordered_map<int, Eigen::Matrix<double, 6, 1>> ci;
    std::unordered_map<int, int> stype;
    std::unordered_map<int, int> s_sz;
    std::unordered_map<int, double> stec_quality;
    std::unordered_map<int, Eigen::VectorXd> dstec;
    std::vector<std::unordered_map<int, double>> stec;
    Eigen::Vector4d ct = Eigen::Vector4d::Zero();
    Eigen::VectorXd dtd;
    Eigen::VectorXd dtw;
    std::unordered_map<int, std::map<core::sCType, domain::gtime_t>> t0;
    std::map<core::sCType, domain::gtime_t> t0s;

    local_corr();
};

class cssr : public models::ISsrOrbitProvider {
public:
    static constexpr int CSSR_MSGTYPE = 4073;
    static constexpr int SYSMAX = 16;

    core::sCSSRTYPE cssrmode = core::sCSSRTYPE::QZS_CLAS;
    int MAXNET = 32;
    int monlevel = 0;
    int week = -1;
    int tow0 = -1;
    double tow = 0.0;
    int iodssr = -1;
    int iodssr_p = -1;
    std::array<int, 16> iodssr_c;
    int mask_id = -1;
    int mask_id_clk = -1;
    int msgtype = 4073;
    int subtype = 0;
    int ngnss = 0;
    int nsat_n = 0;
    int nsig_total = 0;
    int nsig_max = 0;
    int inet = -1;
    int inet_ref = -1;
    int facility = -1;
    int pattern = -1;
    int sid = -1;
    int fcnt = -1;
    bool flg_net = false;
    bool local_pbias = true;
    int ngrid = 0;
    double rngmin = 0.0;

    domain::gtime_t time;
    domain::gtime_t time0;

    std::vector<domain::uGNSS> sys_n;
    std::vector<int> sat_n;
    std::vector<int> sat_n_p;
    std::vector<sGNSS> gnss_n;
    std::vector<int> nsig_n;
    std::unordered_map<int, std::vector<domain::rSigRnx>> sig_n;
    std::unordered_map<int, std::vector<domain::rSigRnx>> sig_n_p;
    std::unordered_map<int, double> ura;
    std::array<int, SYSMAX> nm_idx{};
    std::array<int, SYSMAX> nsat_g{};
    std::vector<domain::uGNSS> gnss_idx;
    std::map<domain::uGNSS, double> dcm;

    std::vector<std::uint8_t> buff;
    std::vector<std::uint8_t> buff_p;
    std::vector<std::uint8_t> sinfo;
    std::vector<GridPoint> grid;
    std::vector<int> grid_index;
    Eigen::VectorXd grid_weight;
    std::vector<std::uint64_t> netmask;
    std::vector<local_corr> lc;

    std::array<double, 3> dorb_scl = {0.0016, 0.0064, 0.0064};
    double dclk_scl = 0.0016;
    std::array<int, 3> dorb_blen = {15, 13, 13};
    int dclk_blen = 15;
    int cb_blen = 11;
    double cb_scl = 0.02;
    int pb_blen = 15;
    double pb_scl = 0.001;

    std::map<core::sCType, double> tmax;
    std::map<domain::uGNSS, int> nav_mode;
    std::ofstream fh;

    explicit cssr(const std::string& foutname = "");
    ~cssr() override = default;

    // ISsrOrbitProvider implementation
    std::optional<models::SsrOrbitClock> resolve_orbit_clock(
        const domain::gtime_t& obs_t, int sat, domain::uGNSS sys) const override;
    std::optional<domain::gtime_t> orbit_epoch(int sat) const override;

    virtual domain::rSigRnx ssig2rsig(domain::uGNSS sys, domain::uTYP utyp,
                                      int ssig) const;
    virtual double sval(std::int64_t u, int n, double scl) const;
    static bool isset(std::uint64_t mask, int nbit, int k);
    void set_t0(int inet_in, int sat, core::sCType ctype,
                const domain::gtime_t& t);
    static double quality_idx(int cl, int val);
    static domain::uGNSS gnss2sys(sGNSS gnss);
    std::vector<int> decode_local_sat(std::uint64_t mask) const;
    static std::pair<std::vector<int>, int> decode_mask(std::uint64_t din,
                                                        int bitlen,
                                                        int ofst = 1);

    virtual std::pair<CssrHead, int> decode_head(
        std::span<const std::uint8_t> msg, int i, int st = -1);
    virtual int decode_cssr_mask(std::span<const std::uint8_t> msg, int i);
    int decode_orb_sat(std::span<const std::uint8_t> msg, int i, int sat,
                       domain::uGNSS sys = domain::uGNSS::NONE, int inet_in = 0);
    int decode_clk_sat(std::span<const std::uint8_t> msg, int i, int sat,
                       int inet_in = 0);
    int decode_cbias_sat(std::span<const std::uint8_t> msg, int i, int sat,
                         const domain::rSigRnx& rsig, int inet_in = 0);
    int decode_pbias_sat(std::span<const std::uint8_t> msg, int i, int sat,
                         const domain::rSigRnx& rsig, int inet_in = 0);

    virtual int decode_cssr_orb(std::span<const std::uint8_t> msg, int i,
                                int inet_in = 0);
    virtual int decode_cssr_clk(std::span<const std::uint8_t> msg, int i,
                                int inet_in = 0);
    virtual int decode_cssr_cbias(std::span<const std::uint8_t> msg, int i,
                                  int inet_in = 0);
    virtual int decode_cssr_pbias(std::span<const std::uint8_t> msg, int i,
                                  int inet_in = 0);
    int decode_cssr_bias(std::span<const std::uint8_t> msg, int i,
                         int inet_in = 0);
    virtual int decode_cssr_ura(std::span<const std::uint8_t> msg, int i);
    std::pair<Eigen::Matrix<double, 6, 1>, int> decode_cssr_stec_coeff(
        std::span<const std::uint8_t> msg, int stype, int i) const;
    int decode_cssr_stec(std::span<const std::uint8_t> msg, int i);
    int decode_cssr_grid(std::span<const std::uint8_t> msg, int i);
    int decode_cssr_sinfo(std::span<const std::uint8_t> msg, int i);
    int decode_cssr_comb(std::span<const std::uint8_t> msg, int i,
                         int inet_in = 0);
    int decode_cssr_atmos(std::span<const std::uint8_t> msg, int i);
    virtual int decode_cssr(std::span<const std::uint8_t> msg, int i = 0);

    bool chk_stat() const;
    virtual void check_validity(const domain::gtime_t& t);
    void read_griddef(const std::string& file);
    virtual int find_grid_index(const Eigen::Vector3d& pos);
    virtual std::pair<double, double> get_dpos(const Eigen::Vector3d& pos) const;
    std::pair<double, double> get_trop(double dlat = 0.0,
                                       double dlon = 0.0) const;
    virtual Eigen::VectorXd get_stec(double dlat = 0.0,
                                     double dlon = 0.0) const;
    int decode_l6msg(std::span<const std::uint8_t> msg, int ofst);
};

}  // namespace cssrlib::ssr
