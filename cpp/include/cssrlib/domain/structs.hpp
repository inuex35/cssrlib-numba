#pragma once

#include "cssrlib/core/constants.hpp"
#include "cssrlib/domain/enums.hpp"
#include "cssrlib/domain/signal.hpp"
#include "cssrlib/domain/timescale.hpp"

#include <Eigen/Dense>
#include <array>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace cssrlib::domain {

struct STOParam {
    int sbas = 0;
    std::array<int, 2> prm = {0, 0};
    std::optional<gtime_t> t_ot;
    double t_t = 0.0;
    Eigen::Vector3d a = Eigen::Vector3d::Zero();
};

struct EOPParam {
    Eigen::Matrix<double, 9, 1> prm = Eigen::Matrix<double, 9, 1>::Zero();
    std::optional<gtime_t> t_ot;
    double t_t = 0.0;
};

struct IONParam {
    int iod = 0;
    Eigen::Matrix<double, 9, 1> prm = Eigen::Matrix<double, 9, 1>::Zero();
    std::optional<gtime_t> t_tm;
    std::optional<int> region;
};

struct Obs {
    gtime_t t;
    Eigen::MatrixXd P;
    Eigen::MatrixXd L;
    Eigen::MatrixXd D;
    Eigen::MatrixXd S;
    Eigen::MatrixXi lli;
    std::vector<int> sat;
    std::map<uGNSS, std::map<uTYP, std::vector<rSigRnx>>> sig;
};

struct Eph {
    int sat = 0;
    int iode = 0;
    int iodc = 0;
    double af0 = 0.0;
    double af1 = 0.0;
    double af2 = 0.0;
    int week = 0;
    gtime_t toc;
    gtime_t toe;
    gtime_t tot;
    int wn_op = 0;
    gtime_t top;
    double crs = 0.0;
    double crc = 0.0;
    double cuc = 0.0;
    double cus = 0.0;
    double cis = 0.0;
    double cic = 0.0;
    double e = 0.0;
    double i0 = 0.0;
    double A = 0.0;
    double Adot = 0.0;
    double deln = 0.0;
    double delnd = 0.0;
    double M0 = 0.0;
    double OMG0 = 0.0;
    double OMGd = 0.0;
    double omg = 0.0;
    double idot = 0.0;
    double tgd = 0.0;
    double tgd_b = 0.0;
    double tgd_c = 0.0;
    int sva = 0;
    int svh = 0;
    int fit = 0;
    double toes = 0.0;
    double tops = 0.0;
    int l2p = 0;
    int sattype = 0;
    int sismai = 0;
    int code = 0;
    std::vector<int> urai;
    std::vector<int> sisai;
    std::vector<double> isc;
    int integ = 0;
    int mode = 0;

    explicit Eph(int s = 0) : sat(s) {}
};

struct Geph {
    int sat = 0;
    int iode = 0;
    int frq = 0;
    int svh = 0;
    int sva = 0;
    double age = 0.0;
    double toes = 0.0;
    double taun = 0.0;
    double gamn = 0.0;
    double beta = 0.0;
    double dtaun = 0.0;
    int mode = 0;
    int status = 0;
    int flag = 0;
    double tau_c = 0.0;
    double dtau_c = 0.0;
    double tau_gps = 0.0;
    double psi = 0.0;
    int sn = 0;
    double win = 0.0;
    double dw = 0.0;
    double wmax = 0.0;
    int aode = 0;
    int aodc = 0;
    double tin = 0.0;
    double tau1 = 0.0;
    double tau2 = 0.0;
    int src = 0;
    int sattype = 0;

    gtime_t toe;
    gtime_t tof;
    Eigen::Vector3d pos = Eigen::Vector3d::Zero();
    Eigen::Vector3d vel = Eigen::Vector3d::Zero();
    Eigen::Vector3d acc = Eigen::Vector3d::Zero();
    std::array<int, 2> urai = {0, 0};
    Eigen::Vector3d dpos = Eigen::Vector3d::Zero();
    Eigen::Vector3d isc = Eigen::Vector3d::Zero();

    explicit Geph(int s = 0) : sat(s) {}
};

struct Seph {
    int sat = 0;
    int iodn = 0;
    int svh = 0;
    int sva = 0;
    double af0 = 0.0;
    double af1 = 0.0;
    int mode = 0;

    gtime_t t0;
    gtime_t tof;
    Eigen::Vector3d pos = Eigen::Vector3d::Zero();
    Eigen::Vector3d vel = Eigen::Vector3d::Zero();
    Eigen::Vector3d acc = Eigen::Vector3d::Zero();

    explicit Seph(int s = 0) : sat(s) {}
};

struct Alm {
    int sat = 0;
    double af0 = 0.0;
    double af1 = 0.0;
    gtime_t toa;
    double toas = 0.0;
    int week = 0;
    double e = 0.0;
    double i0 = 0.0;
    double A = 0.0;
    double M0 = 0.0;
    double OMG0 = 0.0;
    double OMGd = 0.0;
    double omg = 0.0;
    int svh = 0;
    int sattype = 0;
    int mode = 0;

    explicit Alm(int s = 0) : sat(s) {}
};

struct pcv_t {
    int sat = -1;  // -1 means receiver antenna
    std::string code;
    std::string type;
    gtime_t ts;
    gtime_t te;
    std::map<rSigRnx, Eigen::Vector3d> off;
    std::map<rSigRnx, Eigen::VectorXd> var;
    std::array<double, 3> zen = {0.0, 0.0, 0.0};
    int nv = 0;
};

struct peph_t {
    gtime_t time;
    Eigen::Matrix<double, MAXSAT, 4> pos =
        Eigen::Matrix<double, MAXSAT, 4>::Constant(
            std::numeric_limits<double>::quiet_NaN());
    Eigen::Matrix<double, MAXSAT, 4> vel =
        Eigen::Matrix<double, MAXSAT, 4>::Constant(
            std::numeric_limits<double>::quiet_NaN());
    Eigen::Matrix<double, MAXSAT, 4> std =
        Eigen::Matrix<double, MAXSAT, 4>::Zero();
    Eigen::Matrix<double, MAXSAT, 4> vst =
        Eigen::Matrix<double, MAXSAT, 4>::Zero();

    peph_t() = default;
    explicit peph_t(const gtime_t& t) : time(t) {}
};

struct pclk_t {
    gtime_t time;
    Eigen::Matrix<double, MAXSAT, 1> clk =
        Eigen::Matrix<double, MAXSAT, 1>::Constant(
            std::numeric_limits<double>::quiet_NaN());
    Eigen::Matrix<double, MAXSAT, 1> std =
        Eigen::Matrix<double, MAXSAT, 1>::Zero();

    pclk_t() = default;
    explicit pclk_t(const gtime_t& t) : time(t) {}
};

struct NavData {
    std::vector<Eph> eph;
    std::vector<Geph> geph;
    std::vector<Seph> seph;
    std::vector<peph_t> peph;
    std::vector<pclk_t> pclk;
    int ne = 0;
    int nc = 0;

    Eigen::Matrix<double, 2, 4> ion;
    Eigen::Matrix<double, 9, 1> ion_gim = Eigen::Matrix<double, 9, 1>::Zero();
    int ion_region = 0;

    std::map<std::string, STOParam> sto_prm;
    std::map<std::string, EOPParam> eop_prm;
    std::map<std::string, IONParam> ion_prm;
    Eigen::Matrix<double, 9, 1> eop = Eigen::Matrix<double, 9, 1>::Zero();
    int leaps = 18;

    std::unordered_map<int, int> glo_ch;

    std::vector<pcv_t> sat_ant;
    std::optional<pcv_t> rcv_ant;

    Eigen::VectorXd dorb = Eigen::VectorXd::Zero(MAXSAT);
    Eigen::VectorXd dclk = Eigen::VectorXd::Zero(MAXSAT);
    Eigen::VectorXd dsis = Eigen::VectorXd::Zero(MAXSAT);
    Eigen::VectorXd sis = Eigen::VectorXd::Zero(MAXSAT);

    // Ephemeris index cache: (sat, mode) -> sorted indices into eph
    bool eph_index_valid = false;
    std::size_t eph_indexed_count = 0;
    std::map<std::pair<int, int>, std::vector<std::size_t>> eph_index;

    NavData() {
        ion << 0.1118E-07, -0.7451E-08, -0.5961E-07, 0.1192E-06,
            0.1167E+06, -0.2294E+06, -0.1311E+06, 0.1049E+07;
    }
};

struct ProcConfig {
    int nf = 2;
    int pmode = 1;
    int rmode = 0;
    int ephopt = 2;

    double elmin = 15.0 * core::D2R;
    double elmaskar = 20.0 * core::D2R;

    int armode = 0;
    int parmode = 2;
    double par_P0 = 0.995;
    double thresar = 3.0;
    double thresslip = 0.15;

    uTropoModel trpModel = uTropoModel::SAAST;
    uIonoModel ionoModel = uIonoModel::KLOBUCHAR;
    uTideModel tidecorr = uTideModel::NONE;

    int trop_opt = 0;
    int iono_opt = 0;
    int phw_opt = 1;
    bool csmooth = false;

    int monlevel = 1;
    double cnr_min = 25.0;
    double cnr_min_gpy = 15.0;
    bool sat_band_plan = false;
    int maxout = 5;

    std::vector<int> excl_sat;
    Eigen::Vector3d rb = Eigen::Vector3d::Zero();
    double baseline = 0.0;

    Eigen::VectorXd eratio;
    std::array<double, 3> err = {0.0, 0.003, 0.003};

    double sig_p0 = 100.0;
    double sig_v0 = 1.0;
    double sig_ztd0 = 0.1;
    double sig_ion0 = 10.0;
    double sig_n0 = 30.0;

    double sig_qp = 0.01;
    double sig_qv = 1.0;
    double sig_qztd = 0.05 / 60.0;
    double sig_qion = 10.0;
    double sig_qb = 1e-4;

    double maxtdiff = 30.0;
    bool rtklib_mode = false;
    bool arfilter = true;
    int minfixsats = 4;

    explicit ProcConfig(int nf_in = 2)
        : nf(nf_in), eratio(Eigen::VectorXd::Constant(nf_in, 50.0)) {}
};

struct ReceiverState {
    Eigen::MatrixXi fix;
    Eigen::MatrixXi edt;
    Eigen::MatrixXi outc;
    Eigen::MatrixXi vsat;
    Eigen::MatrixXi lock;
    int excsat = 0;
    double prev_ratio1 = 0.0;
    double prev_ratio2 = 0.0;
    Eigen::MatrixXi slip;
    Eigen::Matrix<bool, Eigen::Dynamic, Eigen::Dynamic> band_seen;

    Eigen::VectorXd gf = Eigen::VectorXd::Zero(MAXSAT);
    Eigen::VectorXd el = Eigen::VectorXd::Zero(MAXSAT);
    Eigen::VectorXd phw = Eigen::VectorXd::Zero(MAXSAT);

    std::vector<int> sat;
    gtime_t t;
    double tt = 0.0;
    gtime_t time_p;

    int smode = 0;
    std::array<int, 3> nsat = {0, 0, 0};

    explicit ReceiverState(int nf = 2)
        : fix(Eigen::MatrixXi::Zero(MAXSAT, nf)),
          edt(Eigen::MatrixXi::Zero(MAXSAT, nf)),
          outc(Eigen::MatrixXi::Zero(MAXSAT, nf)),
          vsat(Eigen::MatrixXi::Zero(MAXSAT, nf)),
          lock(Eigen::MatrixXi::Zero(MAXSAT, nf)),
          slip(Eigen::MatrixXi::Zero(MAXSAT, nf)),
          band_seen(Eigen::Matrix<bool, Eigen::Dynamic, Eigen::Dynamic>::Constant(
              MAXSAT, nf, false)) {}

    void resize_nf(int nf) {
        fix = Eigen::MatrixXi::Zero(MAXSAT, nf);
        edt = Eigen::MatrixXi::Zero(MAXSAT, nf);
        outc = Eigen::MatrixXi::Zero(MAXSAT, nf);
        vsat = Eigen::MatrixXi::Zero(MAXSAT, nf);
        lock = Eigen::MatrixXi::Zero(MAXSAT, nf);
        slip = Eigen::MatrixXi::Zero(MAXSAT, nf);
        band_seen = Eigen::Matrix<bool, Eigen::Dynamic, Eigen::Dynamic>::Constant(
            MAXSAT, nf, false);
    }
};

struct FilterState {
    Eigen::VectorXd x;
    Eigen::MatrixXd P;
    Eigen::VectorXd xa;
    Eigen::MatrixXd Pa;
    Eigen::VectorXd y;

    int na = 0;
    int nq = 0;
    int nx = 0;
    int ntrop = 0;
    int niono = 0;
};

struct Nav {
    NavData data;
    ProcConfig cfg;
    ReceiverState rcv;
    FilterState flt;

    explicit Nav(int nf = 2) : cfg(nf), rcv(nf) {}
};

}  // namespace cssrlib::domain
