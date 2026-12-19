#pragma once

#include "cssrlib/domain/structs.hpp"
#include "cssrlib/estimation/ambiguity.hpp"
#include "cssrlib/estimation/layout.hpp"
#include "cssrlib/models/bias.hpp"
#include "cssrlib/models/ephemeris.hpp"
#include "cssrlib/models/precise.hpp"
#include "cssrlib/ssr/base.hpp"

#include <Eigen/Dense>
#include <fstream>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace cssrlib::engine {

class gnssobs {
public:
    static constexpr double VAR_HOLDAMB = 0.001;

    domain::Nav& nav;
    estimation::StateLayout layout;
    Eigen::VectorXd q;
    int monlevel = 0;
    std::ofstream fout;
    double last_s0 = 0.0;
    double last_s1 = 0.0;

    gnssobs(domain::Nav& nav_in,
            const Eigen::Vector3d& pos0 = Eigen::Vector3d::Zero(),
            const std::string& logfile = "",
            std::optional<domain::ProcConfig> cfg = std::nullopt);
    virtual ~gnssobs() = default;

    int IB(int s, int f, int na_in = -1) const {
        return layout.ambiguity(s, f, na_in);
    }
    int II(int s, int na_in = -1) const { return layout.iono(s, na_in); }
    int IT(int na_in = -1) const { return layout.tropo(na_in); }
    static int nsig_sys(const domain::Obs& obs, domain::uGNSS sys);

    // QC
    std::vector<int> qcedit(const domain::Obs& obs, const Eigen::MatrixXd& rs,
                            const Eigen::VectorXd& dts,
                            const Eigen::VectorXi& svh,
                            const Eigen::Vector3d* rr = nullptr,
                            domain::ReceiverState* rcv = nullptr);

    // Observation model
    struct ZdResResult {
        Eigen::MatrixXd y;
        Eigen::MatrixXd e;
        Eigen::VectorXd el;
    };
    ZdResResult zdres(const domain::Obs& obs, ssr::cssr* cs,
                      const models::biasdec* bsx, const Eigen::MatrixXd& rs,
                      const Eigen::MatrixXd& vs, const Eigen::VectorXd& dts,
                      const Eigen::Vector3d& rr);

    struct SdResResult {
        Eigen::VectorXd v;
        Eigen::MatrixXd H;
        Eigen::MatrixXd R;
    };
    SdResResult sdres(const domain::Obs& obs, const Eigen::VectorXd& x,
                      const Eigen::MatrixXd& y, const Eigen::MatrixXd& e,
                      const std::vector<int>& sat, const Eigen::VectorXd& el);

    static Eigen::VectorXd find_bias(const ssr::cssr& cs,
                                     const std::vector<domain::rSigRnx>& sigref,
                                     int sat, int inet = 0);

    // EKF
    int udstate(const domain::Obs& obs);
    static std::tuple<Eigen::VectorXd, Eigen::MatrixXd, Eigen::MatrixXd>
    kfupdate(Eigen::VectorXd x, Eigen::MatrixXd P, const Eigen::MatrixXd& H,
             const Eigen::VectorXd& v, const Eigen::MatrixXd& R);
    bool valpos(const Eigen::VectorXd& v, const Eigen::MatrixXd& R,
                double thres = 4.0) const;
    void initx(double x0, double v0, int i);

    int process(const domain::Obs& obs, ssr::cssr* cs = nullptr,
                const models::peph* orb = nullptr,
                const models::biasdec* bsx = nullptr);

    // Ambiguity resolution
    std::vector<std::pair<int, int>> ddidx(const std::vector<int>& sat);
    Eigen::VectorXd restamb(const Eigen::VectorXd& bias,
                            const std::vector<std::pair<int, int>>& ix) const;
    estimation::ArResult resolve_ambiguities(const std::vector<int>& sat);
    std::pair<int, Eigen::VectorXd> resamb_lambda(const std::vector<int>& sat,
                                                  int parmode = 1,
                                                  double P0 = 0.995);
    std::pair<int, Eigen::VectorXd> resamb_lambda_rtklib(
        const std::vector<int>& sat);
    std::pair<int, Eigen::VectorXd> resamb_lambda_subsets(
        const std::vector<int>& sat);
    int holdamb(const Eigen::VectorXd& xa);
    int holdamb_flags();

protected:
    void apply_config(const domain::ProcConfig& cfg);
    Eigen::Vector3d predict_receiver_ecef(const domain::Obs& obs,
                                          const Eigen::Vector3d* rr) const;
};

}  // namespace cssrlib::engine
