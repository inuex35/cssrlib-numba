#pragma once

#include "cssrlib/domain/structs.hpp"
#include "cssrlib/engine/gnssobs.hpp"
#include "cssrlib/models/bias.hpp"
#include "cssrlib/ssr/base.hpp"

#include <Eigen/Dense>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace cssrlib::engine {

struct PPPMeasurements {
    Eigen::MatrixXd rs, vs;
    Eigen::VectorXd dts;
    Eigen::VectorXi svh;
    std::vector<int> sat;
    Eigen::VectorXd el;
    Eigen::MatrixXd y;
    Eigen::MatrixXd e;
    Eigen::VectorXd mapfw;
    Eigen::MatrixXd mu;
    Eigen::MatrixXd lam;
    Eigen::VectorXd iono_sig;
    double ztd_sig = std::numeric_limits<double>::quiet_NaN();
    Eigen::Vector3d pos_pred = Eigen::Vector3d::Zero();
};

class ppprtkpos : public gnssobs {
public:
    ppprtkpos(domain::Nav& nav_in,
              const Eigen::Vector3d& pos0 = Eigen::Vector3d::Zero(),
              const std::string& logfile = "",
              std::optional<domain::ProcConfig> cfg = std::nullopt);

    std::optional<PPPMeasurements> prepare_ppp_measurements(
        const domain::Obs& obs, ssr::cssr* cs = nullptr,
        const models::biasdec* bsx = nullptr,
        const Eigen::Vector3d* pos_pred = nullptr);
};

}  // namespace cssrlib::engine
