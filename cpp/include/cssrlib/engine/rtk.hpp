#pragma once

#include "cssrlib/domain/structs.hpp"
#include "cssrlib/engine/gnssobs.hpp"

#include <Eigen/Dense>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace cssrlib::engine {

struct DDMeasurements {
    Eigen::MatrixXd rs, vs;
    Eigen::VectorXd dts;
    Eigen::VectorXi svh;
    Eigen::MatrixXd rsb, vsb;
    Eigen::VectorXd dtsb;
    Eigen::VectorXi svhb;
    std::vector<int> iu;
    std::vector<int> ir;
    std::vector<int> sat;
    Eigen::VectorXd el;
    Eigen::Matrix<bool, Eigen::Dynamic, Eigen::Dynamic> edt;
    Eigen::Matrix<bool, Eigen::Dynamic, Eigen::Dynamic> edtb;
    domain::Obs obs_sd;
    Eigen::Vector3d pos_pred = Eigen::Vector3d::Zero();
};

class rtkpos : public gnssobs {
public:
    domain::ReceiverState base_rcv;

    rtkpos(domain::Nav& nav_in,
           const Eigen::Vector3d& pos0 = Eigen::Vector3d::Zero(),
           const std::string& logfile = "",
           std::optional<domain::ProcConfig> cfg = std::nullopt);

    std::pair<std::vector<int>, domain::Obs> single_differences(
        const domain::Obs& obs, const domain::Obs& obsb,
        const Eigen::MatrixXd& rs, const Eigen::VectorXd& dts,
        const Eigen::VectorXi& svh);

    void update_ambiguities(const domain::Obs& obs);

    std::optional<DDMeasurements> prepare_double_difference_measurements(
        const domain::Obs& obs, const domain::Obs& obsb,
        const Eigen::Vector3d* pos_pred = nullptr);

private:
    std::tuple<std::vector<int>, std::vector<int>, domain::Obs>
    compute_single_differences(const domain::Obs& obs, const domain::Obs& obsb,
                               const Eigen::MatrixXd& rs,
                               const Eigen::VectorXd& dts,
                               const Eigen::VectorXi& svh,
                               const Eigen::MatrixXd& rsb,
                               const Eigen::VectorXd& dtsb,
                               const Eigen::VectorXi& svhb);

    Eigen::MatrixXd build_frequency_diff(const Eigen::MatrixXd& rover,
                                         const Eigen::MatrixXd& base) const;
};

}  // namespace cssrlib::engine
