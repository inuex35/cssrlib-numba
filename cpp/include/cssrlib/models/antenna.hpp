#pragma once

#include "cssrlib/domain/signal.hpp"
#include "cssrlib/domain/structs.hpp"
#include "cssrlib/domain/timescale.hpp"

#include <Eigen/Dense>
#include <optional>
#include <string>
#include <vector>

namespace cssrlib::models {

class atxdec {
public:
    std::vector<domain::pcv_t> pcvs;
    std::vector<domain::pcv_t> pcvr;

    void readpcv(const std::string& fname, bool onlyReceiver = false);
};

const domain::pcv_t* searchpcv(const std::vector<domain::pcv_t>& pcvs,
                               const std::string& name,
                               const domain::gtime_t& time);
const domain::pcv_t* searchpcv(const std::vector<domain::pcv_t>& pcvs, int sat,
                               const domain::gtime_t& time);

domain::rSigRnx substSigTx(const domain::pcv_t& pcv, domain::rSigRnx sig);
domain::rSigRnx substSigRx(const domain::pcv_t& pcv, domain::rSigRnx sig);

std::optional<Eigen::VectorXd> antModelTx(
    const domain::Nav& nav, const Eigen::Vector3d& e,
    const std::vector<domain::rSigRnx>& sigs, int sat,
    const domain::gtime_t& time, const Eigen::Vector3d& rs,
    const std::vector<domain::rSigRnx>* sig0 = nullptr);

Eigen::VectorXd antModelRx(const domain::pcv_t& ant, const Eigen::Vector3d& pos,
                           const Eigen::Vector3d& e,
                           const std::vector<domain::rSigRnx>& sigs);

std::optional<Eigen::Vector3d> apc2com(
    const domain::Nav& nav, int sat, const domain::gtime_t& time,
    const Eigen::Vector3d& rs, const std::vector<domain::rSigRnx>& sigs,
    std::optional<int> k = std::nullopt);

}  // namespace cssrlib::models
