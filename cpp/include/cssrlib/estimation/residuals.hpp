#pragma once

#include "cssrlib/core/ssr_types.hpp"
#include "cssrlib/domain/enums.hpp"
#include "cssrlib/domain/signal.hpp"

#include <Eigen/Dense>
#include <array>
#include <vector>

namespace cssrlib::estimation {

double sdres_variance(double el, int col_idx, int nf,
                      const Eigen::VectorXd& eratio,
                      const std::array<double, 3>& err);

Eigen::MatrixXd ddcov_eigen(const std::vector<int>& nb,
                            const Eigen::VectorXd& Ri,
                            const Eigen::VectorXd& Rj, int nv);

std::vector<domain::rSigRnx> select_apc_ref_signals(core::sCSSRTYPE mode,
                                                    domain::uGNSS sys);

}  // namespace cssrlib::estimation
