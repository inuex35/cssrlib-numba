#pragma once

#include <Eigen/Dense>
#include <utility>
#include <vector>

namespace cssrlib::estimation {

struct DdSolution {
    bool accepted = false;
    double s0 = 0.0;
    double s1 = 0.0;
    int nfix = 0;
    double ps = 0.0;
    Eigen::VectorXd bias;
    Eigen::VectorXd xa_corr;
    Eigen::MatrixXd Pa_corr;
};

inline double guarded_ratio(double s0, double s1) {
    return (s0 <= 0.0) ? 0.0 : (s1 / s0);
}

struct ArResult {
    int nb = 0;
    Eigen::VectorXd xa;
    double s0 = 0.0;
    double s1 = 0.0;

    double ratio() const { return guarded_ratio(s0, s1); }
    bool fixed() const { return nb > 0; }
};

std::pair<std::vector<std::pair<int, int>>, Eigen::MatrixXi> ddidx_core(
    const std::vector<int>& sat_arr, const Eigen::VectorXd& nav_x,
    const Eigen::MatrixXi& nav_vsat, const Eigen::VectorXd& nav_el, int na,
    int nf, double elmaskar);

DdSolution solve_dd_ambiguities(const Eigen::VectorXd& x,
                                const Eigen::MatrixXd& P,
                                const std::vector<std::pair<int, int>>& ix,
                                int na, int nx, int parmode, double P0,
                                double thresar);

}  // namespace cssrlib::estimation
