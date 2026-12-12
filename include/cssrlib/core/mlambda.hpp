#pragma once

#include <Eigen/Dense>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace cssrlib::core {

class LambdaError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

struct MlambdaResult {
    Eigen::MatrixXd afix;
    Eigen::VectorXd sqnorm;
    int nfix = 0;
    double Ps = 0.0;
};

struct ParSearchResult {
    Eigen::MatrixXd zpar;
    Eigen::VectorXd sqnorm;
    Eigen::MatrixXd Qzpar;
    Eigen::MatrixXd Zpar;
    double Ps = 0.0;
    int nfix = 0;
    Eigen::MatrixXd zfix;
};

std::pair<Eigen::MatrixXd, Eigen::VectorXd> ldldecom(const Eigen::MatrixXd& Q);
std::tuple<Eigen::MatrixXd, Eigen::VectorXd, Eigen::MatrixXd> reduction(
    Eigen::MatrixXd L, Eigen::VectorXd d);
double sr_boost(const Eigen::VectorXd& d);
std::pair<Eigen::MatrixXd, Eigen::VectorXd> msearch(
    const Eigen::MatrixXd& L, const Eigen::VectorXd& d,
    const Eigen::VectorXd& ahat, int ncands = 2);
std::pair<Eigen::MatrixXd, Eigen::VectorXd> estimILS(
    const Eigen::MatrixXd& L, const Eigen::VectorXd& d,
    const Eigen::VectorXd& ahat, int ncands = 2);
ParSearchResult parsearch(const Eigen::VectorXd& zhat,
                          const Eigen::MatrixXd& Qzhat,
                          const Eigen::MatrixXd& Z, const Eigen::MatrixXd& L,
                          const Eigen::VectorXd& d, double Ps, double P0 = 0.995,
                          int ncands = 2, int exclmax = 1);
MlambdaResult mlambda(const Eigen::VectorXd& ahat, const Eigen::MatrixXd& Qahat,
                      int ncands = 2, int parmode = 1, double P0 = 0.995);

}  // namespace cssrlib::core
