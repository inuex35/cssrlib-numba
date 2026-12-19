#include "cssrlib/core/mlambda.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <vector>

namespace cssrlib::core {

namespace {

inline constexpr double INV_SQRT2 = 0.70710678118654752440;

inline int round_to_int(double v) {
    return static_cast<int>(std::nearbyint(v));
}

inline int signed_step(double v) {
    if (v > 0.0) return 1;
    if (v < 0.0) return -1;
    return 0;
}

}  // namespace

std::pair<Eigen::MatrixXd, Eigen::VectorXd> ldldecom(const Eigen::MatrixXd& Q) {
    const Eigen::Index n = Q.rows();
    Eigen::MatrixXd L = Eigen::MatrixXd::Zero(n, n);
    Eigen::VectorXd d = Eigen::VectorXd::Zero(n);
    Eigen::MatrixXd A = Q;

    for (Eigen::Index i = n - 1; i >= 0; --i) {
        d(i) = A(i, i);
        if (d(i) <= 0.0) {
            continue;
        }
        const double sd = std::sqrt(d(i));
        L.row(i).head(i + 1) = A.row(i).head(i + 1) / sd;
        for (Eigen::Index j = 0; j < i; ++j) {
            A.row(j).head(j + 1) -= L.row(i).head(j + 1) * L(i, j);
        }
        L.row(i).head(i + 1) /= L(i, i);
    }

    for (Eigen::Index i = 0; i < n; ++i) {
        if (d(i) < 1e-10) {
            throw LambdaError("Qah should be positive definite.");
        }
    }
    return {L, d};
}

std::tuple<Eigen::MatrixXd, Eigen::VectorXd, Eigen::MatrixXd> reduction(
    Eigen::MatrixXd L, Eigen::VectorXd d) {
    const Eigen::Index n = d.size();
    Eigen::MatrixXd Z = Eigen::MatrixXd::Identity(n, n);
    Eigen::Index j = n - 2;
    Eigen::Index k = n - 2;
    constexpr int LOOPMAX = 10000;
    int loops = 0;

    while (j >= 0 && loops < LOOPMAX) {
        ++loops;
        if (j <= k) {
            for (Eigen::Index i = j + 1; i < n; ++i) {
                const double mu = std::nearbyint(L(i, j));
                if (mu != 0.0) {
                    L.col(j).tail(n - i) -= mu * L.col(i).tail(n - i);
                    Z.col(j) -= mu * Z.col(i);
                }
            }
        }

        const double lj1j = L(j + 1, j);
        const double delta = d(j) + lj1j * lj1j * d(j + 1);
        if (delta + 1e-6 < d(j + 1)) {
            const double eta = d(j) / delta;
            const double lam = d(j + 1) * lj1j / delta;
            d(j) = eta * d(j + 1);
            d(j + 1) = delta;
            if (j > 0) {
                for (Eigen::Index col = 0; col < j; ++col) {
                    const double Lj_col = L(j, col);
                    const double Lj1_col = L(j + 1, col);
                    L(j, col) = -lj1j * Lj_col + Lj1_col;
                    L(j + 1, col) = eta * Lj_col + lam * Lj1_col;
                }
            }
            L(j + 1, j) = lam;
            for (Eigen::Index row = j + 2; row < n; ++row) {
                std::swap(L(row, j), L(row, j + 1));
            }
            for (Eigen::Index row = 0; row < n; ++row) {
                std::swap(Z(row, j), Z(row, j + 1));
            }
            k = j;
            j = n - 2;
        } else {
            --j;
        }
    }
    return {L, d, Z};
}

double sr_boost(const Eigen::VectorXd& d) {
    double prod = 1.0;
    for (Eigen::Index i = 0; i < d.size(); ++i) {
        const double val = 0.5 / std::sqrt(d(i));
        const double cdf = 0.5 * (1.0 + std::erf(val * INV_SQRT2));
        prod *= 2.0 * cdf - 1.0;
    }
    return prod;
}

std::pair<Eigen::MatrixXd, Eigen::VectorXd> msearch(
    const Eigen::MatrixXd& L, const Eigen::VectorXd& d,
    const Eigen::VectorXd& ahat, int ncands) {
    const Eigen::Index n = d.size();
    double Chi2 = 1e18;
    constexpr int LOOPMAX = 10000;
    int loop_count = 0;

    Eigen::VectorXd dist = Eigen::VectorXd::Zero(n);
    Eigen::VectorXd acond = Eigen::VectorXd::Zero(n);
    std::vector<int> zcond(n, 0);
    std::vector<int> step(n, 0);
    Eigen::MatrixXd afixed = Eigen::MatrixXd::Zero(n, ncands);
    Eigen::VectorXd sqnorm = Eigen::VectorXd::Constant(ncands, 1e18);

    acond(n - 1) = ahat(n - 1);
    zcond[n - 1] = round_to_int(acond(n - 1));
    double left = acond(n - 1) - zcond[n - 1];
    step[n - 1] = signed_step(left);
    if (step[n - 1] == 0) step[n - 1] = 1;

    int imax = ncands - 1;
    Eigen::MatrixXd S = Eigen::MatrixXd::Zero(n, n);
    int count = -1;
    bool endSearch = false;
    Eigen::Index k = n - 1;

    while (!endSearch) {
        ++loop_count;
        if (loop_count > LOOPMAX) break;
        const double newdist = dist(k) + left * left / d(k);
        if (newdist < Chi2) {
            if (k != 0) {
                --k;
                dist(k) = newdist;
                S.row(k).head(k + 1) =
                    S.row(k + 1).head(k + 1) +
                    (zcond[k + 1] - acond(k + 1)) * L.row(k + 1).head(k + 1);
                acond(k) = ahat(k) + S(k, k);
                zcond[k] = round_to_int(acond(k));
                left = acond(k) - zcond[k];
                step[k] = signed_step(left);
                if (step[k] == 0) step[k] = 1;
            } else {
                if (count < ncands - 2) {
                    ++count;
                    for (Eigen::Index i = 0; i < n; ++i) afixed(i, count) = zcond[i];
                    sqnorm(count) = newdist;
                } else {
                    for (Eigen::Index i = 0; i < n; ++i) afixed(i, imax) = zcond[i];
                    sqnorm(imax) = newdist;
                    Eigen::Index max_idx = 0;
                    sqnorm.maxCoeff(&max_idx);
                    imax = static_cast<int>(max_idx);
                    Chi2 = sqnorm(imax);
                }
                zcond[0] += step[0];
                left = acond(0) - zcond[0];
                step[0] = -step[0] - signed_step(step[0]);
            }
        } else {
            if (k == n - 1) {
                endSearch = true;
            } else {
                ++k;
                zcond[k] += step[k];
                left = acond(k) - zcond[k];
                step[k] = -step[k] - signed_step(step[k]);
            }
        }
    }

    std::vector<int> order(ncands);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(),
                     [&](int a, int b) { return sqnorm(a) < sqnorm(b); });
    Eigen::VectorXd sqnorm_sorted(ncands);
    Eigen::MatrixXd afixed_sorted(n, ncands);
    for (int idx = 0; idx < ncands; ++idx) {
        sqnorm_sorted(idx) = sqnorm(order[idx]);
        afixed_sorted.col(idx) = afixed.col(order[idx]);
    }
    return {afixed_sorted, sqnorm_sorted};
}

std::pair<Eigen::MatrixXd, Eigen::VectorXd> estimILS(
    const Eigen::MatrixXd& L, const Eigen::VectorXd& d,
    const Eigen::VectorXd& ahat, int ncands) {
    const Eigen::Index n = d.size();
    double Chi2 = 1e18;
    constexpr int LOOPMAX = 10000;
    int loop_count = 0;
    bool aborted = false;

    const Eigen::Index k0 = (ncands == 1 && n > 1) ? 1 : 0;

    Eigen::MatrixXd afixed = Eigen::MatrixXd::Zero(n, ncands);
    Eigen::VectorXd sqnorm = Eigen::VectorXd::Constant(ncands, 1e18);

    Eigen::VectorXd acond = Eigen::VectorXd::Zero(n);
    std::vector<int> zcond(n, 0);
    Eigen::VectorXd left = Eigen::VectorXd::Zero(n);
    std::vector<int> step(n, 0);

    acond(n - 1) = ahat(n - 1);
    zcond[n - 1] = round_to_int(acond(n - 1));
    left(n - 1) = acond(n - 1) - zcond[n - 1];
    step[n - 1] = signed_step(left(n - 1));
    if (step[n - 1] == 0) step[n - 1] = 1;

    int count = -1;
    int imax = ncands - 1;

    Eigen::MatrixXd S = Eigen::MatrixXd::Zero(n, n);
    Eigen::VectorXd dist = Eigen::VectorXd::Zero(n);
    std::vector<Eigen::Index> path(n, n - 1);

    bool endSearch = false;
    Eigen::Index k = n - 1;

    while (!endSearch) {
        double newdist = dist(k) + left(k) * left(k) / d(k);
        while (newdist < Chi2) {
            ++loop_count;
            if (loop_count > LOOPMAX) {
                aborted = true;
                endSearch = true;
                break;
            }
            if (k != 0) {
                --k;
                dist(k) = newdist;
                for (Eigen::Index j = path[k]; j > k; --j) {
                    S(j - 1, k) = S(j, k) - left(j) * L(j, k);
                }
                acond(k) = ahat(k) + S(k, k);
                zcond[k] = round_to_int(acond(k));
                left(k) = acond(k) - zcond[k];
                step[k] = signed_step(left(k));
                if (step[k] == 0) step[k] = 1;
            } else {
                if (count < ncands - 2) {
                    ++count;
                    for (Eigen::Index i = 0; i < n; ++i) afixed(i, count) = zcond[i];
                    sqnorm(count) = newdist;
                } else {
                    for (Eigen::Index i = 0; i < n; ++i) afixed(i, imax) = zcond[i];
                    sqnorm(imax) = newdist;
                    Eigen::Index max_idx = 0;
                    sqnorm.maxCoeff(&max_idx);
                    imax = static_cast<int>(max_idx);
                    Chi2 = sqnorm(imax);
                }
                k = k0;
                zcond[k] += step[k];
                left(k) = acond(k) - zcond[k];
                step[k] = -step[k] - signed_step(step[k]);
            }
            newdist = dist(k) + left(k) * left(k) / d(k);
        }

        if (aborted) break;

        const Eigen::Index ilevel = k;
        while (newdist >= Chi2) {
            ++loop_count;
            if (loop_count > LOOPMAX) {
                aborted = true;
                endSearch = true;
                break;
            }
            if (k == n - 1) {
                endSearch = true;
                break;
            }
            ++k;
            zcond[k] += step[k];
            left(k) = acond(k) - zcond[k];
            step[k] = -step[k] - signed_step(step[k]);
            newdist = dist(k) + left(k) * left(k) / d(k);
        }

        if (aborted) break;

        for (Eigen::Index j = ilevel; j < k; ++j) path[j] = k;
        for (Eigen::Index j = ilevel - 1; j >= 0; --j) {
            if (path[j] < k) {
                path[j] = k;
            } else {
                break;
            }
        }
    }

    std::vector<int> order(ncands);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(),
                     [&](int a, int b) { return sqnorm(a) < sqnorm(b); });
    Eigen::VectorXd sqnorm_sorted(ncands);
    Eigen::MatrixXd afixed_sorted(n, ncands);
    for (int idx = 0; idx < ncands; ++idx) {
        sqnorm_sorted(idx) = sqnorm(order[idx]);
        afixed_sorted.col(idx) = afixed.col(order[idx]);
    }
    return {afixed_sorted, sqnorm_sorted};
}

ParSearchResult parsearch(const Eigen::VectorXd& zhat,
                          const Eigen::MatrixXd& Qzhat,
                          const Eigen::MatrixXd& Z, const Eigen::MatrixXd& L,
                          const Eigen::VectorXd& d, double Ps, double P0,
                          int ncands, int exclmax) {
    const Eigen::Index n = Qzhat.rows();
    Eigen::Index k = 0;
    while (Ps < P0 && k < n - 1) {
        ++k;
        Ps = sr_boost(d.tail(n - k));
    }

    ParSearchResult res;
    if (k <= exclmax && Ps > P0) {
        const Eigen::Index m = n - k;
        auto [zpar, sqnorm] =
            estimILS(L.bottomRightCorner(m, m), d.tail(m), zhat.tail(m), ncands);
        res.zpar = zpar;
        res.sqnorm = sqnorm;
        res.Qzpar = Qzhat.bottomRightCorner(m, m);
        res.Zpar = Z.rightCols(m);
        res.Ps = Ps;
        res.nfix = static_cast<int>(m);

        Eigen::MatrixXd zfix(n, ncands);
        if (k > 0) {
            const Eigen::MatrixXd QP =
                Qzhat.topRightCorner(k, m) * res.Qzpar.inverse();
            for (int i = 0; i < ncands; ++i) {
                zfix.col(i).head(k) =
                    zhat.head(k) - QP * (zhat.tail(m) - zpar.col(i));
            }
        }
        zfix.bottomRows(m) = zpar;
        res.zfix = zfix;
    } else {
        res.Ps = std::numeric_limits<double>::quiet_NaN();
        res.zfix = zhat;
        res.nfix = 0;
    }
    return res;
}

MlambdaResult mlambda(const Eigen::VectorXd& ahat, const Eigen::MatrixXd& Qahat,
                      int ncands, int parmode, double P0) {
    auto [L0, d0] = ldldecom(Qahat);
    auto [L, d, Z] = reduction(std::move(L0), std::move(d0));
    const Eigen::MatrixXd iZt = Z.transpose().inverse().unaryExpr(
        [](double v) { return std::round(v); });
    const Eigen::VectorXd zhat = Z.transpose() * ahat;
    const Eigen::MatrixXd Qzhat = L.transpose() * d.asDiagonal() * L;

    double Ps = sr_boost(d);
    MlambdaResult res;

    if (parmode == 1) {
        auto [zfix, s] = estimILS(L, d, zhat, ncands);
        res.afix = iZt * zfix;
        res.sqnorm = s;
        res.nfix = static_cast<int>(zhat.size());
        res.Ps = Ps;
    } else if (parmode == 2) {
        auto par = parsearch(zhat, Qzhat, Z, L, d, Ps, P0, ncands);
        res.afix = iZt * par.zfix;
        res.sqnorm = par.sqnorm;
        res.nfix = par.nfix;
        res.Ps = par.Ps;
    } else {
        throw std::invalid_argument("unsupported parmode");
    }
    return res;
}

}  // namespace cssrlib::core
