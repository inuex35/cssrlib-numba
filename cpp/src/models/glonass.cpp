#include "cssrlib/models/glonass.hpp"
#include "cssrlib/core/constants.hpp"

#include <cmath>

namespace cssrlib::models {

namespace {

using Vec6 = Eigen::Matrix<double, 6, 1>;

Vec6 rk4_derivative(const Vec6& state, const Eigen::Vector3d& acc) {
    Vec6 deriv = Vec6::Zero();
    const double r2 =
        state[0] * state[0] + state[1] * state[1] + state[2] * state[2];
    if (r2 <= 0.0) return deriv;

    const double r = std::sqrt(r2);
    const double r3 = r2 * r;
    const double omg2 = core::OMGE_GLO * core::OMGE_GLO;
    const double a =
        1.5 * core::J2_GLO * core::MU_GLO * core::RE_GLO * core::RE_GLO /
        (r2 * r3);
    const double b = 5.0 * state[2] * state[2] / r2;
    const double c = -core::MU_GLO / r3 - a * (1.0 - b);

    deriv.head<3>() = state.tail<3>();
    deriv[3] = (c + omg2) * state[0] + 2.0 * core::OMGE_GLO * state[4] + acc[0];
    deriv[4] = (c + omg2) * state[1] - 2.0 * core::OMGE_GLO * state[3] + acc[1];
    deriv[5] = (c - 2.0 * a) * state[2] + acc[2];
    return deriv;
}

void rk4_step(double dt, Vec6& state, const Eigen::Vector3d& acc) {
    const Vec6 k1 = rk4_derivative(state, acc);
    const Vec6 k2 = rk4_derivative(state + 0.5 * dt * k1, acc);
    const Vec6 k3 = rk4_derivative(state + 0.5 * dt * k2, acc);
    const Vec6 k4 = rk4_derivative(state + dt * k3, acc);
    state += (k1 + 2.0 * k2 + 2.0 * k3 + k4) * (dt / 6.0);
}

}  // namespace

std::tuple<Eigen::Vector3d, Eigen::Vector3d, double> propagate_glonass(
    double dt, const Eigen::Vector3d& pos, const Eigen::Vector3d& vel,
    const Eigen::Vector3d& acc, double taun, double gamn, double step) {
    Vec6 state;
    state.head<3>() = pos;
    state.tail<3>() = vel;

    double t_left = dt;
    double direction = (t_left < 0.0) ? -step : step;
    while (std::abs(t_left) > 1e-9) {
        if (std::abs(t_left) < step) direction = t_left;
        rk4_step(direction, state, acc);
        t_left -= direction;
    }
    const double clk = -taun + gamn * dt;
    return {state.head<3>(), state.tail<3>(), clk};
}

}  // namespace cssrlib::models
