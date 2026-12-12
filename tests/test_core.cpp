#include "test_harness.hpp"

#include "cssrlib/core/atmosphere.hpp"
#include "cssrlib/core/constants.hpp"
#include "cssrlib/core/geometry.hpp"
#include "cssrlib/core/mlambda.hpp"
#include "cssrlib/core/orbit.hpp"
#include "cssrlib/core/ssr_types.hpp"

using namespace cssrlib::core;

TEST(geometry_ecef2llh_and_enu) {
    // Tokyo area roughly
    const Eigen::Vector3d ecef(-3957199.2, 3310199.7, 3737711.6);
    const Eigen::Vector3d llh = ecef2llh(ecef);
    EXPECT_NEAR(llh[0] * R2D, 36.1036, 1e-2);
    EXPECT_NEAR(llh[1] * R2D, 140.0878, 1e-2);

    const Eigen::Matrix3d E = xyz2enu_matrix(llh);
    const Eigen::Matrix3d Et = enu2xyz_matrix(llh);
    EXPECT_NEAR((E * Et - Eigen::Matrix3d::Identity()).norm(), 0.0, 1e-12);

    const Eigen::Vector3d rs(-15000000.0, 15000000.0, 15000000.0);
    const auto [rng, los] = geodist(rs, ecef);
    EXPECT_TRUE(rng > 1e7);
    EXPECT_NEAR(los.norm(), 1.0, 1e-12);

    const auto [az, el] = satazel(llh, los);
    EXPECT_TRUE(el > 0.0 && el <= HALFPI);
    EXPECT_TRUE(std::abs(az) <= PI + 1e-9);
}

TEST(atmosphere_saast_and_niell) {
    const Eigen::Vector3d llh(35.0 * D2R, 139.0 * D2R, 100.0);
    const auto [hs, wet, z] = tropmodel_saast(llh, 45.0 * D2R, 0.7);
    EXPECT_NEAR(hs, 2.28, 0.05);
    EXPECT_TRUE(wet > 0.05 && wet < 0.3);
    EXPECT_NEAR(z, 45.0 * D2R, 1e-9);

    const auto [mfh, mfw] = tropmapf_niell(100.0, llh, 30.0 * D2R);
    EXPECT_NEAR(mfh, 2.0, 0.05);
    EXPECT_NEAR(mfw, 2.0, 0.05);
}

TEST(orbit_broadcast_kepler) {
    const double A = 26560000.0;
    const double n = std::sqrt(MU_GPS / (A * A * A));
    const auto res = broadcast_orbit(
        100.0, 100.0, n, 0.0, A, 0.0, 0.5, 0.01, 1.0,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        0.96, 0.0, 0.2, -8e-9, OMGE, 1000.0, false,
        std::sqrt(MU_GPS * A), 1e-4, 1e-11, 0.0, true);
    EXPECT_NEAR(res.rs.norm(), A, A * 0.02);
    const double h = 1e-3;
    const auto res_p = broadcast_orbit(
        100.0 + h, 100.0 + h, n, 0.0, A, 0.0, 0.5 + n * h, 0.01, 1.0,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        0.96, 0.0, 0.2, -8e-9, OMGE, 1000.0, false,
        std::sqrt(MU_GPS * A), 1e-4, 1e-11, 0.0, false);
    const auto res_m = broadcast_orbit(
        100.0 - h, 100.0 - h, n, 0.0, A, 0.0, 0.5 - n * h, 0.01, 1.0,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        0.96, 0.0, 0.2, -8e-9, OMGE, 1000.0, false,
        std::sqrt(MU_GPS * A), 1e-4, 1e-11, 0.0, false);
    const Eigen::Vector3d vs_fd = (res_p.rs - res_m.rs) / (2.0 * h);
    EXPECT_NEAR((res.vs - vs_fd).norm(), 0.0, 1e-4);
    EXPECT_TRUE(std::isfinite(res.dts));
}

TEST(mlambda_3d_and_non_pd) {
    Eigen::Matrix3d Q;
    Q << 6.2900, 5.9780, 0.5440,
        5.9780, 6.2920, 2.3400,
        0.5440, 2.3400, 6.2880;
    Eigen::Vector3d ah(5.45, 3.10, 2.97);

    const auto res = mlambda(ah, Q, 2, 1);
    EXPECT_EQ(res.nfix, 3);
    EXPECT_EQ(res.afix.rows(), 3);
    EXPECT_EQ(res.afix.cols(), 2);
    EXPECT_NEAR(res.afix(0, 0), 5.0, 1e-9);
    EXPECT_NEAR(res.afix(1, 0), 3.0, 1e-9);
    EXPECT_NEAR(res.afix(2, 0), 4.0, 1e-9);
    EXPECT_TRUE(res.sqnorm(0) < res.sqnorm(1));

    // Non-PD matrix should throw LambdaError
    Eigen::Matrix2d badQ;
    badQ << 1.0, 2.0, 2.0, 1.0;
    EXPECT_THROW(ldldecom(badQ), LambdaError);
}

CSSRLIB_TEST_MAIN()
