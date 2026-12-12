#include "test_harness.hpp"

#include "cssrlib/core/constants.hpp"
#include "cssrlib/domain/coords.hpp"
#include "cssrlib/domain/sat.hpp"
#include "cssrlib/models/antenna.hpp"
#include "cssrlib/models/bias.hpp"
#include "cssrlib/models/ephemeris.hpp"
#include "cssrlib/models/frames.hpp"
#include "cssrlib/models/glonass.hpp"
#include "cssrlib/models/tides.hpp"

#include <string>

using namespace cssrlib::core;
using namespace cssrlib::domain;
using namespace cssrlib::models;

TEST(frames_sunmoon_and_tides) {
    const gtime_t tgps = epoch2time(std::array<int, 6>{2021, 3, 19, 0, 0, 0});
    const gtime_t tutc = gpst2utc(tgps);
    const auto [rsun, rmoon, gmst] = sunmoonpos(tutc);
    EXPECT_NEAR(rsun.norm(), AU, 0.05 * AU);
    EXPECT_NEAR(rmoon.norm(), 384400e3, 40000e3);
    EXPECT_TRUE(std::isfinite(gmst));

    const Eigen::Vector3d pos(0.61678759, 2.43512138, 64.94054687);
    const Eigen::Vector3d dr = tidedisp(tutc, pos);
    EXPECT_TRUE(dr.norm() > 0.0 && dr.norm() < 1.0);
}

TEST(tides_shapiro_and_windup) {
    const gtime_t t = epoch2time(std::array<int, 6>{2021, 3, 19, 0, 0, 0});
    const Eigen::Vector3d rs(-15000000.0, 15000000.0, 15000000.0);
    const Eigen::Vector3d vs(1500.0, 1500.0, -1500.0);
    const Eigen::Vector3d rr(-3957199.2, 3310199.7, 3737711.6);
    const double s = shapiro(rs, rr);
    EXPECT_TRUE(s > 0.01 && s < 0.05);
    const double phw = windupcorr(t, rs, vs, rr, 0.0, false);
    EXPECT_TRUE(std::abs(phw) <= 0.5);
}

TEST(glonass_propagation) {
    const Eigen::Vector3d pos(15000000.0, -12000000.0, 16000000.0);
    const Eigen::Vector3d vel(-1200.0, 2000.0, 1800.0);
    const Eigen::Vector3d acc(1e-6, -1e-6, 0.0);
    const auto [p1, v1, clk] = propagate_glonass(30.0, pos, vel, acc, 1e-4, 1e-11, 1.0);
    EXPECT_TRUE((p1 - pos).norm() > 50000.0);
    EXPECT_TRUE(std::isfinite(v1.norm()));
    EXPECT_NEAR(clk, -1e-4 + 30.0 * 1e-11, 1e-15);
}

TEST(antenna_read_test_atx) {
    atxdec atx;
    atx.readpcv(std::string(CSSRLIB_DATA_DIR) + "/test.atx");
    EXPECT_TRUE(!atx.pcvs.empty());
    EXPECT_TRUE(!atx.pcvr.empty());
    const gtime_t t = epoch2time(std::array<int, 6>{2021, 3, 19, 0, 0, 0});
    const int g01 = prn2sat(uGNSS::GPS, 1);
    const pcv_t* pcv = searchpcv(atx.pcvs, g01, t);
    EXPECT_TRUE(pcv != nullptr);
}

CSSRLIB_TEST_MAIN()
