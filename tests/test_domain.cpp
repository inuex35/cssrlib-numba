#include "test_harness.hpp"

#include "cssrlib/domain/coords.hpp"
#include "cssrlib/domain/enums.hpp"
#include "cssrlib/domain/sat.hpp"
#include "cssrlib/domain/signal.hpp"
#include "cssrlib/domain/structs.hpp"
#include "cssrlib/domain/timescale.hpp"

using namespace cssrlib::domain;

TEST(timescale_roundtrip) {
    const gtime_t t = epoch2time(std::array<int, 6>{2021, 3, 19, 12, 0, 0});
    const auto [w, tow] = time2gpst(t);
    const gtime_t t2 = gpst2time(w, tow);
    EXPECT_NEAR(timediff(t, t2), 0.0, 1e-9);

    const gtime_t tu = gpst2utc(t);
    EXPECT_NEAR(timediff(t, tu), 18.0, 1e-9);
    const gtime_t tg = utc2gpst(tu);
    EXPECT_NEAR(timediff(t, tg), 0.0, 1e-9);

    EXPECT_EQ(time2str(t), "2021-03-19 12:00:00");
    EXPECT_NEAR(time2doy(t), 78.5, 1e-6);

    const auto parsed = str2time("2021 03 19 12 00 00.000", 0, 23);
    EXPECT_TRUE(parsed.has_value());
    EXPECT_NEAR(timediff(*parsed, t), 0.0, 1e-9);
}

TEST(sat_numbering_roundtrip) {
    for (int sat = 1; sat <= MAXSAT; ++sat) {
        const auto [sys, prn] = sat2prn(sat);
        EXPECT_TRUE(sys != uGNSS::NONE);
        EXPECT_EQ(prn2sat(sys, prn), sat);
        const std::string id = sat2id(sat);
        EXPECT_EQ(id2sat(id), sat);
    }
    EXPECT_EQ(sat2id(prn2sat(uGNSS::GPS, 1)), "G01");
    EXPECT_EQ(sat2id(prn2sat(uGNSS::QZS, 193)), "J01");
    EXPECT_EQ(id2sat("E05"), prn2sat(uGNSS::GAL, 5));
}

TEST(signal_parsing_and_frequency) {
    const rSigRnx s("GC1W");
    EXPECT_TRUE(s.sys == uGNSS::GPS);
    EXPECT_TRUE(s.typ == uTYP::C);
    EXPECT_TRUE(s.sig == uSIG::L1W);
    EXPECT_TRUE(s.isGPS_PY());
    EXPECT_EQ(s.repr(), "GC1W");
    EXPECT_NEAR(*s.frequency(), cssrlib::core::FREQ_G1, 1.0);
    EXPECT_NEAR(*s.wavelength(), cssrlib::core::CLIGHT / cssrlib::core::FREQ_G1, 1e-12);

    const rSigRnx r("RL1C");
    EXPECT_FALSE(r.frequency().has_value());
    EXPECT_NEAR(*r.frequency(3), cssrlib::core::FREQ_R1 + 3 * cssrlib::core::FREQ_R1k, 1.0);

    EXPECT_THROW(rSigRnx("GC1Q"), std::invalid_argument);
}

TEST(coords_pos2ecef_roundtrip) {
    const Eigen::Vector3d llh(35.6812 * cssrlib::core::D2R,
                              139.7671 * cssrlib::core::D2R, 42.5);
    const Eigen::Vector3d ecef = pos2ecef(llh);
    const Eigen::Vector3d llh2 = ecef2pos(ecef);
    EXPECT_NEAR(llh2[0], llh[0], 1e-10);
    EXPECT_NEAR(llh2[1], llh[1], 1e-10);
    EXPECT_NEAR(llh2[2], llh[2], 1e-4);
}

TEST(structs_nav_defaults) {
    Nav nav(2);
    EXPECT_EQ(nav.cfg.nf, 2);
    EXPECT_EQ(nav.rcv.fix.rows(), MAXSAT);
    EXPECT_EQ(nav.rcv.fix.cols(), 2);
}

CSSRLIB_TEST_MAIN()
