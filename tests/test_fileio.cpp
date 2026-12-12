#include "test_harness.hpp"

#include "cssrlib/fileio/reader.hpp"
#include "cssrlib/fileio/sync.hpp"
#include "cssrlib/models/ephemeris.hpp"

#include <string>

using namespace cssrlib::domain;
using namespace cssrlib::fileio;
using namespace cssrlib::models;

TEST(rinex_decode_nav_305_and_400) {
    rnxdec dec;
    Nav nav;

    EXPECT_EQ(dec.decode_nav(std::string(CSSRLIB_DATA_DIR) + "/SEPT078M.21P", nav), 0);
    EXPECT_TRUE(!nav.data.eph.empty());

    Nav nav_bds;
    EXPECT_EQ(dec.decode_nav(std::string(CSSRLIB_TEST_DATA_DIR) + "/beidou305.rnx", nav_bds), 0);
    EXPECT_TRUE(!nav_bds.data.eph.empty());

    Nav nav_glo;
    EXPECT_EQ(dec.decode_nav(std::string(CSSRLIB_TEST_DATA_DIR) + "/glonass305.rnx", nav_glo), 0);
    EXPECT_TRUE(!nav_glo.data.geph.empty());

    Nav nav_sbs;
    EXPECT_EQ(dec.decode_nav(std::string(CSSRLIB_TEST_DATA_DIR) + "/sbas305.rnx", nav_sbs), 0);
    EXPECT_TRUE(!nav_sbs.data.seph.empty());

    Nav nav_400;
    EXPECT_EQ(dec.decode_nav(std::string(CSSRLIB_TEST_DATA_DIR) + "/rinex400.rnx", nav_400), 0);
    EXPECT_TRUE(!nav_400.data.eph.empty() || !nav_400.data.geph.empty());
}

TEST(rinex_decode_obs_and_sync) {
    rnxdec dec, decb;
    EXPECT_EQ(dec.decode_obsh(std::string(CSSRLIB_DATA_DIR) + "/SEPT078M1.21O"), 0);
    EXPECT_EQ(decb.decode_obsh(std::string(CSSRLIB_DATA_DIR) + "/3034078M1.21O"), 0);

    auto [sigs, sigsb] = dec.autoSignals(decb, 2);
    EXPECT_TRUE(!sigs.empty());
    EXPECT_EQ(sigs.size(), sigsb.size());

    auto [obs, obsb] = sync_obs(dec, decb);
    EXPECT_FALSE(obs_is_eof(obs));
    EXPECT_FALSE(obs_is_eof(obsb));
    EXPECT_TRUE(!obs.sat.empty());
    EXPECT_TRUE(!obsb.sat.empty());
    EXPECT_NEAR(timediff(obs.t, obsb.t), 0.0, 0.1);

    // Verify satposs works end-to-end on real decoded obs + nav
    Nav nav;
    rnxdec ndec;
    EXPECT_EQ(ndec.decode_nav(std::string(CSSRLIB_DATA_DIR) + "/SEPT078M.21P", nav), 0);
    const auto sp = satposs(obs, nav);
    EXPECT_TRUE(sp.nsat >= 4);
}

CSSRLIB_TEST_MAIN()
