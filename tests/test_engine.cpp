#include "test_harness.hpp"

#include "cssrlib/engine/gnssobs.hpp"
#include "cssrlib/engine/ppprtk.hpp"
#include "cssrlib/engine/rtk.hpp"
#include "cssrlib/estimation/config.hpp"
#include "cssrlib/estimation/layout.hpp"
#include "cssrlib/fileio/reader.hpp"
#include "cssrlib/fileio/sync.hpp"

#include <string>

using namespace cssrlib::domain;
using namespace cssrlib::engine;
using namespace cssrlib::estimation;
using namespace cssrlib::fileio;

TEST(state_layout_all_combinations) {
    // Regression test: tropo=1, iono=0 must not produce negative index
    StateLayout lay(1, 2, 1, 0);
    EXPECT_EQ(lay.npos, 6);
    EXPECT_EQ(lay.na, 7);
    EXPECT_EQ(lay.tropo(), 6);
    EXPECT_EQ(lay.ambiguity(1, 0), 7);
    EXPECT_EQ(lay.ambiguity(1, 1), 7 + MAXSAT);
}

TEST(rtk_prepare_dd_measurements_real_data) {
    rnxdec dec, decb, ndec;
    EXPECT_EQ(dec.decode_obsh(std::string(CSSRLIB_DATA_DIR) + "/SEPT078M1.21O"), 0);
    EXPECT_EQ(decb.decode_obsh(std::string(CSSRLIB_DATA_DIR) + "/3034078M1.21O"), 0);
    dec.autoSignals(decb, 2);

    Nav nav(2);
    EXPECT_EQ(ndec.decode_nav(std::string(CSSRLIB_DATA_DIR) + "/SEPT078M.21P", nav), 0);
    nav.cfg.rb = decb.pos;

    rtkpos rtk(nav, dec.pos);
    int epochs_ok = 0;
    for (int k = 0; k < 5; ++k) {
        auto [obs, obsb] = sync_obs(dec, decb);
        if (obs_is_eof(obs) || obs_is_eof(obsb)) break;
        auto dd = rtk.prepare_double_difference_measurements(obs, obsb);
        if (dd.has_value()) {
            EXPECT_TRUE(dd->sat.size() >= 4);
            EXPECT_EQ(dd->obs_sd.L.rows(), static_cast<Eigen::Index>(dd->sat.size()));
            rtk.update_ambiguities(dd->obs_sd);
            ++epochs_ok;
        }
    }
    EXPECT_TRUE(epochs_ok >= 3);
}

TEST(ppprtk_prepare_measurements_real_data) {
    rnxdec dec, ndec;
    EXPECT_EQ(dec.decode_obsh(std::string(CSSRLIB_DATA_DIR) + "/SEPT078M1.21O"), 0);
    dec.autoSignals(2);

    Nav nav(2);
    EXPECT_EQ(ndec.decode_nav(std::string(CSSRLIB_DATA_DIR) + "/SEPT078M.21P", nav), 0);
    auto cfg = ppprtk_config(2, 1);
    cfg.trop_opt = 0;
    cfg.iono_opt = 0;
    cfg.ephopt = 0;
    ppprtkpos ppp(nav, dec.pos, "", cfg);

    Obs obs = dec.decode_obs();
    EXPECT_FALSE(obs_is_eof(obs));
    auto res = ppp.prepare_ppp_measurements(obs);
    EXPECT_TRUE(res.has_value());
    EXPECT_TRUE(res->sat.size() >= 4);
    EXPECT_EQ(res->y.cols(), 4);
}

CSSRLIB_TEST_MAIN()
