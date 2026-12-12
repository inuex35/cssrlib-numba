#include "test_harness.hpp"

#include "cssrlib/domain/sat.hpp"
#include "cssrlib/ssr/base.hpp"
#include "cssrlib/ssr/bds.hpp"
#include "cssrlib/ssr/bitreader.hpp"
#include "cssrlib/ssr/has.hpp"
#include "cssrlib/ssr/mdc.hpp"
#include "cssrlib/ssr/pvs.hpp"

using namespace cssrlib::domain;
using namespace cssrlib::ssr;

TEST(bitreader_roundtrip) {
    std::vector<std::uint8_t> buf(16, 0);
    setbitu(buf, 3, 12, 4073U);
    setbitu(buf, 15, 4, 1U);
    EXPECT_EQ(getbitu(buf, 3, 12), 4073U);
    EXPECT_EQ(getbitu(buf, 15, 4), 1U);

    // Negative signed value (-5 in 8 bits = 0xFB)
    setbitu(buf, 24, 8, 0xFBU);
    EXPECT_EQ(getbits(buf, 24, 8), -5);
}

TEST(ssr_decoders_basic) {
    cssr cs;
    EXPECT_EQ(cs.ssig2rsig(uGNSS::GPS, uTYP::L, 0).repr(), "GL1C");
    EXPECT_TRUE(std::isnan(cs.sval(-16384, 15, 0.0016)));
    EXPECT_NEAR(cs.sval(100, 15, 0.0016), 0.16, 1e-12);
    EXPECT_NEAR(cssr::quality_idx(7, 7), 5.4665, 1e-9);

    cssr_has has;
    EXPECT_TRUE(std::isnan(has.sval(4095, 13, 0.0025)));

    cssr_bds bds;
    const auto [sys, prn] = cssr_bds::slot2prn(64);
    EXPECT_TRUE(sys == uGNSS::GPS);
    EXPECT_EQ(prn, 1);

    cssr_pvs pvs;
    EXPECT_EQ(cssr_pvs::slot2sat(1), prn2sat(uGNSS::GPS, 1));

    cssr_mdc mdc;
    EXPECT_EQ(mdc.get_inet(1, 0), 0);
    EXPECT_EQ(mdc.get_inet(2, 0), 8);
}

CSSRLIB_TEST_MAIN()
