#pragma once

#include "cssrlib/ssr/base.hpp"

#include <utility>

namespace cssrlib::ssr {

class cssr_bds : public cssr {
public:
    int iodp = -1;
    int iodp_p = -1;
    int tod = 0;

    explicit cssr_bds(const std::string& foutname = "");

    domain::rSigRnx ssig2rsig(domain::uGNSS sys, domain::uTYP utyp,
                              int ssig) const override;
    double sval(std::int64_t u, int n, double scl) const override;
    static std::pair<domain::uGNSS, int> slot2prn(int slot);
    std::pair<CssrHead, int> decode_head(std::span<const std::uint8_t> msg,
                                         int i, int st = -1) override;
    void add_gnss(std::uint64_t mask, int blen, sGNSS gnss);
    int decode_cssr_mask(std::span<const std::uint8_t> msg, int i) override;
    int decode_cssr_orb_sat(std::span<const std::uint8_t> msg, int i,
                            int inet_in);
    int decode_cssr_orb(std::span<const std::uint8_t> msg, int i,
                        int inet_in = 0) override;
    int decode_cssr_cbias(std::span<const std::uint8_t> msg, int i,
                          int inet_in = 0) override;
    int decode_cssr_clk_sat(std::span<const std::uint8_t> msg, int i,
                            int inet_in, int sat);
    int decode_cssr_clk(std::span<const std::uint8_t> msg, int i,
                        int inet_in = 0) override;
    int decode_cssr_ura(std::span<const std::uint8_t> msg, int i) override;
    int decode_cssr_comb1(std::span<const std::uint8_t> msg, int i,
                          int inet_in = 0);
    int decode_cssr_comb2(std::span<const std::uint8_t> msg, int i,
                          int inet_in = 0);
    int decode_cssr(std::span<const std::uint8_t> msg, int i = 0) override;
};

}  // namespace cssrlib::ssr
