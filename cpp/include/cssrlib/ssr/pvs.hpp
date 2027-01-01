#pragma once

#include "cssrlib/ssr/base.hpp"

namespace cssrlib::ssr {

class cssr_pvs : public cssr {
public:
    explicit cssr_pvs(const std::string& foutname = "");

    static int slot2sat(int slot);
    static domain::gtime_t adjust_time_week(const domain::gtime_t& t,
                                            const domain::gtime_t& t0);
    void check_validity(const domain::gtime_t& t) override;
    int decode_cssr_orb(std::span<const std::uint8_t> msg, int i,
                        int inet_in = 0) override;
    int decode_cssr(std::span<const std::uint8_t> msg, int i = 0) override;
};

}  // namespace cssrlib::ssr
