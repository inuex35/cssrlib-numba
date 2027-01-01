#pragma once

#include "cssrlib/ssr/base.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace cssrlib::ssr {

class cssr_has : public cssr {
public:
    int toh = 0;

    explicit cssr_has(const std::string& foutname = "");

    double sval(std::int64_t u, int n, double scl) const override;
    std::pair<CssrHead, int> decode_head(std::span<const std::uint8_t> msg,
                                         int i, int st = -1) override;
    int decode_cssr_clk_sub(std::span<const std::uint8_t> msg, int i = 0);
    int decode_cssr(std::span<const std::uint8_t> msg, int i = 0) override;
};

class cnav_msg {
public:
    std::vector<int> mid_decoded;
    int mid_ = -1;
    int ms_ = -1;
    std::vector<int> rec;
    std::array<std::array<std::uint8_t, 53>, 255> has_pages{};
    std::vector<std::vector<std::uint8_t>> gMat;
    int icnt = 0;
    int msgtype = -1;
    int monlevel = 0;

    void load_gmat(const std::string& file_gm);
    std::vector<std::uint8_t> decode_has_page(
        const std::vector<int>& idx, int ms) const;
    std::vector<std::uint8_t> decode_cnav(
        double tow, const std::vector<std::string>& nav_hex_list);
};

}  // namespace cssrlib::ssr
