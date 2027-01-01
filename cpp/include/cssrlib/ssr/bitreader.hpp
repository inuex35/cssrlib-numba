#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace cssrlib::ssr {

inline std::uint64_t getbitu(std::span<const std::uint8_t> buf, std::size_t pos,
                             int len) {
    if (len <= 0) return 0;
    if (len > 64) throw std::out_of_range("getbitu len > 64");
    const std::size_t total_bits = buf.size() * 8;
    if (pos + static_cast<std::size_t>(len) > total_bits) {
        throw std::out_of_range("getbitu out of range");
    }
    std::uint64_t bits = 0;
    for (int i = 0; i < len; ++i) {
        const std::size_t p = pos + static_cast<std::size_t>(i);
        bits = (bits << 1) | ((buf[p >> 3] >> (7 - (p & 7))) & 1U);
    }
    return bits;
}

inline std::int64_t getbits(std::span<const std::uint8_t> buf, std::size_t pos,
                            int len) {
    if (len <= 0) return 0;
    const std::uint64_t u = getbitu(buf, pos, len);
    if (len < 64 && (u & (1ULL << (len - 1)))) {
        return static_cast<std::int64_t>(u | (~0ULL << len));
    }
    return static_cast<std::int64_t>(u);
}

inline void setbitu(std::vector<std::uint8_t>& buf, std::size_t pos, int len,
                    std::uint64_t val) {
    for (int i = 0; i < len; ++i) {
        const std::size_t p = pos + static_cast<std::size_t>(i);
        if ((p >> 3) >= buf.size()) return;
        const std::uint8_t bit =
            static_cast<std::uint8_t>((val >> (len - 1 - i)) & 1ULL);
        if (bit) {
            buf[p >> 3] |= static_cast<std::uint8_t>(1U << (7 - (p & 7)));
        } else {
            buf[p >> 3] &= static_cast<std::uint8_t>(~(1U << (7 - (p & 7))));
        }
    }
}

}  // namespace cssrlib::ssr
