#include "cssrlib/ssr/has.hpp"
#include "cssrlib/ssr/bitreader.hpp"

#include <algorithm>
#include <fstream>
#include <limits>
#include <sstream>

namespace cssrlib::ssr {

using namespace core;
using namespace domain;

namespace {

// GF(256) arithmetic with primitive polynomial x^8 + x^4 + x^3 + x^2 + 1 (0x11d)
std::uint8_t gf_mul(std::uint8_t a, std::uint8_t b) {
    std::uint8_t p = 0;
    for (int i = 0; i < 8; ++i) {
        if (b & 1) p ^= a;
        const bool hi = (a & 0x80) != 0;
        a = static_cast<std::uint8_t>(a << 1);
        if (hi) a ^= 0x1d;
        b >>= 1;
    }
    return p;
}

std::uint8_t gf_pow(std::uint8_t a, int e) {
    std::uint8_t r = 1;
    while (e > 0) {
        if (e & 1) r = gf_mul(r, a);
        a = gf_mul(a, a);
        e >>= 1;
    }
    return r;
}

std::uint8_t gf_inv(std::uint8_t a) { return gf_pow(a, 254); }

std::vector<std::uint8_t> hex_to_bytes(const std::string& hex) {
    std::vector<std::uint8_t> out;
    out.reserve(hex.size() / 2);
    for (std::size_t i = 0; i + 1 < hex.size(); i += 2) {
        out.push_back(static_cast<std::uint8_t>(
            std::stoul(hex.substr(i, 2), nullptr, 16)));
    }
    return out;
}

}  // namespace

cssr_has::cssr_has(const std::string& foutname) : cssr(foutname) {
    MAXNET = 1;
    cssrmode = sCSSRTYPE::GAL_HAS_SIS;
    dorb_scl = {0.0025, 0.0080, 0.0080};
    dclk_scl = 0.0025;
    dorb_blen = {13, 12, 12};
    dclk_blen = 13;
    cb_blen = 11;
    cb_scl = 0.02;
    pb_blen = 11;
    pb_scl = 0.01;
}

double cssr_has::sval(std::int64_t u, int n, double scl) const {
    const std::int64_t invalid = -(1LL << (n - 1));
    const std::int64_t dnu = (1LL << (n - 1)) - 1;
    if (u == invalid || u == dnu) return std::numeric_limits<double>::quiet_NaN();
    return static_cast<double>(u) * scl;
}

std::pair<CssrHead, int> cssr_has::decode_head(std::span<const std::uint8_t> msg,
                                               int i, int st) {
    int ui = 0;
    if (st != static_cast<int>(sCSSR::MASK)) {
        ui = static_cast<int>(getbitu(msg, static_cast<std::size_t>(i), 4));
        i += 4;
    }
    if (tow0 >= 0) {
        tow = static_cast<double>(tow0 + toh);
        if (week >= 0) time = gpst2time(week, tow);
    }
    return {CssrHead{ui, 0, iodssr}, i};
}

int cssr_has::decode_cssr_clk_sub(std::span<const std::uint8_t> msg, int i) {
    auto [head, i1] = decode_head(msg, i);
    i = i1;
    flg_net = false;
    if (iodssr != head.iodssr) return -1;

    const int nclk_sub = static_cast<int>(getbitu(msg, static_cast<std::size_t>(i), 4));
    i += 4;
    for (int j = 0; j < nclk_sub; ++j) {
        const auto gnss = static_cast<sGNSS>(getbitu(msg, static_cast<std::size_t>(i), 4));
        const int dcm_v = static_cast<int>(getbitu(msg, static_cast<std::size_t>(i + 4), 2));
        i += 6;
        std::vector<int> idx_s;
        for (std::size_t k = 0; k < gnss_n.size(); ++k) {
            if (gnss_n[k] == gnss) idx_s.push_back(sat_n[k]);
        }
        const int ng = nsat_g[static_cast<std::size_t>(gnss)];
        const std::uint64_t mask_s = getbitu(msg, static_cast<std::size_t>(i), ng);
        i += ng;
        auto [idx, nclk] = decode_mask(mask_s, ng, 0);
        for (int k = 0; k < nclk; ++k) {
            const auto dc = getbits(msg, static_cast<std::size_t>(i), dclk_blen);
            i += dclk_blen;
            const int pos_idx = idx[static_cast<std::size_t>(k)];
            if (pos_idx >= 0 && static_cast<std::size_t>(pos_idx) < idx_s.size()) {
                lc[0].dclk[idx_s[static_cast<std::size_t>(pos_idx)]] =
                    sval(dc, dclk_blen, dclk_scl) * (dcm_v + 1);
            }
        }
    }
    return i;
}

int cssr_has::decode_cssr(std::span<const std::uint8_t> msg, int i) {
    if (msgtype != 1 && msgtype != 4073) return -1;
    if (static_cast<std::size_t>(i + 32) > msg.size() * 8) return -1;
    toh = static_cast<int>(getbitu(msg, static_cast<std::size_t>(i), 12));
    const int flags = static_cast<int>(getbitu(msg, static_cast<std::size_t>(i + 12), 6));
    const int mid = static_cast<int>(getbitu(msg, static_cast<std::size_t>(i + 22), 5));
    iodssr = static_cast<int>(getbitu(msg, static_cast<std::size_t>(i + 27), 5));
    i += 32;
    if (toh >= 3600) return -1;

    if ((flags >> 5) & 1) {
        mask_id = mid;
        subtype = static_cast<int>(sCSSR::MASK);
        i = decode_cssr_mask(msg, i);
    }
    if ((flags >> 4) & 1) {
        subtype = static_cast<int>(sCSSR::ORBIT);
        i = decode_cssr_orb(msg, i);
    }
    if ((flags >> 3) & 1) {
        mask_id_clk = mid;
        subtype = static_cast<int>(sCSSR::CLOCK);
        i = decode_cssr_clk(msg, i);
    }
    if ((flags >> 2) & 1) {
        i = decode_cssr_clk_sub(msg, i);
    }
    if ((flags >> 1) & 1) {
        subtype = static_cast<int>(sCSSR::CBIAS);
        i = decode_cssr_cbias(msg, i);
    }
    if ((flags >> 0) & 1) {
        subtype = static_cast<int>(sCSSR::PBIAS);
        i = decode_cssr_pbias(msg, i);
    }
    return i;
}

void cnav_msg::load_gmat(const std::string& file_gm) {
    gMat.clear();
    std::ifstream in(file_gm);
    std::string line;
    while (std::getline(in, line)) {
        std::vector<std::uint8_t> row;
        std::istringstream iss(line);
        std::string tok;
        while (std::getline(iss, tok, ',')) {
            if (!tok.empty()) row.push_back(static_cast<std::uint8_t>(std::stoi(tok)));
        }
        if (!row.empty()) gMat.push_back(std::move(row));
    }
}

std::vector<std::uint8_t> cnav_msg::decode_has_page(
    const std::vector<int>& idx, int ms) const {
    const int k = static_cast<int>(idx.size());
    if (k < ms || gMat.empty()) return {};

    // Build augmented matrix [D | W] over GF(256), D is k x k, W is k x 53
    std::vector<std::vector<std::uint8_t>> A(
        static_cast<std::size_t>(k), std::vector<std::uint8_t>(static_cast<std::size_t>(k), 0));
    std::vector<std::vector<std::uint8_t>> B(
        static_cast<std::size_t>(k), std::vector<std::uint8_t>(53, 0));

    for (int r = 0; r < k; ++r) {
        const int row_i = idx[static_cast<std::size_t>(r)];
        for (int c = 0; c < k; ++c) {
            A[static_cast<std::size_t>(r)][static_cast<std::size_t>(c)] =
                gMat[static_cast<std::size_t>(row_i)][static_cast<std::size_t>(c)];
        }
        for (int c = 0; c < 53; ++c) {
            B[static_cast<std::size_t>(r)][static_cast<std::size_t>(c)] =
                has_pages[static_cast<std::size_t>(row_i)][static_cast<std::size_t>(c)];
        }
    }

    // Gauss-Jordan elimination in GF(256)
    for (int col = 0; col < k; ++col) {
        int piv = col;
        while (piv < k && A[static_cast<std::size_t>(piv)][static_cast<std::size_t>(col)] == 0) {
            ++piv;
        }
        if (piv == k) return {};
        if (piv != col) {
            std::swap(A[static_cast<std::size_t>(piv)], A[static_cast<std::size_t>(col)]);
            std::swap(B[static_cast<std::size_t>(piv)], B[static_cast<std::size_t>(col)]);
        }
        const std::uint8_t inv_p =
            gf_inv(A[static_cast<std::size_t>(col)][static_cast<std::size_t>(col)]);
        for (int c = 0; c < k; ++c) {
            A[static_cast<std::size_t>(col)][static_cast<std::size_t>(c)] =
                gf_mul(A[static_cast<std::size_t>(col)][static_cast<std::size_t>(c)], inv_p);
        }
        for (int c = 0; c < 53; ++c) {
            B[static_cast<std::size_t>(col)][static_cast<std::size_t>(c)] =
                gf_mul(B[static_cast<std::size_t>(col)][static_cast<std::size_t>(c)], inv_p);
        }
        for (int r = 0; r < k; ++r) {
            if (r == col) continue;
            const std::uint8_t f = A[static_cast<std::size_t>(r)][static_cast<std::size_t>(col)];
            if (f == 0) continue;
            for (int c = 0; c < k; ++c) {
                A[static_cast<std::size_t>(r)][static_cast<std::size_t>(c)] ^=
                    gf_mul(f, A[static_cast<std::size_t>(col)][static_cast<std::size_t>(c)]);
            }
            for (int c = 0; c < 53; ++c) {
                B[static_cast<std::size_t>(r)][static_cast<std::size_t>(c)] ^=
                    gf_mul(f, B[static_cast<std::size_t>(col)][static_cast<std::size_t>(c)]);
            }
        }
    }

    std::vector<std::uint8_t> out;
    out.reserve(static_cast<std::size_t>(k) * 53);
    for (int r = 0; r < k; ++r) {
        out.insert(out.end(), B[static_cast<std::size_t>(r)].begin(),
                   B[static_cast<std::size_t>(r)].end());
    }
    return out;
}

std::vector<std::uint8_t> cnav_msg::decode_cnav(
    double, const std::vector<std::string>& nav_hex_list) {
    for (const auto& hex : nav_hex_list) {
        const auto buf = hex_to_bytes(hex);
        if (buf.size() * 8 < 14 + 24 + 53 * 8) continue;
        std::size_t i = 14;
        if (getbitu(buf, i, 24) == 0xaf3bc3U) continue;
        const int hass = static_cast<int>(getbitu(buf, i, 2));
        i += 4;
        if (hass >= 2) continue;
        const int mt = static_cast<int>(getbitu(buf, i, 2));
        const int mid = static_cast<int>(getbitu(buf, i + 2, 5));
        const int ms = static_cast<int>(getbitu(buf, i + 7, 5)) + 1;
        const int pid = static_cast<int>(getbitu(buf, i + 12, 8));
        i += 20;
        msgtype = mt;

        if (mid_ == -1 &&
            std::find(mid_decoded.begin(), mid_decoded.end(), mid) ==
                mid_decoded.end()) {
            mid_ = mid;
            ms_ = ms;
        }
        if (mid == mid_ && pid >= 1 && pid <= 255 &&
            std::find(rec.begin(), rec.end(), pid - 1) == rec.end()) {
            rec.push_back(pid - 1);
            for (int b = 0; b < 53; ++b) {
                has_pages[static_cast<std::size_t>(pid - 1)][static_cast<std::size_t>(b)] =
                    static_cast<std::uint8_t>(getbitu(buf, i + static_cast<std::size_t>(b) * 8, 8));
            }
        }
    }

    if (ms_ > 0 && static_cast<int>(rec.size()) >= ms_) {
        auto HASmsg = decode_has_page(rec, ms_);
        rec.clear();
        mid_decoded.push_back(mid_);
        mid_ = -1;
        if (mid_decoded.size() > 10) mid_decoded.erase(mid_decoded.begin());
        return HASmsg;
    }
    ++icnt;
    if (icnt > 2 * ms_ && mid_ != -1) {
        icnt = 0;
        rec.clear();
        mid_ = -1;
    }
    return {};
}

}  // namespace cssrlib::ssr
