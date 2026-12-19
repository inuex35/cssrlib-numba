#pragma once

#include "cssrlib/core/constants.hpp"

#include <array>
#include <cstdint>

namespace cssrlib::domain {

inline constexpr std::array<int, 6> gpst0 = {1980, 1, 6, 0, 0, 0};
inline constexpr std::array<int, 6> gst0 = {1999, 8, 22, 0, 0, 0};
inline constexpr std::array<int, 6> bdt0 = {2006, 1, 1, 0, 0, 0};

enum class uGNSS : int {
    NONE = -1,
    GPS = 0,
    GAL = 1,
    QZS = 2,
    BDS = 3,
    GLO = 4,
    SBS = 5,
    IRN = 6,
    GNSSMAX = 7,
};

inline constexpr int GPSMAX = 32;
inline constexpr int GALMAX = 36;
inline constexpr int QZSMAX = 17;
inline constexpr int BDSMAX = 63;
inline constexpr int GLOMAX = 32;
inline constexpr int SBSMAX = 39;
inline constexpr int IRNMAX = 14;

inline constexpr int GPSMIN = 0;
inline constexpr int GALMIN = GPSMIN + GPSMAX;
inline constexpr int QZSMIN = GALMIN + GALMAX;
inline constexpr int BDSMIN = QZSMIN + QZSMAX;
inline constexpr int GLOMIN = BDSMIN + BDSMAX;
inline constexpr int SBSMIN = GLOMIN + GLOMAX;
inline constexpr int IRNMIN = SBSMIN + SBSMAX;
inline constexpr int MAXSAT =
    GPSMAX + GALMAX + QZSMAX + BDSMAX + GLOMAX + SBSMAX + IRNMAX;

enum class uTYP : int {
    NONE = -1,
    C = 1,
    L = 2,
    D = 3,
    S = 4,
};

enum class uSIG : int {
    NONE = -1,

    L1 = 100, L1A = 101, L1B = 102, L1C = 103, L1D = 104, L1E = 105,
    L1L = 112, L1M = 113, L1N = 114, L1P = 116, L1S = 119, L1W = 123,
    L1X = 124, L1Y = 125, L1Z = 126,

    L2 = 200, L2C = 203, L2D = 204, L2I = 209, L2L = 212, L2M = 213,
    L2N = 214, L2P = 216, L2Q = 217, L2S = 219, L2W = 223, L2X = 224,
    L2Y = 225,

    L3 = 300, L3I = 309, L3Q = 317, L3X = 324,

    L4 = 400, L4A = 401, L4B = 402, L4X = 424,

    L5 = 500, L5A = 501, L5B = 502, L5C = 503, L5D = 504, L5I = 509,
    L5P = 516, L5Q = 517, L5X = 524, L5Z = 526,

    L6 = 600, L6A = 601, L6B = 602, L6C = 603, L6D = 604, L6E = 605,
    L6I = 609, L6L = 612, L6P = 616, L6Q = 617, L6S = 619, L6X = 624,
    L6Z = 626,

    L7 = 700, L7D = 704, L7I = 709, L7P = 716, L7Q = 717, L7X = 724,
    L7Z = 726,

    L8 = 800, L8D = 804, L8I = 809, L8P = 816, L8Q = 817, L8X = 824,

    L9 = 900, L9A = 901, L9B = 902, L9C = 903, L9X = 924,
};

enum class uTropoModel : int {
    NONE = -1,
    SAAST = 0,
    HOPF = 1,
};

enum class uIonoModel : int {
    NONE = -1,
    KLOBUCHAR = 0,
    NEQUICK_G = 1,
    GIM = 2,
    SBAS = 3,
};

enum class uTideModel : int {
    NONE = -1,
    SIMPLE = 0,
    IERS2010 = 1,
};

}  // namespace cssrlib::domain
