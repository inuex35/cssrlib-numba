#pragma once

namespace cssrlib::core {

enum class sCSSRTYPE : int {
    QZS_CLAS = 0,
    QZS_MADOCA = 1,
    GAL_HAS_SIS = 2,
    GAL_HAS_IDD = 3,
    BDS_PPP = 4,
    IGS_SSR = 5,
    RTCM3_SSR = 6,
    PVS_PPP = 7,
    SBAS_L1 = 8,
    SBAS_L5 = 9,
    DGPS = 10,
    STDPOS = 11,
};

enum class sCType : int {
    MASK = 0,
    ORBIT = 1,
    CLOCK = 2,
    CBIAS = 3,
    PBIAS = 4,
    STEC = 5,
    TROP = 6,
    URA = 7,
    AUTH = 8,
    HCLOCK = 9,
    VTEC = 10,
    MAX = 11,
};

}  // namespace cssrlib::core
