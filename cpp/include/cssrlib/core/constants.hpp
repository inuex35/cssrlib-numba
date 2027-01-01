#pragma once

namespace cssrlib::core {

inline constexpr double CLIGHT = 299792458.0;
inline constexpr double MU_GPS = 3.9860050e14;
inline constexpr double MU_GLO = 3.9860044e14;
inline constexpr double MU_GAL = 3.986004418e14;
inline constexpr double MU_BDS = 3.986004418e14;
inline constexpr double J2_GLO = 1.0826257e-3;
inline constexpr double GME = 3.986004415e14;
inline constexpr double GMS = 1.327124e20;
inline constexpr double GMM = 4.902801e12;
inline constexpr double OMGE = 7.2921151467e-5;
inline constexpr double OMGE_GLO = 7.292115e-5;
inline constexpr double OMGE_GAL = 7.2921151467e-5;
inline constexpr double OMGE_BDS = 7.2921150e-5;
inline constexpr double RE_WGS84 = 6378137.0;
inline constexpr double FE_WGS84 = 1.0 / 298.257223563;
inline constexpr double RE_GLO = 6378136.0;
inline constexpr double AU = 149597870691.0;
inline constexpr double D2R = 0.017453292519943295;
inline constexpr double R2D = 57.29577951308232;
inline constexpr double AS2R = D2R / 3600.0;
inline constexpr double DAY_SEC = 86400.0;
inline constexpr double WEEK_SEC = 604800.0;
inline constexpr double HALFWEEK_SEC = 302400.0;
inline constexpr double CENTURY_SEC = DAY_SEC * 36525.0;

inline constexpr double PI = 3.1415926535898;
inline constexpr double HALFPI = 1.5707963267949;

inline constexpr double FREQ_G1 = 1575.42e6;
inline constexpr double FREQ_G2 = 1227.60e6;
inline constexpr double FREQ_G5 = 1176.45e6;

inline constexpr double FREQ_R1 = 1602.000e6;
inline constexpr double FREQ_R1k = 562.500e3;
inline constexpr double FREQ_R2 = 1246.000e6;
inline constexpr double FREQ_R2k = 437.500e3;
inline constexpr double FREQ_R1a = 1600.995e6;
inline constexpr double FREQ_R2a = 1248.065e6;
inline constexpr double FREQ_R3 = 1202.025e6;

inline constexpr double FREQ_E1 = 1575.42e6;
inline constexpr double FREQ_E5a = 1176.450e6;
inline constexpr double FREQ_E5b = 1207.140e6;
inline constexpr double FREQ_E5 = 1191.795e6;
inline constexpr double FREQ_E6 = 1278.750e6;

inline constexpr double FREQ_C1 = 1575.42e6;
inline constexpr double FREQ_C12 = 1561.098e6;
inline constexpr double FREQ_C2a = 1176.450e6;
inline constexpr double FREQ_C2b = 1207.140e6;
inline constexpr double FREQ_C2 = 1191.795e6;
inline constexpr double FREQ_C3 = 1268.520e6;

inline constexpr double FREQ_J1 = 1575.42e6;
inline constexpr double FREQ_J2 = 1227.60e6;
inline constexpr double FREQ_J5 = 1176.45e6;
inline constexpr double FREQ_J6 = 1278.750e6;

inline constexpr double FREQ_S1 = 1575.42e6;
inline constexpr double FREQ_S5 = 1176.45e6;

inline constexpr double FREQ_I1 = 1575.42e6;
inline constexpr double FREQ_I5 = 1191.795e6;
inline constexpr double FREQ_IS = 2492.028e6;

inline constexpr double COS_5 = 0.9961946980917456;
inline constexpr double SIN_5 = -0.0871557427476582;

inline constexpr double P2_5 = 0.03125;
inline constexpr double P2_6 = 0.015625;
inline constexpr double P2_8 = 0.00390625;
inline constexpr double P2_9 = 0.001953125;
inline constexpr double P2_10 = 9.765625e-04;
inline constexpr double P2_11 = 4.8828125e-04;
inline constexpr double P2_12 = 2.44140625e-04;
inline constexpr double P2_13 = 1.220703125e-04;
inline constexpr double P2_14 = 6.103515625e-05;
inline constexpr double P2_15 = 3.0517578125e-05;
inline constexpr double P2_16 = 1.52587890625e-05;
inline constexpr double P2_17 = 7.62939453125e-06;
inline constexpr double P2_19 = 1.9073486328125e-06;
inline constexpr double P2_20 = 9.5367431640625e-07;
inline constexpr double P2_21 = 4.76837158203125e-07;
inline constexpr double P2_24 = 5.960464477539063e-08;
inline constexpr double P2_26 = 1.490116119384766e-08;
inline constexpr double P2_27 = 7.450580596923828e-09;
inline constexpr double P2_28 = 3.725290298461914e-09;
inline constexpr double P2_29 = 1.862645149230957e-09;
inline constexpr double P2_30 = 9.313225746154785e-10;
inline constexpr double P2_31 = 4.656612873077393e-10;
inline constexpr double P2_32 = 2.328306436538696e-10;
inline constexpr double P2_33 = 1.164153218269348e-10;
inline constexpr double P2_34 = 5.82076609134674e-11;
inline constexpr double P2_35 = 2.91038304567337e-11;
inline constexpr double P2_37 = 7.275957614183426e-12;
inline constexpr double P2_38 = 3.637978807091713e-12;
inline constexpr double P2_39 = 1.818989403545856e-12;
inline constexpr double P2_40 = 9.09494701772928e-13;
inline constexpr double P2_41 = 4.547473508864641e-13;
inline constexpr double P2_43 = 1.13686837721616e-13;
inline constexpr double P2_44 = 5.684341886080802e-14;
inline constexpr double P2_46 = 1.4210854715202e-14;
inline constexpr double P2_48 = 3.552713678800501e-15;
inline constexpr double P2_49 = 1.776356839400251e-15;
inline constexpr double P2_50 = 8.881784197001252e-16;
inline constexpr double P2_51 = 4.440892098500626e-16;
inline constexpr double P2_55 = 2.775557561562891e-17;
inline constexpr double P2_57 = 6.938893903907228e-18;
inline constexpr double P2_59 = 1.73472347597681e-18;
inline constexpr double P2_60 = 8.673617379884035e-19;
inline constexpr double P2_66 = 1.35525271560688e-20;
inline constexpr double P2_68 = 3.388131789017201e-21;
inline constexpr double SC2RAD = 3.1415926535898;

}  // namespace cssrlib::core
