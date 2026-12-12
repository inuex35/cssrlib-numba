# CSSRlib (C++20)

Pure C++20 port of `cssrlib-numba` (`gtsam-gnss-frontend`), preserving the 7-layer architecture:

1. `core` — GNSS constants, SSR enums, WGS84 geometry, Niell/Saastamoinen troposphere, Keplerian broadcast orbit, MLAMBDA ambiguity resolution
2. `domain` — GNSS enums, timescales (`gtime_t`), satellite numbering, RINEX signal codes (`rSigRnx`), coordinate wrappers, `Obs`/`Eph`/`Geph`/`Seph`/`Nav`
3. `models` — Celestial/Earth frames (`eci2ecef`, `sunmoonpos`), tides/windup/Shapiro, ANTEX PCO/PCV, Bias-SINEX, GLONASS RK4, broadcast & precise ephemeris (`satposs`)
4. `fileio` — RINEX 3.0x/4.0x obs & nav decoders (`rnxdec`), rover/base synchronization (`sync_obs`, `sync_obs_hold`, `auto_detect_signals`)
5. `ssr` — Zero-dependency bit reader + Compact SSR (CLAS), MADOCA-PPP, Galileo HAS (+ GF(256) CNAV RS decoder), BeiDou PPP-B2b, SouthPAN PVS
6. `estimation` — Processing configs, `StateLayout`, quality control (`qcedit`), observation model (`zdres`, `sdres`), LAMBDA / RTKLIB AR, EKF
7. `engine` — `gnssobs`, `rtkpos` (`prepare_double_difference_measurements`), `ppprtkpos` (`prepare_ppp_measurements`)

## Dependencies

- C++20 compiler (`g++` or `clang++`)
- CMake >= 3.20
- Eigen3 >= 3.4

## Build & Test

```bash
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

## Example

```bash
./build/rtk_dd_example data
```
