#include "cssrlib/engine/rtk.hpp"
#include "cssrlib/fileio/reader.hpp"
#include "cssrlib/fileio/sync.hpp"

#include <iostream>
#include <string>

int main(int argc, char** argv) {
    const std::string data_dir = (argc > 1) ? argv[1] : "data";

    cssrlib::fileio::rnxdec dec, decb, ndec;
    if (dec.decode_obsh(data_dir + "/SEPT078M1.21O") != 0 ||
        decb.decode_obsh(data_dir + "/3034078M1.21O") != 0) {
        std::cerr << "Failed to open RINEX observation files in " << data_dir << "\n";
        return 1;
    }
    dec.autoSignals(decb, 2);

    cssrlib::domain::Nav nav(2);
    if (ndec.decode_nav(data_dir + "/SEPT078M.21P", nav) != 0) {
        std::cerr << "Failed to open RINEX navigation file in " << data_dir << "\n";
        return 1;
    }
    nav.cfg.rb = decb.pos;

    cssrlib::engine::rtkpos rtk(nav, dec.pos);
    int count = 0;
    for (int k = 0; k < 10; ++k) {
        auto [obs, obsb] = cssrlib::fileio::sync_obs(dec, decb);
        if (cssrlib::fileio::obs_is_eof(obs) || cssrlib::fileio::obs_is_eof(obsb)) {
            break;
        }
        auto dd = rtk.prepare_double_difference_measurements(obs, obsb);
        if (!dd) continue;
        rtk.update_ambiguities(dd->obs_sd);
        std::cout << cssrlib::domain::time2str(obs.t)
                  << " common_sats=" << dd->sat.size() << "\n";
        ++count;
    }
    std::cout << "Processed " << count << " DD-RTK epochs.\n";
    return 0;
}
