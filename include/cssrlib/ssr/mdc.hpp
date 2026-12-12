#pragma once

#include "cssrlib/ssr/base.hpp"

#include <map>

namespace cssrlib::ssr {

struct areaInfo {
    int sid = 0;
    double latr = 0.0;
    double lonr = 0.0;
    double lats = 0.0;
    double lons = 0.0;
    double rng = 0.0;

    areaInfo() = default;
    areaInfo(int sid_in, double latr_in, double lonr_in, double p1 = 0.0,
             double p2 = 0.0)
        : sid(sid_in), latr(latr_in), lonr(lonr_in) {
        if (sid == 0) {
            lats = p1;
            lons = p2;
        } else {
            rng = p1;
        }
    }
};

class cssr_mdc : public cssr {
public:
    std::map<int, std::map<int, areaInfo>> pnt;
    int area = -1;
    int reg = -1;
    int alrt = 0;
    std::map<int, int> narea_t = {{1, 8}, {2, 16}, {3, 5}, {4, 1}, {5, 8}};

    explicit cssr_mdc(const std::string& foutname = "");

    int get_inet(int reg_in, int area_in) const;
    int find_grid_index(const Eigen::Vector3d& pos) override;
    std::pair<double, double> get_dpos(
        const Eigen::Vector3d& pos) const override;
    Eigen::VectorXd get_stec(double dlat = 0.0,
                             double dlon = 0.0) const override;
    int decode_mdc_stec_area(std::span<const std::uint8_t> buf, int i = 0);
    int decode_mdc_stec_corr(std::span<const std::uint8_t> buf, int i = 0);
    int decode_cssr(std::span<const std::uint8_t> msg, int i = 0) override;
};

}  // namespace cssrlib::ssr
