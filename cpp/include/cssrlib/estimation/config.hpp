#pragma once

#include "cssrlib/core/constants.hpp"
#include "cssrlib/domain/enums.hpp"
#include "cssrlib/domain/structs.hpp"

#include <cmath>

namespace cssrlib::estimation {

inline domain::ProcConfig base_config(int nf = 2, int pmode = 1) {
    domain::ProcConfig cfg(nf);
    cfg.pmode = pmode;
    cfg.ephopt = 2;
    cfg.trpModel = domain::uTropoModel::SAAST;
    cfg.ionoModel = domain::uIonoModel::KLOBUCHAR;
    cfg.csmooth = false;
    cfg.tidecorr = domain::uTideModel::IERS2010;
    cfg.thresar = 3.0;
    cfg.armode = 0;
    cfg.elmaskar = 20.0 * core::D2R;
    cfg.elmin = 15.0 * core::D2R;
    cfg.parmode = 2;
    cfg.par_P0 = 0.995;
    if (pmode == 0) {
        cfg.sig_qp = 100.0;
        cfg.sig_qv = 0.0;
    } else {
        cfg.sig_qp = 0.01;
        cfg.sig_qv = 1.0;
    }
    return cfg;
}

inline domain::ProcConfig ppp_config(int nf = 2, int pmode = 1) {
    auto cfg = base_config(nf, pmode);
    cfg.trop_opt = 1;
    cfg.iono_opt = 1;
    cfg.phw_opt = 1;
    return cfg;
}

inline domain::ProcConfig ppprtk_config(int nf = 2, int pmode = 1) {
    auto cfg = base_config(nf, pmode);
    cfg.trop_opt = 2;
    cfg.iono_opt = 2;
    cfg.phw_opt = 2;
    cfg.eratio = Eigen::VectorXd::Constant(nf, 50.0);
    const double s2 = std::sqrt(2.0);
    cfg.err = {0.0, 0.01 / s2, 0.005 / s2};
    cfg.thresar = 2.0;
    cfg.armode = 3;
    return cfg;
}

inline domain::ProcConfig rtk_config(int nf = 2, int pmode = 1) {
    auto cfg = base_config(nf, pmode);
    cfg.trop_opt = 0;
    cfg.iono_opt = 0;
    cfg.phw_opt = 0;
    cfg.eratio = Eigen::VectorXd::Constant(nf, 50.0);
    const double s2 = std::sqrt(2.0);
    cfg.err = {0.0, 0.01 / s2, 0.005 / s2};
    cfg.thresar = 2.0;
    cfg.armode = 1;
    cfg.tidecorr = domain::uTideModel::NONE;
    cfg.maxtdiff = 30.0;
    cfg.rtklib_mode = false;
    cfg.arfilter = true;
    cfg.minfixsats = 4;
    return cfg;
}

}  // namespace cssrlib::estimation
