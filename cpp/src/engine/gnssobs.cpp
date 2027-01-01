#include "cssrlib/engine/gnssobs.hpp"
#include "cssrlib/estimation/config.hpp"

namespace cssrlib::engine {

using namespace domain;
using namespace estimation;

gnssobs::gnssobs(Nav& nav_in, const Eigen::Vector3d& pos0,
                 const std::string& logfile, std::optional<ProcConfig> cfg)
    : nav(nav_in) {
    if (!cfg.has_value()) {
        cfg = base_config(nav.cfg.nf, nav.cfg.pmode);
    }
    apply_config(*cfg);

    layout = StateLayout(nav.cfg.pmode, nav.cfg.nf,
                         nav.cfg.trop_opt == 1 ? 1 : 0,
                         nav.cfg.iono_opt == 1 ? MAXSAT : 0);
    layout.apply_to(nav);

    nav.flt.x = Eigen::VectorXd::Zero(nav.flt.nx);
    nav.flt.P = Eigen::MatrixXd::Zero(nav.flt.nx, nav.flt.nx);
    nav.flt.xa = Eigen::VectorXd::Zero(nav.flt.na);
    nav.flt.Pa = Eigen::MatrixXd::Zero(nav.flt.na, nav.flt.na);

    nav.rcv.resize_nf(nav.cfg.nf);
    nav.rcv.phw = Eigen::VectorXd::Zero(MAXSAT);
    nav.rcv.el = Eigen::VectorXd::Zero(MAXSAT);

    nav.flt.x.head<3>() = pos0;
    if (nav.cfg.pmode >= 1) {
        nav.flt.x.segment<3>(3).setZero();
    }

    for (int k = 0; k < 3; ++k) nav.flt.P(k, k) = nav.cfg.sig_p0 * nav.cfg.sig_p0;
    if (nav.cfg.pmode >= 1) {
        for (int k = 3; k < 6; ++k) {
            nav.flt.P(k, k) = nav.cfg.sig_v0 * nav.cfg.sig_v0;
        }
    }
    if (layout.ntrop > 0) {
        nav.flt.P(layout.npos, layout.npos) = nav.cfg.sig_ztd0 * nav.cfg.sig_ztd0;
    }

    q = Eigen::VectorXd::Zero(nav.flt.nq);
    for (int k = 0; k < 3; ++k) q(k) = nav.cfg.sig_qp * nav.cfg.sig_qp;
    if (layout.pmode >= 1) {
        for (int k = 3; k < 6; ++k) q(k) = nav.cfg.sig_qv * nav.cfg.sig_qv;
    }
    if (layout.ntrop > 0) {
        q(layout.npos) = nav.cfg.sig_qztd * nav.cfg.sig_qztd;
    }
    if (layout.niono > 0) {
        const int i0 = layout.npos + layout.ntrop;
        for (int k = 0; k < layout.niono; ++k) {
            q(i0 + k) = nav.cfg.sig_qion * nav.cfg.sig_qion;
        }
    }

    if (logfile.empty()) {
        nav.cfg.monlevel = 0;
    } else {
        fout.open(logfile);
    }
}

void gnssobs::apply_config(const ProcConfig& cfg) {
    // Preserve caller-set rb and excl_sat when merging config.
    const Eigen::Vector3d saved_rb = nav.cfg.rb;
    const auto saved_excl = nav.cfg.excl_sat;
    nav.cfg = cfg;
    if (saved_rb.norm() > 0.0 && cfg.rb.norm() == 0.0) {
        nav.cfg.rb = saved_rb;
    }
    if (!saved_excl.empty() && cfg.excl_sat.empty()) {
        nav.cfg.excl_sat = saved_excl;
    }
}

int gnssobs::nsig_sys(const Obs& obs, uGNSS sys) {
    auto it = obs.sig.find(sys);
    if (it == obs.sig.end()) return 0;
    auto itL = it->second.find(uTYP::L);
    if (itL == it->second.end()) return 0;
    return static_cast<int>(itL->second.size());
}

}  // namespace cssrlib::engine
