"""
module for RTK positioning

"""

from cssrlib import _cpp
from cssrlib.engine.gnssobs import gnssobs
import numpy as np
from copy import copy, deepcopy
from cssrlib.models.ephemeris import satposs
from cssrlib.gnss import sat2prn, uGNSS, uTYP, rCST, uTideModel
from cssrlib.gnss import Nav, ReceiverState
from cssrlib.estimation.config import rtk_config


class CommonObservations(dict):
    """Raw geometry and QC for shared rover/base observations.

    rs/vs/dts/svh and their base counterparts are full receiver-row arrays
    (ECEF m, m/s, clock s, health); iu/ir select aligned common satellites.
    el is in radians, edt/edtb mark rejected bands, pos_pred is ECEF m.
    """

    __slots__ = ()

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def __setattr__(self, name, value):
        self[name] = value


class DDMeasurements(CommonObservations):
    """Compatibility result with masked rover-minus-base `obs_sd` and unused residual fields."""

    __slots__ = ()


class rtkpos(gnssobs):
    """ class for RTK processing """

    def __init__(self, nav, pos0=np.zeros(3), logfile=None, base_nav=None,
                 cfg=None):
        """ initialize variables for RTK

        Configuration comes from
        :func:`cssrlib.estimation.config.rtk_config`; pass ``cfg`` to adjust it.
        """
        super().__init__(nav=nav, pos0=pos0, logfile=logfile,
                         cfg=rtk_config(nf=nav.nf, pmode=nav.pmode)
                         if cfg is None else cfg)

        # The base gets its own per-receiver bookkeeping (edt / el /
        # gf / slip); ephemerides, corrections and configuration are
        # shared with the rover.
        self.base_rcv = ReceiverState(nf=self.nav.nf)

        if base_nav is None:
            self.base_nav = self.nav
        else:
            # Opt-in: the base runs on different navigation data. Only the
            # data and configuration are copied -- no file handles involved,
            # so none of the old detach-and-restore dance is needed.
            self.base_nav = Nav(nf=self.nav.nf)
            self.base_nav.data = deepcopy(self.nav.data)
            self.base_nav.cfg = deepcopy(self.nav.cfg)
            self.base_nav.rcv = self.base_rcv
            self._override_nav(self.base_nav, base_nav)

        if self.base_nav is not self.nav:
            self.base_nav.tidecorr = uTideModel.NONE

        self._cpp_fe = None
        self._cpp_nav_sig = None

    def _get_cpp_frontend(self):
        """Lazily initialize and sync the C++20 RTK frontend."""
        fe = self._cpp_fe
        nav = self.nav
        nav_sig = (len(nav.eph), len(nav.geph), len(nav.glo_ch))
        if fe is None:
            pos0 = np.asarray(nav.x[0:3], dtype=np.float64)
            rb = np.asarray(nav.rb, dtype=np.float64)
            fe = _cpp.CppRtkFrontend(int(nav.nf), pos0, rb)
            fe.load_nav_from_py(nav)
            self._cpp_fe = fe
            self._cpp_nav_sig = nav_sig
        elif self._cpp_nav_sig != nav_sig:
            fe.load_nav_from_py(nav)
            self._cpp_nav_sig = nav_sig
        fe.sync_config(
            float(nav.elmin),
            float(nav.cnr_min),
            float(nav.cnr_min_gpy),
            float(nav.thresslip),
            float(nav.maxtdiff),
            bool(getattr(nav, 'sat_band_plan', False)),
            np.asarray(nav.rb, dtype=np.float64),
            [int(s) for s in getattr(nav, 'excl_sat', ())],
        )
        return fe

    @staticmethod
    def _mask_rejected_bands(obs, rcv, nf):
        """Zero out L/P on bands rejected by qcedit, into fresh copies."""
        n_bands = min(nf, obs.L.shape[1])
        rejected = rcv.edt[np.asarray(obs.sat) - 1, :n_bands] > 0
        L = obs.L.copy()
        P = obs.P.copy()
        L[:, :n_bands][rejected] = 0.0
        P[:, :n_bands][rejected] = 0.0
        return L, P

    def _select_common_rows(self, obs, obsb, rs, dts, svh, rsb, dtsb, svhb):
        """Run receiver QC once and align their common satellite rows."""
        sat_r = self.qcedit(obsb, rsb, dtsb, svhb,
                            rr=self.base_nav.rb, rcv=self.base_rcv)
        sat_u = self.qcedit(obs, rs, dts, svh, rcv=self.nav.rcv)
        np.maximum(self.nav.rcv.slip, self.base_rcv.slip, out=self.nav.rcv.slip)
        sat = np.intersect1d(sat_u, sat_r, True)
        iu = np.intersect1d(obs.sat, sat, True, True)[1]
        ir = np.intersect1d(obsb.sat, sat, True, True)[1]
        return sat, iu, ir

    def _single_difference_observations(self, obs, obsb, iu, ir):
        """Build the legacy SD bundle from already selected receiver rows."""
        Lu, Pu = self._mask_rejected_bands(obs, self.nav.rcv, self.nav.nf)
        Lr, Pr = self._mask_rejected_bands(obsb, self.base_rcv, self.nav.nf)
        obs_ = copy(obs)
        obs_.sat = obs.sat[iu]
        obs_.L = self._build_frequency_diff(Lu[iu, :], Lr[ir, :])
        obs_.P = self._build_frequency_diff(Pu[iu, :], Pr[ir, :])
        for name in ('S', 'D', 'lli'):
            col = getattr(obs, name, None)
            if (isinstance(col, np.ndarray) and col.ndim == 2
                    and col.shape[0] == len(obs.sat)):
                setattr(obs_, name, col[iu, :])
        return obs_

    def single_differences(self, obs, obsb, rs, dts, svh,
                           rsb=None, dtsb=None, svhb=None):
        """Build rover-base single differences for DD-only pipelines.

        Runs quality control on both receivers, intersects the common
        satellites and differences their L / P observations. The right
        entry point when the state estimate is maintained outside cssrlib
        (e.g. in a GTSAM factor graph).

        Returns (iu, obs_), where obs_ carries rover-base differenced
        L / P at the common satellite set. Pre-computed base satellite
        states (rsb / dtsb / svhb) may be passed to skip satposs.
        """
        if rsb is None or dtsb is None or svhb is None:
            rsb, _, dtsb, svhb, _ = satposs(obsb, self.base_nav)
        _, iu, ir = self._select_common_rows(obs, obsb, rs, dts, svh, rsb, dtsb, svhb)
        return iu, self._single_difference_observations(obs, obsb, iu, ir)

    def update_ambiguities(self, obs):
        """Initialize / reset the float ambiguity states for this epoch.

        Does the per-satellite ambiguity bookkeeping (cycle-slip / outage
        resets and fresh-ambiguity initialization) without any Kalman
        time/measurement update. Intended for external solvers (e.g. GTSAM)
        that reuse cssrlib's ambiguity bookkeeping but own the state.
        """
        ns = len(obs.sat)
        sat = obs.sat
        for f in range(self.nav.nf):
            for i in range(uGNSS.MAXSAT):
                self.nav.outc[i, f] += 1
                sat_ = i + 1
                sys_i, _ = sat2prn(sat_)
                # Per band: qcedit records edt and slip per band, and a
                # satellite now survives on its good bands. Reading the whole
                # row here would let one degraded band reset the ambiguity of
                # every other band on that satellite.
                reset = (
                    self.nav.outc[i, f] > self.nav.maxout
                    or self.nav.edt[i, f] > 0
                    or self.nav.slip[i, f] > 0
                )
                if sys_i not in obs.sig:
                    continue
                j = self.IB(sat_, f, self.nav.na)
                if reset and self.nav.x[j] != 0.0:
                    self.initx(0.0, 0.0, j)
                    self.nav.outc[i, f] = 0
                    self.nav.slip[i, f] = 0

            for i in range(ns):
                sat_i = sat[i]
                if self.nav.edt[sat_i-1, f] > 0:
                    continue
                sys_i, _ = sat2prn(sat_i)
                if sys_i not in obs.sig:
                    continue
                sig = obs.sig[sys_i][uTYP.L][f]
                fi = (
                    sig.frequency(self.nav.glo_ch.get(sat_i, 0))
                    if sys_i == uGNSS.GLO else sig.frequency()
                )
                lam = rCST.CLIGHT / fi if fi > 0 else 0.0
                cp, pr = obs.L[i, f], obs.P[i, f]
                if cp == 0 or pr == 0 or lam == 0:
                    continue

                # Observed band: clear the outage counter incremented
                # above (the EKF driver does the same off vsat).
                self.nav.outc[sat_i-1, f] = 0

                j = self.IB(sat_i, f, self.nav.na)
                if self.nav.x[j] == 0.0:
                    self.initx(cp - pr/lam, self.nav.sig_n0**2, j)

        # Slip flags consumed: clear so the next qcedit starts clean.
        self.nav.slip[:] = 0

    def prepare_common_observations(self, obs, obsb, pos_pred=None, *,
                                    rs=None, vs=None, dts=None, svh=None,
                                    rsb=None, vsb=None, dtsb=None, svhb=None):
        """Select common rover/base observations without computing differences.

        Returns satellite states, aligned row indices, elevations, and per-band
        QC masks. Raw observations are unchanged. The caller owns the
        measurement model. Optional rover/base satellite states skip satposs.
        The masks edt/edtb are aligned with common rows (True means rejected).
        """
        if len(obs.sat) == 0 or obsb is None or len(obsb.sat) == 0:
            return None
        pos_arr = np.asarray(self.nav.x[:3] if pos_pred is None else pos_pred,
                             dtype=np.float64)
        self.nav.x[:3] = pos_arr
        if self.base_nav is not self.nav or any(
                x is not None for x in (rs, vs, dts, svh, rsb, vsb, dtsb, svhb)):
            rs, vs, dts, svh, nsat, pos_arr = self._prepare_sat_states(
                obs, pos_pred=pos_arr, rs=rs, vs=vs, dts=dts, svh=svh)
            self.nav.nsat[0:2] = [len(obs.sat), nsat]
            if nsat < 4:
                return None
            if rsb is None or dtsb is None or svhb is None:
                rsb, vsb, dtsb, svhb, _ = satposs(obsb, self.base_nav)
            sat, iu, ir = self._select_common_rows(obs, obsb, rs, dts, svh,
                                                 rsb, dtsb, svhb)
            self.nav.nsat[2] = len(sat)
            if len(sat) < 4:
                return None
            self.nav.sat = sat
            return CommonObservations(
                rs=rs, vs=vs, dts=dts, svh=svh, rsb=rsb, vsb=vsb,
                dtsb=dtsb, svhb=svhb, iu=iu, ir=ir, sat=sat,
                el=self.nav.el[sat-1].copy(),
                edt=self.nav.rcv.edt[sat-1, :self.nav.nf] > 0,
                edtb=self.base_rcv.edt[sat-1, :self.nav.nf] > 0,
                pos_pred=pos_arr)

        out = self._get_cpp_frontend().prepare_common(obs, obsb, pos_arr)
        if out is None:
            return None
        sat, iu, ir = self._record_common_frontend(out)
        return CommonObservations(
            rs=out['rs'], vs=out['vs'], dts=out['dts'], svh=out['svh'],
            rsb=out['rsb'], vsb=out['vsb'], dtsb=out['dtsb'], svhb=out['svhb'],
            iu=iu, ir=ir, sat=sat, el=out['el'],
            edt=np.asarray(out['edt'], dtype=bool),
            edtb=np.asarray(out['edtb'], dtype=bool), pos_pred=pos_arr)

    def _record_common_frontend(self, out):
        """Synchronize receiver bookkeeping shared by both frontend APIs."""
        sat = np.asarray(out['sat'], dtype=np.int32)
        iu = np.asarray(out['iu'], dtype=np.int64)
        ir = np.asarray(out['ir'], dtype=np.int64)
        self.nav.nsat[:] = out['nsat']
        self.nav.sat = sat
        self.nav.slip[:] = out['slip']
        self.nav.rcv.edt[:] = out['rcv_edt']
        self.base_rcv.edt[:] = out['base_edt']
        self.nav.el[:] = out['rcv_el']
        for k, v in out['glo_ch'].items():
            self.nav.glo_ch[int(k)] = int(v)
        return sat, iu, ir

    def prepare_double_difference_measurements(
        self, obs, obsb, pos_pred=None, cs=None, orb=None, bsx=None,
        rs=None, vs=None, dts=None, svh=None,
        rsb=None, vsb=None, dtsb=None, svhb=None,
        dd_only=True, compute_zdres=False,
    ):
        """Compatibility adapter; new consumers should use prepare_common_observations.

        The legacy correction and residual flags are accepted but ignored.
        """
        common = self.prepare_common_observations(
            obs, obsb, pos_pred, rs=rs, vs=vs, dts=dts, svh=svh,
            rsb=rsb, vsb=vsb, dtsb=dtsb, svhb=svhb)
        if common is None:
            return None
        return DDMeasurements(
            common, obs_sd=self._single_difference_observations(obs, obsb,
                                                               common.iu, common.ir),
            y=None, e=None, yu=None, eu=None, elu=None)

    def _override_nav(self, target, source):
        for attr in (
            'eph',
            'geph',
            'seph',
            'peph',
            'ion',
            'ion_gim',
            'ion_region',
            'excl_sat',
            'leaps',
            'glo_ch',
        ):
            if hasattr(source, attr):
                setattr(target, attr, deepcopy(getattr(source, attr)))

        for attr in (
            'cnr_min',
            'cnr_min_gpy',
            'thresslip',
            'elmin',
            'armode',
            'pmode',
            'ephopt',
        ):
            if hasattr(source, attr):
                setattr(target, attr, getattr(source, attr))

    def _build_frequency_diff(self, rover, base):
        """Rover-minus-base per band, band n against band n.

        Differenced per band, so each column names one frequency. A band
        contributes only where both receivers observed it; anything else
        stays zero, which is how the consumers spell "absent".
        """
        nf = self.nav.nf
        result = np.zeros((rover.shape[0], nf))

        cols = min(nf, rover.shape[1], base.shape[1])
        if cols <= 0:
            return result

        r = rover[:, :cols]
        b = base[:, :cols]
        both = (r != 0.0) & (b != 0.0)
        result[:, :cols] = np.where(both, r - b, 0.0)
        return result
