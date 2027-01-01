"""Receiver QC and geometry are independent of forming single differences."""

import numpy as np

from cssrlib.test.golden_harness import setup


def test_common_observations_matches_legacy_frontend():
    dec, decb, legacy = setup()
    _, _, common = setup()
    for _ in range(5):
        obs, obsb = dec.decode_obs(), decb.decode_obs()
        before = tuple(a.copy() for a in (obs.P, obs.L, obsb.P, obsb.L))
        dd = legacy.prepare_double_difference_measurements(obs, obsb)
        raw = common.prepare_common_observations(obs, obsb)
        assert dd is not None and raw is not None
        assert 'obs_sd' not in raw
        for key in ('rs', 'vs', 'dts', 'svh', 'rsb', 'vsb', 'dtsb', 'svhb',
                    'sat', 'iu', 'ir', 'el', 'edt', 'edtb', 'pos_pred'):
            np.testing.assert_array_equal(raw[key], dd[key])
        for a, saved in zip((obs.P, obs.L, obsb.P, obsb.L), before):
            np.testing.assert_array_equal(a, saved)
        np.testing.assert_array_equal(common.nav.slip, legacy.nav.slip)
        np.testing.assert_array_equal(common.nav.rcv.edt, legacy.nav.rcv.edt)
        np.testing.assert_array_equal(common.base_rcv.edt, legacy.base_rcv.edt)


def test_compatibility_adapter_matches_native_dd():
    dec, decb, legacy = setup()
    _, _, native = setup()
    for _ in range(5):
        obs, obsb = dec.decode_obs(), decb.decode_obs()
        direct = native._get_cpp_frontend().prepare_dd(obs, obsb, native.nav.x[:3])
        dd = legacy.prepare_double_difference_measurements(obs, obsb)
        assert dd is not None and direct is not None
        for name in ("P", "L", "S", "D", "lli"):
            expected = direct["obs_sd_" + name]
            if name in ("P", "L") or expected.size:
                np.testing.assert_array_equal(getattr(dd.obs_sd, name), expected)


def test_precomputed_states_share_common_preparation():
    from cssrlib.models.ephemeris import satposs

    dec, decb, legacy = setup()
    _, _, common = setup()
    obs, obsb = dec.decode_obs(), decb.decode_obs()
    rs, vs, dts, svh, _ = satposs(obs, legacy.nav)
    rsb, vsb, dtsb, svhb, _ = satposs(obsb, legacy.base_nav)
    states = dict(rs=rs, vs=vs, dts=dts, svh=svh,
                  rsb=rsb, vsb=vsb, dtsb=dtsb, svhb=svhb)
    dd = legacy.prepare_double_difference_measurements(obs, obsb, **states)
    raw = common.prepare_common_observations(obs, obsb, **states)
    assert dd is not None and raw is not None
    for key in raw:
        np.testing.assert_array_equal(dd[key], raw[key])
