"""Tests for hod_type="independent" (independent central/satellite occupations, #51)."""
import numpy as np
import pytest

from dark_emulator import model_hod

CPARAM = np.array([0.02225, 0.1198, 0.6844, 3.094, 0.9645, -1.])
REDSHIFT = 1.0
RP = np.logspace(-1, 1.9, 20)

COMMON = {'hod_type': 'independent', 'poff': 0.0, 'Roff': 0.0, 'sat_dist_type': 'emulator',
          'A_s': 0.6, 'logM1': 13.46, 'alpha': 0.98, 'logMcut': 12.4, 'logMmax': 14.5}
CENTRAL = {
    'asymsigmoid': {'cen_model': 'asymsigmoid', 'f_max': 0.36, 'logMmin': 12.07, 'a': 0.027, 'b': 1e-8},
    'hmq': {'cen_model': 'hmq', 'p_max': 0.5, 'sigma_M': 0.05, 'logMc': 12.2, 'gamma': 3.0},
}
STANDARD = {'logMmin': 13.13, 'sigma_sq': 0.22, 'logM1': 14.21, 'alpha': 1.13,
            'kappa': 1.25, 'poff': 0.2, 'Roff': 0.1, 'sat_dist_type': 'emulator',
            'alpha_inc': 0.44, 'logM_inc': 13.57}


def gparam(central, **kwargs):
    """Independent-HOD parameters with the central parameters of CENTRAL[central], updated by kwargs."""
    return {**COMMON, **CENTRAL[central], **kwargs}


@pytest.fixture(scope="module")
def hod():
    hod = model_hod.darkemu_x_hod()
    hod.set_cosmology(CPARAM)
    return hod


@pytest.mark.parametrize("cen_model", ["asymsigmoid", "hmq"])
@pytest.mark.parametrize("sat_model", ["zheng_cutoff", "zheng2005"])
def test_outputs_are_finite(hod, cen_model, sat_model):
    hod.set_galaxy(gparam(cen_model, sat_model=sat_model))
    ng = hod.get_ng(REDSHIFT)
    ng_cen = hod.get_ng_cen(REDSHIFT)
    assert np.isfinite(ng) and ng > 0
    assert 0 < ng_cen < ng
    assert np.all(np.isfinite(hod.get_wp(RP, REDSHIFT)))
    assert np.all(np.isfinite(hod.get_wp(RP, REDSHIFT, pimax=100.)))
    assert np.all(np.isfinite(hod.get_ds(RP, REDSHIFT)))
    assert np.all(np.isfinite(hod.Ncen)) and np.all(np.isfinite(hod.Nsat))


@pytest.mark.parametrize("cen_model", ["asymsigmoid", "hmq"])
def test_central_occupation_at_most_one(hod, cen_model):
    hod.set_galaxy(gparam(cen_model))
    hod.get_ng(REDSHIFT)
    assert np.all(hod.Ncen >= 0) and np.all(hod.Ncen <= 1)


def test_hmq_peak_equals_p_max():
    logMh = np.linspace(11., 16., 100001)
    for p_max, sigma_M, gamma in [(0.1, 0.1, 0.), (0.5, 0.05, 0.), (0.3, 0.2, 3.), (1., 0.3, -2.)]:
        Ncen = model_hod.hod_interface._hmq_central(logMh, p_max, sigma_M, 12.2, gamma)
        assert Ncen.max() == pytest.approx(p_max, rel=1e-6)


@pytest.mark.parametrize("b", [1e-10, 1e-8, 1., 5., 50.])
def test_asymsigmoid_half_maximum_at_Mmin(b):
    f_max, logMmin = 0.36, 12.07
    Ncen = model_hod.hod_interface._asymsigmoid_central(np.array([logMmin]), f_max, logMmin, 0.027, b)
    assert Ncen[0] == pytest.approx(f_max/2, rel=1e-10)


def test_standard_hod_unaffected_by_hod_type_key(hod):
    hod.set_galaxy(STANDARD)
    wp_default = hod.get_wp(RP, 0.55)
    hod.set_galaxy(dict(STANDARD, hod_type='standard'))
    np.testing.assert_array_equal(hod.get_wp(RP, 0.55), wp_default)


@pytest.mark.parametrize("cen_model", ["asymsigmoid", "hmq"])
def test_missing_parameter_raises(hod, cen_model):
    for key in list(CENTRAL[cen_model]) + ['A_s', 'logMmax', 'poff']:
        if key == 'cen_model':
            continue
        params = gparam(cen_model)
        del params[key]
        with pytest.raises(ValueError, match=key):
            hod.set_galaxy(params)
    with pytest.raises(ValueError, match='logMcut'):
        hod.set_galaxy(gparam(cen_model, logMcut=None))


@pytest.mark.parametrize("key,value", [('hod_type', 'elg'), ('cen_model', 'hqm'), ('sat_model', 'power_law')])
def test_unknown_model_name_raises(hod, key, value):
    with pytest.raises(ValueError, match=key):
        hod.set_galaxy(gparam('asymsigmoid', **{key: value}))


@pytest.mark.parametrize("cen_model,key,value", [
    ('asymsigmoid', 'a', 0.), ('asymsigmoid', 'b', -1e-3), ('asymsigmoid', 'b', np.nan),
    ('asymsigmoid', 'f_max', 1.2), ('hmq', 'p_max', 1.5), ('hmq', 'p_max', 0.), ('hmq', 'sigma_M', 0.)])
def test_out_of_range_parameter_raises(hod, cen_model, key, value):
    with pytest.raises(ValueError, match=key):
        hod.set_galaxy(gparam(cen_model, **{key: value}))


def test_incompleteness_parameters(hod):
    # optional: omitted (or None) means no incompleteness
    hod.set_galaxy(gparam('asymsigmoid'))
    hod.get_ng(REDSHIFT)
    assert np.all(hod.f_inc_gal == 1) and hod.f_inc is None
    hod.set_galaxy(gparam('asymsigmoid', alpha_inc_gal=None, logM_inc_gal=None))
    hod.get_ng(REDSHIFT)
    assert np.all(hod.f_inc_gal == 1)
    standard = {k: v for k, v in STANDARD.items() if k not in ('alpha_inc', 'logM_inc')}
    hod.set_galaxy(standard)
    hod.get_ng(0.55)
    assert np.all(hod.f_inc == 1) and hod.f_inc_gal is None
    # must be given together
    with pytest.raises(ValueError, match='alpha_inc_gal'):
        hod.set_galaxy(gparam('asymsigmoid', alpha_inc_gal=0.44))
    with pytest.raises(ValueError, match='alpha_inc'):
        hod.set_galaxy(dict(STANDARD, logM_inc=None))


def test_galaxy_level_incompleteness(hod):
    inc = {'alpha_inc_gal': 0.44, 'logM_inc_gal': 13.57}
    hod.set_galaxy(gparam('asymsigmoid'))
    hod.get_ng(REDSHIFT)
    Ncen, Nsat = hod.Ncen.copy(), hod.Nsat.copy()
    hod.set_galaxy(gparam('asymsigmoid', **inc))
    hod.get_ng(REDSHIFT)
    f = hod.f_inc_gal
    assert np.any(f < 1)
    np.testing.assert_allclose(f, np.clip(1 + 0.44*(np.log10(hod.Mh) - 13.57), 0, 1))
    np.testing.assert_allclose(hod.Ncen, f*Ncen)
    np.testing.assert_allclose(hod.Nsat, f*Nsat)
    assert np.all(np.isfinite(hod.get_wp(RP, REDSHIFT)))


@pytest.mark.parametrize("hod_type,key,value", [
    ('independent', 'alpha_inc', 0.44), ('independent', 'logM_inc', 13.57),
    ('standard', 'alpha_inc_gal', 0.44), ('standard', 'logM_inc_gal', 13.57)])
def test_incompleteness_of_other_hod_type_raises(hod, hod_type, key, value):
    # halo-level (alpha_inc, logM_inc) and galaxy-level (alpha_inc_gal, logM_inc_gal)
    # incompleteness are different quantities and are not interchangeable
    params = gparam('asymsigmoid') if hod_type == 'independent' else dict(STANDARD)
    with pytest.raises(ValueError, match=key):
        hod.set_galaxy({**params, key: value})
