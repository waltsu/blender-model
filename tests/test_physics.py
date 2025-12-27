import numpy as np

from physics import dissipation_efficiency


def test_efficiency_zero_rpm_is_zero():
    eta = dissipation_efficiency(
        blade_radius_m=0.05,
        rpm=0.0,
        viscosity_pa_s=0.001,
    )

    assert eta == 0.0


def test_efficiency_increases_with_rpm():
    eta_low = dissipation_efficiency(
        blade_radius_m=0.05,
        rpm=1000.0,
        viscosity_pa_s=0.001,
    )
    eta_high = dissipation_efficiency(
        blade_radius_m=0.05,
        rpm=5000.0,
        viscosity_pa_s=0.001,
    )

    assert eta_high > eta_low


def test_efficiency_increases_with_blade_radius():
    eta_small = dissipation_efficiency(
        blade_radius_m=0.03,
        rpm=4000.0,
        viscosity_pa_s=0.001,
    )
    eta_large = dissipation_efficiency(
        blade_radius_m=0.06,
        rpm=4000.0,
        viscosity_pa_s=0.001,
    )

    assert eta_large > eta_small


def test_efficiency_increases_with_viscosity():
    eta_low = dissipation_efficiency(
        blade_radius_m=0.05,
        rpm=4000.0,
        viscosity_pa_s=0.001,
    )
    eta_high = dissipation_efficiency(
        blade_radius_m=0.05,
        rpm=4000.0,
        viscosity_pa_s=0.01,
    )

    assert eta_high > eta_low


def test_efficiency_clamped_to_bounds():
    eta = dissipation_efficiency(
        blade_radius_m=0.2,
        rpm=50000.0,
        viscosity_pa_s=1.0,
        base_efficiency=1.0,
    )

    assert 0.0 <= eta <= 0.9
    assert np.isclose(eta, 0.9)
