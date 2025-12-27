import numpy as np

from model import simulate_temperature


def test_no_power_cools_toward_ambient():
    times, temps = simulate_temperature(
        mass_kg=1.0,
        heat_capacity_j_per_kg_k=4200.0,
        motor_power_w=0.0,
        efficiency=0.5,
        h_w_per_m2_k=50.0,
        area_m2=0.05,
        ambient_temp_c=20.0,
        initial_temp_c=60.0,
        t_max_s=600.0,
        dt_s=1.0,
    )

    assert temps[-1] < temps[0]
    assert temps[-1] > 20.0 - 1e-6
    assert np.all(np.diff(temps) <= 1e-6)


def test_ambient_warms_liquid_without_power():
    _, temps = simulate_temperature(
        mass_kg=1.0,
        heat_capacity_j_per_kg_k=4200.0,
        motor_power_w=0.0,
        efficiency=0.5,
        h_w_per_m2_k=30.0,
        area_m2=0.05,
        ambient_temp_c=30.0,
        initial_temp_c=10.0,
        t_max_s=600.0,
        dt_s=1.0,
    )

    assert temps[-1] > temps[0]
    assert temps[-1] < 30.0 + 1e-6


def test_boiling_clamp_prevents_runaway():
    _, temps = simulate_temperature(
        mass_kg=1.0,
        heat_capacity_j_per_kg_k=4200.0,
        motor_power_w=5000.0,
        efficiency=0.9,
        h_w_per_m2_k=5.0,
        area_m2=0.02,
        ambient_temp_c=20.0,
        initial_temp_c=20.0,
        t_max_s=3600.0,
        dt_s=1.0,
    )

    assert np.max(temps) <= 100.0 + 1e-6
