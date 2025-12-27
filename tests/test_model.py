import numpy as np

from model import simulate_temperature


# ============================================================
# BASIC THERMODYNAMICS / SANITY CHECKS (YOUR ORIGINAL TESTS)
# ============================================================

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
    assert temps[-1] >= 20.0 - 1e-6
    assert np.all(np.diff(temps) <= 1e-4)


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
    assert temps[-1] <= 30.0 + 1e-6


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


def test_boiling_plateau_holds_under_net_heating():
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

    reached_boil = np.where(temps >= 100.0 - 1e-6)[0]
    assert reached_boil.size > 0
    assert np.allclose(temps[reached_boil[0]:], 100.0, atol=1e-6)


# ============================================================
# ENERGY SCALING & CONSERVATION TESTS
# ============================================================

def test_temperature_rise_scales_with_power():
    _, temps_low = simulate_temperature(
        mass_kg=1.0,
        heat_capacity_j_per_kg_k=4200.0,
        motor_power_w=500.0,
        efficiency=0.8,
        h_w_per_m2_k=10.0,
        area_m2=0.03,
        ambient_temp_c=20.0,
        initial_temp_c=20.0,
        t_max_s=120.0,
        dt_s=1.0,
    )

    _, temps_high = simulate_temperature(
        mass_kg=1.0,
        heat_capacity_j_per_kg_k=4200.0,
        motor_power_w=1000.0,
        efficiency=0.8,
        h_w_per_m2_k=10.0,
        area_m2=0.03,
        ambient_temp_c=20.0,
        initial_temp_c=20.0,
        t_max_s=120.0,
        dt_s=1.0,
    )

    delta_low = temps_low[-1] - temps_low[0]
    delta_high = temps_high[-1] - temps_high[0]

    assert delta_high > delta_low
    assert abs(delta_high / delta_low - 2.0) < 0.25


def test_larger_mass_heats_slower():
    _, temps_small = simulate_temperature(
        mass_kg=0.5,
        heat_capacity_j_per_kg_k=4200.0,
        motor_power_w=1000.0,
        efficiency=0.8,
        h_w_per_m2_k=10.0,
        area_m2=0.03,
        ambient_temp_c=20.0,
        initial_temp_c=20.0,
        t_max_s=120.0,
        dt_s=1.0,
    )

    _, temps_large = simulate_temperature(
        mass_kg=2.0,
        heat_capacity_j_per_kg_k=4200.0,
        motor_power_w=1000.0,
        efficiency=0.8,
        h_w_per_m2_k=10.0,
        area_m2=0.03,
        ambient_temp_c=20.0,
        initial_temp_c=20.0,
        t_max_s=120.0,
        dt_s=1.0,
    )

    assert (temps_small[-1] - temps_small[0]) > (temps_large[-1] - temps_large[0])


def test_zero_loss_matches_linear_energy_balance():
    times, temps = simulate_temperature(
        mass_kg=1.0,
        heat_capacity_j_per_kg_k=4200.0,
        motor_power_w=1000.0,
        efficiency=1.0,
        h_w_per_m2_k=0.0,
        area_m2=0.0,
        ambient_temp_c=20.0,
        initial_temp_c=20.0,
        t_max_s=100.0,
        dt_s=1.0,
    )

    expected_delta = (1000.0 * 100.0) / 4200.0
    actual_delta = temps[-1] - temps[0]

    assert abs(actual_delta - expected_delta) < 0.5


def test_negative_power_matches_zero_power():
    _, temps_negative = simulate_temperature(
        mass_kg=1.0,
        heat_capacity_j_per_kg_k=4200.0,
        motor_power_w=-1000.0,
        efficiency=0.8,
        h_w_per_m2_k=50.0,
        area_m2=0.05,
        ambient_temp_c=20.0,
        initial_temp_c=60.0,
        t_max_s=600.0,
        dt_s=1.0,
    )

    _, temps_zero = simulate_temperature(
        mass_kg=1.0,
        heat_capacity_j_per_kg_k=4200.0,
        motor_power_w=0.0,
        efficiency=0.8,
        h_w_per_m2_k=50.0,
        area_m2=0.05,
        ambient_temp_c=20.0,
        initial_temp_c=60.0,
        t_max_s=600.0,
        dt_s=1.0,
    )

    assert np.allclose(temps_negative, temps_zero)


# ============================================================
# ASYMPTOTIC & STABILITY TESTS
# ============================================================

def test_converges_to_theoretical_steady_state():
    P = 500.0
    h = 50.0
    A = 0.05
    T_ambient = 20.0
    T_boiling = 100.0
    tol = 1.0

    # theoretical steady state for linear model (no phase change)
    T_inf = T_ambient + P / (h * A)

    _, temps = simulate_temperature(
        mass_kg=1.0,
        heat_capacity_j_per_kg_k=4200.0,
        motor_power_w=P,
        efficiency=1.0,
        h_w_per_m2_k=h,
        area_m2=A,
        ambient_temp_c=T_ambient,
        initial_temp_c=T_ambient,
        t_max_s=3000.0,
        dt_s=1.0,
    )

    sim_T_final = float(temps[-1])
    sim_T_max = float(np.max(temps))

    if T_inf <= T_boiling + tol:
        # regime where linear steady-state prediction is valid
        assert abs(sim_T_final - T_inf) < 1.0
    else:
        # boiling/phase-change dominates: temperature should not exceed boiling
        assert sim_T_max <= T_boiling + 1e-6
        # and final temperature should be close to boiling (plateau)
        assert abs(sim_T_final - T_boiling) < 1.0


def test_time_step_independence():
    _, temps_dt1 = simulate_temperature(
        mass_kg=1.0,
        heat_capacity_j_per_kg_k=4200.0,
        motor_power_w=1000.0,
        efficiency=0.8,
        h_w_per_m2_k=20.0,
        area_m2=0.05,
        ambient_temp_c=20.0,
        initial_temp_c=20.0,
        t_max_s=300.0,
        dt_s=1.0,
    )

    _, temps_dt01 = simulate_temperature(
        mass_kg=1.0,
        heat_capacity_j_per_kg_k=4200.0,
        motor_power_w=1000.0,
        efficiency=0.8,
        h_w_per_m2_k=20.0,
        area_m2=0.05,
        ambient_temp_c=20.0,
        initial_temp_c=20.0,
        t_max_s=300.0,
        dt_s=0.1,
    )

    assert abs(temps_dt1[-1] - temps_dt01[-1]) < 1.0
