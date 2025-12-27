import numpy as np

def simulate_temperature(
    mass_kg,
    heat_capacity_j_per_kg_k,
    motor_power_w,
    efficiency,
    h_w_per_m2_k,
    area_m2,
    ambient_temp_c,
    initial_temp_c,
    t_max_s,
    dt_s,
):
    """
    Solves:
        m c dT/dt = P_diss - h A (T - T_a)
    using forward Euler.
    """

    times = np.arange(0, t_max_s + dt_s, dt_s)
    temps = np.zeros_like(times)

    temps[0] = initial_temp_c
    p_diss = efficiency * motor_power_w

    for i in range(1, len(times)):
        T = temps[i - 1]
        dTdt = (p_diss - h_w_per_m2_k * area_m2 * (T - ambient_temp_c)) / (
            mass_kg * heat_capacity_j_per_kg_k
        )
        temps[i] = T + dTdt * dt_s

    return times, temps
