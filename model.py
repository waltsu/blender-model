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
    Solves a lumped-parameter energy balance with:
      - temperature-dependent convection
      - radiation loss
      - boiling clamp with latent heat and mass loss

    m c dT/dt = P_diss - h(T) A (T - T_a) - q_rad
    using forward Euler.
    """

    times = np.arange(0, t_max_s + dt_s, dt_s)
    temps = np.zeros_like(times)

    temps[0] = initial_temp_c
    p_diss = max(0.0, efficiency * motor_power_w)

    # Physics constants and simplified tuning parameters.
    boil_c = 100.0
    latent_heat_j_per_kg = 2.26e6
    sigma = 5.670374419e-8
    emissivity = 0.9
    h_temp_coeff_per_c = 0.005
    min_mass_kg = max(0.01, 0.05 * mass_kg)
    mass = mass_kg

    for i in range(1, len(times)):
        T = temps[i - 1]
        h = h_w_per_m2_k * (1.0 + h_temp_coeff_per_c * max(0.0, T - ambient_temp_c))
        t_k = T + 273.15
        ta_k = ambient_temp_c + 273.15
        q_conv = h * area_m2 * (T - ambient_temp_c)
        q_rad = emissivity * sigma * area_m2 * (t_k**4 - ta_k**4)
        net_power = p_diss - q_conv - q_rad

        if T >= boil_c and net_power > 0.0:
            dm = (net_power * dt_s) / latent_heat_j_per_kg
            mass = max(mass - dm, min_mass_kg)
            temps[i] = T
            continue

        effective_mass = max(mass, min_mass_kg)
        dTdt = net_power / (effective_mass * heat_capacity_j_per_kg_k)
        temps[i] = T + dTdt * dt_s

        if temps[i] > boil_c:
            excess_energy = (temps[i] - boil_c) * effective_mass * heat_capacity_j_per_kg_k
            temps[i] = boil_c
            dm = excess_energy / latent_heat_j_per_kg
            mass = max(mass - dm, min_mass_kg)

    return times, temps
