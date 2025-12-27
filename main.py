import matplotlib.pyplot as plt

from physics import dissipation_efficiency
from model import simulate_temperature

def main():
    # -----------------------------
    # USER INPUTS
    # -----------------------------
    soup_volume_l = 1.0          # liters
    density_kg_per_l = 1.0       # water-like
    mass_kg = soup_volume_l * density_kg_per_l

    blade_radius_m = 0.06        # 6 cm
    rpm = 22000
    viscosity_pa_s = 0.002       # thicker than water

    motor_power_w = 1500.0
    heat_capacity = 4200.0       # J/kg/K

    h_w_per_m2_k = 60.0
    area_m2 = 0.035

    ambient_temp_c = 20.0
    initial_temp_c = 20.0

    t_max_s = 1 * 60 * 60 * 24
    dt_s = 0.5

    # -----------------------------
    # PHYSICS
    # -----------------------------
    eta = dissipation_efficiency(
        blade_radius_m=blade_radius_m,
        rpm=rpm,
        viscosity_pa_s=viscosity_pa_s,
    )

    print(f"Effective dissipation efficiency η = {eta:.2f}")

    times, temps = simulate_temperature(
        mass_kg=mass_kg,
        heat_capacity_j_per_kg_k=heat_capacity,
        motor_power_w=motor_power_w,
        efficiency=eta,
        h_w_per_m2_k=h_w_per_m2_k,
        area_m2=area_m2,
        ambient_temp_c=ambient_temp_c,
        initial_temp_c=initial_temp_c,
        t_max_s=t_max_s,
        dt_s=dt_s,
    )

    # -----------------------------
    # PLOT
    # -----------------------------
    plt.figure()
    plt.plot(times / 60, temps)
    plt.xlabel("Time (minutes)")
    plt.ylabel("Temperature (°C)")
    plt.title("Blender Soup Heating via Blade Dissipation")
    plt.grid(True)
    plt.show()


if __name__ == "__main__":
    main()
