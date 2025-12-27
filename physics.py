import numpy as np

def dissipation_efficiency(
    blade_radius_m,
    rpm,
    viscosity_pa_s,
    base_efficiency=0.4,
):
    """
    Empirical efficiency model:
    - Larger blades -> more coupling
    - Higher RPM -> more turbulence
    - Higher viscosity -> more dissipation

    Returns eta in [0, 0.9]
    """

    omega = 2 * np.pi * rpm / 60.0  # rad/s

    geom_factor = blade_radius_m / 0.05          # normalize to 5 cm
    speed_factor = omega / 300.0                 # normalize
    viscosity_factor = viscosity_pa_s / 0.001    # water ≈ 0.001 Pa·s

    eta = base_efficiency * (
        0.5 * geom_factor +
        0.3 * speed_factor +
        0.2 * viscosity_factor
    )

    # At very low RPM the coupling drops sharply; apply a smooth attenuation.
    rpm_ref = 2000.0
    rpm_factor = (rpm / rpm_ref) ** 2
    rpm_factor = rpm_factor / (1.0 + rpm_factor)

    eta = eta * rpm_factor

    return float(np.clip(eta, 0.0, 0.9))
