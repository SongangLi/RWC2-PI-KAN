"""Reflected-wave consistency (RWC) loss at the pulmonary bifurcation."""

import torch


def separate_pressure_waves_torch(
    area_star, velocity_star, pressure_star,
    area_scale, velocity_scale, pressure_scale, beta, rho,
):
    """Return dimensionless forward and backward pressure waves and admittance.

    The first dimension spans the cardiac phases of one vessel. Use SI units
    for the scales, wall stiffness beta and density rho. All three vessels
    must share a pressure scale and phase grid.
    """
    area = area_star * area_scale
    flow = area * velocity_star * velocity_scale
    pressure_relative = pressure_star - pressure_star.mean(dim=0, keepdim=True)
    flow_relative = flow - flow.mean(dim=0, keepdim=True)

    area_reference = area.mean(dim=0, keepdim=True).clamp_min(
        torch.finfo(area.dtype).tiny
    )
    wave_speed = torch.sqrt(beta * torch.sqrt(area_reference) / (2.0 * rho))
    impedance = rho * wave_speed / area_reference
    impedance_flow_star = impedance * flow_relative / pressure_scale

    forward = 0.5 * (pressure_relative + impedance_flow_star)
    backward = 0.5 * (pressure_relative - impedance_flow_star)
    return forward, backward, impedance.reciprocal()


def reflected_wave_consistency_loss(
    mpa_forward, mpa_backward, lpa_backward, rpa_backward,
    admittance_mpa, admittance_lpa, admittance_rpa,
):
    """Return the normalized RWC loss and the superposed backward MPA wave."""
    admittance_sum = admittance_mpa + admittance_lpa + admittance_rpa
    reflection_mpa = 2.0 * admittance_mpa / admittance_sum - 1.0
    transmission_lpa = 2.0 * admittance_lpa / admittance_sum
    transmission_rpa = 2.0 * admittance_rpa / admittance_sum

    superposed = (
        reflection_mpa * mpa_forward
        + transmission_lpa * lpa_backward
        + transmission_rpa * rpa_backward
    )
    mse = torch.mean((mpa_backward - superposed) ** 2)
    scale = 0.5 * (
        torch.mean(mpa_backward ** 2) + torch.mean(superposed ** 2)
    ).detach()
    return mse / scale.clamp_min(torch.finfo(mse.dtype).eps), superposed


def same_phase_rwc(mpa, lpa, rpa):
    """Evaluate RWC from the three outputs of separate_pressure_waves_torch."""
    forward, backward, y_m = mpa
    _, back_l, y_l = lpa
    _, back_r, y_r = rpa
    return reflected_wave_consistency_loss(
        forward, backward, back_l, back_r, y_m, y_l, y_r
    )
