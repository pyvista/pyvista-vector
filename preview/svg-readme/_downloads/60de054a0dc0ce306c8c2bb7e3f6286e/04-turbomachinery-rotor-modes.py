"""
Integrally Bladed Rotor Mode Shapes & Optical Masking
=====================================================

``pyvista-vector`` was originally developed to generate compact, razor-sharp
vector figures of full-rotor 3D Scanning Laser Doppler Vibrometry (SLDV) mode
shapes and vibratory strain reconstructions on mistuned integrally bladed
rotors (IBRs), where standard per-triangle vector exports produce 50+ MB files
with element-edge conflation seams and line-of-sight optical shadows require
first-class vector masking.

This example builds a 16-blade cyclic gas-turbine rotor from
``examples.download_turbine_blade()``, synthesizes an engine-order-localized
mistuned vibratory mode shape plus a line-of-sight optical occlusion mask, and
renders a publication comparison onto Matplotlib ``Axes``.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
from pyvista import examples

import pyvista_vector as pvvec

###############################################################################
# Construct a 16-sector bladed disk from the PyVista turbine blade mesh (lightly
# decimated for fast gallery execution) and assign a localized mistuned bending-
# torsion deflection field along with a line-of-sight visibility mask:

raw_blade = examples.download_turbine_blade().decimate_pro(0.92, preserve_topology=True)
bpts = raw_blade.points.copy()
# Center chord/axial coordinates and orient blade span radially along +r
bpts[:, 0] -= bpts[:, 0].mean()
bpts[:, 1] -= bpts[:, 1].mean()
z_min, z_ptp = float(bpts[:, 2].min()), float(np.ptp(bpts[:, 2]))
span = np.clip((bpts[:, 2] - (z_min + 0.34 * z_ptp)) / (0.66 * z_ptp), 0.0, 1.0)
chord = bpts[:, 0] / float(np.ptp(bpts[:, 0]))
blade_mode = (span**1.4) * (0.75 * np.cos(1.6 * chord) + 0.55 * np.sin(2.8 * chord))

# Seat the fir-tree root inside the rotor hub so the blade platform sits flush on the rim
r_hub = z_ptp * 0.92
r_local = (bpts[:, 2] - (z_min + 0.34 * z_ptp)) + r_hub

n_sectors = 20
rng = np.random.default_rng(7)
sector_amp = 0.28 * np.cos(3.0 * np.arange(n_sectors) * (2.0 * np.pi / n_sectors))
sector_amp[3] = 1.00  # Mistuned energy localization on Sector 4
sector_amp[4] = -0.82
sector_amp[12] = 0.52
sector_amp += 0.08 * rng.standard_normal(n_sectors)

sectors: list[pv.PolyData] = []
hub = pv.Cylinder(
    center=(0.0, 0.0, 0.0),
    direction=(0.0, 0.0, 1.0),
    radius=r_hub * 1.02,
    height=z_ptp * 0.72,
    resolution=96,
).triangulate()
hub.point_data["Deflection"] = np.zeros(hub.n_points)
hub.cell_data["LOS_Observed"] = np.zeros(hub.n_cells, dtype=np.uint8)
sectors.append(hub)

stagger = np.deg2rad(52.0)
cos_s, sin_s = float(np.cos(stagger)), float(np.sin(stagger))
tang_local = (bpts[:, 0] * cos_s - bpts[:, 1] * sin_s) * 0.78
axial_local = (bpts[:, 0] * sin_s + bpts[:, 1] * cos_s) * 0.78

for k in range(n_sectors):
    theta = k * (2.0 * np.pi / n_sectors)
    sec = raw_blade.copy(deep=True)
    x_rot = r_local * np.cos(theta) - tang_local * np.sin(theta)
    y_rot = r_local * np.sin(theta) + tang_local * np.cos(theta)
    sec.points = np.column_stack([x_rot, y_rot, axial_local])
    sec.point_data["Deflection"] = sector_amp[k] * blade_mode

    # Simulate partial optical line-of-sight shadowing from adjacent blades:
    cell_centers = sec.cell_centers().points
    cell_r = np.hypot(cell_centers[:, 0], cell_centers[:, 1])
    local_tang = -cell_centers[:, 0] * np.sin(theta) + cell_centers[:, 1] * np.cos(theta)
    sec.cell_data["LOS_Observed"] = ((local_tang > -0.02 * z_ptp) & (cell_r > r_hub * 1.02)).astype(np.uint8)
    sectors.append(sec)

rotor = pv.merge(sectors)
obs_mask = rotor.cell_data["LOS_Observed"].astype(bool)

###############################################################################
# Render side-by-side pure-vector panels comparing the optical line-of-sight
# SLDV view (unobserved hub and shadowed blade surfaces rendered in neutral
# grey via ``mask=obs_mask``) against the full-rotor mistuned modal reconstruction:

fig, (ax_los, ax_full) = plt.subplots(1, 2, figsize=(9.2, 4.3))
cpos_oblique = [(0.35, -0.45, 1.85), (0.0, 0.0, 0.0), (0.0, 1.0, 0.22)]

pvvec.add_to_axes(
    ax_los,
    rotor,
    scalars="Deflection",
    mask=obs_mask,
    cmap="jet",
    clim=(-1.0, 1.0),
    n_bands=13,
    camera_position=cpos_oblique,
    shade_bands=True,
)
ax_los.set_title("Optical Line-of-Sight SLDV (Shadow Masked)", fontsize=10, fontweight="bold")

mappable = pvvec.add_to_axes(
    ax_full,
    rotor,
    scalars="Deflection",
    cmap="jet",
    clim=(-1.0, 1.0),
    n_bands=13,
    camera_position=cpos_oblique,
    shade_bands=True,
)
ax_full.set_title("Full-Rotor Mistuned Mode Reconstruction", fontsize=10, fontweight="bold")
fig.colorbar(mappable, ax=[ax_los, ax_full], fraction=0.028, pad=0.03, label="Normalized Deflection")
plt.show()
