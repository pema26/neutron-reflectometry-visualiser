import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
import matplotlib.patches as patches

import refnx
from refnx.dataset import ReflectDataset
from refnx.reflect import SLD, ReflectModel, Slab

# Enable constrained layout for auto-adjusting subplots
plt.rcParams["figure.constrained_layout.use"] = True

# ----------------------------------------------------------------------------
# Define Data / Model (example placeholders)
# ----------------------------------------------------------------------------
DATASET_NAME = "c_PLP0011859_q.txt"
# data = ReflectDataset(file_path)  # if you have real data

# Define some SLDs
water = SLD(6.36, name="Subphase")
film  = SLD(4.0,  name="film")
si    = SLD(2.07, name="Superphase")

# Define layers with initial thickness and roughness
water_layer = water(thick=10, rough=3)  # "fronting" (subphase)
film_layer  = film(thick=250, rough=3)  # middle
si_layer    = si(thick=10, rough=3)     # "backing" (superphase)

# Set parameter bounds (example only)
water_layer.sld.real.setp(bounds=(-0.55, 6.36), vary=True)
film_layer.sld.real.setp(bounds=(-0.1, 5), vary=True)
si_layer.sld.real.setp(bounds=(1, 3), vary=True)

water_layer.thick.setp(bounds=(0, 10), vary=True)
film_layer.thick.setp(bounds=(0, 500), vary=True)
si_layer.thick.setp(bounds=(0, 10), vary=True)

water_layer.rough.setp(bounds=(1, 15), vary=True)
film_layer.rough.setp(bounds=(1, 15), vary=True)
si_layer.rough.setp(bounds=(1, 15), vary=True)

# (Optional) adding vfsolv
si_layer.vfsolv.setp(bounds=(0, 5), vary=True)
film_layer.vfsolv.setp(bounds=(0,5), vary=True)
water_layer.vfsolv.setp(bounds=(0, 5), vary=True)

# Define a reflectivity model
structure = si_layer | film_layer | water_layer
multi_model = ReflectModel(structure, bkg=3e-6, dq=5.0)
multi_model.scale.setp(bounds=(0.6, 1.2), vary=True)
multi_model.bkg.setp(bounds=(1e-9, 9e-6), vary=True)

# Q-range
q = np.linspace(0.005, 0.3, 1001)
multi_reflectivity = multi_model(q)

# ----------------------------------------------------------------------------
# Helper function: Map a numeric value to a grayscale color (1=white, 0=black)
# ----------------------------------------------------------------------------
def sld_to_color(val):
    """
    Currently set up for SLD in range -0.55 to ~6.36,
    but we can also reuse it for roughness with some safe range.
    """
    # For roughness, you could define a separate min/max if you want.
    # We'll reuse the same logic for simplicity.
    min_sld, max_sld = -0.55, 6.36
    normalized = (val - min_sld) / (max_sld - min_sld)
    normalized = np.clip(normalized, 0, 1)
    # invert grayscale so higher => darker
    return (1 - normalized, 1 - normalized, 1 - normalized)

# ----------------------------------------------------------------------------
# Main Figure with 4 subplots (2 rows × 2 columns)
# ----------------------------------------------------------------------------
fig_main, ((ax_tl, ax_tr), (ax_bl, ax_br)) = plt.subplots(
    nrows=2,
    ncols=2,
    figsize=(10, 8),
    constrained_layout=True
)
fig_main.suptitle("Neutron Reflectometry profile", fontsize=14)

# 1) Reflectivity in top-left
line_ref, = ax_tl.plot(q, multi_reflectivity, label='Reflectivity')
ax_tl.set_yscale('log')
ax_tl.set_xlabel('Q (Å⁻¹)')
ax_tl.set_ylabel('Reflectivity')
ax_tl.set_title('Neutron Reflectivity Curve')
ax_tl.legend()

# 2) SLD profile in top-right
z, sld_profile = structure.sld_profile()
line_sld, = ax_tr.plot(z, sld_profile, label='SLD Profile')
ax_tr.set_xlabel("distance / Å")
ax_tr.set_ylabel("SLD / $10^{-6}$ Å$^{-2}$")
ax_tr.set_title("SLD Profile")
ax_tr.legend()

# 3) NR interface diagram in bottom-left
ax_bl.set_title("NR mono-layer sample setup")
ax_bl.set_aspect('equal')
ax_bl.set_xticks([])
ax_bl.set_yticks([])
ax_bl.set_axis_off()

# -- Compute scaled thicknesses (for the rectangles)
max_display_height = 1.0
total_thick = water_layer.thick.value + film_layer.thick.value + si_layer.thick.value
scale = max_display_height / total_thick if total_thick > 0 else 0

water_height = water_layer.thick.value * scale
film_height  = film_layer.thick.value * scale
si_height    = si_layer.thick.value   * scale

# Colors for the main layer rectangles (based on SLD)
color_water = sld_to_color(water_layer.sld.real.value)
color_film  = sld_to_color(film_layer.sld.real.value)
color_si    = sld_to_color(si_layer.sld.real.value)

# -- Draw rectangles so that WATER is at bottom, FILM above water, SI on top
water_rect = patches.Rectangle(
    (0, 0),
    2,
    water_height,
    facecolor=color_water
)
film_rect = patches.Rectangle(
    (0, water_height),
    2,
    film_height,
    facecolor=color_film
)
si_rect = patches.Rectangle(
    (0, water_height + film_height),
    2,
    si_height,
    facecolor=color_si
)

ax_bl.add_patch(water_rect)
ax_bl.add_patch(film_rect)
ax_bl.add_patch(si_rect)

ax_bl.set_xlim(0, 2)
ax_bl.set_ylim(0, max_display_height)

# -- Roughness caps: subphase-film boundary, film-superphase boundary, superphase-top boundary
#    We'll create 3 rectangles to represent them, but initially with height=0. They will be updated in the slider callback.

# Subphase roughness (boundary between water and film at y = water_height)
subphase_rough_rect = patches.Rectangle(
    (0, water_height),
    2,
    0,
    linestyle="--",
    facecolor=sld_to_color(water_layer.rough.value),
    hatch="xxx",
    alpha=0.3
)

# Film roughness (boundary between film and superphase at y = water_height + film_height)
film_rough_rect = patches.Rectangle(
    (0, water_height + film_height),
    2,
    0,
    linestyle="--",
    facecolor=sld_to_color(film_layer.rough.value),
    hatch="xxx",
    alpha=0.3
)

# Superphase roughness (boundary at top of the Si layer = water_height + film_height + si_height)
superphase_rough_rect = patches.Rectangle(
    (0, water_height + film_height + si_height),
    2,
    0,
    linestyle="--",
    facecolor=sld_to_color(si_layer.rough.value),
    hatch="xxx",
    alpha=0.3
)

ax_bl.add_patch(subphase_rough_rect)
ax_bl.add_patch(film_rough_rect)
ax_bl.add_patch(superphase_rough_rect)

# 4) Bottom-right subplot (placeholder)
ax_br.text(0.5, 0.5, "possible multi-contrast plot", fontsize=12, ha='center', va='center')
ax_br.set_xticks([])
ax_br.set_yticks([])
ax_br.set_axis_off()

# ----------------------------------------------------------------------------
# Separate Figure for Sliders
# ----------------------------------------------------------------------------
fig_sliders = plt.figure("Sliders", figsize=(4, 8), constrained_layout=True)
fig_sliders.suptitle("Controls")
gs = fig_sliders.add_gridspec(nrows=8, ncols=1)

# 1) Water SLD
ax_sld1 = fig_sliders.add_subplot(gs[0,0])
ax_sld1.set_title("Scattering Length Density (SLD)")
slider_water_sld = Slider(
    ax=ax_sld1,
    label="Subphase SLD",
    valmin=-0.55,
    valmax=6.36,
    valinit=water_layer.sld.real.value,
    orientation='horizontal'
)

# 2) Film SLD
ax_sld2 = fig_sliders.add_subplot(gs[1,0])
slider_film_sld = Slider(
    ax=ax_sld2,
    label="Film SLD",
    valmin=-0.1,
    valmax=5.0,
    valinit=film_layer.sld.real.value,
    orientation='horizontal'
)

# 3) Si SLD
ax_sld3 = fig_sliders.add_subplot(gs[2,0])
slider_si_sld = Slider(
    ax=ax_sld3,
    label="Superphase SLD",
    valmin=1.0,
    valmax=3.0,
    valinit=si_layer.sld.real.value,
    orientation='horizontal'
)

# 4) Water Thickness
ax_sld4 = fig_sliders.add_subplot(gs[3,0])
ax_sld4.set_title("Size of each layer")
slider_water_thick = Slider(
    ax=ax_sld4,
    label="Subphase Thickness",
    valmin=0,
    valmax=10,
    valinit=water_layer.thick.value,
    orientation='horizontal'
)

# 5) Film Thickness
ax_sld5 = fig_sliders.add_subplot(gs[4,0])
slider_film_thick = Slider(
    ax=ax_sld5,
    label="Film Thickness",
    valmin=0,
    valmax=500,
    valinit=film_layer.thick.value,
    orientation='horizontal'
)

# 6) Si Thickness
ax_sld6 = fig_sliders.add_subplot(gs[5,0])
slider_si_thick = Slider(
    ax=ax_sld6,
    label="Superphase Thickness",
    valmin=0,
    valmax=10,
    valinit=si_layer.thick.value,
    orientation='horizontal'
)

# 7) Film Roughness
ax_sld7 = fig_sliders.add_subplot(gs[6,0])
ax_sld7.set_title("Roughness of each layer")
slider_film_rough = Slider(
    ax=ax_sld7,
    label="Film R",
    valmin=1,
    valmax=15,
    valinit=film_layer.rough.value,
    orientation='horizontal'
)

# 8) Water Roughness
ax_sld8 = fig_sliders.add_subplot(gs[7,0])
slider_water_rough = Slider(
    ax=ax_sld8,
    label="Subphase R",
    valmin=1,
    valmax=15,
    valinit=water_layer.rough.value,
    orientation='horizontal'
)

# 9) Si Roughness

# ----------------------------------------------------------------------------
# UPDATE FUNCTION
# ----------------------------------------------------------------------------
def update(val):
    # 1) Update layer parameters from sliders
    water_layer.sld.real.value = slider_water_sld.val
    film_layer.sld.real.value  = slider_film_sld.val
    si_layer.sld.real.value    = slider_si_sld.val

    water_layer.thick.value = slider_water_thick.val
    film_layer.thick.value  = slider_film_thick.val
    si_layer.thick.value    = slider_si_thick.val

    water_layer.rough.value = slider_water_rough.val
    film_layer.rough.value  = slider_film_rough.val

    # 2) Recompute reflectivity
    new_reflectivity = multi_model(q)
    line_ref.set_ydata(new_reflectivity)
    ax_tl.relim()
    ax_tl.autoscale_view()

    # 3) Recompute SLD Profile
    z, sld_profile = structure.sld_profile()
    line_sld.set_xdata(z)
    line_sld.set_ydata(sld_profile)
    ax_tr.relim()
    ax_tr.autoscale_view()

    # 4) Update interface diagram

    # Recompute scaled heights
    total_thick_ = water_layer.thick.value + film_layer.thick.value + si_layer.thick.value
    scale_ = max_display_height / total_thick_ if total_thick_ > 0 else 0

    w_h = water_layer.thick.value * scale_
    f_h = film_layer.thick.value  * scale_
    s_h = si_layer.thick.value    * scale_

    # Update main layer rectangle face colors (based on SLD)
    color_water_ = sld_to_color(water_layer.sld.real.value)
    color_film_  = sld_to_color(film_layer.sld.real.value)
    color_si_    = sld_to_color(si_layer.sld.real.value)

    water_rect.set_facecolor(color_water_)
    film_rect.set_facecolor(color_film_)
    si_rect.set_facecolor(color_si_)

    # Move & resize the rectangles
    water_rect.set_xy((0, 0))
    water_rect.set_height(w_h)

    film_rect.set_xy((0, w_h))
    film_rect.set_height(f_h)

    si_rect.set_xy((0, w_h + f_h))
    si_rect.set_height(s_h)

    # ----- Roughness rectangles -----
    # We'll color them based on the current roughness:
    y_subphase_film = w_h  # boundary water <-> film
    y_film_super = w_h + f_h  # boundary film <-> si

    # Convert layer's roughness (Å) to "cap" height in the diagram
    # Multiply by some factor (e.g. 0.3) for visual clarity
    R_sub = water_layer.rough.value * scale_ * 0.5
    R_film = film_layer.rough.value * scale_ * 0.5

    # For color, we map the *roughness* to grayscale
    subphase_rough_rect.set_facecolor(sld_to_color(water_layer.rough.value))
    film_rough_rect.set_facecolor(sld_to_color(film_layer.rough.value))

    #
    # PLACEMENT: To make it half in each layer, set_xy at boundary - R/2
    #

    # Subphase-Film boundary (higher division values will make it above more)
    subphase_rough_rect.set_xy((0, y_subphase_film - R_sub / 2))
    subphase_rough_rect.set_height(R_sub)

    # Film-Superphase boundary (lower division will put it down a bit more)
    film_rough_rect.set_xy((0, y_film_super - R_film / 1.0))
    film_rough_rect.set_height(R_film)

    fig_main.canvas.draw_idle()

# ----------------------------------------------------------------------------
# Connect Sliders
# ----------------------------------------------------------------------------
slider_water_sld.on_changed(update)
slider_film_sld.on_changed(update)
slider_si_sld.on_changed(update)

slider_water_thick.on_changed(update)
slider_film_thick.on_changed(update)
slider_si_thick.on_changed(update)

slider_film_rough.on_changed(update)
slider_water_rough.on_changed(update)

# ----------------------------------------------------------------------------
# Show Everything
# ----------------------------------------------------------------------------
plt.show()
