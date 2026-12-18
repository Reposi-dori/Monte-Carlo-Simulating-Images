"""
Monte Carlo Image Lab
=====================

An interactive web app that demonstrates how Monte Carlo (photon) noise
affects the two image statistics used in the radiative-transfer work:

    * RMSD  (root-mean-square difference between two images)
    * Variability (the spread of pixel values inside one image)

and how the *effective* (bias-corrected) estimator gives a much more
reliable value and error bar than the *naive* estimator.

The Monte Carlo image simulation, the naive and effective estimators,
and the layout of this app were created by Dorothea Schwaerzel.
The example photos are stock images from Pixabay and are not the
author's own work; see the "Credit" section at the bottom of the app
and the README for the exact sources and licenses.
"""

import io
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

# ----------------------------------------------------------------------
# Page config
# ----------------------------------------------------------------------
st.set_page_config(
    page_title="Monte Carlo Simulating Images",
    page_icon="🎲",
    layout="wide",
)

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
IMG1_PATH = HERE / "image1_cat.jpg"
IMG2_PATH = HERE / "image2.jpg"

# The reference grid size (the "cat" image is resized to this).
GRID = (600, 400)  # (width, height) -> array shape (400, 600)

# Default photon budget: this is the noise level the notebook used for
# "realistic noise for 8-bit grayscale".
DEFAULT_PPP = 0.4

# Seconds of wall-clock time per photon, from one reference simulation
# (used to estimate the runtime shown next to the photon slider).
SECONDS_PER_PHOTON = 6.0


# ----------------------------------------------------------------------
# Image loading
# ----------------------------------------------------------------------
def load_grayscale_image(source, size=GRID):
    """Load an image from a local path or a PIL image, resize to `size`,
    convert to grayscale and return a float64 array of shape (H, W)."""
    if isinstance(source, (str, Path)):
        img = Image.open(source)
    else:
        img = source
    img = img.resize(size)
    gray_img = img.convert("L")
    return np.array(gray_img, dtype=np.float64)


def load_stock_image(path):
    """Load one of the bundled stock images (with a network fallback)."""
    try:
        return load_grayscale_image(path)
    except Exception:
        # Fallback: try to fetch from the original URLs.
        import requests

        url = {
            "image1_cat.jpg": "https://cdn.pixabay.com/photo/2022/09/30/12/56/cat-7489398_960_720.jpg",
            "image2.jpg": "https://cdn.pixabay.com/photo/2026/02/23/11/18/11-18-48-660_960_720.jpg",
        }.get(Path(path).name)
        if url is None:
            raise
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        return load_grayscale_image(Image.open(io.BytesIO(resp.content)))


# ----------------------------------------------------------------------
# Estimators  (ported from methods_paper_draft.ipynb, "1. Image examples")
# ----------------------------------------------------------------------
def general_mean(array):
    return np.mean(array)


def general_spread(array):
    """Naive variability: root-mean-square deviation from the mean."""
    mean = np.mean(array)
    N = array.size
    return np.sqrt(np.sum((array - mean) ** 2) / N)


def general_spread_corr(array, var_est):
    """Effective (bias-corrected) variability."""
    mean = np.mean(array)
    N = array.size
    correction = np.mean(var_est) * (1 - 1 / N)
    spread2 = np.sum((array - mean) ** 2) / N
    return np.sqrt(spread2 - correction)


def general_std_spread(array, var_est):
    """Uncertainty of the effective variability."""
    N = array.size
    var_spread2 = 4 / N**2 * np.sum((array - np.mean(array)) ** 2 * var_est)
    return np.sqrt(var_spread2 / (4 * general_spread_corr(array, var_est) ** 2))


def general_MSD(array1, array2):
    """Naive mean-square difference."""
    return np.mean((array1 - array2) ** 2)


def general_MSD_corr(array1, array2, var_est1, var_est2):
    """Effective (bias-corrected) mean-square difference."""
    msd_measured = np.mean((array1 - array2) ** 2)
    correction = np.mean(var_est1 + var_est2)
    return msd_measured - correction


def general_Var_MSD_corr(array1, array2, var_est1, var_est2):
    """Variance of the effective MSD estimator."""
    N = array1.size
    return 4 * np.mean(((array1 - array2) ** 2) * (var_est1 + var_est2)) / N


def general_Var_mean(array, var_est):
    """Variance of the mean estimator."""
    N = array.size
    return np.sum(var_est) / N


def general_Var_spread2_corr(array, var_est):
    mean = np.mean(array)
    N = array.size
    return 4.0 / N**2 * np.sum((array - mean) ** 2 * var_est)


# ----------------------------------------------------------------------
# Monte Carlo field generation
# ----------------------------------------------------------------------
def generate_mc_field(arr, n_photons_per_pixel, rng=None):
    """
    Monte Carlo field generation using the classical sample-variance
    estimator.

    Each pixel j of the (noise-free) image has a "true" value F_j.  We
    distribute M = n_photons_per_pixel * N pixels-worth of photons over
    the pixels with probability proportional to F_j.  The noisy value of
    pixel j is the number of photons that landed there, rescaled back to
    the original units.
    """
    if rng is None:
        rng = np.random.default_rng()

    shape = arr.shape
    arr_flat = arr.ravel()

    total_flux = arr_flat.sum()
    if total_flux <= 0:
        raise ValueError("Total flux must be positive")

    p = arr_flat / total_flux
    n_photons = n_photons_per_pixel * arr_flat.size  # = M in the text

    # Photon counts per pixel
    counts = rng.binomial(n_photons, p)

    # Mean estimator (the noisy image)
    noisy_arr = counts / n_photons * total_flux

    # ---- Classical MC variance estimation ----
    # X_i = F if photon i lands in pixel j, else 0
    # sum_i X_i   = counts * F
    # sum_i X_i^2 = counts * F^2
    sum_x = counts * total_flux
    sum_x2 = counts * total_flux**2

    sample_var = (sum_x2 - sum_x**2 / n_photons) / (n_photons - 1)
    estimated_var = sample_var / n_photons

    return noisy_arr.reshape(shape), estimated_var.reshape(shape)


# ----------------------------------------------------------------------
# Derived quantities
# ----------------------------------------------------------------------
def variability_naive_unc(arr, var_est):
    """Gaussian error propagation for the naive variability."""
    mean = np.mean(arr)
    V = general_spread(arr)
    if V == 0:
        return 0.0
    return np.sqrt(
        np.sum(((arr - mean) / (arr.size * V)) ** 2 * var_est)
    )


def rmsd_naive_unc(arr1, arr2, var_est1, var_est2):
    """Gaussian error propagation for the naive RMSD."""
    rmsd = np.sqrt(general_MSD(arr1, arr2))
    if rmsd == 0:
        return 0.0
    diff = arr1 - arr2
    N = arr1.size
    return np.sqrt(np.sum((diff / (N * rmsd)) ** 2 * (var_est1 + var_est2)))


def rmsd_effective_unc(arr1, arr2, var_est1, var_est2):
    """Uncertainty of the effective (bias-corrected) RMSD."""
    msd_corr = general_MSD_corr(arr1, arr2, var_est1, var_est2)
    if msd_corr <= 0:
        return 0.0
    var_rmsd = general_Var_MSD_corr(arr1, arr2, var_est1, var_est2)
    return np.sqrt(1 / (4 * msd_corr) * var_rmsd)


def mean_unc(arr, var_est):
    return np.sqrt(general_Var_mean(arr, var_est))


def bias_unc(arr1, arr2, var_est1, var_est2):
    return np.sqrt(
        general_Var_mean(arr1, var_est1) / 2
        + general_Var_mean(arr2, var_est2) / 2
    )


def fmt(x, nd=1):
    """Format a number, guarding against NaN/inf."""
    if x is None or not np.isfinite(x):
        return "–"
    return f"{x:.{nd}f}"


# ----------------------------------------------------------------------
# Image rendering helpers
# ----------------------------------------------------------------------
def gray_to_uint8(arr, vmin, vmax):
    """Map a float array to uint8 grayscale with a fixed color range."""
    a = np.clip(arr, vmin, vmax)
    if vmax > vmin:
        a = (a - vmin) / (vmax - vmin)
    return (a * 255).astype(np.uint8)


def show_gray_image(arr, caption, vmin, vmax):
    """Render a float array as a grayscale image with a fixed color range
    (0 = black, 255 = white)."""
    img = Image.fromarray(gray_to_uint8(arr, vmin, vmax))
    st.image(img, caption=caption, use_container_width=True)


# ======================================================================
# HEADER
# ======================================================================
st.title("Separating Monte Carlo Noise from Model Differences - 🎲 An Interactive Playground with Your Own Images 📸")

st.markdown(
    """
    Ever run a Monte Carlo simulation and found that comparing two results
    using the RMSD is ... well, rather expensive? Is there a smarter way?

    In Monte Carlo radiative transfer (e.g. [MYSTIC (Mayer, 2009)](https://elib.dlr.de/59646/1/2009-Mayer_A9RA3_tmp.pdf)),
    photons are traced individually and counted in surface pixels to estimate
    irradiance (W/m²). Here, we mimic this process using images: the brighter
    a pixel, the more photons it receives. 
    
    **In our paper, we introduce the effective estimator** as a way to account
    for Monte Carlo noise when comparing simulation results. Use this interactive
    demo to explore the underlying problem and see how the estimator works!

    *Interactive supplementary material for Schwaerzel and Mayer (2027, in preparation).*
    """
)


# ======================================================================
# THE TWO EXAMPLE IMAGES
# ======================================================================
st.subheader("Example Images")
st.markdown(
    """
Here are two grayscale example images. They are treated as if each were
the output of a (perfect, noise-free) radiative-transfer simulation.
Pixel brightness is mapped to grayscale values (0 = black, 255 = white). We will give them the unit "grey" going forward. Each pixel gets an index *j* = 1,..,*N*
"""
)

# Load the two stock images (cached so we only load them once).
@st.cache_data(show_spinner="Loading example images…")
def get_stock_images():
    return load_stock_image(IMG1_PATH), load_stock_image(IMG2_PATH)


gray1, gray2 = get_stock_images()

# True values
true_mean1 = general_mean(gray1)
true_mean2 = general_mean(gray2)
true_V1 = general_spread(gray1)
true_V2 = general_spread(gray2)
true_RMSD = np.sqrt(general_MSD(gray1, gray2))
true_bias = true_mean2 - true_mean1

col_a, col_b = st.columns(2)
with col_a:
    show_gray_image(
        gray1,
        "Example image 1 (noise-free) — photo: "
        "[\"Cat\" (2022), Pixabay](https://pixabay.com/photos/cat-7489398/)",
        0, 255,
    )
with col_b:
    show_gray_image(
        gray2,
        "Example image 2 (noise-free) — photo: "
        "[Pixabay stock image](https://cdn.pixabay.com/photo/2026-02-23-11-18-11-18-48-660_960_720.jpg)",
        0, 255,
    )

# The "true" values sit right next to the images, in a row of metrics.
# The [?] tooltips define the quantities (section 5 has the full
# definitions with equations).
c1, c2, c3, c4, c5 = st.columns(5)
with c1:
    st.metric(
        "True RMSD",
        f"{fmt(true_RMSD)} grey",
        help="**RMSD** (root-mean-square difference) — how different the two images are from each other: the square root of the mean of the squared pixel differences.  $$\\mathrm{RMSD} = \\sqrt{\\tfrac{1}{N}\\sum_{j=1}^{N}(a_j - b_j)^2}$$",
    )
with c2:
    st.metric(
        "True Variability image 1",
        f"{fmt(true_V1)} grey",
        help="**Variability** — how spread out the pixel values are within one image: the square root of the mean of the squared deviations from the mean.  $$V = \\sqrt{\\tfrac{1}{N}\\sum_{j=1}^{N}(x_j - \\bar{x})^2}$$",
    )
with c3:
    st.metric(
        "True Variability image 2",
        f"{fmt(true_V2)} grey",
        help="**Variability** — how spread out the pixel values are within one image: the square root of the mean of the squared deviations from the mean.  $$V = \\sqrt{\\tfrac{1}{N}\\sum_{j=1}^{N}(x_j - \\bar{x})^2}$$",
    )
with c4:
    st.metric(
        "True mean image 1",
        f"{fmt(true_mean1)} grey",
        help="**Mean** — the average pixel value of the image.  $$\\bar{x} = \\tfrac{1}{N}\\sum_{j=1}^{N} x_j$$",
    )
with c5:
    st.metric(
        "True mean image 2",
        f"{fmt(true_mean2)} grey",
        help="**Mean** — the average pixel value of the image.  $$\\bar{x} = \\tfrac{1}{N}\\sum_{j=1}^{N} x_j$$",
    )

# ======================================================================
# HOW MANY PHOTONS  +  THE NOISY (MONTE CARLO) IMAGES
# ======================================================================
st.divider()
st.subheader("Noisy Monte Carlo Simulations of the Example Images")

n_pixels = gray1.size
st.markdown(
    f"""
Each simulation uses a total photon budget of
**$M = M_{{ppp}} \\times N$** photons, where $N = {n_pixels:,}$
is the number of pixels.  The slider sets $M_{{ppp}}$, the number
of **p**hotons **p**er **p**ixel.

> ⏱️ The runtime of a Monte Carlo simulation is **directly
> proportional to the number of photons**.  So the slider below is really a *runtime
> slider*: moving it to the right makes the simulation more accurate
> **and** slower.
"""
)

col_slider, col_runtime = st.columns([3, 2])
with col_slider:
    ppp = st.slider(
        "Photons per pixel  $M_{\\text{ppp}}$",
        min_value=0.01,
        max_value=50.0,
        value=float(DEFAULT_PPP),
        step=0.01,
        help="The default 0.4 photons/pixel is the 'realistic noise for 8-bit grayscale' level used in the notebook.",
    )

total_photons = ppp * n_pixels
rel_noise_pct = 100.0 / np.sqrt(ppp)
runtime_s = total_photons * SECONDS_PER_PHOTON
runtime_h = runtime_s / 3600.0
with col_runtime:
    st.metric(
        "Estimated runtime",
        f"{runtime_h:.2f} h",
        help=(
            "Wall-clock time for this photon budget, assuming "
            f"{SECONDS_PER_PHOTON:.0f} s per photon, which is a representative value observed in one actual 3D [MYSTIC](https://elib.dlr.de/59646/1/2009-Mayer_A9RA3_tmp.pdf) Simulation.  This is an "
            "exemplary estimate — the actual time depends on the machine and setup "
            "and the simulation."
        ),
    )

st.markdown(
    f"""
That is **{ppp:.1f} photons per pixel**, i.e. a total of
**$M = {total_photons:,.0f}$ photons** for the {n_pixels:,} pixels of
one image.  The expected Monte Carlo error on a pixel scales as
$1/\\sqrt{{M_{{ppp}}}}$, so at {ppp:.1f} photons/pixel the relative
pixel noise is roughly $100/\\sqrt{{{ppp:.1f}}} \\approx
{rel_noise_pct:.0f}\\%$.
"""
)

# A seed that changes each time the user clicks "regenerate".
if "mc_seed" not in st.session_state:
    st.session_state.mc_seed = 2027

col_run, _ = st.columns([1, 3])
with col_run:
    if st.button("🎲 Regenerate simulation", type="primary"):
        st.session_state.mc_seed = int(np.random.default_rng().integers(0, 2**31 - 1))

# Generate the noisy images (cached per seed + ppp so re-renders are fast).
@st.cache_data(show_spinner="Running Monte Carlo simulation…")
def run_mc(seed, ppp_val):
    rng_local = np.random.default_rng(seed)
    a1 = load_stock_image(IMG1_PATH)
    a2 = load_stock_image(IMG2_PATH)
    n1, v1 = generate_mc_field(a1, ppp_val, rng=rng_local)
    n2, v2 = generate_mc_field(a2, ppp_val, rng=rng_local)
    return n1, v1, n2, v2


noisy1, var1, noisy2, var2 = run_mc(st.session_state.mc_seed, ppp)

# Naive estimates of the noisy images.
naive_RMSD = np.sqrt(general_MSD(noisy1, noisy2))
naive_V1 = general_spread(noisy1)
naive_V2 = general_spread(noisy2)
naive_mean1 = general_mean(noisy1)
naive_mean2 = general_mean(noisy2)

# Naive error bars (Gaussian error propagation on the noisy pixels).
naive_RMSD_unc = rmsd_naive_unc(noisy1, noisy2, var1, var2)
naive_V1_unc = variability_naive_unc(noisy1, var1)
naive_V2_unc = variability_naive_unc(noisy2, var2)
naive_mean1_unc = mean_unc(noisy1, var1)
naive_mean2_unc = mean_unc(noisy2, var2)

# Effective (bias-corrected) estimates + their error bars.
eff_RMSD = np.sqrt(general_MSD_corr(noisy1, noisy2, var1, var2))
eff_RMSD_unc = rmsd_effective_unc(noisy1, noisy2, var1, var2)
eff_V1 = general_spread_corr(noisy1, var1)
eff_V1_unc = general_std_spread(noisy1, var1)
eff_V2 = general_spread_corr(noisy2, var2)
eff_V2_unc = general_std_spread(noisy2, var2)
eff_mean1 = general_mean(noisy1)
eff_mean1_unc = mean_unc(noisy1, var1)
eff_mean2 = general_mean(noisy2)
eff_mean2_unc = mean_unc(noisy2, var2)


def _fmt_err(val, err):
    """Format 'value ± error' in grey, guarding against NaN."""
    if not np.isfinite(val):
        return "– (signal-to-noise ratio too low)"
    if err is not None and np.isfinite(err) and err > 0:
        return f"{val:.1f} ± {err:.1f} grey"
    return f"{val:.1f} grey"

# ------------------------------------------------------------------
# Quantity selector (above the noisy images).  Picks which quantity to
# compare in the one-row table below the images.
# ------------------------------------------------------------------
QTY_DEF = {
    "RMSD": (
        "**RMSD** (root-mean-square difference) — how different the two "
        "images are from each other: the square root of the mean of the "
        "squared pixel differences.  "
        "$$\\mathrm{RMSD} = \\sqrt{\\tfrac{1}{N}\\sum_{j=1}^{N}(a_j - b_j)^2}$$"
    ),
    "Variability image 1": (
        "**Variability** (image 1) — how spread out the pixel values are "
        "within the image: the square root of the mean of the squared "
        "deviations from the mean.  "
        "$$V = \\sqrt{\\tfrac{1}{N}\\sum_{j=1}^{N}(x_j - \\bar{x})^2}$$"
    ),
    "Variability image 2": (
        "**Variability** (image 2) — how spread out the pixel values are "
        "within the image: the square root of the mean of the squared "
        "deviations from the mean.  "
        "$$V = \\sqrt{\\tfrac{1}{N}\\sum_{j=1}^{N}(x_j - \\bar{x})^2}$$"
    ),
    "Mean image 1": (
        "**Mean** (image 1) — the average pixel value of the image.  "
        "$$\\bar{x} = \\tfrac{1}{N}\\sum_{j=1}^{N} x_j$$"
    ),
    "Mean image 2": (
        "**Mean** (image 2) — the average pixel value of the image.  "
        "$$\\bar{x} = \\tfrac{1}{N}\\sum_{j=1}^{N} x_j$$"
    ),
}

# label -> (true value, (naive, naive_err), (effective, effective_err))
QTY_ROWS = {
    "RMSD": (true_RMSD, (naive_RMSD, naive_RMSD_unc), (eff_RMSD, eff_RMSD_unc)),
    "Variability image 1": (true_V1, (naive_V1, naive_V1_unc), (eff_V1, eff_V1_unc)),
    "Variability image 2": (true_V2, (naive_V2, naive_V2_unc), (eff_V2, eff_V2_unc)),
    "Mean image 1": (true_mean1, (naive_mean1, naive_mean1_unc), (eff_mean1, eff_mean1_unc)),
    "Mean image 2": (true_mean2, (naive_mean2, naive_mean2_unc), (eff_mean2, eff_mean2_unc)),
}

sel_qty = st.radio(
    "Show which quantity?",
    options=list(QTY_ROWS.keys()),
    horizontal=True,
    help="Pick the quantity to compare in the row above the noisy images.",
)

# One row (above the images): true value | naive estimator | effective estimator.
true_val, (naive_v, naive_e), (eff_v, eff_e) = QTY_ROWS[sel_qty]
c_true, c_naive, c_eff = st.columns(3)
with c_true:
    st.metric(
        "True (noise-free)",
        f"{fmt(true_val)} grey",
        help=QTY_DEF[sel_qty],
    )
with c_naive:
    st.metric(
        "Naive",
        _fmt_err(naive_v, naive_e),
        help=(
            "The **naive** estimator plugs the noisy pixels straight into "
            "the formula (no correction for the Monte Carlo noise in the "
            "pixels).  The error bar is from Gaussian error propagation "
            "on the noisy pixels."
        ),
    )
with c_eff:
    if sel_qty in ("Mean image 1", "Mean image 2"):
        st.metric(
            "Effective",
            "–",
            help=(
                "No effective estimator is needed for the mean: the "
                "Monte Carlo errors of the individual pixels cancel out in the average and the "
                "naive mean is already an unbiased estimator."
            ),
        )
    else:
        st.metric(
            "Effective",
            _fmt_err(eff_v, eff_e),
            help=(
                "The **effective** estimator subtracts the (estimated) "
                "per-pixel Monte Carlo variance, which removes the bias, and "
                "gives a conservative error estimate."
                "See the paper draft for details."
            ),
        )

# Render the noisy images with the same color range as the noise-free
# ones, so the brightness differences are directly comparable.
col_a, col_b = st.columns(2)
with col_a:
    show_gray_image(noisy1, f"Noisy image 1  ({ppp:.1f} photons/pixel)", 0, 255)
with col_b:
    show_gray_image(noisy2, f"Noisy image 2  ({ppp:.1f} photons/pixel)", 0, 255)

st.caption(
    "Random seed for this realization: "
    f"`{st.session_state.mc_seed}`.  Click **Regenerate** for a new random draw."
)

# ======================================================================
# ESTIMATORS: NAIVE vs EFFECTIVE
# ======================================================================
st.divider()
st.subheader("Naive vs. effective estimator")

st.markdown(
    """The **naive** estimator plugs the noisy pixels straight into the
formulas (the error bar is from Gaussian error propagation on the noisy
pixels).  The **effective** estimator corrects for the Monte Carlo noise
in the pixels and gives an honest error bar.

> 📔 **How the effective estimator works is explained in the paper
> draft:** [link to paper draft]
"""
)


# ======================================================================
# USE-CASE: 3D RADIATIVE TRANSPORT CALCULATIONS
# ======================================================================
st.divider()
st.subheader("Use-case: 3D radiative transport calculations")
st.markdown(
    """
A concrete situation where this matters: comparing two images of the
**solar surface irradiance** (in W/m²) — for example, one computed with
a fast **1D** radiative-transport model and one with a full **3D**
model.  The question is how large the difference between the two images
is, i.e. the **RMSD** of the two images.

The problem is the cost.  A 3D Monte Carlo simulation is expensive, and
the standard way to estimate the RMSD — the naive estimator — is
**biased**: the Monte Carlo noise in the pixels inflates the measured
difference.  To get a trustworthy number the usual recipe is to run the
3D simulation again and again with more and more photons until the
naive RMSD stops changing.  Because the MC error scales like
$1/\\sqrt{M}$, that can mean **orders of magnitude more photons**
(and runtime) than the original run.

The **effective estimator** changes the game: it subtracts the
(estimated) per-pixel Monte Carlo variance from the measured
difference, so the RMSD is unbiased **even for a single, relatively
cheap 3D run**.  The error bar tells you exactly how precise that
single-run estimate is — no convergence study needed.  In short: the
effective estimator enables a **much faster evaluation of the RMSD**
between the 1D and 3D images, at the same accuracy.
"""
)

# ======================================================================
# WHAT IS A MONTE CARLO SIMULATION OF RADIATIVE TRANSPORT?
# ======================================================================
st.divider()
with st.expander("📖 What is a Monte Carlo simulation of radiative transport?", expanded=False):
    st.markdown(
        """
Radiative transport asks a simple question: *how much light arrives at a
given point?*  In a real atmosphere the light is scattered, absorbed and
emitted many times, and the exact answer is a high-dimensional integral
that cannot be solved in closed form.

A **Monte Carlo (MC) simulation** answers the question statistically.
Instead of solving the integral directly, we *sample* it:

1. We launch a large number $M$ of **photons** (or "radiative bundles"),
   each carrying a small fraction of the total light.
2. Every photon is traced through the atmosphere.  At each step we draw
   **random numbers** to decide what happens to it:
   * where does it scatter to next?
   * is it absorbed (and if so, how much)?
   * does it leave the domain (and if so, where)?
3. We **count** how many photons (and how much of their weight) arrive
   at each pixel of the output image.

Because the result is built from a *finite* number of random draws, the
answer is only an **estimate** of the true value.  The difference between
the estimate and the true value is the **Monte Carlo error**, and it
scales like

$$
\\sigma_{\\text{MC}} \\;\\propto\\; \\frac{1}{\\sqrt{M}}
$$

where $M$ is the number of photons.  This is the key fact of the whole
app: **halving the error requires 4× the photons (and 4× the runtime)**.

> **In this app** we do not trace individual photons through an
> atmosphere — we use the *same statistical mechanism* in a simpler
> setting.  Each pixel of an image has a "true" brightness $F_j$, and we
> distribute $M$ photons over the pixels with a probability proportional
> to $F_j$.  The pixel value we measure is just the number of photons
> that landed there, rescaled back.  This is exactly the counting
> process that produces MC noise in a real radiative-transfer image, so
> it is the perfect toy model to study the statistics.
        """
    )


# ======================================================================
# UPLOAD YOUR OWN IMAGES
# ======================================================================
st.divider()
st.subheader("Try it with your own images")
st.markdown(
    """
Upload two images of your own.  Each one is **resized to the same
600 × 400 grid** as the example images and converted to **black and
white** (grayscale), so the same Monte Carlo simulation and estimators
apply.  Keep it simple — only the pixel values matter.
"""
)

uploads = st.file_uploader(
    "Upload two images (first = image 1, second = image 2)",
    type=["png", "jpg", "jpeg"],
    accept_multiple_files=True,
)

if uploads and len(uploads) >= 2:
    user1 = load_grayscale_image(Image.open(io.BytesIO(uploads[0].read())))
    user2 = load_grayscale_image(Image.open(io.BytesIO(uploads[1].read())))

    # True values for the user's images
    u_true_V1 = general_spread(user1)
    u_true_V2 = general_spread(user2)
    u_true_RMSD = np.sqrt(general_MSD(user1, user2))
    u_true_mean1 = general_mean(user1)
    u_true_mean2 = general_mean(user2)

    st.markdown("**Your images (noise-free):**")
    ca, cb = st.columns(2)
    with ca:
        show_gray_image(user1, f"Your image 1  ({uploads[0].name})", 0, 255)
    with cb:
        show_gray_image(user2, f"Your image 2  ({uploads[1].name})", 0, 255)

    uc1, uc2, uc3, uc4, uc5 = st.columns(5)
    with uc1:
        st.metric(
            "True RMSD",
            f"{fmt(u_true_RMSD)} grey",
            help=QTY_DEF["RMSD"],
        )
    with uc2:
        st.metric(
            "True Variability image 1",
            f"{fmt(u_true_V1)} grey",
            help=QTY_DEF["Variability image 1"],
        )
    with uc3:
        st.metric(
            "True Variability image 2",
            f"{fmt(u_true_V2)} grey",
            help=QTY_DEF["Variability image 2"],
        )
    with uc4:
        st.metric(
            "True mean image 1",
            f"{fmt(u_true_mean1)} grey",
            help=QTY_DEF["Mean image 1"],
        )
    with uc5:
        st.metric(
            "True mean image 2",
            f"{fmt(u_true_mean2)} grey",
            help=QTY_DEF["Mean image 2"],
        )

    u_ppp = st.slider(
        "Photons per pixel for your images  $M_{\\text{ppp}}$",
        min_value=0.01,
        max_value=50.0,
        value=float(DEFAULT_PPP),
        step=0.01,
        help="Photon budget for the Monte Carlo simulation of your images.  The default 0.4 photons/pixel is the 'realistic noise for 8-bit grayscale' level used in the notebook.",
    )

    u_total_photons = u_ppp * user1.size
    u_runtime_h = u_total_photons * SECONDS_PER_PHOTON / 3600.0
    st.markdown(
        f"Running the Monte Carlo simulation with **{u_ppp:.1f} photons/pixel** "
        f"(**$M = {u_total_photons:,.0f}$ photons** total, "
        f"≈ {u_runtime_h:.2f} h at {SECONDS_PER_PHOTON:.0f} s/photon)…"
    )

    # Same seed as the example section, but the user's own photon budget.
    u_rng = np.random.default_rng(st.session_state.mc_seed)
    u_noisy1, u_var1 = generate_mc_field(user1, u_ppp, rng=u_rng)
    u_noisy2, u_var2 = generate_mc_field(user2, u_ppp, rng=u_rng)

    ca, cb = st.columns(2)
    with ca:
        show_gray_image(
            u_noisy1,
            f"Noisy image 1  ({u_ppp:.1f} photons/pixel)  —  true Variability: {fmt(u_true_V1)} grey",
            0, 255,
        )
    with cb:
        show_gray_image(
            u_noisy2,
            f"Noisy image 2  ({u_ppp:.1f} photons/pixel)  —  true Variability: {fmt(u_true_V2)} grey",
            0, 255,
        )

    # Estimators for the user's images
    u_V_naive1 = general_spread(u_noisy1)
    u_V_naive2 = general_spread(u_noisy2)
    u_V_naive_unc1 = variability_naive_unc(u_noisy1, u_var1)
    u_V_naive_unc2 = variability_naive_unc(u_noisy2, u_var2)
    u_V_eff1 = general_spread_corr(u_noisy1, u_var1)
    u_V_eff2 = general_spread_corr(u_noisy2, u_var2)
    u_V_eff_unc1 = general_std_spread(u_noisy1, u_var1)
    u_V_eff_unc2 = general_std_spread(u_noisy2, u_var2)

    u_RMSD_naive = np.sqrt(general_MSD(u_noisy1, u_noisy2))
    u_RMSD_naive_unc = rmsd_naive_unc(u_noisy1, u_noisy2, u_var1, u_var2)
    u_MSD_eff = general_MSD_corr(u_noisy1, u_noisy2, u_var1, u_var2)
    u_RMSD_eff = np.sqrt(u_MSD_eff) if u_MSD_eff > 0 else float("nan")
    u_RMSD_eff_unc = rmsd_effective_unc(u_noisy1, u_noisy2, u_var1, u_var2)

    # One-row comparison (same layout as the example section):
    # true value | naive estimator | effective estimator.
    u_mean1_naive = general_mean(u_noisy1)
    u_mean2_naive = general_mean(u_noisy2)
    u_mean1_naive_unc = mean_unc(u_noisy1, u_var1)
    u_mean2_naive_unc = mean_unc(u_noisy2, u_var2)

    u_QTY_ROWS = {
        "RMSD": (u_true_RMSD, (u_RMSD_naive, u_RMSD_naive_unc), (u_RMSD_eff, u_RMSD_eff_unc)),
        "Variability image 1": (u_true_V1, (u_V_naive1, u_V_naive_unc1), (u_V_eff1, u_V_eff_unc1)),
        "Variability image 2": (u_true_V2, (u_V_naive2, u_V_naive_unc2), (u_V_eff2, u_V_eff_unc2)),
        "Mean image 1": (u_true_mean1, (u_mean1_naive, u_mean1_naive_unc), (u_mean1_naive, u_mean1_naive_unc)),
        "Mean image 2": (u_true_mean2, (u_mean2_naive, u_mean2_naive_unc), (u_mean2_naive, u_mean2_naive_unc)),
    }
    u_sel = st.radio(
        "Show which quantity? (your images)",
        options=list(u_QTY_ROWS.keys()),
        horizontal=True,
        help="Pick the quantity to compare for your images.",
    )
    u_true_v, (u_naive_v, u_naive_e), (u_eff_v, u_eff_e) = u_QTY_ROWS[u_sel]
    uc_true, uc_naive, uc_eff = st.columns(3)
    with uc_true:
        st.metric("True (noise-free)", f"{fmt(u_true_v)} grey", help=QTY_DEF[u_sel])
    with uc_naive:
        st.metric(
            "Naive",
            _fmt_err(u_naive_v, u_naive_e),
            help=(
                "The **naive** estimator plugs the noisy pixels straight into "
                "the formula (no correction for the Monte Carlo noise in the "
                "pixels).  The error bar is from Gaussian error propagation "
                "on the noisy pixels."
            ),
        )
    with uc_eff:
        if u_sel in ("Mean image 1", "Mean image 2"):
            st.metric(
                "Effective",
                "–",
                help=(
                    "No effective estimator is needed for the mean: the "
                    "Monte Carlo errors of the individual pixels are "
                    "unbiased, so they cancel out in the average and the "
                    "naive mean is already an unbiased estimator.  The "
                    "error bar is the same as for the naive estimator."
                ),
            )
        else:
            st.metric(
                "Effective",
                _fmt_err(u_eff_v, u_eff_e),
                help=(
                    "The **effective** estimator subtracts the (estimated) "
                    "per-pixel Monte Carlo variance, which removes the bias, and "
                    "gives a conservative error estimate."
                    "See the paper draft for details."
                ),
            )
else:
    st.info("Upload two images to run the simulation on your own data.")

# ======================================================================
# HOW MONTE CARLO SIMULATIONS OF IMAGES ARE DONE  +  CREDIT
# ======================================================================
st.divider()
st.subheader("How Monte Carlo simulations of images are done")
st.markdown(
    """
**The example images.** The two example photos were **not taken by the
author**; they are stock images from [Pixabay](https://pixabay.com)
(see the Credit section below for the exact sources and licenses).  For
the lab they are simply **resized to a 600 × 400 grid** and converted to
**grayscale** (one number per pixel, 0 = black, 255 = white).  We then
treat those pixel values as if they were the *true* output of a
radiative-transfer simulation.

**The noisy images.** For each image we run the Monte Carlo photon
simulation described above:

1. Let $F_j$ be the true value of pixel $j$ and $F = \\sum_j F_j$ the
   total "flux" of the image.
2. A pixel $j$ receives a photon with probability
   $p_j = F_j / F$ (bright pixels catch more photons).
3. We draw the number of photons landing in each pixel from a
   **binomial distribution** with $M = M_{\\text{ppp}} \\times N$ total
   photons:  $c_j \\sim \\mathrm{Binomial}(M, p_j)$.
4. The noisy pixel value is the count rescaled back to the original
   units:  $\\tilde F_j = c_j / M \\times F$.

Because the counts are random, the noisy image differs from the true one
by exactly the Monte Carlo noise we want to study.

**How can the variance be determined so precisely from Monte Carlo?**
The key is that the Monte Carlo estimate of each pixel is a **sample
mean** of the contributions $X_i$ of the individual photons:

$$
\\tilde F_j \\;=\\; \\frac{1}{M} \\sum_{i=1}^{M} X_i,
$$

where $X_i$ is the contribution of photon $i$ to pixel $j$ (the photon's
full weight if it landed in pixel $j$, 0 otherwise).  The variance of a
sample mean is the variance of the individual contributions divided by
the sample size, $\\mathrm{Var}(\\tilde F_j) = \\mathrm{Var}(X_i)/M$ —
and the variance of the contributions can be estimated from the **same
single run**, with no extra simulations at all:

$$
\\hat\\sigma_j^2 \\;=\\; \\frac{1}{M-1} \\left( \\sum_{i=1}^{M} X_i^2 \\;-\\; \\frac{\\left(\\sum_{i=1}^{M} X_i\\right)^2}{M} \\right) \\cdot \\frac{1}{M}
$$

This is the **classical sample-variance estimator** — the same one used
in the Monte Carlo radiative-transfer code [MYSTIC](https://elib.dlr.de/59646/1/2009-Mayer_A9RA3_tmp.pdf) to
estimate the statistical uncertainty of every pixel.  In the app it is
implemented in the function `generate_mc_field`: each photon that lands
in pixel $j$ adds its weight to $\\sum_i X_i$ and its squared weight to
$\\sum_i X_i^2$, and the formula above is applied pixel by pixel.  The
result is a per-pixel variance estimate $\\hat\\sigma_j^2$ that is
unbiased and available **for free** from the same simulation that
produced the noisy image — and it is exactly what the *effective*
estimator subtracts out.

> 📚 **Reference:** Mayer, B. (2009). *Monte Carlo methods for radiative
> transfer in atmospheric and oceanic sciences — self-contained
> lecture notes.*  DLR, Report 2009-10.
> [https://elib.dlr.de/59646/1/2009-Mayer_A9RA3_tmp.pdf](https://elib.dlr.de/59646/1/2009-Mayer_A9RA3_tmp.pdf)

---

### Credit

> **The Monte Carlo image simulation, the naive and effective
> estimators, and this interactive app were created
> by Dorothea Schwaerzel.**
>
> The two example photos are stock images from
> [Pixabay](https://pixabay.com), used here only as a neutral grayscale
> test pattern. They are licensed under the [Pixabay Content
> License](https://pixabay.com/service/license-v2/):
>
> - `image1_cat.jpg`: ["Cat" (2022)](https://pixabay.com/photos/cat-7489398/)
> - `image2.jpg`: ["Daisy"](https://cdn.pixabay.com/photo/2026/02/23/11/18/11-18-48-660_960_720.jpg)
"""
)

st.divider()
st.caption(
    "Monte Carlo Image Lab — app and estimators by Dorothea Schwaerzel. "
    "Estimators ported from `methods_paper_draft.ipynb` (section "
    "“1. Image examples”). Example photos: stock images from "
    "[Pixabay](https://pixabay.com), see Credit above for sources."
)
