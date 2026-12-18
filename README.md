# Monte Carlo Image Lab

An interactive web application that demonstrates how **Monte Carlo (photon)
noise** affects image statistics and how the **effective (bias-corrected)
estimator** gives a more reliable value and error bar than the naive
estimator.

This is the interactive supplementary material for:

> Schwaerzel, D. and Mayer, B. (2027, in preparation).
> *Separating Monte Carlo noise from model differences: an effective
> estimator for comparing radiative-transport simulations.*
> *Geosci. Model Dev.*

---

## What the application does

The app treats two grayscale images as if each were the output of a
noise-free radiative-transfer simulation.  It then:

1. **Shows the two example images** (stock photos from [Pixabay](https://pixabay.com)  — see "Example image sources" below) and their
   "true" (noise-free) values: RMSD, Variability, and Mean.
2. **Runs a Monte Carlo photon simulation** on both images at a user-chosen
   photon budget (photons per pixel, 0.01–50).  The result is a pair of
   noisy images.
3. **Compares three estimators** for a user-selected quantity (RMSD,
   Variability image 1/2, Mean image 1/2):
   - **True** — the noise-free value.
   - **Naive** — the noisy pixels plugged straight into the formula, with
     an error bar from Gaussian error propagation.
   - **Effective** — the bias-corrected estimator, which subtracts the
     (estimated) per-pixel Monte Carlo variance and builds the error bar
     from the same per-pixel variances.
4. **Lets the user upload two of their own images** and repeat the whole
   analysis on their own data.

The key message: the naive estimator is **biased** (the MC noise inflates
the measured difference), while the effective estimator is **unbiased**
and gives an conservative error bar from a single run — no convergence study
needed.

---

## Scientific motivation

In Monte Carlo radiative transfer (e.g. MYSTIC, Mayer 2009), photons are
traced individually and counted in surface pixels to estimate irradiance
(W/m²).  When two simulation results are compared using the RMSD, the
Monte Carlo noise in the pixels inflates the measured difference.  The
standard way to get a trustworthy number is to re-run the simulation with
more and more photons until the naive RMSD converges — because the MC
error scales like $1/\sqrt{M}$, this can cost orders of magnitude more
runtime.

The **effective estimator** (introduced in the paper) subtracts the
estimated per-pixel MC variance from the measured difference, so the RMSD
is unbiased even for a single, relatively cheap run.  The error bar tells
you exactly how precise that single-run estimate is.

The app uses a simplified photon-counting model (binomial sampling of
photons over pixels, proportional to pixel brightness) that reproduces the
same statistical mechanism as a real radiative-transfer image.

---

## Monte Carlo methodology

For each image with true pixel values $F_j$ and total flux
$F = \sum_j F_j$:

1. A pixel $j$ receives a photon with probability $p_j = F_j / F$.
2. The number of photons landing in each pixel is drawn from a binomial
   distribution: $c_j \sim \mathrm{Binomial}(M, p_j)$, where
   $M = M_{\text{ppp}} \times N$ is the total photon budget.
3. The noisy pixel value is the count rescaled back:
   $\tilde{F}_j = c_j / M \times F$.
4. The per-pixel variance is estimated from the **same single run** using
   the classical sample-variance estimator (the same one used in MYSTIC):

   $$\hat{\sigma}_j^2 = \frac{1}{M-1}\left(\sum_{i=1}^{M} X_i^2 - \frac{(\sum_{i=1}^{M} X_i)^2}{M}\right) \cdot \frac{1}{M}$$

   where $X_i$ is the contribution of photon $i$ to pixel $j$.

The effective estimator then subtracts $\hat{\sigma}_j^2$ from the
measured quantity to remove the bias.

---

## Project structure

```
streamlit_MCimages_upoadready/
├── app.py              # the Streamlit application
├── image1_cat.jpg      # example image 1 (Pixabay stock photo, not the author's — see "Example image sources")
├── image2.jpg          # example image 2 (Pixabay stock photo, not the author's — see "Example image sources")
├── requirements.txt    # Python dependencies
├── LICENSE             # MIT License
├── .gitignore
└── README.md           # this file
```

---

## Running locally

### Prerequisites

- Python 3.10 or newer
- [pip](https://pypa.org/pip/)

### Steps

```bash
# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate        # Linux / macOS
# .venv\Scripts\activate         # Windows

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the app
streamlit run app.py
```

The app opens in your browser at `http://localhost:8501`.

---

## Using the application

1. **Example images** — scroll down to see the two noise-free example
   images and their true RMSD, Variability, and Mean values.
2. **Noisy Monte Carlo simulations** — adjust the "Photons per pixel"
   slider (0.01–50, default 0.4) to set the noise level.  The estimated
   runtime is shown next to the slider.  Click **Regenerate simulation**
   for a new random realization.
3. **Quantity selector** — use the "Show which quantity?" radio buttons
   to switch between RMSD, Variability image 1/2, and Mean image 1/2.
   The three metric cards (True / Naive / Effective) update accordingly.
4. **Your own images** — scroll to "Try it with your own images", upload
   two images (PNG or JPEG), and repeat the analysis on your own data.
   Each image is resized to a 600 × 400 grid and converted to grayscale.

---

## Limitations

- **Image size:** uploaded images are resized to a fixed 600 × 400 grid
  (240,000 pixels).  Very large uploads are downscaled automatically.
- **Photon budget:** the slider goes up to 50 photons/pixel (12 million
  photons total).  At the default 0.4 photons/pixel the simulation runs
  in well under a second; at 50 photons/pixel it takes a few seconds.
- **Memory:** each simulation allocates a handful of 240,000-element
  float64 arrays (~2 MB each).
- **Simultaneous users:** each user session runs independently.  The
  Monte Carlo simulation is CPU-bound but fast (< 1 s at the default
  photon budget).

---

## References

- Mayer, B. (2009). *Monte Carlo methods for radiative transfer in
  atmospheric and oceanic sciences — self-contained lecture notes.*
  DLR, Report 2009-10.
  [https://elib.dlr.de/59646/1/2009-Mayer_A9RA3_tmp.pdf](https://elib.dlr.de/59646/1/2009-Mayer_A9RA3_tmp.pdf)

- Schwaerzel, D. and Mayer, B. (2027, in preparation). *Separating Monte
  Carlo noise from model differences: an effective estimator for
  comparing radiative-transport simulations.* Geosci. Model Dev.

---

## License

This project is licensed under the [MIT License](LICENSE).

## Credit

The Monte Carlo image simulation, the naive and effective
estimators, and this interactive app were created by
**Dorothea Schwaerzel**.

## Example image sources

The two example photos were **not taken by the author**.  They are stock
images from [Pixabay](https://pixabay.com), used here only as a neutral
grayscale test pattern.  They are licensed under the [Pixabay Content
License](https://pixabay.com/service/license-v2/) and are distributed with
this repository:

| File | Source |
|---|---|
| `image1_cat.jpg` | [Pixabay — "Cat" (2022)](https://pixabay.com/photos/cat-7489398/) |
| `image2.jpg` | [Pixabay stock image](https://cdn.pixabay.com/photo/2026/02/23/11/18/11-18-48-660_960_720.jpg) |
