# Compressed Sensing — Image Reconstruction

A educational implementation of **Compressed Sensing** applied to image reconstruction in Python. The pipeline compresses image patches through random measurements, quantizes those measurements, then reconstructs the original image by exploiting the sparsity of the signal in the DCT domain.

---

## How it works

```
x (64 pixels)  ──[Φ]──▶  y (32 measurements)  ──[quant.]──▶  ỹ  ──[OMP]──▶  x̂
```

| Symbol | Role | In the code |
|--------|------|-------------|
| **x** | flattened image patch (n × 1) | `patch.flatten()` |
| **Φ** | Gaussian measurement matrix (m × n) | `np.random.randn(m, n)` |
| **y = Φx** | compressed measurements (m × 1) | `Phi @ x` |
| **Ψ** | DCT basis, sparsity domain (n × n) | `build_dct_basis(n)` |
| **A = ΦΨ** | combined sensing matrix | `Phi @ Psi` |
| **ŝ** | reconstructed DCT coefficients (OMP) | `orthogonal_mp(...)` |
| **x̂ = Ψŝ** | reconstructed patch | `Psi @ s_hat` |

Reconstruction is possible thanks to **sparsity**: an 8×8 patch only uses ~6 significant DCT coefficients out of 64. OMP recovers those coefficients from just 32 measurements, which is guaranteed by the **RIP theorem** as long as `m ≥ C · k · log(n/k)`.

---

## Installation

```bash
git clone https://github.com/m-tahri/compressed-sensing.git
cd compressed-sensing
pip install numpy scikit-image scikit-learn scipy matplotlib
```

---

## Usage

```bash
python compressed_sensing.py
```

By default the script uses the `astronaut` image from scikit-image. To use your own PNG image:

```python
# In compressed_sensing.py, replace:
image = color.rgb2gray(data.astronaut()).astype(np.float64)

# With:
from skimage import io
image = io.imread("your_image.png").astype(np.float64) / 255.0
```

---

## Parameters

All parameters are grouped at the top of the file:

```python
PATCH_SIZE    = 8     # patch size (8×8 = 64 pixels)
SAMPLING_RATE = 0.5   # fraction of measurements kept (0.5 → 32/64)
SPARSITY      = 6     # number of non-zero coefficients for OMP
N_BITS        = 6     # quantization resolution of measurements
```

| Parameter | Effect on quality | Effect on compression |
|-----------|------------------|-----------------------|
| `SAMPLING_RATE` ↑ | PSNR ↑ | compression ratio ↓ |
| `SPARSITY` ↑ | PSNR ↑ (up to RIP threshold) | — |
| `N_BITS` ↑ | PSNR ↑ | compression ratio ↓ |

---

## Results

With default parameters on a 256×256 image:

| Metric | Value |
|--------|-------|
| Measurements kept | 32 / 64 (50%) |
| Quantization | 6 bits |
| Data reduction | ~62% |
| PSNR | ~23 dB |

---

## Project structure

```
compressed-sensing/
├── compressed_sensing.py   # main script
└── README.md
```

---

## Possible improvements

- **Haar wavelets** — replace `build_dct_basis` with a `pywt.dwt2` basis for +2 to +4 dB on images with sharp edges
- **Total Variation minimization** — replace OMP with TV minimization via `skimage.restoration` to better preserve contours
- **Overlapping patches** — use a 50% stride with a Hann window to eliminate block artifacts
- **K-SVD** — learn a dictionary adapted to the image for optimal sparsity

---

## References

- Candès, E. & Donoho, D. (2006). *Compressed sensing*. IEEE Transactions on Information Theory.
- Mallat, S. (2009). *A Wavelet Tour of Signal Processing*. Academic Press.
- Tropp, J. & Gilbert, A. (2007). *Signal Recovery from Random Measurements via Orthogonal Matching Pursuit*. IEEE Transactions on Information Theory.
