import numpy as np
import matplotlib.pyplot as plt
from skimage import color, data
from skimage import io
from sklearn.linear_model import orthogonal_mp
from scipy.fftpack import dct

# ──────────────────────────────────────────────
# PARAMETERS
# ──────────────────────────────────────────────
PATCH_SIZE    = 8       # patch 8×8 = 64 pixels
SAMPLING_RATE = 0.50    # 50% of measurements kept
SPARSITY      = 6       # number of non-zero coefficients for OMP
N_BITS        = 6       # bits for measurement quantization

# ──────────────────────────────────────────────
# IMAGE
# ──────────────────────────────────────────────
image = color.rgb2gray(data.astronaut()).astype(np.float64)
#image = color.rgb2gray(io.imread("bat_500x763.jpg")).astype(np.float64)

# image = image[:256, :256]   [Optional] : crop image to speed up testing
H, W  = image.shape

n = PATCH_SIZE ** 2                # flattened patch size: 64
m = int(SAMPLING_RATE * n)         # number of measurements: 32

# ──────────────────────────────────────────────
# MATRICES
# ──────────────────────────────────────────────
np.random.seed(0)

# Measurement matrix (m×n) — random Gaussian
Phi = np.random.randn(m, n) / np.sqrt(m)

# Sparsity basis (n×n) — DCT-II column by column
def build_dct_basis(n: int) -> np.ndarray:
    """Returns the DCT-II matrix of size n×n (columns = atoms)."""
    D = dct(np.eye(n), axis=0, norm="ortho")   # D[k, i] = DCT_k(e_i)
    return D.T                                  # columns = basis vectors

Psi = build_dct_basis(n)

# Sensing matrix A (m×n)
A = Phi @ Psi

# Column normalization (required by scikit-learn's OMP)
col_norms          = np.linalg.norm(A, axis=0)
col_norms[col_norms == 0] = 1.0
A_norm             = A / col_norms

# ──────────────────────────────────────────────
# QUANTIZATION (uniform scalar)
# ──────────────────────────────────────────────
def quantize(y: np.ndarray, n_bits: int) -> np.ndarray:
    """Uniformly quantizes vector y to n_bits bits."""
    levels = 2 ** n_bits - 1
    lo, hi = y.min(), y.max()
    if hi == lo:
        return y.copy()
    y_norm  = (y - lo) / (hi - lo)                # -> [0, 1]
    y_q     = np.round(y_norm * levels) / levels  # quantization
    return y_q * (hi - lo) + lo                   # -> original scale

# ──────────────────────────────────────────────
# COMPRESSION  (patch by patch)
# ──────────────────────────────────────────────
reconstructed = np.zeros_like(image)

for i in range(0, H, PATCH_SIZE):
    for j in range(0, W, PATCH_SIZE):
        patch = image[i:i+PATCH_SIZE, j:j+PATCH_SIZE]
        if patch.shape != (PATCH_SIZE, PATCH_SIZE):
            continue

        x = patch.flatten()

        # 1) MEASUREMENT  :  y = Phi * x
        y = Phi @ x

        # 2) QUANTIZATION of measurements  (simulates compressed storage)
        y_q = quantize(y, N_BITS)

        # 3) RECONSTRUCTION via OMP  (sparse recovery)
        #    Find s such that  A_norm s ≈ y_q  with at most SPARSITY non-zero terms
        s_norm = orthogonal_mp(A_norm, y_q, n_nonzero_coefs=SPARSITY)

        # Undo column normalization
        s_hat = s_norm / col_norms

        # Back to image space  :  x̂ = Psi * s
        x_rec = Psi @ s_hat
        reconstructed[i:i+PATCH_SIZE, j:j+PATCH_SIZE] = x_rec.reshape(PATCH_SIZE, PATCH_SIZE)

reconstructed = np.clip(reconstructed, 0, 1)

# ──────────────────────────────────────────────
# METRICS
# ──────────────────────────────────────────────
mse  = np.mean((image - reconstructed) ** 2)
psnr = 10 * np.log10(1.0 / mse) if mse > 0 else float("inf")

ratio = (m * N_BITS) / (n * 8)    # compressed bits / original bits (8 bits)

print("=" * 45)
print(f"  Patch size           : {PATCH_SIZE}×{PATCH_SIZE} = {n} pixels")
print(f"  Measurements kept    : {m}/{n}  ({SAMPLING_RATE*100:.0f} %)")
print(f"  Quantization         : {N_BITS} bits")
print(f"  Compression ratio    : {ratio:.2f}  ({(1-ratio)*100:.0f} % reduction)")
print(f"  OMP sparsity (k)     : {SPARSITY}")
print(f"  PSNR                 : {psnr:.2f} dB")
print("=" * 45)

# ──────────────────────────────────────────────
# DISPLAY
# ──────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Compressed Sensing — simple demo", fontsize=14, fontweight="bold")

axes[0].imshow(image, cmap="gray", vmin=0, vmax=1)
axes[0].set_title("Original image\n(8 bits/pixel)")
axes[0].axis("off")

axes[1].imshow(reconstructed, cmap="gray", vmin=0, vmax=1)
axes[1].set_title(
    f"Reconstructed image\n"
    f"Measurements: {SAMPLING_RATE*100:.0f}%  |  Quant.: {N_BITS} bits  |  PSNR: {psnr:.1f} dB"
)
axes[1].axis("off")

plt.tight_layout()
plt.savefig("compressed_sensing_result.png", dpi=150, bbox_inches="tight")
plt.show()
