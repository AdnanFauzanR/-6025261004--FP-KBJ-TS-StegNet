# TSS-StegNet: Architecture and Mathematical Reference

This document provides the complete block-by-block technical and mathematical specification of **TSS-StegNet** (*Tri-Scale Spatial Steganalysis Network*), matching the exact implementation in [src/Model TSS-StegNet/tss_stegnet.py](src/Model%20TSS-StegNet/tss_stegnet.py) and [src/Model TSS-StegNet/tss_engine.py](src/Model%20TSS-StegNet/tss_engine.py).

For the Indonesian technical monograph, see [TSS-StegNet-ID.md](TSS-StegNet-ID.md).

---

## 1. The Spatial Steganalysis Problem

Unlike semantic computer vision tasks that ignore subtle sensor noise to focus on high-contrast object boundaries, spatial image steganalysis suppresses visible image content to detect minute $\pm 1$ intensity perturbations produced by adaptive message embedding.

Let $I_{\text{cover}} \in \{0, 1, \dots, 255\}^{H \times W}$ be an uncompressed grayscale cover image (default $256 \times 256$, or $65{,}536$ pixels). A stego image $I_{\text{stego}}$ is created by embedding a secret bitstream using **Syndrome-Trellis Codes** (**STC**, Filler et al., *IEEE TIFS*, 2011) paired with a content-adaptive distortion function:
- **S-UNIWARD** (Holub et al., *EURASIP J. Information Security*, 2014)
- **WOW** (Holub & Fridrich, *IEEE WIFS*, 2012)
- **HILL** (Li et al., *IEEE ICIP*, 2014)

At low payloads such as `0.1 bpp`, roughly $6{,}554$ bits are embedded across $65{,}536$ pixels; only a small fraction of pixels (predominantly inside textured edges and complex neighborhoods) change by $\pm 1$, while flat areas remain virtually unchanged. TSS-StegNet is strictly *blind* (`content_prior = False`): it receives only the grayscale pixel tensor and no selection-channel side information.

---

## 2. End-to-End Tensor Flow & Complexity

Mini-batches interleave matched cover–stego pairs (`[cover_0, stego_0, cover_1, stego_1, ...]`). A `batch_size` of `32` holds `16` matched pairs. On `256×256` grayscale inputs:

```text
Input I: (B, 1, 256, 256)  [0..255]
  -> SRMTLU (30 x 5x5 Zero-Mean SRM, ReflectPad=2, TLU[-3,3], BatchRenorm2d)
     S: (B, 30, 256, 256)
  -> SharedStem (Conv3x3 30->24, 3x ResidualBlock(24), AvgPool2d(2) + Conv3x3 24->48)
     T: (B, 48, 128, 128)
     |
     +--> Macro Path  (1 full frame)       : CSPVAMStage(48->96) + AvgPool2d + Conv1x1 -> F1 (B,  96, 64, 64)
     +--> Meso Path   (2 vertical halves)  : Siamese CSPCBDIStage(48->96) + AvgPool2d + Conv1x1 -> F2 (2B, 96, 64, 32)
     +--> Micro Path  (4 quadrants)        : Siamese CSPLVGStage(48->96)  + AvgPool2d + Conv1x1 -> F3 (4B, 96, 32, 32)
     |       \--> Pre-neck Auxiliary Heads (train only): 3 x [BRN1d(192) -> Linear(2)]
     v
  -> RegionStat-BiNeck (decoupled 1 <-> 2 <-> 4, zero interpolation)
     N1: (B, 96, 64, 64) | N2: (2B, 96, 64, 32) | P3: (4B, 96, 32, 32)
  -> Head
     - RegionGeMStd per path: N1 -> 192-d, N2 -> 384-d, P3 -> 768-d
     - Linear + LayerNorm + LeakyReLU projections: each -> 64-d (z_m, z_e, z_i)
     - ISqrtCovPool(N1, d=16, 5 Newton-Schulz iters): 136-d -> Linear + LN + LeakyReLU -> 64-d (z_c)
     - Concat [z_m, z_e, z_i, z_c] -> 256-d -> SharedPairDropout(0.2) -> Linear(2)
```

| Component | Output Shape | Parameters | GMAC |
| :--- | :---: | ---: | ---: |
| `SRMTLU` (Zero-Mean SRM + TLU + BRN) | `(B, 30, 256, 256)` | 810 | 0.0492 |
| `SharedStem` (full-resolution residual blocks) | `(B, 48, 128, 128)` | 48,384 | 2.6330 |
| `MacroPath` (`CSP-VAM`, 1 region) | `(B, 96, 64, 64)` | 104,876 | 0.5474 |
| `MesoPath` (`Siamese CSP-CBDI`, 2 halves) | `(2B, 96, 64, 32)` | 109,322 | 0.5568 |
| `MicroPath` (`Siamese CSP-QLVG`, 4 quadrants) | `(4B, 96, 32, 32)` | 109,106 | 0.5851 |
| `RegionStatBiNeck` (`1 ↔ 2 ↔ 4`) | `1/2/4 × 96` | 122,120 | 0.3788 |
| `RegionGeMStd` (3 learnable `p_k`) | `192 / 384 / 768-d` | 3 | 0.0000 |
| `ISqrtCovPool (d=16)` + embed | `64-d` | 10,736 | 0.0063 |
| Per-path projections + joint `FC(2)` | `256-d → 2` | 87,106 | 0.0001 |
| Auxiliary heads (training only) | `3 × (B, 2)` | 2,310 | 0.0000 |
| **Total (Training)** | — | **594,773** | — |
| **Total (Inference)** | — | **592,463** | **4.7565** |

*Direct forward-pass profiling on `256×256` yields `4.7565` GMAC (individual row GMACs are rounded to 4 decimal places).*

---

## 3. Front-End (`SRMTLU`) & Shared Stem (`SharedStem`)

### 3.1 Zero-Mean 5×5 SRM Filters, TLU, and Batch Renormalization

The front-end initializes 30 high-pass $5 \times 5$ Spatial Rich Model (SRM) filters from `SRM_Kernels.npy` (Fridrich & Kodovsky, *IEEE TIFS*, 2012; trainable initialization following Ye-Net, Ye et al., *IEEE TIFS*, 2017), normalized per kernel and applied via reflection padding (`padding=2`, `padding_mode="reflect"`).

To prevent DC brightness drift during gradient updates, `ZeroMeanConv2d` centers every kernel on the fly before convolution:

$$\widetilde{K}_m = K_m - \frac{1}{25}\sum_{u,v} K_m[u,v], \qquad R = \widetilde{K} * I_{\text{pad}}$$

Responses are symmetrically clipped using a Truncated Linear Unit (`TLU`, $T = 3.0$) and normalized via **Batch Renormalization** (`BatchRenorm2d`, Ioffe, *NeurIPS*, 2017):

$$S = \mathrm{BRN}\!\left(\mathrm{clip}(R, -T, T)\right), \quad T = 3.0$$

Note on `BatchRenorm`: training computes FP32 mini-batch moments $(\mu_{\mathcal{B}}, \sigma_{\mathcal{B}})$ and stop-gradient correction factors $(r, d)$ clipped to $[1/r_{\max}(t), r_{\max}(t)]$ and $[-d_{\max}(t), d_{\max}(t)]$, ramping linearly after warmup (`renorm_warmup_epochs = 5`, `renorm_ramp_epochs = 15`) up to $r_{\text{limit}} = 3.0$, $d_{\text{limit}} = 5.0$ with EMA momentum `0.01`.

### 3.2 Full-Resolution Shared Stem

`SharedStem` operates at full `256×256` resolution before any pooling or region splitting:
1. `ConvBNAct(30 → 24, 3×3, s=1)`
2. Three `ResidualBlock(24)` blocks preserving full `256×256` spatial detail
3. Anti-aliased downsampling `_make_avgpool_down(24 → 48)`: `AvgPool2d(2, 2) → Conv3×3(24 → 48, s=1) → BRN → LeakyReLU(0.2)`

Output: $T \in \mathbb{R}^{B \times 48 \times 128 \times 128}$.

---

## 4. Tri-Scale Parallel Branches (`csp_blocks = 1`)

Each branch uses a single Cross-Stage Partial (CSP) stage (`csp_blocks = 1`) followed by `AvgPool2d(2, 2) → Conv3×3(s=1)` and a resolution-preserving `1×1` transition (`_make_transition_1x1`), bringing all three branches to `64×64` equivalent resolution (`96` channels) without losing spatial localization.

### 4.1 Macro Path (`MacroPath`, 1 full frame)

Processes the intact tensor $T \in \mathbb{R}^{B \times 48 \times 128 \times 128}$ using **Variance Attention Module** (`VAM`). Unlike squeeze-and-excitation average pooling (which collapses toward zero on zero-mean residuals), `VAM` gates channels by spatial log-variance computed in FP32:

$$v = \ln\!\big(1 + \mathrm{Var}_s(X)\big), \qquad a = \sigma\!\Big(W_2\,\phi\!\big(W_1\,\mathrm{LN}(v)\big)\Big)$$

$$\mathrm{VAM}(X) = X \odot (1 + s_v \cdot a)$$

where $\phi$ is `LeakyReLU(0.2)` and $s_v$ is a learnable scalar initialized to `0.5`. Output: $F_1 \in \mathbb{R}^{B \times 96 \times 64 \times 64}$.

### 4.2 Meso Path (`MesoPath`, 2 vertical halves, Siamese)

Splits $T$ vertically into left and right halves $T_L, T_R \in \mathbb{R}^{B \times 48 \times 128 \times 64}$ stacked along the batch axis. Inside the stage, **Cross-Branch Differential Interaction** (`CBDI`) combines spatial disparity with alignment-invariant channel log-variance disparity:

$$\Delta_s = \mathrm{BRN}\!\Big(\mathrm{Conv}_{1\times 1}\big(|F_L - F_R|\big)\Big)$$

$$\Delta_v = W_m\,\mathrm{LN}\!\Big(\big|\ln(1 + \mathrm{Var}_s(F_L)) - \ln(1 + \mathrm{Var}_s(F_R))\big|\Big)$$

$$M = s_m\,\sigma(\Delta_s + \Delta_v), \qquad F_L' = F_L \odot (1 + M), \qquad F_R' = F_R \odot (1 + M)$$

with learnable scalar $s_m$ initialized to `0.5`. The branch outputs unmerged Siamese features $F_2 \in \mathbb{R}^{2B \times 96 \times 64 \times 32}$.

### 4.3 Micro Path (`MicroPath`, 4 quadrants, Siamese)

Splits $T$ into four non-overlapping quadrants $T_q \in \mathbb{R}^{B \times 48 \times 64 \times 64}$ ($q = 1,\dots,4$) stacked along the batch axis. Each CSP block applies **Quadrant-aware Local Variance Gating** (`Q-LVG`), computing exact valid-pixel `3×3` neighbor variance (`count_include_pad=False` via custom `_LocalVariance` autograd) so zero-padding borders never distort edge statistics:

$$v_q = \ln\!\big(1 + \mathrm{Var}_{3\times 3}(X_q)\big), \qquad v_{q,\mathrm{rel}} = v_q - \bar{v}_q$$

$$g_q = \sigma\!\Big(\mathrm{BRN}\!\big(\mathrm{Conv}_{1\times 1}([v_q, v_{q,\mathrm{rel}}])\big)\Big), \qquad \mathrm{Q\text{-}LVG}(X_q) = X_q \odot (1 + s_q \cdot g_q)$$

where $\bar{v}_q$ is the spatial mean of $v_q$ inside quadrant $q$ alone (zero cross-quadrant leakage) and $s_q$ is initialized to `0.5`. Output: $F_3 \in \mathbb{R}^{4B \times 96 \times 32 \times 32}$.

---

## 5. Interpolation-Free `RegionStat-BiNeck`

`RegionStatBiNeck` couples the three scales across exact spatial partitions (`1 ↔ 2 ↔ 4`) with zero bilinear upsampling or interpolation.

- **Top-down variance gating** (`RegionVarianceGate`, exact child-region slicing):
  - $P_2 = F_2 \odot \big(1 + G_1(\mathcal{S}_{1\to 2}(F_1))\big)$
  - $P_3 = F_3 \odot \big(1 + G_2(\mathcal{S}_{2\to 4}(P_2)) + G_{1\to 3}(\mathcal{S}_{1\to 4}(F_1))\big)$
  (initial gate scales: `0.5` for $G_1$, `0.25` for $G_2$ and $G_{1\to 3}$).
- **Bottom-up region-isolated Evidence fusion**:
  Each `Evidence` block uses a `1×1 (96 → 48)` bottleneck followed by `3×3 (48 → 96)` applied strictly inside each region before exact spatial reassembly ($\mathcal{R}$). Features are merged via EfficientDet-style `FastNormalizedFusion`:

$$\mathrm{Fuse}(X_1, \dots, X_K) = \sum_{i=1}^{K} \frac{\mathrm{ReLU}(w_i)}{\sum_{j=1}^{K}\mathrm{ReLU}(w_j) + \varepsilon} X_i, \quad \varepsilon = 10^{-4}$$

$$N_2 = \mathrm{Fuse}_2\!\big(P_2,\, \mathcal{R}_{4\to 2}(E_3(F_3))\big)$$

$$N_1 = \mathrm{Fuse}_1\!\big(F_1,\, \mathcal{R}_{2\to 1}(E_2(N_2)),\, \mathcal{R}_{4\to 1}(E_3(F_3))\big)$$

The neck returns decoupled refined maps $(N_1, N_2, P_3)$ to the pooling head. For two-branch ablations (`active_paths`), the neck automatically instantiates only the matching gate, evidence block, and 2-input fusion.

---

## 6. Pooling Head & Training Objective

### 6.1 Order-1 Pooling (`RegionGeMStd`)

Each refined region map is summarized in FP32 by concatenating learnable Generalized Mean (`GeM`, initialized at $p_0 = 2.5$, clamped to $(1, 6]$) and spatial standard deviation ($\varepsilon = 10^{-4}$):

$$\mathrm{GeM}(X_c) = \left(\frac{1}{hw}\sum_{i,j} \max(|X_c(i,j)|, \varepsilon)^p\right)^{1/p}, \qquad \mathrm{Std}(X_c) = \sqrt{\mathrm{Var}_s(X_c) + \varepsilon}$$

Per-branch concatenated region vectors (`192-d` Macro, `384-d` Meso, `768-d` Micro) are projected through `Linear → LayerNorm → LeakyReLU(0.2)` into `64-d` embeddings $z_m, z_e, z_i$.

### 6.2 Order-2 Covariance Pooling (`ISqrtCovPool`)

To capture cross-channel second-order correlations, $N_1$ is projected to $d = 16$ channels (`Conv1×1 → BRN → LeakyReLU(0.2)`), centered into $Z \in \mathbb{R}^{16 \times 4096}$, formed into $\Sigma = \frac{1}{4096}ZZ^\top + \varepsilon I$, and passed through 5 trace-normalized Newton–Schulz iterations in FP32:

$$Y_0 = \frac{\Sigma}{\mathrm{tr}(\Sigma)}, \quad Q_0 = I$$

$$Y_{t+1} = \frac{1}{2}Y_t(3I - Q_t Y_t), \quad Q_{t+1} = \frac{1}{2}(3I - Q_t Y_t)Q_t, \quad \Sigma^{1/2} \approx Y_5\sqrt{\mathrm{tr}(\Sigma)}$$

The upper triangle (`136-d`) is projected via `LayerNorm → Linear(136 → 64) → LeakyReLU(0.2)` to $z_c$.

### 6.3 Classification Head & Loss

Embeddings $[z_m, z_e, z_i, z_c] \in \mathbb{R}^{256}$ pass through `SharedPairDropout(p = 0.2)` (sampling one identical dropout mask per cover–stego pair during training) and a linear classifier producing 2 logits $\hat{y}$. Pre-neck auxiliary heads supervise $(F_1, F_2, F_3)$ during training only ($\lambda_{\text{aux}} = 0.3$):

$$\mathcal{L} = \mathcal{L}_{\text{CE}}(\hat{y}, y) + \frac{\lambda_{\text{aux}}}{K}\sum_{k=1}^{K}\mathcal{L}_{\text{CE}}(\hat{y}_k, y)$$

---

## 7. Experimental Protocol & Verified Results (`seed=29`)

### 7.1 Training Configuration

- **Dataset:** BOSSbase 1.01 resized to `256×256` grayscale (MATLAB bicubic), split `6:1:3` (`6,000` train / `1,000` val / `3,000` test pairs, `Dataset/Splits/256x256/split-29-matlab.csv`).
- **Curriculum schedule:** `0.4 bpp` (`150` epochs, `lr=5e-4`, warmup `5`, ES skip `75`, patience `30`) → `0.2 bpp` (`75` epochs, `lr=2e-4`, warmup `3`, ES skip `35`, patience `20`) → `0.1 bpp` (`90` epochs, `lr=1.5e-4`, warmup `3`, ES skip `40`, patience `25`).
- **Optimization:** `AdamW` (`weight_decay = 1e-4`, `srm_lr_mult = 0.1`, `grad_clip = 1.0`), cosine LR decay (`min_lr = 1e-6`), `EMA` (`decay = 0.995`), `batch_size = 32` (`16` pairs), `AMP FP16` with `GradScaler`, `channels_last` (NHWC), checkpoint selection on `Val ROC-AUC`.

### 7.2 Validation Ablation (`S-UNIWARD 0.4 bpp`, 1,000 pairs)

| ID | Variant | BiNeck | Epoch | Val Acc (%) | Val AUC (%) | TPR@5% (%) | Params (Infer) | GMAC |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | ---: | ---: |
| V1 | Macro only | No | 106 | 94.30 | 99.024 | 93.40 | 177,545 | 3.2358 |
| V2 | Meso only | No | 126 | 93.70 | 98.806 | 92.90 | 194,279 | 3.2452 |
| V3 | Micro only | No | 103 | 94.20 | 98.942 | 92.70 | 218,639 | 3.2736 |
| V4 | Macro + Meso | No | 113 | 93.75 | 98.966 | 93.50 | 311,764 | 3.7926 |
| V5 | Macro + Meso | Yes | 106 | 93.90 | 99.045 | 93.50 | 367,927 | 3.9818 |
| V6 | Macro + Micro | No | 108 | 93.85 | 98.841 | 92.30 | 336,124 | 3.8210 |
| V7 | Macro + Micro | Yes | 120 | 93.85 | 99.023 | 92.30 | 392,287 | 4.0101 |
| V8 | Meso + Micro | No | 106 | 93.70 | 98.995 | 93.00 | 352,858 | 3.8304 |
| V9 | Meso + Micro | Yes | 125 | 93.45 | 98.888 | 91.70 | 409,021 | 4.0196 |
| V10 | All three (no neck) | No | 128 | 93.80 | 99.023 | 92.70 | 470,343 | 4.3778 |
| **V11** | **TSS-StegNet (Full)** | **Yes** | **114** | **94.70** | **99.100** | **94.70** | **592,463** | **4.7565** |

### 7.3 Held-Out Test Benchmarks (3,000 pairs × 9 settings)

| Algorithm | Payload | Acc (%) | AUC (%) | wAUC (%) | TPR@5% (%) | TPR@1% (%) | Pair Acc (%) | Logit Bias |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| S-UNIWARD | 0.4 | 93.25 | 98.87 | 99.19 | 91.20 | 84.00 | 98.50 | 0.96 |
| S-UNIWARD | 0.2 | 85.50 | 94.83 | 96.31 | 73.47 | 61.67 | 96.70 | 0.95 |
| S-UNIWARD | 0.1 | 75.07 | 85.71 | 89.70 | 49.23 | 34.43 | 93.27 | 0.93 |
| WOW | 0.4 | 94.05 | 98.99 | 99.28 | 92.63 | 83.87 | 98.70 | 1.08 |
| WOW | 0.2 | 87.83 | 96.37 | 97.40 | 78.97 | 67.07 | 96.97 | 0.93 |
| WOW | 0.1 | 80.17 | 90.81 | 93.42 | 61.03 | 47.37 | 92.63 | 0.98 |
| HILL | 0.4 | 91.40 | 97.99 | 98.57 | 86.30 | 76.40 | 97.97 | 0.90 |
| HILL | 0.2 | 82.95 | 93.20 | 95.14 | 68.03 | 55.43 | 95.97 | 1.04 |
| HILL | 0.1 | 74.10 | 85.02 | 89.22 | 47.10 | 36.90 | 89.50 | 0.93 |

**Mean across all 9 benchmarks:**

| Model | Mean Acc (%) | Mean AUC (%) | Mean wAUC (%) | Mean TPR@5% (%) | Mean TPR@1% (%) | Mean Logit Bias | Params (Infer) | GMAC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: |
| **TSS-StegNet** | **84.92** | **93.53** | **95.36** | **72.00** | **60.79** | **0.97** | **592,463** | **4.7565** |
| FA-CLNet | 84.17 | 92.96 | 94.89 | 69.78 | 55.19 | 1.96 | 610,706 | 6.1511 |
| SRNet | 83.18 | 92.06 | 94.26 | 67.97 | 54.46 | 1.74 | 4,779,616 | 5.9517 |
| SiaStegNet | 83.18 | 91.60 | 93.89 | 65.75 | 50.42 | 2.38 | 706,828 | 7.1599 |

### 7.4 Curriculum vs Independent From-Scratch Training

| Algorithm | Payload | Cur. Acc (%) | Indep. Acc (%) | ΔAcc (pp) | Cur. AUC (%) | Indep. AUC (%) | ΔAUC (pp) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| S-UNIWARD | 0.2 | 85.50 | 84.88 | +0.62 | 94.83 | 94.46 | +0.36 |
| S-UNIWARD | 0.1 | 75.07 | 75.05 | +0.02 | 85.71 | 85.37 | +0.34 |
| WOW | 0.2 | 87.83 | 87.58 | +0.25 | 96.37 | 96.28 | +0.09 |
| WOW | 0.1 | 80.17 | 79.47 | +0.70 | 90.81 | 90.43 | +0.39 |
| HILL | 0.2 | 82.95 | 82.70 | +0.25 | 93.20 | 92.98 | +0.22 |
| HILL | 0.1 | 74.10 | 74.23 | −0.13 | 85.02 | 84.98 | +0.05 |
