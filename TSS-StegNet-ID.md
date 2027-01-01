# Monograf Teknis & Formulasi Matematis TSS-StegNet (*Tri-Scale Spatial Steganalysis Network*)

Dokumen ini menyajikan spesifikasi teknis, alur tensor, penurunan rumus matematis, serta hasil evaluasi terverifikasi **TSS-StegNet** (*Tri-Scale Spatial Steganalysis Network*), sesuai implementasi eksak pada [src/Model TSS-StegNet/tss_stegnet.py](src/Model%20TSS-StegNet/tss_stegnet.py) dan [src/Model TSS-StegNet/tss_engine.py](src/Model%20TSS-StegNet/tss_engine.py).

Untuk versi bahasa Inggris, lihat [TSS-StegNet-EN.md](TSS-StegNet-EN.md).

---

## Bab 1. Masalah Steganalisis Spasial Adaptif

Berbeda dari *computer vision* umum yang menekan *noise* berfrekuensi tinggi agar invarian terhadap variasi sensor, steganalisis spasial bekerja berlawanan arah: menekan konten semantik foto alami (*cover content*) untuk mengungkap gangguan mikroskopis sebesar $\pm 1$ tingkat keabuan akibat penyisipan pesan rahasia.

Misalkan citra *cover grayscale* 8-bit dinotasikan sebagai $I_{\text{cover}} \in \{0, 1, \dots, 255\}^{H \times W}$ ($H = W = 256$, total $65{,}536$ piksel). Algoritma steganografi adaptif menyisipkan pesan biner sepanjang $L = \alpha \cdot H \cdot W$ bit menggunakan **Syndrome-Trellis Codes** (**STC**, Filler et al., *IEEE TIFS*, 2011) dan fungsi biaya distorsi $\rho_{i,j}$:
- **S-UNIWARD** (Holub et al., *EURASIP J. Information Security*, 2014): memanfaatkan *directional wavelet filter bank* untuk menjaga konsistensi perubahan pada area bertekstur.
- **WOW** (Holub & Fridrich, *IEEE WIFS*, 2012): menggabungkan residu filter *wavelet* lintas arah melalui norma $L^{-1}$.
- **HILL** (Li et al., *IEEE ICIP*, 2014): memadukan satu filter *high-pass* dengan dua filter *low-pass* sehingga modifikasi mengelompok di kantong tekstur padat.

Pada *payload* rendah seperti `0.1 bpp` ($L \approx 6{,}554$ bit), hanya sebagian kecil piksel di wilayah bertekstur tinggi yang bergeser sebesar $\pm 1$, sementara area datar nyaris tidak berubah. **TSS-StegNet** beroperasi secara *blind* murni (`content_prior = False`), tanpa masukan *selection channel* ataupun informasi tambahan selain citra *grayscale*.

---

## Bab 2. Ikhtisar Arsitektur & Alur Tensor

Pada *batch* berpasangan (`[cover_0, stego_0, cover_1, stego_1, ...]`), `batch_size = 32` terdiri atas `16` pasang *cover–stego*. Diagram alur tensor untuk masukan `256×256`:

```text
Input I: (B, 1, 256, 256)  [0..255]
  -> SRMTLU (30 x 5x5 Zero-Mean SRM, ReflectPad=2, TLU[-3,3], BatchRenorm2d)
     S: (B, 30, 256, 256)
  -> SharedStem (Conv3x3 30->24, 3x ResidualBlock(24), AvgPool2d(2) + Conv3x3 24->48)
     T: (B, 48, 128, 128)
     |
     +--> Macro Path  (1 bingkai penuh)    : CSPVAMStage(48->96) + AvgPool2d + Conv1x1 -> F1 (B,  96, 64, 64)
     +--> Meso Path   (2 paruh vertikal)   : Siamese CSPCBDIStage(48->96) + AvgPool2d + Conv1x1 -> F2 (2B, 96, 64, 32)
     +--> Micro Path  (4 kuadran)          : Siamese CSPLVGStage(48->96)  + AvgPool2d + Conv1x1 -> F3 (4B, 96, 32, 32)
     |       \--> Auxiliary Heads (train only): 3 x [BRN1d(192) -> Linear(2)]
     v
  -> RegionStat-BiNeck (terkopel bebas interpolasi, 1 <-> 2 <-> 4)
     N1: (B, 96, 64, 64) | N2: (2B, 96, 64, 32) | P3: (4B, 96, 32, 32)
  -> Head
     - RegionGeMStd per jalur: N1 -> 192-d, N2 -> 384-d, P3 -> 768-d
     - Proyeksi Linear + LayerNorm + LeakyReLU: masing-masing -> 64-d (z_m, z_e, z_i)
     - ISqrtCovPool(N1, d=16, 5 iterasi Newton-Schulz): 136-d -> Linear + LN + LeakyReLU -> 64-d (z_c)
     - Concat [z_m, z_e, z_i, z_c] -> 256-d -> SharedPairDropout(0.2) -> Linear(2)
```

| Komponen | Dimensi Keluaran | Parameter | GMAC |
| :--- | :---: | ---: | ---: |
| `SRMTLU` (Zero-Mean SRM + TLU + BRN) | `(B, 30, 256, 256)` | 810 | 0.0492 |
| `SharedStem` (blok residual resolusi penuh) | `(B, 48, 128, 128)` | 48,384 | 2.6330 |
| `MacroPath` (`CSP-VAM`, 1 region) | `(B, 96, 64, 64)` | 104,876 | 0.5474 |
| `MesoPath` (`Siamese CSP-CBDI`, 2 paruh) | `(2B, 96, 64, 32)` | 109,322 | 0.5568 |
| `MicroPath` (`Siamese CSP-QLVG`, 4 kuadran) | `(4B, 96, 32, 32)` | 109,106 | 0.5851 |
| `RegionStatBiNeck` (`1 ↔ 2 ↔ 4`) | `1/2/4 × 96` | 122,120 | 0.3788 |
| `RegionGeMStd` (3 parameter `p_k`) | `192 / 384 / 768-d` | 3 | 0.0000 |
| `ISqrtCovPool (d=16)` + embed | `64-d` | 10,736 | 0.0063 |
| Proyeksi per jalur + *joint* `FC(2)` | `256-d → 2` | 87,106 | 0.0001 |
| Auxiliary Heads (*train only*) | `3 × (B, 2)` | 2,310 | 0.0000 |
| **Total (Training)** | — | **594,773** | — |
| **Total (Inference)** | — | **592,463** | **4.7565** |

*Pengukuran langsung pada forward pass `256×256` menghasilkan `4.7565` GMAC (selisih kecil terhadap penjumlahan baris berasal dari pembulatan 4 angka desimal per komponen).*

---

## Bab 3. Front-End (`SRMTLU`) & Shared Stem

### 3.1 Filter 5×5 SRM *Zero-Mean*, TLU, dan Batch Renormalization

Lapisan awal diinisialisasi dengan 30 kernel *high-pass* `5×5` **Spatial Rich Model (SRM)** dari `SRM_Kernels.npy` (Fridrich & Kodovský, *IEEE TIFS*, 2012; inisialisasi terlatih mengikuti Ye-Net, Ye et al., *IEEE TIFS*, 2017) dengan `padding_mode="reflect"` (`padding=2`) untuk mencegah tepi buatan di perbatasan citra.

Kelas `ZeroMeanConv2d` menjaga setiap kernel selalu berjumlah nol saat *forward pass* sehingga komponen kecerahan DC tidak bocor ke *TLU*:

$$\widetilde{K}_m = K_m - \frac{1}{25}\sum_{u,v} K_m[u,v], \qquad R = \widetilde{K} * I_{\text{pad}}$$

Residu kemudian dipangkas secara simetris oleh *Truncated Linear Unit* (`TLU`, $T = 3.0$) dan dinormalisasi dengan **Batch Renormalization** (`BatchRenorm2d`, Ioffe, *NeurIPS*, 2017):

$$S = \mathrm{BRN}\!\left(\mathrm{clip}(R, -T, T)\right), \quad T = 3.0$$

*Ilustrasi numerik (`Square 3×3`):* Pada petak *cover* rata bernilai `100`, respons konvolusi bernilai tepat `0`. Jika satu piksel tengah diubah oleh steganografi menjadi `101` (`+1`), bobot pusat `-4` menghasilkan lonjakan residu `-4` terhadap latar nol.

Konfigurasi default `BatchRenorm2d`: momen dihitung dalam FP32, *warmup* `5` *epoch* diikuti *ramp* linear `15` *epoch* menuju batas $r_{\max} = 3.0$ dan $d_{\max} = 5.0$ dengan momentum EMA `0.01`.

### 3.2 Shared Residual Stem

`SharedStem` mengekstrak korelasi residu spasial pada resolusi penuh `256×256` sebelum penyusutan spasial:
1. `ConvBNAct(30 → 24, 3×3, s=1)`
2. Tiga blok `ResidualBlock(24)` pada resolusi `256×256`
3. *Downsampling anti-aliased*: `AvgPool2d(2, 2) → Conv3×3(24 → 48, s=1) → BRN → LeakyReLU(0.2)`

Keluaran: $T \in \mathbb{R}^{B \times 48 \times 128 \times 128}$.

---

## Bab 4. Tiga Jalur Spasial Paralel (`csp_blocks = 1`)

Setiap jalur menerapkan satu *stage* **Cross-Stage Partial (CSP)** (`csp_blocks = 1`), diikuti `AvgPool2d(2, 2) → Conv3×3(s=1)` dan transisi `1×1` sehingga ketiga jalur berada pada resolusi ekuivalen `64×64` dengan `96` kanal.

### 4.1 Jalur Macro (`MacroPath`, 1 bingkai utuh)

Memproses peta utuh $T \in \mathbb{R}^{B \times 48 \times 128 \times 128}$ dengan **Variance Attention Module (`VAM`)**. Karena residu stego cenderung *zero-mean*, rata-rata spasial (*global average pooling* biasa) mendekati nol; oleh sebab itu `VAM` memanfaatkan *log-variance* per kanal (FP32):

$$v = \ln\!\big(1 + \mathrm{Var}_s(X)\big), \qquad a = \sigma\!\Big(W_2\,\phi\!\big(W_1\,\mathrm{LN}(v)\big)\Big)$$

$$\mathrm{VAM}(X) = X \odot (1 + s_v \cdot a)$$

dengan $\phi = \text{LeakyReLU}(0.2)$ dan skala awal terlatih $s_v = 0.5$. Keluaran: $F_1 \in \mathbb{R}^{B \times 96 \times 64 \times 64}$.

### 4.2 Jalur Meso (`MesoPath`, 2 paruh vertikal *Siamese*)

Membelah $T$ secara vertikal menjadi paruh kiri dan kanan $T_L, T_R \in \mathbb{R}^{B \times 48 \times 128 \times 64}$ yang ditumpuk pada dimensi *batch*. Modul **Cross-Branch Differential Interaction (`CBDI`)** memadukan selisih spasial dengan selisih *log-variance* per kanal:

$$\Delta_s = \mathrm{BRN}\!\Big(\mathrm{Conv}_{1\times 1}\big(|F_L - F_R|\big)\Big)$$

$$\Delta_v = W_m\,\mathrm{LN}\!\Big(\big|\ln(1 + \mathrm{Var}_s(F_L)) - \ln(1 + \mathrm{Var}_s(F_R))\big|\Big)$$

$$M = s_m\,\sigma(\Delta_s + \Delta_v), \qquad F_L' = F_L \odot (1 + M), \qquad F_R' = F_R \odot (1 + M)$$

dengan $s_m$ awal `0.5`. Keluaran tanpa penggabungan: $F_2 \in \mathbb{R}^{2B \times 96 \times 64 \times 32}$.

### 4.3 Jalur Micro (`MicroPath`, 4 kuadran *Siamese*)

Membelah $T$ menjadi empat kuadran $T_q \in \mathbb{R}^{B \times 48 \times 64 \times 64}$ ($q = 1,\dots,4$) pada dimensi *batch*. Blok CSP memakai **Quadrant-aware Local Variance Gating (`Q-LVG`)** dengan rata-rata ketetanggaan `3×3` *valid-pixel* (`count_include_pad=False`, tanpa distorsi *zero-padding* tepi) dan isolasi ketat antar-kuadran:

$$v_q = \ln\!\big(1 + \mathrm{Var}_{3\times 3}(X_q)\big), \qquad v_{q,\mathrm{rel}} = v_q - \bar{v}_q$$

$$g_q = \sigma\!\Big(\mathrm{BRN}\!\big(\mathrm{Conv}_{1\times 1}([v_q, v_{q,\mathrm{rel}}])\big)\Big), \qquad \mathrm{Q\text{-}LVG}(X_q) = X_q \odot (1 + s_q \cdot g_q)$$

dengan $\bar{v}_q$ adalah rata-rata spasial $v_q$ pada kuadran $q$ itu sendiri (nol kebocoran antar-kuadran) dan $s_q$ awal `0.5`. Keluaran: $F_3 \in \mathbb{R}^{4B \times 96 \times 32 \times 32}$.

---

## Bab 5. `RegionStat-BiNeck` (Bebas Interpolasi)

`RegionStatBiNeck` menghubungkan ketiga skala pada partisi spasial eksak (`1 ↔ 2 ↔ 4`) tanpa *upsampling* ataupun interpolasi bilinear:

- **Lintasan *Top-Down* (`RegionVarianceGate`, pemotongan region eksak):**
  - $P_2 = F_2 \odot \big(1 + G_1(\mathcal{S}_{1\to 2}(F_1))\big)$
  - $P_3 = F_3 \odot \big(1 + G_2(\mathcal{S}_{2\to 4}(P_2)) + G_{1\to 3}(\mathcal{S}_{1\to 4}(F_1))\big)$
  (skala awal gerbang: `0.5` untuk $G_1$, serta `0.25` untuk $G_2$ dan $G_{1\to 3}$).
- **Lintasan *Bottom-Up* (blok `Evidence` terisolasi per region + `FastNormalizedFusion`):**
  Blok `Evidence` terdiri atas *bottleneck* `1×1 (96 → 48)` diikuti `3×3 (48 → 96)` pada tiap region sebelum penyusunan ulang spasial eksak ($\mathcal{R}$):

$$\mathrm{Fuse}(X_1, \dots, X_K) = \sum_{i=1}^{K} \frac{\mathrm{ReLU}(w_i)}{\sum_{j=1}^{K}\mathrm{ReLU}(w_j) + \varepsilon} X_i, \quad \varepsilon = 10^{-4}$$

$$N_2 = \mathrm{Fuse}_2\!\big(P_2,\, \mathcal{R}_{4\to 2}(E_3(F_3))\big)$$

$$N_1 = \mathrm{Fuse}_1\!\big(F_1,\, \mathcal{R}_{2\to 1}(E_2(N_2)),\, \mathcal{R}_{4\to 1}(E_3(F_3))\big)$$

*Neck* mengembalikan ketiga peta fitur terpisah $(N_1, N_2, P_3)$. Untuk varian ablasi dua jalur, hanya pasangan gerbang, blok `Evidence`, dan fusi 2 masukan yang bersesuaian yang diaktifkan.

---

## Bab 6. *Pooling Head* & Fungsi Objektif

### 6.1 *Pooling* Orde-1 (`RegionGeMStd`)

Setiap region diringkas dalam FP32 dengan menggabungkan *Generalized Mean* terlatih (`GeM`, $p_0 = 2.5$, dibatasi pada $(1, 6]$) dan simpangan baku spasial ($\varepsilon = 10^{-4}$):

$$\mathrm{GeM}(X_c) = \left(\frac{1}{hw}\sum_{i,j} \max(|X_c(i,j)|, \varepsilon)^p\right)^{1/p}, \qquad \mathrm{Std}(X_c) = \sqrt{\mathrm{Var}_s(X_c) + \varepsilon}$$

Vektor tergabung (`192-d` Macro, `384-d` Meso, `768-d` Micro) diproyeksikan via `Linear → LayerNorm → LeakyReLU(0.2)` menjadi tiga *embedding* `64-d`: $z_m, z_e, z_i$.

### 6.2 *Pooling* Orde-2 (`ISqrtCovPool`)

Untuk menangkap korelasi kovarians orde-2 lintas kanal, $N_1$ diproyeksikan ke $d = 16$ kanal (`Conv1×1 → BRN → LeakyReLU(0.2)`), dipusatkan menjadi $Z \in \mathbb{R}^{16 \times 4096}$, dibentuk $\Sigma = \frac{1}{4096}ZZ^\top + \varepsilon I$, lalu dihitung akar matriks melalui 5 iterasi Newton–Schulz ternormalisasi *trace* dalam FP32:

$$Y_0 = \frac{\Sigma}{\mathrm{tr}(\Sigma)}, \quad Q_0 = I$$

$$Y_{t+1} = \frac{1}{2}Y_t(3I - Q_t Y_t), \quad Q_{t+1} = \frac{1}{2}(3I - Q_t Y_t)Q_t, \quad \Sigma^{1/2} \approx Y_5\sqrt{\mathrm{tr}(\Sigma)}$$

Segitiga atas matriks simetris (`136-d`) diproyeksikan via `LayerNorm → Linear(136 → 64) → LeakyReLU(0.2)` menjadi $z_c$.

### 6.3 Kepala Klasifikasi & Loss

Keempat *embedding* digabung $[z_m, z_e, z_i, z_c] \in \mathbb{R}^{256}$, melewati `SharedPairDropout(p = 0.2)` (*mask* identik untuk setiap pasang *cover–stego* saat *training*), lalu masuk ke `Linear(2)`. Tiga *auxiliary head* pra-*neck* mengawasi $(F_1, F_2, F_3)$ khusus saat pelatihan ($\lambda_{\text{aux}} = 0.3$):

$$\mathcal{L} = \mathcal{L}_{\text{CE}}(\hat{y}, y) + \frac{\lambda_{\text{aux}}}{K}\sum_{k=1}^{K}\mathcal{L}_{\text{CE}}(\hat{y}_k, y)$$

---

## Bab 7. Protokol & Hasil Eksperimen Terverifikasi (`seed=29`)

### 7.1 Pengaturan Pelatihan

- **Dataset:** BOSSbase 1.01 `256×256` *grayscale* (MATLAB *bicubic*), partisi `6:1:3` (`6,000` *train* / `1,000` *val* / `3,000` *test* pasang, `Dataset/Splits/256x256/split-29-matlab.csv`).
- **Jadwal *curriculum*:** `0.4 bpp` (`150` *epoch*, `lr=5e-4`, *warmup* `5`, ES *skip* `75`, *patience* `30`) → `0.2 bpp` (`75` *epoch*, `lr=2e-4`, *warmup* `3`, ES *skip* `35`, *patience* `20`) → `0.1 bpp` (`90` *epoch*, `lr=1.5e-4`, *warmup* `3`, ES *skip* `40`, *patience* `25`).
- **Optimasi:** `AdamW` (`weight_decay = 1e-4`, `srm_lr_mult = 0.1`, `grad_clip = 1.0`), *cosine LR* (`min_lr = 1e-6`), `EMA` (`decay = 0.995`), `batch_size = 32` (`16` pasang), `AMP FP16` (*GradScaler*), `channels_last` (NHWC), seleksi *checkpoint* pada `Val ROC-AUC`.

### 7.2 Ablasi Validasi (`S-UNIWARD 0.4 bpp`, 1,000 pasang)

| ID | Varian | BiNeck | Epoch | Val Acc (%) | Val AUC (%) | TPR@5% (%) | Params (Infer) | GMAC |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | ---: | ---: |
| V1 | Macro only | Tidak | 106 | 94.30 | 99.024 | 93.40 | 177,545 | 3.2358 |
| V2 | Meso only | Tidak | 126 | 93.70 | 98.806 | 92.90 | 194,279 | 3.2452 |
| V3 | Micro only | Tidak | 103 | 94.20 | 98.942 | 92.70 | 218,639 | 3.2736 |
| V4 | Macro + Meso | Tidak | 113 | 93.75 | 98.966 | 93.50 | 311,764 | 3.7926 |
| V5 | Macro + Meso | Ya | 106 | 93.90 | 99.045 | 93.50 | 367,927 | 3.9818 |
| V6 | Macro + Micro | Tidak | 108 | 93.85 | 98.841 | 92.30 | 336,124 | 3.8210 |
| V7 | Macro + Micro | Ya | 120 | 93.85 | 99.023 | 92.30 | 392,287 | 4.0101 |
| V8 | Meso + Micro | Tidak | 106 | 93.70 | 98.995 | 93.00 | 352,858 | 3.8304 |
| V9 | Meso + Micro | Ya | 125 | 93.45 | 98.888 | 91.70 | 409,021 | 4.0196 |
| V10 | All three (no neck) | Tidak | 128 | 93.80 | 99.023 | 92.70 | 470,343 | 4.3778 |
| **V11** | **TSS-StegNet (Full)** | **Ya** | **114** | **94.70** | **99.100** | **94.70** | **592,463** | **4.7565** |

### 7.3 Benchmark Pengujian *Held-Out* (3,000 pasang × 9 skenario)

| Algoritma | Payload | Acc (%) | AUC (%) | wAUC (%) | TPR@5% (%) | TPR@1% (%) | Pair Acc (%) | Logit Bias |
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

**Rata-rata lintas 9 benchmark:**

| Model | Mean Acc (%) | Mean AUC (%) | Mean wAUC (%) | Mean TPR@5% (%) | Mean TPR@1% (%) | Mean Logit Bias | Params (Infer) | GMAC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: |
| **TSS-StegNet** | **84.92** | **93.53** | **95.36** | **72.00** | **60.79** | **0.97** | **592,463** | **4.7565** |
| FA-CLNet | 84.17 | 92.96 | 94.89 | 69.78 | 55.19 | 1.96 | 610,706 | 6.1511 |
| SRNet | 83.18 | 92.06 | 94.26 | 67.97 | 54.46 | 1.74 | 4,779,616 | 5.9517 |
| SiaStegNet | 83.18 | 91.60 | 93.89 | 65.75 | 50.42 | 2.38 | 706,828 | 7.1599 |

### 7.4 Curriculum vs Pelatihan Independen (*From Scratch*)

| Algoritma | Payload | Cur. Acc (%) | Indep. Acc (%) | ΔAcc (pp) | Cur. AUC (%) | Indep. AUC (%) | ΔAUC (pp) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| S-UNIWARD | 0.2 | 85.50 | 84.88 | +0.62 | 94.83 | 94.46 | +0.36 |
| S-UNIWARD | 0.1 | 75.07 | 75.05 | +0.02 | 85.71 | 85.37 | +0.34 |
| WOW | 0.2 | 87.83 | 87.58 | +0.25 | 96.37 | 96.28 | +0.09 |
| WOW | 0.1 | 80.17 | 79.47 | +0.70 | 90.81 | 90.43 | +0.39 |
| HILL | 0.2 | 82.95 | 82.70 | +0.25 | 93.20 | 92.98 | +0.22 |
| HILL | 0.1 | 74.10 | 74.23 | −0.13 | 85.02 | 84.98 | +0.05 |
