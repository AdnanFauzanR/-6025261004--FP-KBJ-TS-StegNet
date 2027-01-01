# TSS-StegNet: Tri-Scale Spatial Steganalysis Network

Repository resmi implementasi **TSS-StegNet** untuk deteksi steganografi spasial adaptif (**S-UNIWARD**, **WOW**, dan **HILL**) pada citra *grayscale* tidak terkompresi berukuran `256×256`, mencakup rentang *payload* **0.1–0.4 bpp**.

**TSS-StegNet** membagi peta fitur dari *shared residual stem* ke dalam tiga jalur spasial paralel berskala hierarkis—**Macro** (bingkai penuh `CSP-VAM`), **Meso** (dua paruh *Siamese* `CSP-CBDI`), dan **Micro** (empat kuadran *Siamese* `CSP-QLVG`)—pada resolusi `64×64` ekuivalen, lalu menyelaraskan ketiganya secara dua arah tanpa interpolasi melalui **RegionStat-BiNeck** sebelum diagregasi dengan **RegionGeMStd** dan **iSQRT-COV (`d=16`)**.

Dokumentasi teknis lengkap tersedia dalam dua bahasa:
- **English:** [TSS-StegNet-EN.md](TSS-StegNet-EN.md)
- **Bahasa Indonesia:** [TSS-StegNet-ID.md](TSS-StegNet-ID.md)

---

## Ringkasan Arsitektur & Kompleksitas

| Komponen | Operasi Utama | Dimensi Keluaran (`256×256`) | Parameter | GMAC |
| :--- | :--- | :---: | ---: | ---: |
| **SRM Front-End (`SRMTLU`)** | 30 filter `5×5` SRM *zero-mean* ternormalisasi → `TLU(3.0)` → `BatchRenorm2d` | `(B, 30, 256, 256)` | 810 | 0.0492 |
| **Shared Residual Stem** | `Conv3×3(30→24)` + 3 `ResidualBlock` + `AvgPool2d(2)` → `Conv3×3(48)` | `(B, 48, 128, 128)` | 48,384 | 2.6330 |
| **Macro Path (`CSP-VAM`)** | `CSPVAMStage(48→96)` + `AvgPool2d(2)` + `Conv1×1` | `(B, 96, 64, 64)` | 104,876 | 0.5474 |
| **Meso Path (`Siamese CSP-CBDI`)** | 2 paruh vertikal *Siamese*, `CSPCBDIStage(48→96)` + `AvgPool2d(2)` + `Conv1×1` | `(2B, 96, 64, 32)` | 109,322 | 0.5568 |
| **Micro Path (`Siamese CSP-QLVG`)** | 4 kuadran *Siamese*, `CSPLVGStage(48→96)` + `AvgPool2d(2)` + `Conv1×1` | `(4B, 96, 32, 32)` | 109,106 | 0.5851 |
| **RegionStat-BiNeck** | *Top-down* `g₁, g₂, g₁→₃` + *bottom-up* `Evidence` & `FastNormalizedFusion` → `(N₁, N₂, P₃)` | `1/2/4 × 96` | 122,120 | 0.3788 |
| **Pooling Orde-1 (`RegionGeMStd`)** | *Learnable* `GeM(\|X\|)` + *spatial std* (FP32) per region | `192 / 384 / 768-d` | 3 | 0.0000 |
| **Pooling Orde-2 (`iSQRT-COV`)** | `Conv1×1(96→16)` → 5 iterasi Newton–Schulz → `LayerNorm(136)` → `Linear(64)` | `(B, 64)` | 10,736 | 0.0063 |
| **Proyeksi & Joint Head** | 3 proyeksi `64-d` + `iSQRT-COV 64-d` → `Concat(256)` → `SharedPairDropout(0.2)` → `FC(2)` | `(B, 2)` | 87,106 | 0.0001 |
| **Auxiliary Heads (*train only*)** | 3× `BRN1d(192)` → `Linear(192→2)` (dilepas saat inferensi) | `3× (B, 2)` | 2,310 | 0.0000 |
| **Total (Training)** | Termasuk *auxiliary heads* | — | **594,773** | — |
| **Total (Inference)** | *Auxiliary heads* dilepas | — | **592,463** | **4.7565** |

*Catatan: total GMAC terukur langsung pada forward pass tunggal `256×256` adalah `4.7565` (selisih digit terakhir terhadap penjumlahan baris berasal dari pembulatan per komponen).*

---

## Ringkasan Hasil Eksperimen (BOSSbase 1.01, `seed=29`)

Seluruh eksperimen dijalankan pada partisi deterministik bebas kebocoran `6:1:3` (`6,000` *train* / `1,000` *val* / `3,000` *test* pasang *cover–stego*, `Dataset/Splits/256x256/split-29-matlab.csv`), skema *curriculum* `0.4 → 0.2 → 0.1 bpp` (`150 / 75 / 90` *epoch*), presisi campuran `AMP FP16` (*GradScaler*), dan pemilihan *checkpoint* berdasarkan `Val ROC-AUC`.

### 1. Ablasi Validasi (`S-UNIWARD 0.4 bpp`, 1,000 pasang)

| ID | Varian | Jalur Aktif | BiNeck | Epoch | Val Acc (%) | Val AUC (%) | TPR@5% (%) | Params (Infer) | GMAC |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | ---: | ---: |
| V1 | Macro only | Macro | Tidak | 106 | 94.30 | 99.024 | 93.40 | 177,545 | 3.2358 |
| V2 | Meso only | Meso | Tidak | 126 | 93.70 | 98.806 | 92.90 | 194,279 | 3.2452 |
| V3 | Micro only | Micro | Tidak | 103 | 94.20 | 98.942 | 92.70 | 218,639 | 3.2736 |
| V4 | Macro + Meso | Macro, Meso | Tidak | 113 | 93.75 | 98.966 | 93.50 | 311,764 | 3.7926 |
| V5 | Macro + Meso | Macro, Meso | Ya | 106 | 93.90 | 99.045 | 93.50 | 367,927 | 3.9818 |
| V6 | Macro + Micro | Macro, Micro | Tidak | 108 | 93.85 | 98.841 | 92.30 | 336,124 | 3.8210 |
| V7 | Macro + Micro | Macro, Micro | Ya | 120 | 93.85 | 99.023 | 92.30 | 392,287 | 4.0101 |
| V8 | Meso + Micro | Meso, Micro | Tidak | 106 | 93.70 | 98.995 | 93.00 | 352,858 | 3.8304 |
| V9 | Meso + Micro | Meso, Micro | Ya | 125 | 93.45 | 98.888 | 91.70 | 409,021 | 4.0196 |
| V10 | All three (no neck) | Macro, Meso, Micro | Tidak | 128 | 93.80 | 99.023 | 92.70 | 470,343 | 4.3778 |
| **V11** | **TSS-StegNet (Full)** | **Macro, Meso, Micro** | **Ya** | **114** | **94.70** | **99.100** | **94.70** | **592,463** | **4.7565** |

### 2. Hasil Uji *Held-Out* TSS-StegNet (3,000 pasang per skenario)

| Algoritma | Payload | Acc (%) | AUC (%) | wAUC (%) | TPR@5% (%) | TPR@1% (%) | Pair Acc (%) | Logit Midpoint Bias |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| S-UNIWARD | 0.4 bpp | 93.25 | 98.87 | 99.19 | 91.20 | 84.00 | 98.50 | 0.96 |
| S-UNIWARD | 0.2 bpp | 85.50 | 94.83 | 96.31 | 73.47 | 61.67 | 96.70 | 0.95 |
| S-UNIWARD | 0.1 bpp | 75.07 | 85.71 | 89.70 | 49.23 | 34.43 | 93.27 | 0.93 |
| WOW | 0.4 bpp | 94.05 | 98.99 | 99.28 | 92.63 | 83.87 | 98.70 | 1.08 |
| WOW | 0.2 bpp | 87.83 | 96.37 | 97.40 | 78.97 | 67.07 | 96.97 | 0.93 |
| WOW | 0.1 bpp | 80.17 | 90.81 | 93.42 | 61.03 | 47.37 | 92.63 | 0.98 |
| HILL | 0.4 bpp | 91.40 | 97.99 | 98.57 | 86.30 | 76.40 | 97.97 | 0.90 |
| HILL | 0.2 bpp | 82.95 | 93.20 | 95.14 | 68.03 | 55.43 | 95.97 | 1.04 |
| HILL | 0.1 bpp | 74.10 | 85.02 | 89.22 | 47.10 | 36.90 | 89.50 | 0.93 |

### 3. Perbandingan Rata-Rata Lintas 9 Benchmark (3 Algoritma × 3 Payload)

| Model | Mean Acc (%) | Mean AUC (%) | Mean wAUC (%) | Mean TPR@5% (%) | Mean TPR@1% (%) | Mean Logit Bias | Params (Infer) | GMAC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: |
| **TSS-StegNet** | **84.92** | **93.53** | **95.36** | **72.00** | **60.79** | **0.97** | **592,463** | **4.7565** |
| FA-CLNet | 84.17 | 92.96 | 94.89 | 69.78 | 55.19 | 1.96 | 610,706 | 6.1511 |
| SRNet | 83.18 | 92.06 | 94.26 | 67.97 | 54.46 | 1.74 | 4,779,616 | 5.9517 |
| SiaStegNet | 83.18 | 91.60 | 93.89 | 65.75 | 50.42 | 2.38 | 706,828 | 7.1599 |

### 4. Curriculum vs Pelatihan Independen (*From Scratch*, 0.2 & 0.1 bpp)

| Algoritma | Payload | Cur. Acc (%) | Indep. Acc (%) | ΔAcc (pp) | Cur. AUC (%) | Indep. AUC (%) | ΔAUC (pp) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| S-UNIWARD | 0.2 bpp | 85.50 | 84.88 | +0.62 | 94.83 | 94.46 | +0.36 |
| S-UNIWARD | 0.1 bpp | 75.07 | 75.05 | +0.02 | 85.71 | 85.37 | +0.34 |
| WOW | 0.2 bpp | 87.83 | 87.58 | +0.25 | 96.37 | 96.28 | +0.09 |
| WOW | 0.1 bpp | 80.17 | 79.47 | +0.70 | 90.81 | 90.43 | +0.39 |
| HILL | 0.2 bpp | 82.95 | 82.70 | +0.25 | 93.20 | 92.98 | +0.22 |
| HILL | 0.1 bpp | 74.10 | 74.23 | −0.13 | 85.02 | 84.98 | +0.05 |

---

## Struktur Direktori Repository

```text
.
├── README.md                                  # Ringkasan arsitektur, hasil, & panduan reproduksi
├── TSS-StegNet-EN.md                          # Dokumentasi teknis & matematis (English)
├── TSS-StegNet-ID.md                          # Monograf teknis & matematis (Bahasa Indonesia)
├── LICENSE                                    # Pemberitahuan dual-lisensi (MIT + CC BY 4.0)
├── .gitignore                                 # Mengecualikan citra mentah, hasil lokal, manuskrip, & baseline
├── requirements.txt                           # Dependensi Python
├── pyproject.toml                             # Konfigurasi linter / type-checker
├── pyrightconfig.json                         # Konfigurasi Pyright / Pylance
├── Dataset/
│   ├── LICENSE                                # Lisensi manifest split & atribusi BOSSbase 1.01
│   └── Splits/
│       ├── 256x256/                           # split-{29,2026,2027,2028}-matlab.{csv,json} & cover_fingerprints.csv
│       └── 256x256_mini/                      # split-2026-matlab.{csv,json} & cover_fingerprints.csv
└── src/
    ├── LICENSE                                # Lisensi MIT untuk kode sumber
    ├── Preprocessing/
    │   ├── pack_dataset_tar.py                # Utilitas arsip .tar untuk cache Colab
    │   └── matlab/
    │       ├── preprocess_resize.m            # Resize BOSSbase 1.01 -> 256×256 (bicubic MATLAB)
    │       ├── generate_stego.m               # Pembangkitan stego S-UNIWARD, WOW, HILL
    │       ├── split_dataset.m                # Group-aware split 6:1:3
    │       └── stego_tools/                   # Implementasi referensi MATLAB & lisensi asal
    ├── Model TSS-StegNet/
    │   ├── SRM_Kernels.npy                    # 30 kernel dasar 5×5 SRM
    │   ├── __init__.py                        # Ekspor paket TSS-StegNet
    │   ├── tss_stegnet.py                     # Definisi model TSS-StegNet + self-test 11 varian
    │   ├── tss_engine.py                      # Engine training (AMP FP16/NHWC), evaluasi, resume, inferensi
    │   ├── hyperparameters.yaml               # Default hyperparameter CLI (seed=29, fp16)
    │   └── cli.py                             # CLI: train, test, predict
    └── Exp/
        ├── README_EXP.md                      # Panduan menjalankan notebook (lokal & Colab)
        ├── TSS_StegNet_Experiment.ipynb       # Eksperimen tunggal & inferensi gambar
        ├── TSS_StegNet_Ablation_and_Benchmark.ipynb  # Suite penuh ablasi 11 varian + curriculum + independen
        ├── TSS_StegNet_Curriculum.ipynb       # Curriculum learning mandiri (3 algo × 3 payload)
        └── TSS_StegNet_Independent.ipynb      # Independent from-scratch (0.2 & 0.1 bpp)
```

---

## Panduan Reproduksi

### 1. Instalasi & Self-Test Model

```bash
pip install -r requirements.txt
python "src/Model TSS-StegNet/tss_stegnet.py"
```

Perintah *self-test* memverifikasi kesetaraan `local_variance` *edge-corrected*, sifat *zero-sum* / penolakan DC pada filter SRM, isolasi kuadran `Q-LVG`, ekivalensi gradien `memory_saver='balanced'` vs `'off'`, isolasi region `RegionStat-BiNeck`, serta *forward/backward* seluruh 11 varian ablasi.

### 2. Persiapan Dataset (BOSSbase 1.01)

Citra mentah dan citra *stego* tidak diunggah ke GitHub. Manifest partisi `Dataset/Splits/256x256/split-29-matlab.csv` (`6,000` *train* / `1,000` *val* / `3,000` *test*) sudah disertakan.

```matlab
addpath(genpath('src/Preprocessing/matlab'));
preprocess_resize('Sources', {'BOSSBase'}, 'ImageSize', [256 256], 'Variant', '256x256');
generate_stego('Variant', '256x256', 'Algorithms', {'S-UNIWARD', 'WOW', 'HILL'}, ...
               'Payloads', [0.1 0.2 0.4], 'Seed', 2026);
```

### 3. Training & Evaluasi (`seed=29`, `AMP FP16`)

- **Notebook (direkomendasikan untuk Google Colab):**
  - [src/Exp/TSS_StegNet_Ablation_and_Benchmark.ipynb](src/Exp/TSS_StegNet_Ablation_and_Benchmark.ipynb) untuk suite lengkap (model penuh → ablasi 11 varian → *curriculum* → independen).
  - [src/Exp/TSS_StegNet_Curriculum.ipynb](src/Exp/TSS_StegNet_Curriculum.ipynb) untuk *curriculum* `0.4 → 0.2 → 0.1 bpp`.
  - [src/Exp/TSS_StegNet_Independent.ipynb](src/Exp/TSS_StegNet_Independent.ipynb) untuk pelatihan *from scratch* pada `0.2` dan `0.1 bpp`.
  - [src/Exp/TSS_StegNet_Experiment.ipynb](src/Exp/TSS_StegNet_Experiment.ipynb) untuk eksperimen tunggal atau inferensi citra.
- **CLI Terminal:**
  ```bash
  # Curriculum penuh S-UNIWARD 0.4 -> 0.2 -> 0.1 (seed=29)
  python "src/Model TSS-StegNet/cli.py" train --mode curriculum --algorithm S-UNIWARD --seed 29

  # Single run S-UNIWARD 0.4 bpp
  python "src/Model TSS-StegNet/cli.py" train --algorithm S-UNIWARD --payload 0.4 --seed 29

  # Testing checkpoint
  python "src/Model TSS-StegNet/cli.py" test --experiment "Result/TSS-StegNet-Seed29/Ablation_Path_BiNeck/A11_tss_stegnet_full"

  # Prediksi citra tunggal
  python "src/Model TSS-StegNet/cli.py" predict --checkpoint "path/to/best_roc-auc.pt" --image "path/to/image.pgm"
  ```

---

## Lisensi

Repository ini menggunakan skema **dual-lisensi** (lihat [LICENSE](LICENSE)):
- **Kode sumber (`src/`):** [MIT License](src/LICENSE).
- **Dokumentasi, split manifest, & artefak hasil (`README.md`, `TSS-StegNet-*.md`, `Dataset/Splits/`, `Result/`):** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- Komponen pihak ketiga (`BOSSbase 1.01`, `SRM_Kernels.npy`, dan skrip MATLAB *steganography* di `src/Preprocessing/matlab/stego_tools/`) tetap tunduk pada lisensi dan ketentuan sitasi masing-masing sumber aslinya.
