# TSS-StegNet: Tri-Scale Spatial Steganalysis Network

Repository penelitian **TSS-StegNet** untuk deteksi steganografi spasial adaptif (**S-UNIWARD**, **WOW**, dan **HILL**) pada citra *grayscale* tidak terkompresi, khususnya pada tingkat *payload* rendah (**0.1–0.4 bpp**).

Arsitektur **TSS-StegNet** dirancang sebagai jaringan multi-skala berbasis *object detection* (*Cross-Stage Partial* dan piramida fitur dua arah) dengan *downsampling* berbasis `AvgPool2d` yang menjaga resolusi fitur akhir pada **64×64 piksel**, serta penggabungan statistik orde pertama (`RegionGeMStd`) dan orde kedua ringan (`iSQRT-COV`, `d=16`).

---

## Ringkasan Arsitektur & Spesifikasi

| Komponen | Operasi Utama | Dimensi Keluaran (`256×256`) | Parameter |
| :--- | :--- | :---: | ---: |
| **Front-End (`SRM-TLU-BRN`)** | 30 filter SRM 5×5 ternormalisasi → `TLU(3.0)` → `BatchRenorm2d` | `(B, 30, 256, 256)` | 810 |
| **Shared Stem** | `Conv3×3(30→24)` + 3 `ResBlock` + `AvgPool2d` → `Conv3×3(48)` | `(B, 48, 128, 128)` | 48,384 |
| **Macro Path (`CSP-VAM`)** | `CSPVAMStage(48, 1)` → `AvgPool2d(96)` → `CSPVAMStage(96, 1)` → `Conv1×1` | `(B, 96, 64, 64)` | 104,876 |
| **Meso Path (`Siamese CSP-CBDI`)** | 2 paruh horizontal, `CSPCBDIStage(48/96, 1)` + `AvgPool2d` + `Conv1×1` | `(2B, 96, 64, 32)` | 109,322 |
| **Micro Path (`Siamese CSP-LVG`)** | 4 kuadran, `CSPLVGStage(48/96, 1)` + `AvgPool2d` + `Conv1×1` | `(4B, 96, 32, 32)` | 106,226 |
| **Region Stat-BiNeck** | *Decoupled cross-scale* `1 ↔ 2 ↔ 4` tanpa interpolasi (`g₁, g₂, g₁→₃` + `Ev₃(f₃)`) | `64×64` / `2×64×32` / `4×32×32` | 122,120 |
| **Pooling Orde-1 (`RegionGeMStd`)** | *Learnable* `GeM(|X|)` + *spatial std* (FP32) per region | 1 / 2 / 4 region | 3 |
| **Pooling Orde-2 (`iSQRT-COV`)** | `Conv1×1(96→16)` → Newton–Schulz (5 iter) → 136 → `Embed(64)` | `(B, 64)` | 10,736 |
| **Embedding & Joint Head** | 3× `Linear→LayerNorm→LReLU(64)` + `SharedPairDropout(0.2)` → `Linear(256→2)` | `(B, 2)` | 87,106 |
| **Auxiliary Heads (*train only*)** | 3× `BRN1d(192) → Linear(192→2)` (tidak dipakai saat inferensi) | `3× (B, 2)` | 2,310 |
| **Total (Training)** | Termasuk *auxiliary heads* | — | **591,893** |
| **Total (Inference)** | *Auxiliary heads* dilepas | — | **589,583** |
| **Komputasi Forward** | Input tunggal `256×256` | — | **4.738 GMAC** |

---

## Struktur Direktori

```text
.
├── README.md                              # Dokumentasi arsitektur & panduan reproduksi
├── LICENSE                                # Lisensi proyek
├── .gitignore                             # Mengecualikan citra mentah, arsip, hasil, dan arsip lokal
├── requirements.txt                       # Dependensi Python
├── pyproject.toml                         # Konfigurasi linter/type-checker
├── pyrightconfig.json                     # Konfigurasi Pyright/Pylance
├── Dataset/
│   ├── LICENSE
│   └── Splits/
│       ├── 256x256/                       # split-{2026,2027,2028}-matlab.{csv,json} & cover_fingerprints.csv
│       └── 256x256_mini/                  # split-2026-matlab.{csv,json} & cover_fingerprints.csv
└── src/
    ├── LICENSE
    ├── Preprocessing/
    │   ├── pack_dataset_tar.py            # Utilitas pengarsipan dataset .tar untuk caching Colab
    │   └── matlab/
    │       ├── preprocess_resize.m        # Resize BOSSBase 1.01 -> 256x256 (bicubic MATLAB)
    │       ├── generate_stego.m           # Pembangkitan stego S-UNIWARD, WOW, HILL
    │       ├── split_dataset.m            # Group-aware leakage-safe split (60:10:30)
    │       └── stego_tools/               # Implementasi seeded MATLAB & lisensi asal
    ├── Model TSS-StegNet/
    │   ├── SRM_Kernels.npy                # 30 kernel dasar 5x5 SRM
    │   ├── tss_stegnet.py                 # Definisi arsitektur TSS-StegNet & self-test
    │   ├── tss_engine.py                  # Engine training, evaluasi, resume, & inferensi
    │   ├── hyperparameters.yaml           # Konfigurasi hyperparameter default untuk CLI
    │   └── cli.py                         # Antarmuka terminal: train, test, predict
    └── Exp/
        ├── README_EXP.md                  # Panduan eksperimen notebook lokal & Google Colab
        └── TSS_StegNet_Experiment.ipynb   # Notebook utama training, resume, testing, & prediksi
```

---

## Panduan Reproduksi

### 1. Instalasi Lingkungan & Uji Model

Gunakan Python **3.10+** dengan PyTorch berdukungan CUDA.

```bash
pip install -r requirements.txt
python "src/Model TSS-StegNet/tss_stegnet.py"
```

Perintah `tss_stegnet.py` menjalankan `self_test` otomatis yang memverifikasi:
- *Gradient check* presisi ganda (`float64`) pada operator `local_variance`.
- Normalisasi 30 filter *high-pass* SRM (zero-sum).
- Kesetaraan eksak gradien dan buffer `BatchRenorm` antara `memory_saver="balanced"` dan `"off"`.
- Dimensi tensor, isolasi pemetaan `1 ↔ 2 ↔ 4` pada `RegionStatBiNeck`, serta keterbatasan/keteraturan gradien.

---

### 2. Persiapan Dataset (BOSSBase 1.01 & MATLAB)

Citra mentah dan citra *stego* tidak disimpan di GitHub (`.gitignore`). File pembagian partisi *group-aware leakage-safe* **disertakan langsung** di `Dataset/Splits/` agar pembagian `train / val / test` selalu identik.

1. Unduh **BOSSBase 1.01** (10.000 citra *grayscale* `512×512` PGM) dan letakkan di `Dataset/BOSSBase/`.
2. Jalankan *preprocessing* di MATLAB:

```matlab
addpath(genpath('src/Preprocessing/matlab'));

% 1. Resize cover 512x512 -> 256x256 (bicubic MATLAB)
preprocess_resize('Sources', {'BOSSBase'}, 'ImageSize', [256 256], 'Variant', '256x256');

% 2. Bangkitkan citra stego (S-UNIWARD, WOW, HILL pada 0.1, 0.2, 0.4 bpp)
generate_stego('Variant', '256x256', 'Algorithms', {'S-UNIWARD', 'WOW', 'HILL'}, ...
               'Payloads', [0.1 0.2 0.4], 'Seed', 2026);

% 3. (Opsional) Buat ulang split group-aware 60:10:30
%    Lewati langkah ini jika ingin langsung memakai CSV di Dataset/Splits/256x256/
split_dataset('Variant', '256x256', 'Mode', 'holdout', 'Ratios', [6 1 3], 'Seed', 2026);
```

3. *(Opsional untuk Google Colab)* Kemas folder `Cover` dan `Stego` ke file `.tar` agar penyalinan ke disk lokal `/content/data` jauh lebih cepat:

```bash
python src/Preprocessing/pack_dataset_tar.py
```

---

### 3. Training, Testing, dan Inferensi via CLI

Seluruh *hyperparameter* default berada di `src/Model TSS-StegNet/hyperparameters.yaml` (`AdamW`, `lr=5e-4`, `weight_decay=1e-4`, `Cosine Annealing` + *warm-up* 5 epoch, `150 epoch`, `batch_size=32` / 16 pasang *cover–stego*, `EMA=0.995`, `aux_weight=0.3`, `early_stopping_skip_epochs=75`, `early_stopping_patience=30`, `channels_last=true`, `select_metric=roc_auc`).

**Training:**
```bash
python "src/Model TSS-StegNet/cli.py" train \
  --algorithm S-UNIWARD \
  --payload 0.4 \
  --seed 2026 \
  --epochs 150
```

**Evaluasi pada *test set*:**
```bash
python "src/Model TSS-StegNet/cli.py" test \
  --experiment "Result/TSS-StegNet-S-UNIWARD-0.4 bpp-2026 Matlab-Config 1" \
  --checkpoint best_roc-auc.pt
```

**Inferensi citra tunggal:**
```bash
python "src/Model TSS-StegNet/cli.py" predict \
  --checkpoint "Result/TSS-StegNet-S-UNIWARD-0.4 bpp-2026 Matlab-Config 1/Train/best_roc-auc.pt" \
  --image "path/to/image.pgm"
```

---

### 4. Menjalankan via Jupyter Notebook / Google Colab

Buka [src/Exp/TSS_StegNet_Experiment.ipynb](src/Exp/TSS_StegNet_Experiment.ipynb) untuk menjalankan training (`independent`, `curriculum`, atau `cv`), *resume* otomatis dari `Train/last.pt`, evaluasi *test set*, dan prediksi gambar tunggal. Semua *hyperparameter* diatur langsung pada **Sel 1** (notebook mengabaikan `hyperparameters.yaml`). Lihat [src/Exp/README_EXP.md](src/Exp/README_EXP.md) untuk detail penggunaan di Google Colab.

---

## Struktur Output & Metrik Evaluasi

Setiap run menyimpan hasil ke `Result/TSS-StegNet-<Algo>-<Payload>-<Seed> <Backend>-<Config N>/`:

- **`Train/`**: `config.json`, `epoch_log.csv`, `history.json`, `curves.png`, `last.pt` (untuk *resume*), `best_roc-auc.pt`, `best_acc.pt`, `best_loss.pt`.
- **`Testing/`**: `test_metrics.json`, `predictions.csv`, grafik evaluasi (`ROC`, *confusion matrix*, distribusi *logit*).

Metrik utama yang dicatat pada evaluasi *test set*:
- **Accuracy@0.5**, **$P_E$** dan **$P_{E,\min}$**
- **ROC-AUC** dan **TPR @ FPR = 5%**
- **Pair Accuracy** dan **Logit Midpoint Abs** (`|r_cover + r_stego| / 2`)
- **Parameter (train/infer)** dan **GMAC** per citra `256×256`

---

## Referensi Inti

- Fridrich, J., & Kodovsky, J. (2012). Rich models for steganalysis of digital images. *IEEE Transactions on Information Forensics and Security*, 7(3), 868–882.
- Ye, J., Ni, J., & Yi, Y. (2017). Deep learning hierarchical representations for image steganalysis. *IEEE Transactions on Information Forensics and Security*, 12(11), 2545–2557.
- Ioffe, S. (2017). Batch renormalization: Towards reducing minibatch dependence in batch-normalized models. *NeurIPS*.
- Wang, C.-Y., et al. (2020). CSPNet: A new backbone that can enhance learning capability of CNN. *CVPR Workshops*.
- Li, P., Xie, J., Wang, Q., & Gao, Z. (2018). Towards faster training of global covariance pooling networks by iterative matrix square root normalization. *CVPR*.
- Tan, M., Pang, R., & Le, Q. V. (2020). EfficientDet: Scalable and efficient object detection. *CVPR*.
- Radenović, F., Tolias, G., & Chum, O. (2019). Fine-tuning CNN image retrieval with no human annotation. *IEEE TPAMI*.
