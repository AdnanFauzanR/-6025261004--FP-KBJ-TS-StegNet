# Panduan Eksperimen Notebook (`src/Exp/`)

Folder ini berisi 4 notebook utama **TSS-StegNet** untuk menjalankan *training*, *resume*, ablasi, *curriculum learning*, pelatihan independen, *testing*, dan inferensi gambar tunggal secara lokal maupun di Google Colab.

| Notebook | Fungsi |
| :--- | :--- |
| [TSS_StegNet_Experiment.ipynb](TSS_StegNet_Experiment.ipynb) | Eksperimen tunggal (*independent*, *curriculum*, atau *cross-validation*), *resume*, *testing*, dan inferensi satu citra. |
| [TSS_StegNet_Ablation_and_Benchmark.ipynb](TSS_StegNet_Ablation_and_Benchmark.ipynb) | Suite lengkap `seed=29`: model penuh (`A11`), ablasi 10 varian (`A1..A10`) beserta uji statistik berpasangan (*McNemar*, *DeLong*, *Holm–Bonferroni*), *curriculum* 9 benchmark (`0.4 → 0.2 → 0.1`), dan *independent from-scratch*. |
| [TSS_StegNet_Curriculum.ipynb](TSS_StegNet_Curriculum.ipynb) | Notebook mandiri khusus *curriculum learning* (`0.4 → 0.2 → 0.1 bpp`, `150 / 75 / 90 epoch`) untuk **S-UNIWARD**, **WOW**, dan **HILL** (`seed=29`, `AMP FP16`). |
| [TSS_StegNet_Independent.ipynb](TSS_StegNet_Independent.ipynb) | Notebook mandiri khusus pelatihan independen (*from scratch*, tanpa *warm-start*) pada payload rendah `0.2` dan `0.1 bpp` (`seed=29`, `AMP FP16`). |

## Pengaturan Konfigurasi

* Seluruh *hyperparameter* (dataset, *optimizer*, *learning rate*, *scheduler*, *warmup*, *early stopping*, *curriculum learning*, dan dimensi model) diatur langsung di **Sel 1** pada masing-masing notebook.
* File `src/Model TSS-StegNet/hyperparameters.yaml` hanya dipakai oleh CLI terminal (`cli.py`) dan tidak dibaca oleh notebook ini agar pengaturan antar-eksperimen tetap terpisah.

## Menjalankan & Menduplikasi Eksperimen

1. **Membuat eksperimen baru:** Duplikasi `TSS_StegNet_Experiment.ipynb`, lalu sesuaikan variabel pada Sel 1.
2. **Menangani folder hasil yang sudah ada (`EXISTING_EXPERIMENT_ACTION`):**
   - `'continue'`: Jika *training* sempat berhenti di tengah jalan, otomatis lanjut dari `Train/last.pt`. Jika sudah selesai, hasil tersimpan langsung dipakai.
   - `'restart'`: Menghapus isi folder `Train/` dan `Testing/` lalu mengulang *training* dari epoch 1.
   - `'new_config'`: Membuat folder baru (`Config 2`, `Config 3`, dst.) tanpa menimpa hasil lama.
   - `'ask'`: Meminta konfirmasi interaktif saat dijalankan.
3. **Menjalankan di Google Colab:**
   - Unggah folder `(6025261004)-FP KBJ TS-StegNet/` ke Google Drive (misalnya `MyDrive/(6025261004)-FP KBJ TS-StegNet`).
   - Buka notebook yang diinginkan di Colab, sesuaikan `COLAB_DRIVE_ROOT` jika lokasinya berbeda, lalu pilih *Restart session & Run all*.
   - Bagian persiapan Colab menyalin subset `Cover`, `Splits`, dan `Stego` yang aktif ke `/content/data` agar pembacaan `.pgm` jauh lebih cepat, sementara seluruh *checkpoint* dan grafik tetap tersimpan di Google Drive (`Result/`).
