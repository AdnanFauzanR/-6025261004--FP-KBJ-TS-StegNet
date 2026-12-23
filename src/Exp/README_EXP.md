# Panduan Eksperimen Notebook (`src/Exp/`)

Folder ini berisi [TSS_StegNet_Experiment.ipynb](TSS_StegNet_Experiment.ipynb) untuk menjalankan training, *resume*, *testing*, dan inferensi gambar tunggal secara lokal maupun di Google Colab.

## Pengaturan Konfigurasi
* Seluruh *hyperparameter* (dataset, *optimizer*, *learning rate*, *scheduler*, *warmup*, *early stopping*, *curriculum learning*, dan dimensi model) diatur langsung di **Sel 1** pada notebook.
* File `src/Model TSS-StegNet/hyperparameters.yaml` hanya dipakai oleh CLI terminal (`cli.py`) dan tidak dibaca oleh notebook ini agar pengaturan antar-eksperimen tetap terpisah.

## Menjalankan & Menduplikasi Eksperimen
1. **Membuat eksperimen baru:** Duplikasi `TSS_StegNet_Experiment.ipynb` (misalnya `Exp_WOW_01bpp.ipynb`), lalu sesuaikan variabel pada Sel 1.
2. **Menangani folder hasil yang sudah ada (`EXISTING_EXPERIMENT_ACTION`):**
   - `'continue'`: Jika training sempat berhenti di tengah jalan, otomatis lanjut dari `Train/last.pt`. Jika sudah selesai, hasil tersimpan langsung dipakai.
   - `'restart'`: Menghapus isi folder `Train/` dan `Testing/` lalu mengulang training dari epoch 1.
   - `'new_config'`: Membuat folder baru (`Config 2`, `Config 3`, dst.) tanpa menimpa hasil lama.
   - `'ask'`: Meminta konfirmasi interaktif saat dijalankan.
3. **Menjalankan di Google Colab:**
   - Unggah folder `(6025261004)-FP KBJ TS-StegNet/` ke Google Drive (misalnya `MyDrive/(6025261004)-FP KBJ TS-StegNet`).
   - Buka `src/Exp/TSS_StegNet_Experiment.ipynb` di Colab, sesuaikan `COLAB_DRIVE_ROOT` jika lokasinya berbeda, lalu pilih *Restart session & Run all*.
   - Bagian persiapan Colab akan menyalin subset `Cover`, `Splits`, dan `Stego` yang aktif ke `/content/data` agar pembacaan `.pgm` jauh lebih cepat, sedangkan seluruh *checkpoint* dan grafik tetap tersimpan di Google Drive (`Result/`).
