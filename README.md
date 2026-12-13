# Deteksi Gambar Buatan AI

Final project Deep Learning, LE01, BINUS University.

Kelompok: Christopher Setyawan, Nur Hady, Nikolas Tjahjadi.

Proyek ini membangun model deep learning untuk membedakan foto asli dari gambar buatan generator (Stable Diffusion 2.1, SDXL, Stable Diffusion 3, DALL-E 3, Midjourney v6), lalu menganalisis ketahanannya terhadap perubahan kondisi gambar seperti kompresi, noise, dan perubahan kecerahan.

## Dataset

Defactify Image Dataset (MS COCOAI), Roy et al. (2026): https://huggingface.co/datasets/Rajarshi-Roy-research/Defactify_Image_Dataset

Dataset tidak disimpan di repo ini. Notebook mengambil data langsung dari Hugging Face dengan streaming.

## Isi repo

| Path | Isi |
|---|---|
| `notebooks/01_data_eda.ipynb` | Distribusi label, ukuran gambar per generator, baseline berbasis ukuran gambar |
| `notebooks/02_training.ipynb` | Subset data, E0 (CNN dari nol) dan E1 (ResNet-50, EfficientNet-B0, resize vs crop) |
| `notebooks/03_eksperimen.ipynb` | E2 sampai E7 pada ResNet-50: strategi transfer learning, learning rate, batch size, optimizer, augmentasi, jumlah epoch |
| `notebooks/04_evaluasi.ipynb` | Evaluasi test awal, uji ketahanan E8, analisis kesalahan, waktu inferensi CPU |
| `notebooks/05_uji_akhir.ipynb` | Evaluasi per blok split test (kecerahan 0,5, noise, flip, bersih, JPEG 50) |
| `notebooks/06_kalibrasi.ipynb` | Batas kategori aplikasi dari data validation, sebaran kategori per blok test, dan contoh Grad-CAM |
| `examples/` | Contoh gambar untuk aplikasi: foto HP kelompok (asli) dan gambar buatan generator AI |
| `models/effnetb0_aug_degradasi.pt` | Bobot model aplikasi: EfficientNet-B0 dengan augmentasi degradasi (state_dict PyTorch) |
| `app.py` | Aplikasi web Gradio: prediksi, probabilitas, kategori (asli, tidak yakin, AI), dan Grad-CAM |
| `requirements.txt` | Library yang dibutuhkan aplikasi |

Semua notebook disimpan beserta output dari eksekusi di Google Colab.

## Ringkasan hasil

Macro-F1 pada data validation (subset 1.800 gambar):

| Model | Macro-F1 | Parameter |
|---|---|---|
| CNN dari nol (baseline) | 0,737 | 0,42 juta |
| ResNet-50, fine-tuning penuh | 0,952 | 23,51 juta |
| EfficientNet-B0, fine-tuning penuh | 0,954 | 4,01 juta |

Macro-F1 per blok split test (200 gambar per kelas per blok):

| Model | Kecerahan 0,5 | Noise | Flip | Bersih | JPEG 50 (dugaan) | Rata-rata |
|---|---|---|---|---|---|---|
| ResNet-50 | 0,810 | 0,794 | 0,938 | 0,934 | 0,899 | 0,875 |
| EfficientNet-B0 | 0,753 | 0,656 | 0,939 | 0,944 | 0,880 | 0,835 |
| ResNet-50 + augmentasi degradasi | 0,814 | 0,863 | 0,925 | 0,932 | 0,903 | 0,887 |
| EfficientNet-B0 + augmentasi degradasi (model aplikasi) | 0,813 | 0,835 | 0,909 | 0,911 | 0,900 | 0,874 |

Temuan utama:
- Ukuran gambar sangat berkorelasi dengan kelas. Decision tree yang hanya memakai lebar, tinggi, dan rasio aspek mencapai akurasi 0,998, sehingga semua gambar diseragamkan ukurannya sebelum masuk model.
- Split test dataset tersusun atas lima blok berurutan dengan perlakuan berbeda. Model bekerja baik pada gambar bersih, tetapi performanya turun pada gambar yang digelapkan dan diberi noise, terutama karena gambar AI diprediksi asli.
- Augmentasi degradasi (JPEG dan blur acak) meningkatkan ketahanan terhadap noise secara nyata.

## Menjalankan notebook

1. Buka notebook di Google Colab dan pilih runtime T4 GPU.
2. Notebook 02 sampai 05 menyimpan data dan hasil ke Google Drive pada folder `MyDrive/deep_learning`.
3. Jalankan berurutan dari 01 sampai 05. Notebook 03 sampai 05 memakai hasil run dari notebook sebelumnya.

## Menjalankan aplikasi

```bash
pip install -r requirements.txt
python app.py
```

Lalu buka http://localhost:7860. Aplikasi menerima satu gambar dan menampilkan probabilitas buatan AI, kategori hasil, dan peta Grad-CAM. Batas kategori "tidak yakin" dibaca dari `kalibrasi.json` bila tersedia.

## Memuat model

```python
import torch
import torch.nn as nn
from torchvision import models

model = models.efficientnet_b0(weights=None)
model.classifier[1] = nn.Linear(model.classifier[1].in_features, 1)
model.load_state_dict(torch.load("models/effnetb0_aug_degradasi.pt", map_location="cpu"))
model.eval()
```

Masukan: gambar RGB 224 x 224 yang dinormalisasi dengan rata-rata dan simpangan baku ImageNet. Keluaran: satu logit, probabilitas gambar buatan AI didapat dengan sigmoid.

## Penggunaan AI

Penyusunan kode dan dokumen dibantu Claude (Anthropic). Seluruh eksperimen dijalankan oleh kelompok di Google Colab, dan seluruh angka berasal dari eksekusi tersebut. Rincian penggunaan AI dicantumkan dalam laporan.
