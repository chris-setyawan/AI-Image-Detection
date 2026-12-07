import json
import os

import gradio as gr
import matplotlib
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms as T

FOLDER = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(FOLDER, "models", "effnetb0_aug_degradasi.pt")
KALIBRASI_PATH = os.path.join(FOLDER, "kalibrasi.json")

# batas kategori; nilai sementara dipakai sampai kalibrasi.json dari notebook 06 tersedia
if os.path.exists(KALIBRASI_PATH):
    with open(KALIBRASI_PATH) as f:
        BATAS = json.load(f)
else:
    BATAS = {"t_lo": 0.3, "t_hi": 0.7, "sementara": True}

# model sama dengan saat training: EfficientNet-B0, keluaran satu logit
model = models.efficientnet_b0(weights=None)
model.classifier[1] = nn.Linear(model.classifier[1].in_features, 1)
model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu", weights_only=True))
model.eval()

# praproses sama dengan evaluasi di notebook (mode resize, tanpa augmentasi)
praproses = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


class GradCAM:
    """Menyimpan aktivasi dan gradien lapisan konvolusi terakhir."""

    def __init__(self, layer):
        self.aktivasi = None
        self.gradien = None
        layer.register_forward_hook(self._simpan)

    def _simpan(self, modul, masukan, keluaran):
        self.aktivasi = keluaran
        keluaran.register_hook(self._simpan_gradien)

    def _simpan_gradien(self, grad):
        self.gradien = grad

    def peta(self):
        bobot = self.gradien.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((bobot * self.aktivasi).sum(dim=1))[0]
        if cam.max() > 0:
            cam = cam / cam.max()
        return cam.detach().cpu().numpy()


gradcam = GradCAM(model.features[-1])
peta_warna = matplotlib.colormaps["jet"]


def tumpuk_peta(img, cam):
    cam_img = Image.fromarray(np.uint8(cam * 255)).resize(img.size, Image.BILINEAR)
    warna = peta_warna(np.asarray(cam_img) / 255.0)[..., :3]
    dasar = np.asarray(img, dtype=np.float32) / 255.0
    hasil = 0.55 * dasar + 0.45 * warna
    return Image.fromarray(np.uint8(np.clip(hasil, 0, 1) * 255))


def kategori(p):
    if p >= BATAS["t_hi"]:
        return "ai", "Kemungkinan buatan AI", "Model menilai gambar ini kemungkinan dibuat oleh generator AI."
    if p < BATAS["t_lo"]:
        return "asli", "Kemungkinan foto asli", "Model menilai gambar ini kemungkinan foto asli."
    return "ragu", "Tidak yakin", "Model tidak cukup yakin. Sebaiknya periksa sumber gambar dengan cara lain."


def peringatan(img):
    catatan = []
    terang = np.asarray(img.convert("L"), dtype=np.float32).mean()
    if terang < 70:
        catatan.append("Gambar cukup gelap. Pada pengujian, model kurang andal untuk gambar gelap.")
    if min(img.size) < 224:
        catatan.append("Resolusi gambar kecil, sehingga detail yang dipakai model terbatas.")
    return catatan


KARTU_KOSONG = """
<div class="kartu kosong">
  <div class="judul-kartu">Belum ada gambar</div>
  <p>Unggah atau tempel gambar di sebelah kiri, lalu tekan <b>Periksa gambar</b>.</p>
</div>
"""


def periksa(img):
    if img is None:
        return KARTU_KOSONG, None
    img = img.convert("RGB")
    if max(img.size) > 1024:
        img.thumbnail((1024, 1024))

    x = praproses(img).unsqueeze(0)
    model.zero_grad()
    logit = model(x)[0, 0]
    p = torch.sigmoid(logit).item()
    kode, label, penjelasan = kategori(p)

    # Grad-CAM menyorot area yang mendukung keputusan model
    (logit if p >= 0.5 else -logit).backward()
    overlay = tumpuk_peta(img, gradcam.peta())

    persen = round(p * 100, 1)
    daftar = "".join(f"<li>{c}</li>" for c in peringatan(img))
    blok_peringatan = f'<ul class="peringatan">{daftar}</ul>' if daftar else ""
    html = f"""
<div class="kartu {kode}">
  <div class="label-kecil">Hasil</div>
  <div class="judul-kartu">{label}</div>
  <p>{penjelasan}</p>
  <div class="baris-prob"><span>Probabilitas buatan AI</span><span class="angka">{persen}%</span></div>
  <div class="bar">
    <div class="garis" style="left:{BATAS['t_lo'] * 100}%"></div>
    <div class="garis" style="left:{BATAS['t_hi'] * 100}%"></div>
    <div class="penanda" style="left:{persen}%"></div>
  </div>
  <div class="skala"><span>Asli</span><span>Tidak yakin</span><span>AI</span></div>
  {blok_peringatan}
  <p class="catatan">Hasil ini adalah bahan pertimbangan, bukan keputusan akhir.</p>
</div>
"""
    return html, overlay


CSS = """
.gradio-container { max-width: 1120px !important; margin: 0 auto; }
#kepala { text-align: center; padding: 18px 0 6px; }
#kepala h1 { font-size: 1.9rem; font-weight: 700; margin-bottom: 4px; }
#kepala p { opacity: 0.75; margin: 0; }
.kartu { border-radius: 14px; padding: 20px 22px; border: 1px solid var(--border-color-primary);
         background: var(--block-background-fill); }
.kartu p { margin: 6px 0 0; line-height: 1.5; }
.kartu .label-kecil { font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.06em; opacity: 0.7; }
.kartu .judul-kartu { font-size: 1.6rem; font-weight: 700; margin-top: 2px; }
.kartu.asli { border-left: 6px solid #16a34a; }
.kartu.ai { border-left: 6px solid #dc2626; }
.kartu.ragu { border-left: 6px solid #d97706; }
.kartu.asli .judul-kartu { color: #16a34a; }
.kartu.ai .judul-kartu { color: #dc2626; }
.kartu.ragu .judul-kartu { color: #d97706; }
.kartu.kosong { text-align: center; padding: 48px 22px; }
.baris-prob { display: flex; justify-content: space-between; margin-top: 18px; font-size: 0.95rem; }
.baris-prob .angka { font-weight: 700; }
.bar { position: relative; height: 10px; border-radius: 5px; margin: 10px 0 0;
       background: linear-gradient(90deg, #16a34a, #d97706, #dc2626); }
.bar .garis { position: absolute; top: -3px; bottom: -3px; width: 2px; background: var(--body-text-color); opacity: 0.45; }
.bar .penanda { position: absolute; top: 50%; width: 18px; height: 18px; border-radius: 50%;
                transform: translate(-50%, -50%); background: var(--body-background-fill);
                border: 4px solid var(--body-text-color); box-shadow: 0 1px 4px rgba(0, 0, 0, 0.35); }
.skala { display: flex; justify-content: space-between; font-size: 0.78rem; opacity: 0.7; margin-top: 4px; }
.peringatan { margin: 14px 0 0; padding: 10px 14px 10px 30px; border-radius: 10px;
              background: rgba(217, 119, 6, 0.12); font-size: 0.92rem; }
.catatan { font-size: 0.85rem; opacity: 0.7; margin-top: 14px !important; }
#kaki { text-align: center; opacity: 0.6; font-size: 0.85rem; padding: 8px 0 16px; }
"""

TEMA = gr.themes.Soft(
    primary_hue="orange",
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("Inter"), "sans-serif"],
)

CARA_MEMBACA = f"""
- **Probabilitas buatan AI** menunjukkan seberapa kuat model menilai gambar sebagai buatan generator AI, dari 0% sampai 100%.
- **Kategori**: di bawah {BATAS['t_lo'] * 100:.0f}% dianggap kemungkinan foto asli, {BATAS['t_hi'] * 100:.0f}% ke atas kemungkinan buatan AI, dan di antaranya tidak yakin. Garis tipis pada bar menandai kedua batas tersebut.
- **Grad-CAM** mewarnai area gambar yang paling memengaruhi keputusan model. Merah dan kuning berarti pengaruh besar, biru berarti pengaruh kecil. Peta ini petunjuk, bukan bukti.
"""

BATASAN = """
- Model dilatih dengan foto asli dari MS COCO dan gambar dari lima generator: Stable Diffusion 2.1, SDXL, Stable Diffusion 3, DALL-E 3, dan Midjourney v6. Gambar dari generator lain belum tentu terdeteksi.
- Gambar AI dalam data latih bergaya foto realistis. Ilustrasi, seni digital, atau gambar bergaya kartun belum tentu terdeteksi dengan baik dan bisa masuk kategori tidak yakin.
- Gambar dari internet umumnya sudah dikompres JPEG. Pada pengujian, kompresi membuat gambar AI cenderung dinilai lebih asli.
- Pada pengujian, performa turun untuk gambar yang digelapkan (macro-F1 0,81) dan diberi noise (0,84), dibanding gambar bersih (0,91). Kesalahan yang paling sering terjadi adalah gambar AI yang dinilai asli.
- Model cenderung memakai tekstur halus. Foto asli yang buram atau sangat halus bisa dinilai sebagai buatan AI.
- Gambar diubah ke ukuran 224 x 224 piksel sebelum diproses, sehingga detail kecil bisa hilang.
"""

with gr.Blocks(title="Deteksi Gambar Buatan AI") as demo:
    gr.HTML("""
<div id="kepala">
  <h1>Deteksi Gambar Buatan AI</h1>
  <p>Unggah gambar untuk melihat apakah model menilainya sebagai foto asli atau buatan AI.</p>
</div>
""")
    with gr.Row(equal_height=False):
        with gr.Column(scale=1):
            masukan = gr.Image(type="pil", label="Gambar", sources=["upload", "clipboard"], height=440)
            with gr.Row():
                tombol_hapus = gr.Button("Hapus")
                tombol = gr.Button("Periksa gambar", variant="primary")
        with gr.Column(scale=1):
            kartu = gr.HTML(KARTU_KOSONG)
            peta = gr.Image(label="Grad-CAM", interactive=False, height=300)
    with gr.Accordion("Cara membaca hasil", open=False):
        gr.Markdown(CARA_MEMBACA)
    with gr.Accordion("Batasan model", open=False):
        gr.Markdown(BATASAN)
    gr.HTML('<div id="kaki">Final project Deep Learning, BINUS University. Model: EfficientNet-B0 dengan augmentasi degradasi.</div>')

    tombol.click(periksa, inputs=masukan, outputs=[kartu, peta])
    masukan.upload(periksa, inputs=masukan, outputs=[kartu, peta])
    tombol_hapus.click(lambda: (None, KARTU_KOSONG, None), outputs=[masukan, kartu, peta])

if __name__ == "__main__":
    demo.launch(theme=TEMA, css=CSS)
