import glob
import json
import os
import time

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
CONTOH = sorted(glob.glob(os.path.join(FOLDER, "examples", "*.jpg")) + glob.glob(os.path.join(FOLDER, "examples", "*.png")))

if os.path.exists(KALIBRASI_PATH):
    with open(KALIBRASI_PATH) as f:
        BATAS = json.load(f)
else:
    BATAS = {"t_lo": 0.3, "t_hi": 0.7}
T_LO, T_HI = BATAS["t_lo"], BATAS["t_hi"]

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
peta_warna = matplotlib.colormaps["inferno"]


def warnai_peta(cam, ukuran):
    cam_img = Image.fromarray(np.uint8(cam * 255)).resize(ukuran, Image.BILINEAR)
    return peta_warna(np.asarray(cam_img) / 255.0)[..., :3].astype(np.float32)


def campur(dasar, warna, kekuatan):
    a = kekuatan / 100.0
    hasil = (1 - a) * dasar + a * warna
    return Image.fromarray(np.uint8(np.clip(hasil, 0, 1) * 255))


def kategori(p):
    if p >= T_HI:
        return "ai", "Kemungkinan buatan AI", "Model menilai gambar ini kemungkinan dibuat oleh generator AI."
    if p < T_LO:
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


def cincin(p, kode):
    warna = {"asli": "#4ade80", "ai": "#f87171", "ragu": "#fbbf24"}[kode]
    keliling = 2 * np.pi * 42
    isi = keliling * p
    return f"""
<svg class="cincin" viewBox="0 0 100 100" aria-hidden="true">
  <circle cx="50" cy="50" r="42" fill="none" stroke="rgba(255,255,255,0.08)" stroke-width="9"/>
  <circle cx="50" cy="50" r="42" fill="none" stroke="{warna}" stroke-width="9" stroke-linecap="round"
          stroke-dasharray="{isi:.1f} {keliling:.1f}" transform="rotate(-90 50 50)"/>
  <text x="50" y="55" text-anchor="middle">{p * 100:.0f}%</text>
</svg>"""


KARTU_KOSONG = """
<div class="kartu kosong">
  <div class="ikon-kosong">?</div>
  <div class="judul-kartu">Belum ada gambar</div>
  <p>Unggah atau tempel gambar, lalu tekan <b>Periksa gambar</b>.</p>
</div>
"""


def periksa(img, kekuatan):
    if img is None:
        return KARTU_KOSONG, None, None, None
    mulai = time.perf_counter()
    img = img.convert("RGB")
    ukuran_asli = img.size
    if max(img.size) > 1024:
        img.thumbnail((1024, 1024))

    x = praproses(img).unsqueeze(0)
    model.zero_grad()
    logit = model(x)[0, 0]
    p = torch.sigmoid(logit).item()
    kode, label, penjelasan = kategori(p)

    # Grad-CAM menyorot area yang mendukung keputusan model
    (logit if p >= 0.5 else -logit).backward()
    dasar = np.asarray(img, dtype=np.float32) / 255.0
    warna = warnai_peta(gradcam.peta(), img.size)
    durasi = time.perf_counter() - mulai

    daftar = "".join(f"<li>{c}</li>" for c in peringatan(img))
    blok_peringatan = f'<ul class="peringatan">{daftar}</ul>' if daftar else ""
    html = f"""
<div class="kartu {kode}">
  <div class="atas">
    {cincin(p, kode)}
    <div>
      <div class="label-kecil">Hasil pemeriksaan</div>
      <div class="judul-kartu">{label}</div>
      <p>{penjelasan}</p>
    </div>
  </div>
  <div class="baris-prob"><span>Probabilitas buatan AI</span><span class="angka">{p * 100:.1f}%</span></div>
  <div class="bar">
    <div class="garis" style="left:{T_LO * 100}%"></div>
    <div class="garis" style="left:{T_HI * 100}%"></div>
    <div class="penanda" style="left:{p * 100:.1f}%"></div>
  </div>
  <div class="skala"><span style="left:{T_LO * 50:.1f}%">Asli</span><span style="left:{(T_LO + T_HI) * 50:.1f}%">Tidak yakin</span><span style="left:{(1 + T_HI) * 50:.1f}%">AI</span></div>
  <div class="info">
    <span>{ukuran_asli[0]} x {ukuran_asli[1]} px</span>
    <span>{durasi:.2f} detik</span>
    <span>EfficientNet-B0</span>
  </div>
  {blok_peringatan}
  <p class="catatan">Hasil ini adalah bahan pertimbangan, bukan keputusan akhir.</p>
</div>
"""
    return html, img, campur(dasar, warna, kekuatan), {"dasar": dasar, "warna": warna}


def ubah_kekuatan(simpanan, kekuatan):
    if not simpanan:
        return None
    return campur(simpanan["dasar"], simpanan["warna"], kekuatan)


def kosongkan():
    return None, KARTU_KOSONG, None, None, None


HERO = """
<div id="hero">
  <div class="eyebrow">Final project deep learning</div>
  <h1>Asli atau <span>buatan AI?</span></h1>
  <p>Unggah sebuah gambar. Model akan menilai apakah gambar itu foto asli atau dibuat oleh generator AI,
     lengkap dengan peta area yang memengaruhi keputusannya.</p>
  <div class="chips">
    <span class="chip">EfficientNet-B0</span>
    <span class="chip">5 generator AI</span>
    <span class="chip">Grad-CAM</span>
  </div>
</div>
"""

LANGKAH = """
<div class="langkah">
  <div><b>01</b><h3>Unggah gambar</h3><p>Pilih file, seret ke kotak, atau tempel dari clipboard.</p></div>
  <div><b>02</b><h3>Model memeriksa</h3><p>Gambar diubah ke 224 x 224 piksel lalu dinilai oleh model.</p></div>
  <div><b>03</b><h3>Baca hasilnya</h3><p>Lihat probabilitas, kategori, dan area yang paling berpengaruh.</p></div>
</div>
"""

CARA_MEMBACA = f"""
- **Probabilitas buatan AI** menunjukkan seberapa kuat model menilai gambar sebagai buatan generator AI, dari 0% sampai 100%.
- **Kategori**: di bawah {T_LO * 100:.0f}% kemungkinan foto asli, {T_HI * 100:.0f}% ke atas kemungkinan buatan AI, dan di antaranya tidak yakin. Garis tipis pada bar menandai kedua batas tersebut.
- **Grad-CAM** mewarnai area gambar yang paling memengaruhi keputusan model. Area terang berarti pengaruh besar. Geser slider untuk mengatur kekuatan warnanya. Peta ini petunjuk, bukan bukti.
"""


def tabel_html(judul_kolom, baris):
    kepala = "".join(f"<th>{k}</th>" for k in judul_kolom)
    isi = "".join("<tr>" + "".join(f"<td>{v}</td>" for v in b) + "</tr>" for b in baris)
    return f'<table class="tabel"><thead><tr>{kepala}</tr></thead><tbody>{isi}</tbody></table>'


TENTANG_ATAS = f"""
<div class="tentang">
  <div class="stat-grid">
    <div class="stat"><span>Macro-F1 gambar bersih</span><b>0,911</b></div>
    <div class="stat"><span>Rata-rata 5 kondisi test</span><b>0,874</b></div>
    <div class="stat"><span>Foto asli dinilai AI (validation)</span><b>4,7%</b></div>
    <div class="stat"><span>Waktu per gambar (CPU)</span><b>~42 ms</b></div>
  </div>

  <h2>Cara kerja</h2>
  <div class="langkah">
    <div><b>Data</b><h3>Defactify Image Dataset</h3><p>Foto asli dari MS COCO dan gambar dari SD 2.1, SDXL, SD 3, DALL-E 3, dan Midjourney v6. Dipakai 6.000 gambar latih.</p></div>
    <div><b>Model</b><h3>EfficientNet-B0</h3><p>Pretrained ImageNet lalu di-fine-tune penuh, dengan augmentasi kompresi JPEG dan blur supaya lebih tahan gambar terdegradasi.</p></div>
    <div><b>Kalibrasi</b><h3>Batas {T_LO * 100:.0f}% dan {T_HI * 100:.0f}%</h3><p>Dipilih dari data validation supaya paling banyak 5% salah per kelas pada kategori yang yakin.</p></div>
  </div>

  <h2>Hasil per kondisi test</h2>
  <p class="sub">Split test dataset berisi lima kondisi. Setiap kondisi diuji dengan 200 gambar per kelas.</p>
  {tabel_html(["Kondisi", "Macro-F1", "Foto asli dinilai asli", "Gambar AI dinilai AI"], [
      ["Bersih", "0,911", "87,0%", "91,7%"],
      ["Flip horizontal", "0,909", "87,5%", "90,4%"],
      ["JPEG kualitas 50 (dugaan)", "0,900", "94,5%", "86,2%"],
      ["Noise", "0,835", "98,5%", "74,0%"],
      ["Kecerahan 0,5", "0,813", "95,5%", "73,4%"],
  ])}
  <p class="sub">Macro-F1 dihitung dengan ambang 0,5. Persentase dihitung dengan batas kategori aplikasi, sisanya masuk kategori tidak yakin atau kategori yang salah.</p>

  <h2>Sebaran probabilitas pada data validation</h2>
</div>
"""

TENTANG_BAWAH = """
<div class="tentang">
  <h2>Keterbatasan</h2>
  <ul class="daftar">
    <li>Model hanya dilatih dengan lima generator. Gambar dari generator lain belum tentu terdeteksi.</li>
    <li>Gambar AI dalam data latih bergaya foto realistis. Ilustrasi, seni digital, atau gambar bergaya kartun belum tentu terdeteksi dengan baik.</li>
    <li>Performa turun pada gambar gelap dan berderau. Kesalahan yang paling sering adalah gambar AI yang dinilai asli.</li>
    <li>Gambar dari internet umumnya sudah dikompres JPEG, dan kompresi membuat gambar AI cenderung dinilai lebih asli.</li>
    <li>Foto asli yang diedit kuat, misalnya hitam putih atau kontras tinggi, bisa dinilai sebagai buatan AI.</li>
  </ul>
</div>
"""

KAKI = """
<div id="kaki">
  <span>Final project Deep Learning, BINUS University</span>
  <a href="https://github.com/chris-setyawan/AI-Image-Detection" target="_blank">Kode di GitHub</a>
</div>
"""

CSS = """
:root, .dark { --latar: #07070b; --panel: #0f0f16; --garis-tipis: rgba(255, 255, 255, 0.08);
               --teks: #ededf2; --teks-redup: #a1a1aa; --emas: #f5c16c; --merah-muda: #e879f9; }
body, gradio-app { background: var(--latar) !important; }
.gradio-container { max-width: 1180px !important; margin: 0 auto !important; background: transparent !important; }
.mono, .eyebrow, .chip, .langkah b, .info span, .stat span, .tabel th { font-family: 'JetBrains Mono', monospace; }

#hero { position: relative; text-align: center; padding: 64px 16px 36px; overflow: visible; }
#hero::before { content: ""; position: absolute; left: 50%; top: -80px; width: 760px; max-width: 100%; height: 440px;
  transform: translateX(-50%); pointer-events: none; z-index: 0;
  background: radial-gradient(closest-side, rgba(139, 92, 246, 0.32), rgba(232, 121, 249, 0.10) 55%, transparent 80%); }
#hero > * { position: relative; z-index: 1; }
.eyebrow { display: inline-block; font-size: 12px; letter-spacing: 0.14em; text-transform: uppercase; color: var(--emas);
  border: 1px solid rgba(245, 193, 108, 0.35); background: rgba(245, 193, 108, 0.06); padding: 6px 14px; border-radius: 999px; }
#hero h1 { font-size: clamp(2.2rem, 5vw, 3.6rem); font-weight: 800; letter-spacing: -0.03em; line-height: 1.05;
  margin: 20px 0 14px; color: var(--teks); }
#hero h1 span { display: inline-block; background: linear-gradient(90deg, var(--emas), var(--merah-muda));
  -webkit-background-clip: text; background-clip: text; color: transparent !important;
  -webkit-text-fill-color: transparent; padding-bottom: 0.08em; }
#hero p { color: var(--teks-redup); max-width: 620px; margin: 0 auto; font-size: 1.05rem; line-height: 1.6; }
.chips { display: flex; gap: 10px; justify-content: center; flex-wrap: wrap; margin-top: 22px; }
.chip { font-size: 12px; color: #d4d4d8; background: rgba(255, 255, 255, 0.04); border: 1px solid var(--garis-tipis);
  padding: 6px 12px; border-radius: 999px; }

.langkah { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px; margin: 6px 0 18px; }
.langkah > div { background: linear-gradient(180deg, rgba(255, 255, 255, 0.045), rgba(255, 255, 255, 0.01));
  border: 1px solid var(--garis-tipis); border-radius: 18px; padding: 18px; }
.langkah b { font-size: 12px; color: var(--emas); letter-spacing: 0.08em; }
.langkah h3 { margin: 8px 0 6px; font-size: 1.02rem; font-weight: 700; color: var(--teks); }
.langkah p { margin: 0; color: var(--teks-redup); font-size: 0.92rem; line-height: 1.5; }

.block, .form { border-radius: 18px !important; }
#tombol-periksa { background: linear-gradient(90deg, var(--emas), var(--merah-muda)) !important; color: #1b1022 !important;
  border: none !important; border-radius: 999px !important; font-weight: 700 !important; }
#tombol-hapus { border-radius: 999px !important; background: rgba(255, 255, 255, 0.04) !important;
  border: 1px solid rgba(255, 255, 255, 0.14) !important; color: var(--teks) !important; }
button[role="tab"] { font-weight: 600 !important; }
button[role="tab"][aria-selected="true"] { color: var(--emas) !important; }

.kartu { border-radius: 18px; padding: 22px; border: 1px solid var(--garis-tipis); color: var(--teks);
  background: linear-gradient(180deg, rgba(255, 255, 255, 0.05), rgba(255, 255, 255, 0.015)); }
.kartu.asli { box-shadow: inset 0 0 0 1px rgba(74, 222, 128, 0.25); }
.kartu.ai { box-shadow: inset 0 0 0 1px rgba(248, 113, 113, 0.28); }
.kartu.ragu { box-shadow: inset 0 0 0 1px rgba(251, 191, 36, 0.28); }
.kartu .atas { display: flex; gap: 18px; align-items: center; }
.cincin { width: 104px; height: 104px; flex: none; }
.cincin text { fill: var(--teks); font-size: 20px; font-weight: 800; font-family: 'Plus Jakarta Sans', sans-serif; }
.kartu .label-kecil { font-size: 11px; text-transform: uppercase; letter-spacing: 0.12em; color: var(--teks-redup);
  font-family: 'JetBrains Mono', monospace; }
.kartu .judul-kartu { font-size: 1.55rem; font-weight: 800; letter-spacing: -0.01em; margin-top: 4px; }
.kartu.asli .judul-kartu { color: #4ade80; }
.kartu.ai .judul-kartu { color: #f87171; }
.kartu.ragu .judul-kartu { color: #fbbf24; }
.kartu p { margin: 6px 0 0; line-height: 1.55; color: var(--teks-redup); }
.kartu.kosong { text-align: center; padding: 56px 22px; }
.ikon-kosong { width: 54px; height: 54px; border-radius: 50%; margin: 0 auto 12px; display: flex; align-items: center;
  justify-content: center; font-size: 24px; font-weight: 800; color: var(--emas); border: 1px dashed rgba(245, 193, 108, 0.5); }
.baris-prob { display: flex; justify-content: space-between; margin-top: 20px; font-size: 0.92rem; color: var(--teks-redup); }
.baris-prob .angka { font-weight: 800; color: var(--teks); }
.bar { position: relative; height: 8px; border-radius: 4px; margin-top: 10px;
  background: linear-gradient(90deg, #22c55e, #f59e0b, #ef4444); }
.bar .garis { position: absolute; top: -4px; bottom: -4px; width: 2px; background: rgba(255, 255, 255, 0.55); }
.bar .penanda { position: absolute; top: 50%; width: 18px; height: 18px; border-radius: 50%; transform: translate(-50%, -50%);
  background: var(--latar); border: 4px solid #ffffff; }
.skala { position: relative; height: 18px; font-size: 0.75rem; color: var(--teks-redup); margin-top: 6px; }
.skala span { position: absolute; top: 0; transform: translateX(-50%); white-space: nowrap; }
.info { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 16px; }
.info span { font-size: 11px; color: #d4d4d8; background: rgba(255, 255, 255, 0.05); border: 1px solid var(--garis-tipis);
  padding: 4px 10px; border-radius: 999px; }
.peringatan { margin: 14px 0 0; padding: 10px 14px 10px 30px; border-radius: 12px; color: #fde68a;
  background: rgba(251, 191, 36, 0.08); border: 1px solid rgba(251, 191, 36, 0.25); font-size: 0.9rem; }
.catatan { font-size: 0.82rem !important; margin-top: 14px !important; }

.tentang h2 { font-size: 1.3rem; font-weight: 800; color: var(--teks); margin: 28px 0 8px; }
.tentang .sub { color: var(--teks-redup); font-size: 0.9rem; margin: 6px 0; }
.stat-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 14px; margin-top: 8px; }
.stat { border: 1px solid var(--garis-tipis); border-radius: 18px; padding: 16px;
  background: linear-gradient(180deg, rgba(255, 255, 255, 0.045), rgba(255, 255, 255, 0.01)); }
.stat span { display: block; font-size: 11px; color: var(--teks-redup); text-transform: uppercase; letter-spacing: 0.06em; }
.stat b { display: block; font-size: 1.8rem; font-weight: 800; color: var(--teks); margin-top: 6px; }
.tabel { width: 100%; border-collapse: collapse; margin-top: 8px; font-size: 0.92rem; border: none !important; }
.tabel tr, .tabel thead, .tabel tbody { border: none !important; }
.tabel th, .tabel td { border-left: none !important; border-right: none !important; border-top: none !important;
  background: transparent !important; }
.tabel th { text-align: left; font-size: 11px; font-weight: 500; text-transform: uppercase; letter-spacing: 0.06em;
  color: var(--teks-redup); padding: 10px 12px; border-bottom: 1px solid var(--garis-tipis); }
.tabel td { padding: 10px 12px; border-bottom: 1px solid var(--garis-tipis); color: var(--teks); }
.daftar { color: var(--teks-redup); line-height: 1.7; padding-left: 20px; }
#kaki { display: flex; justify-content: space-between; flex-wrap: wrap; gap: 8px; color: var(--teks-redup);
  font-size: 0.85rem; padding: 28px 4px 20px; margin-top: 24px; border-top: 1px solid var(--garis-tipis); }
#kaki a { color: var(--emas); text-decoration: none; }
footer { display: none !important; }

@media (max-width: 760px) {
  .langkah, .stat-grid { grid-template-columns: 1fr; }
  .kartu .atas { flex-direction: column; align-items: flex-start; }
}
"""

GELAP = dict(
    body_background_fill="#07070b", block_background_fill="#0f0f16", background_fill_primary="#0f0f16",
    background_fill_secondary="#13131c", panel_background_fill="#0f0f16", input_background_fill="#13131c",
    block_border_color="rgba(255,255,255,0.08)", border_color_primary="rgba(255,255,255,0.10)",
    body_text_color="#ededf2", body_text_color_subdued="#a1a1aa", block_title_text_color="#ededf2",
    block_label_background_fill="rgba(255,255,255,0.06)", block_label_text_color="#d4d4d8",
    button_secondary_background_fill="rgba(255,255,255,0.04)", button_secondary_text_color="#ededf2",
    color_accent_soft="rgba(245,193,108,0.15)",
)
TEMA = gr.themes.Base(
    primary_hue="amber",
    neutral_hue="zinc",
    font=[gr.themes.GoogleFont("Plus Jakarta Sans"), "sans-serif"],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "monospace"],
).set(
    **GELAP, **{k + "_dark": v for k, v in GELAP.items()},
    slider_color="#f5c16c", color_accent="#f5c16c", block_radius="18px", button_large_radius="999px",
    block_shadow="none", shadow_drop="none",
)
JS_GELAP = "() => { document.body.classList.add('dark'); document.documentElement.classList.add('dark'); }"

with gr.Blocks(title="Deteksi Gambar Buatan AI") as demo:
    gr.HTML(HERO)
    with gr.Tabs():
        with gr.Tab("Periksa gambar"):
            gr.HTML(LANGKAH)
            with gr.Row(equal_height=False):
                with gr.Column(scale=1):
                    masukan = gr.Image(type="pil", label="Gambar", sources=["upload", "clipboard"], height=420)
                    with gr.Row():
                        tombol_hapus = gr.Button("Hapus", elem_id="tombol-hapus")
                        tombol = gr.Button("Periksa gambar", elem_id="tombol-periksa")
                    if CONTOH:
                        contoh = gr.Examples(examples=CONTOH, inputs=masukan, label="Contoh gambar")
                with gr.Column(scale=1):
                    kartu = gr.HTML(KARTU_KOSONG)
            with gr.Group():
                with gr.Row(equal_height=True):
                    asli = gr.Image(label="Gambar", interactive=False, height=320, buttons=["fullscreen"])
                    peta = gr.Image(label="Grad-CAM", interactive=False, height=320, buttons=["download", "fullscreen"])
                kekuatan = gr.Slider(0, 100, value=50, step=5, label="Kekuatan warna Grad-CAM (%)")
            simpanan = gr.State(None)
            with gr.Accordion("Cara membaca hasil", open=False):
                gr.Markdown(CARA_MEMBACA)
        with gr.Tab("Tentang model"):
            gr.HTML(TENTANG_ATAS)
            gr.Image(os.path.join(FOLDER, "assets", "sebaran_probabilitas_val.png"), show_label=False,
                     interactive=False, height=320, buttons=[])
            gr.HTML(TENTANG_BAWAH)
    gr.HTML(KAKI)

    keluaran = [kartu, asli, peta, simpanan]
    tombol.click(periksa, inputs=[masukan, kekuatan], outputs=keluaran)
    masukan.upload(periksa, inputs=[masukan, kekuatan], outputs=keluaran)
    kekuatan.change(ubah_kekuatan, inputs=[simpanan, kekuatan], outputs=peta)
    tombol_hapus.click(kosongkan, outputs=[masukan] + keluaran)

if __name__ == "__main__":
    demo.launch(theme=TEMA, css=CSS, js=JS_GELAP)
