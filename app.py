import base64
import glob
import io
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
GITHUB = "https://github.com/chris-setyawan/AI-Image-Detection"
MAKS_RIWAYAT = 8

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


LABEL_SINGKAT = {"asli": "Asli", "ai": "AI", "ragu": "Tidak yakin"}
WARNA = {"asli": "#4ade80", "ai": "#f87171", "ragu": "#fbbf24"}
KELILING = 2 * np.pi * 42


def peringatan(img):
    catatan = []
    terang = np.asarray(img.convert("L"), dtype=np.float32).mean()
    if terang < 70:
        catatan.append("Gambar cukup gelap. Pada pengujian, model kurang andal untuk gambar gelap.")
    if min(img.size) < 224:
        catatan.append("Resolusi gambar kecil, sehingga detail yang dipakai model terbatas.")
    return catatan


def cincin(p, kode):
    sisa = KELILING * (1 - p)
    return f"""
<div class="cincin-wrap">
  <svg class="cincin" viewBox="0 0 100 100" aria-hidden="true">
    <circle cx="50" cy="50" r="42" fill="none" stroke="rgba(255,255,255,0.08)" stroke-width="9"/>
    <circle class="isi" cx="50" cy="50" r="42" fill="none" stroke="{WARNA[kode]}" stroke-width="9" stroke-linecap="round"
            stroke-dasharray="{KELILING:.1f} {KELILING:.1f}" style="stroke-dashoffset:{sisa:.1f}" transform="rotate(-90 50 50)"/>
  </svg>
  <span class="angka-cincin" data-hitung="{p * 100:.0f}">{p * 100:.0f}%</span>
</div>"""


def gambar_kecil(img):
    kecil = img.copy()
    kecil.thumbnail((180, 180))
    buf = io.BytesIO()
    kecil.save(buf, "JPEG", quality=75)
    return base64.b64encode(buf.getvalue()).decode()


def html_riwayat(riwayat):
    if not riwayat:
        return ""
    isi = "".join(
        f'<div class="riwayat-item {r["kode"]}"><img src="data:image/jpeg;base64,{r["thumb"]}" alt="">'
        f'<div><b>{r["p"] * 100:.0f}%</b><span>{LABEL_SINGKAT[r["kode"]]}</span></div></div>'
        for r in riwayat
    )
    return f"""
<div class="riwayat">
  <div class="riwayat-judul">Riwayat pemeriksaan <span>{len(riwayat)} gambar di sesi ini</span></div>
  <div class="riwayat-grid">{isi}</div>
</div>"""


KARTU_KOSONG = """
<div class="kartu kosong">
  <div class="ikon-kosong">?</div>
  <div class="judul-kartu">Belum ada gambar</div>
  <p>Unggah atau tempel gambar, lalu hasilnya muncul di sini.</p>
</div>
"""


def nilai(img, kekuatan):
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
    simpanan = {"dasar": dasar, "warna": warna}
    entri = {"thumb": gambar_kecil(img), "p": p, "kode": kode}
    return html, img, campur(dasar, warna, kekuatan), simpanan, entri


def periksa_baru(img, kekuatan, riwayat):
    """Dipanggil saat gambar baru masuk; hasilnya dicatat ke riwayat."""
    riwayat = riwayat or []
    if img is None:
        return KARTU_KOSONG, None, None, None, riwayat, html_riwayat(riwayat)
    html, asli, peta, simpanan, entri = nilai(img, kekuatan)
    riwayat = ([entri] + riwayat)[:MAKS_RIWAYAT]
    return html, asli, peta, simpanan, riwayat, html_riwayat(riwayat)


def periksa_ulang(img, kekuatan):
    if img is None:
        return KARTU_KOSONG, None, None, None
    html, asli, peta, simpanan, _ = nilai(img, kekuatan)
    return html, asli, peta, simpanan


def ubah_kekuatan(simpanan, kekuatan):
    if not simpanan:
        return None
    return campur(simpanan["dasar"], simpanan["warna"], kekuatan)


def kosongkan():
    return None, KARTU_KOSONG, None, None, None


LOGO = """
<svg viewBox="0 0 32 32" width="30" height="30" aria-hidden="true">
  <defs><linearGradient id="lg" x1="0" y1="0" x2="1" y2="1">
    <stop offset="0" stop-color="#f5c16c"/><stop offset="1" stop-color="#a855f7"/></linearGradient></defs>
  <rect width="32" height="32" rx="9" fill="url(#lg)"/>
  <path d="M9 13V9h4M19 9h4v4M23 19v4h-4M13 23H9v-4" fill="none" stroke="#14101c" stroke-width="2.2" stroke-linecap="round"/>
  <circle cx="16" cy="16" r="3.2" fill="#14101c"/>
</svg>
"""

NAVBAR = f"""
<nav class="nav">
  <a class="merek-nav" href="#" data-tab="Periksa gambar">{LOGO}<span>Deteksi AI</span></a>
  <div class="tautan">
    <a href="#" data-tab="Periksa gambar">Periksa</a>
    <a href="#" data-tab="Tentang model">Tentang model</a>
    <a class="tombol-nav" href="{GITHUB}" target="_blank" rel="noopener">GitHub</a>
  </div>
</nav>
"""

HERO = """
<div id="hero">
  <div class="orb orb-1"></div>
  <div class="orb orb-2"></div>
  <div class="eyebrow">Final project deep learning</div>
  <h1>Asli atau <span>buatan AI?</span></h1>
  <p>Unggah sebuah gambar. Model akan menilai apakah gambar itu foto asli atau dibuat oleh generator AI,
     lengkap dengan peta area yang memengaruhi keputusannya.</p>
  <div class="chips">
    <span class="chip">EfficientNet-B0</span>
    <span class="chip">Kalibrasi 3 kategori</span>
    <span class="chip">Grad-CAM</span>
  </div>
  <div class="strip">
    <div class="strip-judul">Dilatih mengenali gambar dari</div>
    <div class="merek-generator">
      <span>Stable Diffusion 2.1</span><span>SDXL</span><span>Stable Diffusion 3</span><span>DALL-E 3</span><span>Midjourney v6</span>
    </div>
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
- **Riwayat** menyimpan gambar yang sudah diperiksa selama halaman ini terbuka, supaya hasilnya bisa dibandingkan.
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
  <p class="sub">Persentase dihitung per kelas. Garis putus-putus menandai batas kategori aplikasi.</p>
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

KAKI = f"""
<div id="kaki">
  <div class="kaki-merek">{LOGO}<div><b>Deteksi AI</b><span>Final project Deep Learning, BINUS University</span></div></div>
  <div class="kaki-tautan">
    <a href="#" data-tab="Periksa gambar">Periksa gambar</a>
    <a href="#" data-tab="Tentang model">Tentang model</a>
    <a href="{GITHUB}" target="_blank" rel="noopener">Kode di GitHub</a>
  </div>
</div>
"""

PETUNJUK_UPLOAD = "# Seret gambar ke sini\natau klik untuk memilih file, atau tempel dari clipboard"

CSS = """
:root, .dark { --latar: #07070b; --garis-tipis: rgba(255, 255, 255, 0.08); --teks: #ededf2; --teks-redup: #a1a1aa;
               --emas: #f5c16c; --merah-muda: #e879f9; --ungu: #a855f7;
               --kartu-isi: linear-gradient(180deg, #15151f, #0d0d14);
               --kartu-bingkai: linear-gradient(135deg, rgba(168, 85, 247, 0.45), rgba(255, 255, 255, 0.06) 45%, rgba(245, 193, 108, 0.35)); }
html, body { background: var(--latar) !important; }
body::before { content: ""; position: fixed; inset: 0; z-index: 0; pointer-events: none;
  background-image: linear-gradient(rgba(255, 255, 255, 0.035) 1px, transparent 1px),
                    linear-gradient(90deg, rgba(255, 255, 255, 0.035) 1px, transparent 1px);
  background-size: 56px 56px;
  -webkit-mask-image: radial-gradient(ellipse 80% 55% at 50% 0%, #000 25%, transparent 75%);
  mask-image: radial-gradient(ellipse 80% 55% at 50% 0%, #000 25%, transparent 75%); }
gradio-app, .gradio-container { position: relative; z-index: 1; background: transparent !important; }
.gradio-container { max-width: 1180px !important; margin: 0 auto !important; }
.eyebrow, .chip, .langkah b, .info span, .stat span, .tabel th, .label-kecil, .strip-judul { font-family: 'JetBrains Mono', monospace; }

#navbar { position: fixed !important; top: 12px; left: 50%; transform: translateX(-50%); z-index: 50;
  width: min(1148px, calc(100% - 32px)); padding: 0 !important; border: none !important; background: transparent !important; }
.nav { display: flex; align-items: center; justify-content: space-between; gap: 12px; padding: 8px 10px 8px 12px;
  border-radius: 999px; border: 1px solid var(--garis-tipis); background: rgba(12, 12, 18, 0.72);
  backdrop-filter: blur(14px); -webkit-backdrop-filter: blur(14px); }
.nav a { color: var(--teks-redup); text-decoration: none; font-size: 0.92rem; font-weight: 600; }
.nav a:hover { color: var(--teks); }
.merek-nav { display: flex; align-items: center; gap: 10px; color: var(--teks) !important; font-weight: 800 !important; font-size: 1rem !important; }
.tautan { display: flex; align-items: center; gap: 22px; }
.tombol-nav { color: #1b1022 !important; background: linear-gradient(90deg, var(--emas), var(--merah-muda));
  padding: 8px 16px; border-radius: 999px; }

#hero { position: relative; text-align: center; padding: 120px 16px 28px; }
#hero::before { content: ""; position: absolute; left: 50%; top: -40px; width: 780px; max-width: 100%; height: 460px;
  transform: translateX(-50%); pointer-events: none; z-index: 0;
  background: radial-gradient(closest-side, rgba(139, 92, 246, 0.34), rgba(232, 121, 249, 0.10) 55%, transparent 80%); }
#hero > * { position: relative; z-index: 1; }
.orb { position: absolute !important; border-radius: 50%; pointer-events: none; z-index: 0 !important; }
.orb-1 { width: 140px; height: 140px; left: 6%; top: 120px; opacity: 0.55;
  background: radial-gradient(circle at 35% 30%, #f5c16c, #7c3aed 55%, transparent 72%); filter: blur(2px); }
.orb-2 { width: 90px; height: 90px; right: 9%; top: 60px; opacity: 0.45;
  background: radial-gradient(circle at 35% 30%, #e879f9, #312e81 60%, transparent 75%); filter: blur(1px); }
.eyebrow { display: inline-block; font-size: 12px; letter-spacing: 0.14em; text-transform: uppercase; color: var(--emas);
  border: 1px solid rgba(245, 193, 108, 0.35); background: rgba(245, 193, 108, 0.06); padding: 6px 14px; border-radius: 999px; }
#hero h1 { font-size: clamp(2.3rem, 5.4vw, 3.9rem); font-weight: 800; letter-spacing: -0.035em; line-height: 1.04;
  margin: 20px 0 14px; color: var(--teks); }
#hero h1 span { display: inline-block; background-image: linear-gradient(90deg, #f5c16c, #e879f9) !important;
  -webkit-background-clip: text !important; background-clip: text !important; color: transparent !important;
  -webkit-text-fill-color: transparent; padding-bottom: 0.08em; }
#hero p { color: var(--teks-redup); max-width: 620px; margin: 0 auto; font-size: 1.05rem; line-height: 1.6; }
.chips { display: flex; gap: 10px; justify-content: center; flex-wrap: wrap; margin-top: 22px; }
.chip { font-size: 12px; color: #d4d4d8; background: rgba(255, 255, 255, 0.04); border: 1px solid var(--garis-tipis);
  padding: 6px 12px; border-radius: 999px; }
.strip { margin-top: 44px; }
.strip-judul { font-size: 11px; letter-spacing: 0.14em; text-transform: uppercase; color: #71717a; }
.merek-generator { display: flex; justify-content: center; flex-wrap: wrap; gap: 14px 34px; margin-top: 14px; }
.merek-generator span { font-size: 1.02rem; font-weight: 800; letter-spacing: -0.01em; color: #6b6b78; }

.langkah { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px; margin: 6px 0 18px; }
.langkah > div, .stat { border: 1px solid transparent; border-radius: 18px; padding: 18px;
  background: var(--kartu-isi) padding-box, var(--kartu-bingkai) border-box; }
.langkah b { font-size: 12px; color: var(--emas); letter-spacing: 0.08em; }
.langkah h3 { margin: 8px 0 6px; font-size: 1.02rem; font-weight: 700; color: var(--teks); }
.langkah p { margin: 0; color: var(--teks-redup); font-size: 0.92rem; line-height: 1.5; }

.block, .form { border-radius: 18px !important; }
#masukan { border: 1px dashed rgba(245, 193, 108, 0.35) !important; transition: border-color 0.2s, box-shadow 0.2s; }
#masukan:hover { border-color: rgba(245, 193, 108, 0.8) !important; box-shadow: 0 0 0 4px rgba(245, 193, 108, 0.07); }
#masukan h1 { font-size: 1.15rem !important; font-weight: 800 !important; color: var(--teks) !important; margin-bottom: 4px; }
#tombol-periksa { background: linear-gradient(90deg, var(--emas), var(--merah-muda)) !important; color: #1b1022 !important;
  border: none !important; border-radius: 999px !important; font-weight: 700 !important; }
#tombol-hapus { border-radius: 999px !important; background: rgba(255, 255, 255, 0.04) !important;
  border: 1px solid rgba(255, 255, 255, 0.14) !important; color: var(--teks) !important; }
.gallery { display: grid !important; grid-template-columns: repeat(auto-fill, minmax(88px, 1fr)); gap: 10px !important; }
button.gallery-item { border-radius: 12px !important; padding: 0 !important; overflow: hidden; width: 100% !important;
  height: 88px !important; border: 1px solid var(--garis-tipis) !important; background: #0f0f16 !important;
  transition: border-color 0.2s, transform 0.2s; }
button.gallery-item:hover { border-color: rgba(245, 193, 108, 0.7) !important; transform: translateY(-2px); }
button.gallery-item > span, button.gallery-item .container { display: block !important; width: 100% !important;
  height: 100% !important; max-width: none !important; }
button.gallery-item img { width: 100% !important; height: 100% !important; max-width: none !important; object-fit: cover; }
button[role="tab"] { font-weight: 600 !important; }
button[role="tab"][aria-selected="true"] { color: var(--emas) !important; }

@keyframes muncul { from { opacity: 0; transform: translateY(14px); } to { opacity: 1; transform: none; } }
@keyframes isi-cincin { from { stroke-dashoffset: 263.9; } }
.kartu { border: 1px solid transparent; border-radius: 18px; padding: 22px; color: var(--teks);
  background: var(--kartu-isi) padding-box, var(--kartu-bingkai) border-box; animation: muncul 0.5s ease both; }
.kartu.asli { box-shadow: 0 24px 80px -36px rgba(74, 222, 128, 0.55); }
.kartu.ai { box-shadow: 0 24px 80px -36px rgba(248, 113, 113, 0.6); }
.kartu.ragu { box-shadow: 0 24px 80px -36px rgba(251, 191, 36, 0.55); }
.kartu .atas { display: flex; gap: 18px; align-items: center; }
.cincin-wrap { position: relative; width: 108px; height: 108px; flex: none; }
.cincin { width: 108px; height: 108px; }
.cincin .isi { animation: isi-cincin 1.1s cubic-bezier(0.2, 0.8, 0.2, 1) both; }
.angka-cincin { position: absolute; inset: 0; display: flex; align-items: center; justify-content: center;
  font-size: 1.35rem; font-weight: 800; color: var(--teks); }
.kartu .label-kecil { font-size: 11px; text-transform: uppercase; letter-spacing: 0.12em; color: var(--teks-redup); }
.kartu .judul-kartu { font-size: 1.55rem; font-weight: 800; letter-spacing: -0.01em; margin-top: 4px; }
.kartu.asli .judul-kartu { color: #4ade80; }
.kartu.ai .judul-kartu { color: #f87171; }
.kartu.ragu .judul-kartu { color: #fbbf24; }
.kartu p { margin: 6px 0 0; line-height: 1.55; color: var(--teks-redup); }
.kartu.kosong { text-align: center; padding: 64px 22px; animation: none; }
.ikon-kosong { width: 54px; height: 54px; border-radius: 50%; margin: 0 auto 12px; display: flex; align-items: center;
  justify-content: center; font-size: 24px; font-weight: 800; color: var(--emas); border: 1px dashed rgba(245, 193, 108, 0.5); }
.baris-prob { display: flex; justify-content: space-between; margin-top: 20px; font-size: 0.92rem; color: var(--teks-redup); }
.baris-prob .angka { font-weight: 800; color: var(--teks); }
.bar { position: relative; height: 8px; border-radius: 4px; margin-top: 10px;
  background: linear-gradient(90deg, #22c55e, #f59e0b, #ef4444); }
.bar .garis { position: absolute; top: -4px; bottom: -4px; width: 2px; background: rgba(255, 255, 255, 0.55); }
.bar .penanda { position: absolute; top: 50%; width: 18px; height: 18px; border-radius: 50%; transform: translate(-50%, -50%);
  background: var(--latar); border: 4px solid #ffffff; box-shadow: 0 0 0 4px rgba(255, 255, 255, 0.08); }
.skala { position: relative; height: 18px; font-size: 0.75rem; color: var(--teks-redup); margin-top: 6px; }
.skala span { position: absolute; top: 0; transform: translateX(-50%); white-space: nowrap; }
.info { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 16px; }
.info span { font-size: 11px; color: #d4d4d8; background: rgba(255, 255, 255, 0.05); border: 1px solid var(--garis-tipis);
  padding: 4px 10px; border-radius: 999px; }
.peringatan { margin: 14px 0 0; padding: 10px 14px 10px 30px; border-radius: 12px; color: #fde68a;
  background: rgba(251, 191, 36, 0.08); border: 1px solid rgba(251, 191, 36, 0.25); font-size: 0.9rem; }
.catatan { font-size: 0.82rem !important; margin-top: 14px !important; }

.riwayat { margin-top: 6px; }
.riwayat-judul { font-weight: 800; color: var(--teks); font-size: 1.05rem; margin-bottom: 10px; }
.riwayat-judul span { font-weight: 500; font-size: 0.85rem; color: var(--teks-redup); margin-left: 8px; }
.riwayat-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(120px, 1fr)); gap: 12px; }
.riwayat-item { border-radius: 14px; overflow: hidden; border: 1px solid var(--garis-tipis); background: #0f0f16;
  animation: muncul 0.4s ease both; }
.riwayat-item img { width: 100%; height: 86px; object-fit: cover; display: block; }
.riwayat-item div { display: flex; justify-content: space-between; align-items: baseline; padding: 8px 10px; }
.riwayat-item b { color: var(--teks); font-weight: 800; }
.riwayat-item span { font-size: 0.75rem; }
.riwayat-item.asli span { color: #4ade80; }
.riwayat-item.ai span { color: #f87171; }
.riwayat-item.ragu span { color: #fbbf24; }

.tentang h2 { font-size: 1.3rem; font-weight: 800; color: var(--teks); margin: 28px 0 8px; }
.tentang .sub { color: var(--teks-redup); font-size: 0.9rem; margin: 6px 0; }
.stat-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 14px; margin-top: 8px; }
.stat span { display: block; font-size: 11px; color: var(--teks-redup); text-transform: uppercase; letter-spacing: 0.06em; }
.stat b { display: block; font-size: 1.9rem; font-weight: 800; color: var(--teks); margin-top: 6px; }
.tabel { width: 100%; border-collapse: collapse; margin-top: 8px; font-size: 0.92rem; border: none !important; }
.tabel tr, .tabel thead, .tabel tbody { border: none !important; }
.tabel th, .tabel td { border-left: none !important; border-right: none !important; border-top: none !important;
  background: transparent !important; }
.tabel th { text-align: left; font-size: 11px; font-weight: 500; text-transform: uppercase; letter-spacing: 0.06em;
  color: var(--teks-redup); padding: 10px 12px; border-bottom: 1px solid rgba(255, 255, 255, 0.12) !important; }
.tabel td { padding: 12px; border-bottom: 1px solid var(--garis-tipis) !important; color: var(--teks); }
.daftar { color: var(--teks-redup); line-height: 1.7; padding-left: 20px; }

#kaki { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 16px;
  padding: 28px 4px 24px; margin-top: 28px; border-top: 1px solid var(--garis-tipis); }
.kaki-merek { display: flex; align-items: center; gap: 12px; }
.kaki-merek b { display: block; color: var(--teks); }
.kaki-merek span { font-size: 0.85rem; color: var(--teks-redup); }
.kaki-tautan { display: flex; gap: 22px; flex-wrap: wrap; }
.kaki-tautan a { color: var(--teks-redup); text-decoration: none; font-size: 0.9rem; }
.kaki-tautan a:hover { color: var(--emas); }
footer { display: none !important; }

@media (max-width: 760px) {
  .langkah, .stat-grid { grid-template-columns: 1fr; }
  .kartu .atas { flex-direction: column; align-items: flex-start; }
  .tautan a:not(.tombol-nav) { display: none; }
  .orb { display: none; }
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

# mode gelap, tautan navbar ke tab, dan animasi angka pada cincin hasil
JS = """
() => {
  document.body.classList.add('dark');
  document.documentElement.classList.add('dark');
  document.addEventListener('click', (e) => {
    const a = e.target.closest('[data-tab]');
    if (!a) return;
    e.preventDefault();
    const tab = [...document.querySelectorAll('button[role="tab"]')].find((b) => b.textContent.trim() === a.dataset.tab);
    if (tab) { tab.click(); tab.scrollIntoView({ behavior: 'smooth', block: 'center' }); }
  });
  const hitung = (el) => {
    const akhir = parseFloat(el.dataset.hitung);
    const mulai = performance.now();
    const langkah = (t) => {
      const k = Math.min(1, (t - mulai) / 1100);
      el.textContent = Math.round(akhir * (1 - Math.pow(1 - k, 3))) + '%';
      if (k < 1) requestAnimationFrame(langkah);
    };
    requestAnimationFrame(langkah);
  };
  new MutationObserver((daftar) => {
    for (const m of daftar) for (const n of m.addedNodes) {
      if (n.nodeType !== 1) continue;
      if (n.matches('[data-hitung]')) hitung(n);
      n.querySelectorAll('[data-hitung]').forEach(hitung);
    }
  }).observe(document.body, { childList: true, subtree: true });
}
"""

with gr.Blocks(title="Deteksi Gambar Buatan AI") as demo:
    gr.HTML(NAVBAR, elem_id="navbar")
    gr.HTML(HERO)
    with gr.Tabs():
        with gr.Tab("Periksa gambar"):
            gr.HTML(LANGKAH)
            with gr.Row(equal_height=False):
                with gr.Column(scale=1):
                    masukan = gr.Image(type="pil", label="Gambar", sources=["upload", "clipboard"], height=420,
                                       placeholder=PETUNJUK_UPLOAD, elem_id="masukan")
                    with gr.Row():
                        tombol_hapus = gr.Button("Hapus", elem_id="tombol-hapus")
                        tombol = gr.Button("Periksa ulang", elem_id="tombol-periksa")
                    if CONTOH:
                        gr.Examples(examples=CONTOH, inputs=masukan, label="Contoh gambar")
                with gr.Column(scale=1):
                    kartu = gr.HTML(KARTU_KOSONG)
            with gr.Group():
                with gr.Row(equal_height=True):
                    asli = gr.Image(label="Gambar", interactive=False, height=320, buttons=["fullscreen"])
                    peta = gr.Image(label="Grad-CAM", interactive=False, height=320, buttons=["download", "fullscreen"])
                kekuatan = gr.Slider(0, 100, value=50, step=5, label="Kekuatan warna Grad-CAM (%)")
            riwayat_html = gr.HTML("")
            simpanan = gr.State(None)
            riwayat = gr.State([])
            with gr.Accordion("Cara membaca hasil", open=False):
                gr.Markdown(CARA_MEMBACA)
        with gr.Tab("Tentang model"):
            gr.HTML(TENTANG_ATAS)
            gr.Image(os.path.join(FOLDER, "assets", "sebaran_probabilitas_val.png"), show_label=False,
                     interactive=False, height=320, buttons=[])
            gr.HTML(TENTANG_BAWAH)
    gr.HTML(KAKI)

    utama = [kartu, asli, peta, simpanan]
    masukan.change(periksa_baru, inputs=[masukan, kekuatan, riwayat], outputs=utama + [riwayat, riwayat_html])
    tombol.click(periksa_ulang, inputs=[masukan, kekuatan], outputs=utama)
    kekuatan.change(ubah_kekuatan, inputs=[simpanan, kekuatan], outputs=peta)
    tombol_hapus.click(kosongkan, outputs=[masukan] + utama)

if __name__ == "__main__":
    demo.launch(theme=TEMA, css=CSS, js=JS)
