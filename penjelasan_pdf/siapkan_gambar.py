# =============================================================================
# penjelasan_pdf/siapkan_gambar.py  -  MEMBUAT SEMUA GAMBAR UNTUK PDF
#
# Menjalankan program deteksi (deteksi.py + dip/) pada foto contoh, lalu
# menyimpan gambar setiap langkah + gambar penjelasan (diagram, contoh kecil)
# ke folder penjelasan_pdf/gambar/. Angka-angka asli dari foto (threshold,
# luas, dll.) disimpan di penjelasan_pdf/angka.json supaya naskah PDF memakai
# angka yang BENAR-BENAR keluar dari program.
#
# Pillow dan matplotlib di file ini hanya untuk MENGGAMBAR dokumen, bukan
# bagian program deteksi (program deteksi tetap Python murni).
# =============================================================================
import colorsys
import json
import math
import os
import random
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
PROYEK = os.path.dirname(ROOT)
sys.path.insert(0, PROYEK)
os.chdir(PROYEK)

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle, Ellipse, FancyArrowPatch, Polygon  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

import deteksi as D  # noqa: E402
from main import analisis  # noqa: E402
from masukan import baca_gambar  # noqa: E402
from tampilan import gambar_hasil  # noqa: E402
from dip.dasar import sampling, nilai_tengah, ke_int  # noqa: E402
from dip.m02_enhancement import histogram, skala_8bit, lut_equalization, pakai_lut  # noqa: E402
from dip.m03_spasial import std_lokal, rata_dan_std_lokal, median3, sobel  # noqa: E402
from dip.m05_warna import ke_abu, rgb_ke_hsi, median_warna, jarak_warna  # noqa: E402
from dip.m08_segmentasi import otsu, label_region, mask_dari_region  # noqa: E402
from dip.m09_representasi import (opening, closing, dilasi, erosi, isi_lubang, top_hat,  # noqa: E402
                                  chain_code, keliling, signature)

GB = os.path.join(ROOT, "gambar")
os.makedirs(GB, exist_ok=True)

FOTO_UTAMA = "gambar/WhatsApp Image 2026-11-09 at 11.18.23 PM.jpeg"
FOTO_KAPSUL = ["gambar/WhatsApp Image 2026-11-22 at 3.58.32 PM (3).jpeg",
               "gambar/WhatsApp Image 2026-11-22 at 5.32.38 PM.jpeg",
               "uji_bentuk/gambar/05_kapsul_merah_putih.jpg"]
FOTO_STOP = "gambar/Gagal1.jpg"
FOTO_DOMINO = "gambar/DataSalah.jpg"
FOTO_KOIN = "uji_negatif/neg05_koin.jpg"
FOTO_LUBANG = "uji_negatif/neg14_stopkontak_lampu_kuning.jpg"
FOTO_ALASAN = "gambar/WhatsApp Image 2026-11-22 at 3.47.07 PM.jpeg"
FOLDER_BENTUK = "uji_bentuk/gambar"

LEBAR = 7.0             # lebar gambar (inci) = lebar teks A4
HIJAU = "#22c55e"
MERAH = "#ef4444"
KUNING = "#facc15"
BIRU = "#3b82f6"
UNGU = "#8b5cf6"

plt.rcParams.update({
    "font.family": "Segoe UI", "font.size": 8.5, "axes.titlesize": 8.8, "axes.titleweight": "bold",
    "axes.titlepad": 4, "figure.dpi": 160, "savefig.dpi": 160, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04, "axes.edgecolor": "#94a3b8", "axes.labelcolor": "#334155",
    "xtick.color": "#475569", "ytick.color": "#475569",
})

N = {}                  # angka untuk naskah  (kunci -> teks)
H = {}                  # potongan HTML buatan (tabel angka) untuk naskah


def f1(x, d=1):
    return str(round(float(x), d)) if d > 0 else str(int(round(float(x))))


# ------------------------------ alat gambar ---------------------------------
def ke8(data):
    return bytes(0 if v < 0 else (255 if v > 255 else int(v + 0.5)) for v in data)


def im_rgb(w, h, R, G, B):
    buf = bytearray(3 * w * h)
    buf[0::3] = ke8(R)
    buf[1::3] = ke8(G)
    buf[2::3] = ke8(B)
    return Image.frombytes("RGB", (w, h), bytes(buf))


def im_abu(w, h, data):
    return Image.frombytes("L", (w, h), ke8(data))


def im_mask(w, h, m):
    return Image.frombytes("L", (w, h), bytes(255 if v else 0 for v in m))


def warnai_mask(dasar, w, h, mask, warna, alpha=0.55):
    # dasar (PIL RGB) diberi warna transparan di piksel mask
    px = list(dasar.getdata())
    out = []
    for p, m in zip(px, mask):
        if m:
            out.append(tuple(int(p[k] * (1 - alpha) + warna[k] * alpha) for k in range(3)))
        else:
            out.append(p)
    im = Image.new("RGB", (w, h))
    im.putdata(out)
    return im


def redup(im, f=0.55):
    return im.point(lambda v: int(v * f))


def simpan(fig, nama, jpg=True):
    path = os.path.join(GB, nama + (".jpg" if jpg else ".png"))
    if jpg:
        fig.savefig(path, pil_kwargs={"quality": 88}, facecolor="white")
    else:
        fig.savefig(path, facecolor="white")
    plt.close(fig)
    print("  gambar:", os.path.basename(path))


def tanpa_sumbu(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def deret(panel, nama, kolom=None, lebar=LEBAR, jpg=True, judul_atas=None, colorbar=False):
    # panel = [(gambar PIL / None, judul, opsi dict)]; semua gambar sama ukuran
    n = len(panel)
    kolom = kolom or n
    baris = (n + kolom - 1) // kolom
    contoh = next(p[0] for p in panel if p[0] is not None)
    rasio = contoh.size[1] / float(contoh.size[0])
    tinggi = baris * (lebar / kolom * rasio + 0.32) + (0.25 if judul_atas else 0)
    fig, axs = plt.subplots(baris, kolom, figsize=(lebar, tinggi), squeeze=False)
    for k in range(baris * kolom):
        ax = axs[k // kolom][k % kolom]
        tanpa_sumbu(ax)
        if k >= n:
            ax.set_visible(False)
            continue
        im, judul, op = panel[k]
        op = op or {}
        if im.mode == "L":
            h = ax.imshow(im, cmap=op.get("cmap", "gray"), vmin=0, vmax=255,
                          interpolation=op.get("interp", "antialiased"))
            if op.get("cmap") and colorbar:
                cb = fig.colorbar(h, ax=ax, fraction=0.045, pad=0.02)
                cb.ax.tick_params(labelsize=6.5)
                cb.outline.set_visible(False)
        else:
            ax.imshow(im, interpolation=op.get("interp", "antialiased"))
        ax.set_title(judul, fontsize=op.get("fs", 8.5))
    if judul_atas:
        fig.suptitle(judul_atas, fontsize=9.5, fontweight="bold", y=1.0)
    fig.tight_layout(pad=0.3, w_pad=0.6, h_pad=0.8)
    simpan(fig, nama, jpg)


def warna_label(k):
    h = (k * 0.618034) % 1.0
    r, g, b = colorsys.hsv_to_rgb(h, 0.75, 1.0)
    return int(r * 255), int(g * 255), int(b * 255)


# ------------------------------ menjalankan program -------------------------
class Jalan:
    # program dijalankan lengkap (hasil + langkah) dan juga per tahap supaya
    # data di tengah jalan (Konteks c, kandidat) bisa digambar
    def __init__(self, path):
        print("menjalankan", path)
        self.path = path
        self.nama = os.path.basename(path)
        self.hasil = analisis(path)
        self.w0, self.h0, self.data = baca_gambar(path)
        L = []
        self.acuan, self.fa, self.kotak, self.kosong = D.tahap_a(self.w0, self.h0, self.data, L)
        self.c = None
        if self.kosong is None:
            self.c = D.tahap_b_awal(self.w0, self.h0, self.data, self.acuan, self.fa, self.kotak, L)
            self.kand = D.tahap_b_peta(self.c, L)
            self.peta_b()

    def langkah(self, nomor):
        for L in self.hasil["langkah"]:
            if L["nomor"] == nomor:
                return L
        return None

    def foto_b(self):
        c = self.c
        return im_rgb(c.w, c.h, c.R, c.G, c.B)

    def peta_b(self):
        # ulangi perhitungan langkah 7-10 (rumus sama dengan deteksi.py) supaya
        # setiap peta antara bisa digambar
        c = self.c
        w, h, n = c.w, c.h, c.w * c.h
        roi = c.roi
        mu, sd = rata_dan_std_lokal(c.Y, w, h, D.JENDELA_STD)
        self.mu, self.sd = mu, sd
        self.sd8 = skala_8bit(sd, 0, D.SKALA_STD)
        self.t_sd = otsu(histogram(self.sd8, roi))
        self.kasar = [1 if (roi[i] and self.sd8[i] > self.t_sd) else 0 for i in range(n)]
        self.foil_mentah = [1 if (s / (m + 10.0) > D.TEKSTUR_RELATIF and sat <= D.MAKS_S_BLISTER) else 0
                            for s, m, sat in zip(sd, mu, c.S)]
        self.foil = opening(self.foil_mentah, w, h, D.SE_FOIL)
        batas = D.BATAS_FOIL * c.Yf
        self.g = [(y if y > batas else batas) if m else 255.0 for y, m in zip(c.Y, roi)]
        k = D.ganjil(0.25 * D.akar(c.luas_roi))
        self.k = max(15, min(k, D.ganjil(min(w, h) / 3.0)))
        self.th, self.o = top_hat(self.g, w, h, self.k)
        self.th8 = skala_8bit([t if m else 0.0 for t, m in zip(self.th, roi)], 0, D.SKALA_TOPHAT)
        self.t_th = max(otsu(histogram(self.th8, roi)), int(D.MIN_T_TOPHAT * 255 / D.SKALA_TOPHAT))
        self.dc = [((a - c.c1f) ** 2 + (b - c.c2f) ** 2) ** 0.5 for a, b in zip(c.c1, c.c2)]
        self.dc8 = skala_8bit(self.dc, 0, D.SKALA_KROMA)
        self.t_dc = max(otsu(histogram(self.dc8, roi)), int(D.MIN_T_KROMA * 255 / D.SKALA_KROMA))
        self.halus = [1 if (roi[i] and self.sd8[i] <= self.t_sd) else 0 for i in range(n)]
        self.terang = [1 if (roi[i] and self.th8[i] > self.t_th) else 0 for i in range(n)]
        self.berwarna = [1 if (roi[i] and self.dc8[i] > self.t_dc and
                               (c.Y[i] > D.GELAP_BOLEH * c.Yf or (c.S[i] > D.JENUH_GELAP and c.Y[i] > 0.25 * c.Yf)))
                         else 0 for i in range(n)]
        self.gabungan = [1 if (hl and (t or b)) else 0 for hl, t, b in zip(self.halus, self.terang, self.berwarna)]


def detail_tahap_a(J):
    # salinan langkah 1-3 (deteksi.tahap_a) yang menyimpan semua peta antara
    w0, h0, data = J.w0, J.h0, J.data
    wa, ha, Ra, Ga, Ba, fa = sampling(w0, h0, data, D.UKURAN_A)
    na = wa * ha
    Ya, c1a, c2a = D.kroma_yiq(Ra, Ga, Ba)
    p = max(3, min(wa, ha) // D.PITA_TEPI)
    pita = [1 if (i % wa) < p or (i % wa) >= wa - p or (i // wa) < p or (i // wa) >= ha - p else 0
            for i in range(na)]
    tepi = [i for i in range(na) if pita[i]]
    b1 = nilai_tengah([c1a[i] for i in tepi])
    b2 = nilai_tengah([c2a[i] for i in tepi])
    latar = median_warna(Ra, Ga, Ba, tepi)
    jk = [((a - b1) ** 2 + (b - b2) ** 2) ** 0.5 for a, b in zip(c1a, c2a)]
    jk8 = skala_8bit(jk, 0, D.SKALA_KROMA)
    hist_k = histogram(jk8)
    t_k = otsu(hist_k)
    jr = jarak_warna(Ra, Ga, Ba, latar)
    jr8 = skala_8bit(jr, 0, 255)
    hist_r = histogram(jr8)
    t_r = otsu(hist_r)
    tk = t_k * D.SKALA_KROMA / 255.0
    acuan = (b1, b2, latar, tk, float(t_r))
    mentah = [1 if (((a - b1) ** 2 + (b - b2) ** 2) ** 0.5 > tk or d > t_r) else 0 for a, b, d in zip(c1a, c2a, jr)]
    roi_a = D.mask_roi(wa, ha, c1a, c2a, Ra, Ga, Ba, acuan, 1.0)
    _, daftar = label_region(roi_a, wa, ha, 4)
    _, Sa, _ = rgb_ke_hsi(Ra, Ga, Ba)
    pilih = []
    for d in daftar:
        di_pita = sum(pita[i] for i in d["piksel"])
        if d["luas"] >= 0.005 * na and di_pita <= 0.3 * d["luas"] and \
                nilai_tengah([Sa[i] for i in d["piksel"]]) <= D.MAKS_S_BLISTER:
            pilih.append(d)
    sd8a = skala_8bit(std_lokal(Ya, wa, ha, D.JENDELA_STD), 0, D.SKALA_STD)
    t_sd = otsu(histogram(sd8a))
    mt0 = [1 if (s <= D.MAKS_S_BLISTER and v > t_sd) else 0 for s, v in zip(Sa, sd8a)]
    mt = isi_lubang(closing(mt0, wa, ha, 9), wa, ha)
    mt = opening(mt, wa, ha, 9)
    _, daftar_t = label_region(mt, wa, ha, 4)
    pilih_t = [d for d in daftar_t if d["luas"] >= D.MIN_LUAS_BLISTER * na]
    roi = mask_dari_region(pilih + pilih_t, wa, ha)
    return {"wa": wa, "ha": ha, "R": Ra, "G": Ga, "B": Ba, "fa": fa, "Y": Ya, "c1": c1a, "c2": c2a,
            "pita": pita, "p": p, "b1": b1, "b2": b2, "latar": latar, "jk8": jk8, "hist_k": hist_k, "t_k": t_k,
            "tk": tk, "jr8": jr8, "hist_r": hist_r, "t_r": t_r, "mentah": mentah, "roi_a": roi_a,
            "pilih": pilih, "sd8": sd8a, "t_sd": t_sd, "mt0": mt0, "mt": mt, "pilih_t": pilih_t, "roi": roi,
            "S": Sa}


# =============================== BAB 1-3 ====================================
def gambar_bab1(U):
    fig, axs = plt.subplots(1, 2, figsize=(LEBAR, 2.6))
    foto = ImageOps.exif_transpose(Image.open(U.path)).convert("RGB")
    foto.thumbnail((900, 900))
    axs[0].imshow(foto)
    axs[0].set_title("MASUKAN: foto blister dari HP")
    gambar_hasil(axs[1], U.hasil, False)
    axs[1].set_title("KELUARAN: sisa obat = " + str(U.hasil["jumlah"]) + " (elips hijau + nomor)")
    for ax in axs:
        tanpa_sumbu(ax)
    fig.tight_layout(pad=0.3)
    simpan(fig, "b1_masukan_keluaran")


def gambar_bab2(U):
    c = U.c
    foto = U.foto_b()
    d = U.hasil["_obat_lengkap"][0]
    # ---- piksel & RGB: kotak kecil di tepi obat pertama
    x0 = int(d["cx"] - d["a"]) - 4            # 4 piksel foil + 3 piksel obat
    y0 = int(d["cy"]) - 2
    kol, bar = 7, 5
    fig, axs = plt.subplots(1, 2, figsize=(LEBAR, 2.9), gridspec_kw={"width_ratios": [1, 1.35]})
    axs[0].imshow(foto)
    axs[0].add_patch(Rectangle((x0 - 0.5, y0 - 0.5), kol, bar, fill=False, edgecolor=KUNING, linewidth=1.6))
    axs[0].set_title("Foto = kumpulan titik kecil (piksel)")
    ax = axs[1]
    for yy in range(bar):
        for xx in range(kol):
            i = (y0 + yy) * c.w + x0 + xx
            r, g, b = c.R[i], c.G[i], c.B[i]
            ax.add_patch(Rectangle((xx, yy), 1, 1, facecolor=(r / 255, g / 255, b / 255), edgecolor="white",
                                   linewidth=1))
            terang = (0.299 * r + 0.587 * g + 0.114 * b) > 140
            ax.text(xx + 0.5, yy + 0.5, "R %d\nG %d\nB %d" % (r, g, b), ha="center", va="center", fontsize=5.6,
                    color="black" if terang else "white", family="Consolas")
    ax.set_xlim(0, kol)
    ax.set_ylim(bar, 0)
    ax.set_aspect("equal")
    ax.set_title("Diperbesar: setiap kotak = 1 piksel = 3 angka (R, G, B)")
    for a in axs:
        tanpa_sumbu(a)
    fig.tight_layout(pad=0.3)
    simpan(fig, "b2_piksel_rgb")
    N["B2_x0"], N["B2_y0"] = str(x0), str(y0)

    # ---- kanal R, G, B dan Y
    w, h = c.w, c.h
    deret([(foto, "Foto warna (RGB)", None), (im_abu(w, h, c.R), "Kanal R (merah)", None),
           (im_abu(w, h, c.G), "Kanal G (hijau)", None), (im_abu(w, h, c.B), "Kanal B (biru)", None),
           (im_abu(w, h, c.Y), "Y = kecerahan (grayscale)", None)], "b2_kanal", kolom=5)

    # ---- indeks 1 dimensi + tetangga N4 / N8
    fig, ax = plt.subplots(figsize=(LEBAR * 0.62, 2.6))
    W, Hh = 7, 4
    p = (3, 1)
    for y in range(Hh):
        for x in range(W):
            i = y * W + x
            dx, dy = x - p[0], y - p[1]
            warna = "#f8fafc"
            if (dx, dy) == (0, 0):
                warna = "#fde68a"
            elif abs(dx) + abs(dy) == 1:
                warna = "#bfdbfe"
            elif abs(dx) == 1 and abs(dy) == 1:
                warna = "#fed7aa"
            ax.add_patch(Rectangle((x, y), 1, 1, facecolor=warna, edgecolor="#64748b", linewidth=0.8))
            ax.text(x + 0.5, y + 0.38, str(i), ha="center", va="center", fontsize=9, fontweight="bold")
            ket = ""
            if (dx, dy) == (0, 0):
                ket = "p"
            elif abs(dx) <= 1 and abs(dy) <= 1:
                ket = ("%+d" % dx if dx else "") + (("%+dW" % dy).replace("1W", "W") if dy else "")
            ax.text(x + 0.5, y + 0.75, ket, ha="center", va="center", fontsize=6.5, color="#334155")
    ax.set_xlim(0, W)
    ax.set_ylim(Hh, 0)
    ax.set_aspect("equal")
    tanpa_sumbu(ax)
    ax.set_title("Lebar W = 7: piksel (x, y) disimpan di indeks i = y*W + x  (contoh p = (3, 1) -> 10)")
    simpan(fig, "b2_indeks", jpg=False)

    # ---- mask biner
    m = [1 if v > 165 else 0 for v in c.Y]
    N["B2_T"] = "165"
    zx, zy = int(d["cx"] - d["a"]) - 5, int(d["cy"]) - 3
    fig, axs = plt.subplots(1, 3, figsize=(LEBAR, 2.3), gridspec_kw={"width_ratios": [1, 1, 1.05]})
    axs[0].imshow(im_abu(w, h, c.Y), cmap="gray", vmin=0, vmax=255)
    axs[0].set_title("Grayscale Y")
    axs[1].imshow(im_mask(w, h, m), cmap="gray", vmin=0, vmax=255)
    axs[1].add_patch(Rectangle((zx - 0.5, zy - 0.5), 10, 7, fill=False, edgecolor=MERAH, linewidth=1.4))
    axs[1].set_title("Mask: 1 (putih) bila Y > 165")
    ax = axs[2]
    for yy in range(7):
        for xx in range(10):
            v = m[(zy + yy) * w + zx + xx]
            ax.add_patch(Rectangle((xx, yy), 1, 1, facecolor="white" if v else "#111827", edgecolor="#94a3b8",
                                   linewidth=0.6))
            ax.text(xx + 0.5, yy + 0.5, str(v), ha="center", va="center", fontsize=7,
                    color="black" if v else "white")
    ax.set_xlim(0, 10)
    ax.set_ylim(7, 0)
    ax.set_aspect("equal")
    ax.set_title("Isi mask = angka 0 / 1")
    for a in axs:
        tanpa_sumbu(a)
    fig.tight_layout(pad=0.3)
    simpan(fig, "b2_mask")


def gambar_alur(U):
    nama = ["1 Sampling", "2 YIQ + Otsu", "3 ROI blister", "4 Cropping", "5 Restorasi", "6 Grayscale",
            "7 Tekstur (std)", "8 Top-hat", "9 Jarak kroma", "10 Kandidat", "11 Labeling + nilai",
            "12 Gabung kapsul", "13 Ukuran/lubang/foil", "14 Bentuk", "15 Hasil"]
    fig, axs = plt.subplots(3, 5, figsize=(LEBAR, 4.6))
    for k, L in enumerate(U.hasil["langkah"]):
        ax = axs[k // 5][k % 5]
        tanpa_sumbu(ax)
        g = L["gambar"]
        if g["jenis"] == "rgb":
            ax.imshow(im_rgb(g["w"], g["h"], g["R"], g["G"], g["B"]))
        elif g["jenis"] in ("gray", "mask"):
            ax.imshow(im_abu(g["w"], g["h"], g["data"]), cmap="gray", vmin=0, vmax=255)
        elif g["jenis"] == "heat":
            ax.imshow(im_abu(g["w"], g["h"], g["data"]), cmap="magma", vmin=0, vmax=255)
        elif g["jenis"] == "hist":
            ax.bar(range(256), g["hist"], width=1.0, color="#60a5fa")
            ax.axvline(g["garis"], color=MERAH, linewidth=1.2)
            ax.set_xlim(0, 255)
            ax.set_box_aspect(0.56)
        elif g["jenis"] == "hasil":
            gambar_hasil(ax, U.hasil, False)
        ax.set_title(nama[k], fontsize=7.8)
    fig.tight_layout(pad=0.2, w_pad=0.3, h_pad=0.5)
    simpan(fig, "b3_alur_15_langkah")


# =============================== LANGKAH 1-4 ================================
def gambar_langkah1(U, A):
    fa = A["fa"]
    w0 = U.w0
    d = U.hasil["_obat_lengkap"][0]
    kx0, ky0 = U.kotak[0], U.kotak[1]
    f = U.c.f
    # titik di tepi kiri obat pertama, dalam koordinat foto asli
    xo = int(kx0 + (d["cx"] - d["a"]) * f)
    yo = int(ky0 + d["cy"] * f)
    bx, by = (xo // fa) - 1, (yo // fa) - 1          # mulai dari batas blok
    nb = 3
    X0, Y0 = bx * fa, by * fa
    S = nb * fa
    a, b = fa // 4, (3 * fa) // 4
    fig, axs = plt.subplots(1, 2, figsize=(LEBAR, 3.1), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axs[0]
    for yy in range(S):
        for xx in range(S):
            q = ((Y0 + yy) * w0 + X0 + xx) * 3
            r, g, bb = U.data[q], U.data[q + 1], U.data[q + 2]
            ax.add_patch(Rectangle((xx, yy), 1, 1, facecolor=(r / 255, g / 255, bb / 255), edgecolor="#cbd5e1",
                                   linewidth=0.3))
    for k in range(nb + 1):
        ax.plot([k * fa, k * fa], [0, S], color=KUNING, linewidth=2)
        ax.plot([0, S], [k * fa, k * fa], color=KUNING, linewidth=2)
    for j in range(nb):
        for i in range(nb):
            for sx in (a, b):
                for sy in (a, b):
                    ax.plot(i * fa + sx + 0.5, j * fa + sy + 0.5, "o", color=MERAH, markersize=4,
                            markeredgecolor="white", markeredgewidth=0.6)
    ax.set_xlim(0, S)
    ax.set_ylim(S, 0)
    ax.set_aspect("equal")
    ax.set_title("Foto ASLI: %d x %d piksel = %d x %d blok (garis kuning)\nbulatan merah = 4 titik sampel per blok"
                 % (S, S, nb, nb, ))
    ax2 = axs[1]
    contoh = None
    for j in range(nb):
        for i in range(nb):
            nilai = []
            for sy in (a, b):
                for sx in (a, b):
                    q = ((Y0 + j * fa + sy) * w0 + X0 + i * fa + sx) * 3
                    nilai.append((U.data[q], U.data[q + 1], U.data[q + 2]))
            rata = [(sum(v[k] for v in nilai) + 2) >> 2 for k in range(3)]
            if contoh is None:
                contoh = (nilai, rata)
            ax2.add_patch(Rectangle((i, j), 1, 1, facecolor=tuple(v / 255 for v in rata), edgecolor="white",
                                    linewidth=1.5))
            terang = 0.299 * rata[0] + 0.587 * rata[1] + 0.114 * rata[2] > 140
            ax2.text(i + 0.5, j + 0.5, "%d\n%d\n%d" % tuple(rata), ha="center", va="center", fontsize=7,
                     family="Consolas", color="black" if terang else "white")
    ax2.set_xlim(0, nb)
    ax2.set_ylim(nb, 0)
    ax2.set_aspect("equal")
    ax2.set_title("Hasil SAMPLING: %d x %d piksel\n(setiap piksel = rata-rata 4 sampel, angka = R G B)" % (nb, nb))
    for x in axs:
        tanpa_sumbu(x)
    fig.tight_layout(pad=0.4)
    simpan(fig, "L01_blok")
    nilai, rata = contoh
    H["tabel_sampling"] = (
        "<table class='angka'><tr><th>titik sampel</th><th>R</th><th>G</th><th>B</th></tr>" +
        "".join("<tr><td>%s</td><td>%d</td><td>%d</td><td>%d</td></tr>" % ((nm,) + tuple(v))
                for nm, v in zip(["f(a, a)", "f(b, a)", "f(a, b)", "f(b, b)"], nilai)) +
        "<tr class='jumlah'><td>rata-rata (dibulatkan)</td><td>%d</td><td>%d</td><td>%d</td></tr></table>" % tuple(rata))
    N["L1_fa"], N["L1_a"], N["L1_b"] = str(fa), str(a), str(b)
    N["L1_w0"], N["L1_h0"] = str(U.w0), str(U.h0)
    N["L1_wa"], N["L1_ha"] = str(A["wa"]), str(A["ha"])
    N["L1_npiksel0"] = "{:,}".format(U.w0 * U.h0).replace(",", ".")
    N["L1_npiksela"] = "{:,}".format(A["wa"] * A["ha"]).replace(",", ".")
    N["L1_kali"] = f1(U.w0 * U.h0 / float(A["wa"] * A["ha"]), 0)
    # perbandingan foto asli vs hasil sampling
    asli = ImageOps.exif_transpose(Image.open(U.path)).convert("RGB")
    kecil = im_rgb(A["wa"], A["ha"], A["R"], A["G"], A["B"])
    zx, zy = xo - 40, yo - 30
    z_asli = asli.crop((zx, zy, zx + 80, zy + 60)).resize((320, 240), Image.NEAREST)
    z_kecil = kecil.crop((zx // fa, zy // fa, zx // fa + 80 // fa, zy // fa + 60 // fa)).resize((320, 240), Image.NEAREST)
    deret([(asli.resize((800, int(800 * U.h0 / U.w0))), "Foto asli %d x %d" % (U.w0, U.h0), None),
           (kecil.resize((800, int(800 * A["ha"] / A["wa"])), Image.NEAREST),
            "Hasil sampling %d x %d" % (A["wa"], A["ha"]), None)], "L01_hasil", kolom=2)
    deret([(z_asli, "Diperbesar: foto asli (80 x 60 piksel)", {"interp": "nearest"}),
           (z_kecil, "Bagian sama setelah sampling (%d x %d piksel)" % (80 // fa, 60 // fa), {"interp": "nearest"})],
          "L01_zoom", kolom=2, lebar=LEBAR * 0.8)


def gambar_langkah2(A):
    wa, ha = A["wa"], A["ha"]
    foto = im_rgb(wa, ha, A["R"], A["G"], A["B"])
    pita = warnai_mask(foto, wa, ha, A["pita"], (250, 204, 21), 0.6)
    c1 = [128 + 3 * v for v in A["c1"]]
    c2 = [128 + 3 * v for v in A["c2"]]
    deret([(pita, "Foto + pita tepi (kuning) = contoh LATAR", None),
           (im_abu(wa, ha, A["Y"]), "Y (terang-gelap)", None),
           (im_abu(wa, ha, c1), "c1 = 100 I / (Y+20)  (abu = 0)", None),
           (im_abu(wa, ha, c2), "c2 = 100 Q / (Y+20)  (abu = 0)", None)], "L02_yiq", kolom=4)
    deret([(im_abu(wa, ha, A["jk8"]), "Jarak KROMA ke latar", {"cmap": "magma"}),
           (im_abu(wa, ha, A["jr8"]), "Jarak RGB ke latar", {"cmap": "magma"})], "L02_jarak", kolom=2,
          lebar=LEBAR * 0.85)
    # histogram + kurva variansi antar-kelas (Otsu)
    fig, axs = plt.subplots(1, 2, figsize=(LEBAR, 2.4))
    for ax, hist, T, judul in ((axs[0], A["hist_k"], A["t_k"], "Histogram jarak kroma (0..255)"),
                               (axs[1], A["hist_r"], A["t_r"], "Histogram jarak RGB (0..255)")):
        ax.bar(range(256), hist, width=1.0, color="#93c5fd")
        ax.set_xlim(0, 255)
        ax.set_ylabel("jumlah piksel")
        ax.set_title(judul)
        n = sum(hist)
        tot = sum(k * hist[k] for k in range(256))
        sb = []
        n1 = t1 = 0
        for t in range(256):
            n1 += hist[t]
            t1 += t * hist[t]
            n2 = n - n1
            if n1 == 0 or n2 == 0:
                sb.append(0)
                continue
            m1 = t1 / n1
            m2 = (tot - t1) / n2
            sb.append((n1 / n) * (n2 / n) * (m1 - m2) ** 2)
        ax2 = ax.twinx()
        ax2.plot(range(256), sb, color=UNGU, linewidth=1.2)
        ax2.set_yticks([])
        ax.axvline(T, color=MERAH, linewidth=1.6)
        ax.text(T + 4, max(hist) * 0.9, "T Otsu = %d" % T, color=MERAH, fontsize=8, fontweight="bold")
        ax.text(0.98, 0.55, "garis ungu =\nvariansi antar-kelas", transform=ax.transAxes, ha="right",
                color=UNGU, fontsize=7)
    fig.tight_layout(pad=0.3)
    simpan(fig, "L02_otsu", jpg=False)
    N["L2_p"] = str(A["p"])
    N["L2_latar"] = "(%d, %d, %d)" % tuple(A["latar"])
    N["L2_b1"], N["L2_b2"] = f1(A["b1"]), f1(A["b2"])
    N["L2_tk8"], N["L2_tk"] = str(A["t_k"]), f1(A["tk"])
    N["L2_tr"] = str(A["t_r"])
    # tabel contoh warna -> YIQ, kroma, S
    contoh = [("Foil terang", (190, 190, 196)), ("Foil di bayangan", (95, 95, 98)),
              ("Meja kayu", (150, 100, 60)), ("Meja kayu di bayangan", (75, 50, 30)),
              ("Obat putih", (236, 234, 228)), ("Kapsul merah", (190, 32, 46)), ("Obat kuning", (232, 200, 64))]
    baris = []
    for nm, (r, g, b) in contoh:
        Y = 0.299 * r + 0.587 * g + 0.114 * b
        I = 0.596 * r - 0.275 * g - 0.321 * b
        Q = 0.212 * r - 0.523 * g + 0.311 * b
        _, S, _ = rgb_ke_hsi([r], [g], [b])
        baris.append("<tr><td><span class='swatch' style='background:rgb(%d,%d,%d)'></span>%s</td>"
                     "<td>(%d, %d, %d)</td><td>%.0f</td><td>%.1f</td><td>%.1f</td><td><b>%.1f</b></td>"
                     "<td><b>%.1f</b></td><td>%.2f</td></tr>" % (r, g, b, nm, r, g, b, Y, I, Q,
                                                                    100 * I / (Y + 20), 100 * Q / (Y + 20), S[0]))
    H["tabel_yiq"] = ("<table class='angka'><tr><th>warna</th><th>R, G, B</th><th>Y</th><th>I</th><th>Q</th>"
                      "<th>c1</th><th>c2</th><th>S (HSI)</th></tr>" + "".join(baris) + "</table>")


def gambar_langkah3(A, J):
    wa, ha = A["wa"], A["ha"]
    foto = im_rgb(wa, ha, A["R"], A["G"], A["B"])
    roi_warna = mask_dari_region(A["pilih"], wa, ha)
    roi = A["roi"]
    hasil = warnai_mask(foto, wa, ha, roi, (34, 197, 94), 0.35)
    kx0, ky0, kx1, ky1 = J.kotak
    deret([(im_mask(wa, ha, A["mentah"]), "a. Warna beda dari latar (mentah)", None),
           (im_mask(wa, ha, A["roi_a"]), "b. Setelah opening, closing, isi lubang", None),
           (im_mask(wa, ha, roi_warna), "c. Region warna terpilih (S <= 0.3)", None),
           (im_abu(wa, ha, A["sd8"]), "d. Std lokal 5x5 (tekstur)", {"cmap": "magma"}),
           (im_mask(wa, ha, A["mt0"]), "e. Bertekstur DAN tidak berwarna", None),
           (im_mask(wa, ha, A["mt"]), "f. Setelah closing, isi lubang, opening", None)],
          "L03_roi", kolom=3)
    fig, ax = plt.subplots(figsize=(LEBAR * 0.55, 2.4))
    ax.imshow(hasil)
    fa = A["fa"]
    ax.add_patch(Rectangle((kx0 / fa, ky0 / fa), (kx1 - kx0) / fa, (ky1 - ky0) / fa, fill=False,
                           edgecolor=KUNING, linewidth=1.8, linestyle="--"))
    ax.set_title("ROI = c OR f (hijau) + kotak potong (kuning)")
    tanpa_sumbu(ax)
    simpan(fig, "L03_roi_akhir")
    terbesar = max([d["luas"] for d in A["pilih"] + A["pilih_t"]] or [0])
    N["L3_tsd"] = f1(A["t_sd"] * D.SKALA_STD / 255.0)
    N["L3_nwarna"], N["L3_ntekstur"] = str(len(A["pilih"])), str(len(A["pilih_t"]))
    N["L3_terbesar"] = f1(100.0 * terbesar / (wa * ha))


def gambar_langkah4(U, A):
    c = U.c
    kx0, ky0, kx1, ky1 = U.kotak
    N["L4_kotak"] = "x %d..%d, y %d..%d" % (kx0, kx1, ky0, ky1)
    N["L4_f"], N["L4_w"], N["L4_h"] = str(c.f), str(c.w), str(c.h)
    asli = ImageOps.exif_transpose(Image.open(U.path)).convert("RGB")
    fig, axs = plt.subplots(1, 2, figsize=(LEBAR, 2.3), gridspec_kw={"width_ratios": [U.w0 / U.h0, c.w / c.h]})
    axs[0].imshow(asli.resize((800, int(800 * U.h0 / U.w0))))
    s = 800.0 / U.w0
    axs[0].add_patch(Rectangle((kx0 * s, ky0 * s), (kx1 - kx0) * s, (ky1 - ky0) * s, fill=False,
                               edgecolor=KUNING, linewidth=1.8))
    axs[0].set_title("Kotak dari ROI dipetakan ke foto ASLI")
    axs[1].imshow(U.foto_b())
    axs[1].set_title("Potongan blister %d x %d (bahan tahap B)" % (c.w, c.h))
    for ax in axs:
        tanpa_sumbu(ax)
    fig.tight_layout(pad=0.3)
    simpan(fig, "L04_potong")


# =============================== LANGKAH 5-10 ===============================
def gambar_langkah5(U):
    c = U.c
    w, h = c.w, c.h
    Y8 = ke_int(c.Y)
    salt, _ = D.cek_salt_pepper(Y8, w, h)
    noise = D.estimasi_noise(c.Y, w, h)
    N["L5_salt"] = f1(100 * salt, 3)
    N["L5_noise"] = f1(noise, 2)
    # demo: potongan kecil diberi noise salt & pepper buatan lalu median 3x3
    d = U.hasil["_obat_lengkap"][0]
    x0, y0 = max(0, int(d["cx"] - 2.2 * d["a"])), max(0, int(d["cy"] - 1.6 * d["b"]))
    ww, hh = min(110, w - x0), min(70, h - y0)
    pot = [Y8[(y0 + y) * w + x0 + x] for y in range(hh) for x in range(ww)]
    acak = random.Random(7)
    kotor = list(pot)
    for i in range(len(kotor)):
        r = acak.random()
        if r < 0.03:
            kotor[i] = 0
        elif r < 0.06:
            kotor[i] = 255
    bersih = median3(kotor, ww, hh)
    s2, _ = D.cek_salt_pepper(kotor, ww, hh)
    N["L5_demo_salt"] = f1(100 * s2, 1)
    deret([(im_abu(ww, hh, pot), "a. Asli (tidak berbintik)", {"interp": "nearest"}),
           (im_abu(ww, hh, kotor), "b. Diberi salt & pepper 6%% (terdeteksi %s%%)" % N["L5_demo_salt"],
            {"interp": "nearest"}),
           (im_abu(ww, hh, bersih), "c. Setelah median 3x3", {"interp": "nearest"})], "L05_median", kolom=3)


def gambar_langkah6(U):
    c = U.c
    w, h = c.w, c.h
    Y8 = ke_int(c.Y)
    hist = histogram(Y8, c.roi)
    n = float(sum(hist))
    mu = sum(k * hist[k] for k in range(256)) / n
    sd = (sum((k - mu) ** 2 * hist[k] for k in range(256)) / n) ** 0.5
    fig, axs = plt.subplots(1, 3, figsize=(LEBAR, 2.0), gridspec_kw={"width_ratios": [1, 1, 1.25]})
    axs[0].imshow(U.foto_b())
    axs[0].set_title("Potongan berwarna")
    axs[1].imshow(im_abu(w, h, c.Y), cmap="gray", vmin=0, vmax=255)
    axs[1].set_title("Y = 0.299R + 0.587G + 0.114B")
    tanpa_sumbu(axs[0])
    tanpa_sumbu(axs[1])
    ax = axs[2]
    ax.bar(range(256), hist, width=1.0, color="#93c5fd")
    ax.axvline(mu, color=MERAH, linewidth=1.4)
    ax.text(mu + 3, max(hist) * 0.88, "rata-rata %.0f" % mu, color=MERAH, fontsize=7.5)
    ax.set_xlim(0, 255)
    ax.set_title("Histogram Y di dalam blister")
    ax.set_xlabel("kecerahan Y")
    ax.set_ylabel("jumlah piksel")
    fig.tight_layout(pad=0.3)
    simpan(fig, "L06_gray")
    N["L6_mu"], N["L6_sd"] = f1(mu, 0), f1(sd, 1)
    # contoh perhitungan Y satu piksel obat
    d = U.hasil["_obat_lengkap"][0]
    i = int(d["cy"]) * w + int(d["cx"])
    r, g, b = c.R[i], c.G[i], c.B[i]
    N["L6_r"], N["L6_g"], N["L6_b"] = str(r), str(g), str(b)
    N["L6_y"] = f1(0.299 * r + 0.587 * g + 0.114 * b, 1)


def tabel_patch(J, cx, cy, judul):
    c = J.c
    w = c.w
    v = [[c.Y[(cy + dy) * w + cx + dx] for dx in range(-2, 3)] for dy in range(-2, 3)]
    datar = [x for r in v for x in r]
    m = sum(datar) / 25.0
    m2 = sum(x * x for x in datar) / 25.0
    sd = max(0.0, m2 - m * m) ** 0.5
    isi = "".join("<tr>" + "".join("<td>%.0f</td>" % x for x in r) + "</tr>" for r in v)
    return ("<div class='patch'><div class='patch-judul'>%s</div><table class='grid5'>%s</table>"
            "<div class='patch-ket'>mean = %.1f<br>mean(f&sup2;) = %.0f<br>std = &radic;(%.0f &minus; %.1f&sup2;) = <b>%.1f</b>"
            "<br>std/(mean+10) = <b>%.3f</b></div></div>" % (judul, isi, m, m2, m2, m, sd, sd / (m + 10)))


def gambar_langkah7(U, S, DM):
    c = U.c
    w, h = c.w, c.h
    foto = U.foto_b()
    deret([(im_abu(w, h, c.Y), "a. Grayscale Y", None),
           (im_abu(w, h, U.sd8), "b. Std lokal 5x5", {"cmap": "magma"}),
           (im_mask(w, h, U.kasar), "c. Kasar = contoh foil", None),
           (warnai_mask(foto, w, h, U.foil, (34, 211, 238), 0.55), "d. Area foil %.1f%%" % (100 * c.foil),
            None)], "L07_tekstur", kolom=4)
    N["L7_tsd"] = f1(U.t_sd * D.SKALA_STD / 255.0)
    N["L7_yf"] = f1(c.Yf, 0)
    N["L7_c1f"], N["L7_c2f"] = f1(c.c1f), f1(c.c2f)
    N["L7_foil"] = f1(100 * c.foil)
    # patch angka: di tengah obat & di foil
    d = U.hasil["_obat_lengkap"][0]
    H["patch_obat"] = tabel_patch(U, int(d["cx"]), int(d["cy"]), "Di tengah OBAT")
    # piksel foil: kasar, jauh dari obat, std di sekitar median std kasar
    obat_px = set()
    for e in U.hasil["_obat_lengkap"]:
        obat_px.update(e["piksel"])
    kand = [i for i in range(w * h) if U.kasar[i] and 3 <= i % w < w - 3 and 3 <= i // w < h - 3
            and i not in obat_px]
    kand.sort(key=lambda i: U.sd[i])
    i = kand[len(kand) // 2]
    H["patch_foil"] = tabel_patch(U, i % w, i // w, "Di FOIL")
    # perbandingan area foil: blister vs stopkontak vs domino
    panel = []
    for J, ket in ((U, "Blister (foto utama)"), (S, "Stopkontak (Gagal1.jpg)"), (DM, "Domino (DataSalah.jpg)")):
        cc = J.c
        f = J.foto_b()
        panel.append((f.resize((300, int(300 * cc.h / cc.w))), ket, None))
    for J in (U, S, DM):
        cc = J.c
        f = warnai_mask(J.foto_b(), cc.w, cc.h, J.foil, (34, 211, 238), 0.6)
        panel.append((f.resize((300, int(300 * cc.h / cc.w))), "area foil = %.1f%%  ->  %s" %
                      (100 * cc.foil, "BLISTER" if cc.foil >= D.MIN_FOIL else "BUKAN blister"), None))
    # ukuran berbeda -> gambar satu per satu dalam grid
    fig, axs = plt.subplots(2, 3, figsize=(LEBAR, 3.9))
    for k, (im, judul, _) in enumerate(panel):
        ax = axs[k // 3][k % 3]
        ax.imshow(im)
        ax.set_title(judul, fontsize=8)
        tanpa_sumbu(ax)
    fig.tight_layout(pad=0.3)
    simpan(fig, "L07_foil_banding")
    N["F_utama"], N["F_stop"], N["F_domino"] = f1(100 * U.c.foil), f1(100 * S.c.foil), f1(100 * DM.c.foil)


def gambar_langkah8(U):
    c = U.c
    w, h = c.w, c.h
    T = U.t_th * D.SKALA_TOPHAT / 255.0
    deret([(im_abu(w, h, U.g), "a. Masukan f", None),
           (im_abu(w, h, U.o), "b. Opening %dx%d" % (U.k, U.k), None),
           (im_abu(w, h, U.th8), "c. Top-hat = a - b", {"cmap": "magma"}),
           (im_mask(w, h, U.terang), "d. Top-hat > %.1f" % T, None)], "L08_tophat", kolom=4)
    # profil satu baris melewati obat
    d = U.hasil["_obat_lengkap"][0]
    y = int(d["cy"])
    xs = list(range(w))
    fig, ax = plt.subplots(figsize=(LEBAR, 2.3))
    ax.plot(xs, [c.Y[y * w + x] for x in xs], color="#94a3b8", linewidth=0.9, label="Y asli")
    ax.plot(xs, [U.g[y * w + x] if c.roi[y * w + x] else float("nan") for x in xs], color="#1d4ed8",
            linewidth=1.2, label="f (masukan top-hat)")
    ax.plot(xs, [U.o[y * w + x] if c.roi[y * w + x] else float("nan") for x in xs], color="#f97316",
            linewidth=1.6, label="opening = perkiraan foil")
    ax.fill_between(xs, [U.o[y * w + x] if c.roi[y * w + x] else float("nan") for x in xs],
                    [U.g[y * w + x] if c.roi[y * w + x] else float("nan") for x in xs],
                    color="#22c55e", alpha=0.35, label="top-hat (selisih)")
    ax.plot(xs, [U.o[y * w + x] + T if c.roi[y * w + x] else float("nan") for x in xs], color=MERAH,
            linewidth=1.0, linestyle="--", label="opening + T (batas lolos)")
    ax.set_xlim(0, w - 1)
    ax.set_ylim(0, 260)
    ax.set_xlabel("posisi x pada baris y = %d" % y)
    ax.set_ylabel("kecerahan")
    ax.legend(loc="lower center", ncol=5, fontsize=6.6, frameon=False)
    ax.set_title("Profil satu baris yang melewati beberapa obat")
    fig.tight_layout(pad=0.3)
    simpan(fig, "L08_profil", jpg=False)
    fig, ax = plt.subplots(figsize=(LEBAR, 1.25))
    ax.imshow(U.foto_b())
    ax.axhline(y, color=KUNING, linewidth=1.2)
    tanpa_sumbu(ax)
    ax.set_ylim(min(h, y + 45), max(0, y - 45))
    simpan(fig, "L08_baris")
    N["L8_k"], N["L8_T"], N["L8_y"] = str(U.k), f1(T), str(y)
    N["L8_batas"] = f1(D.BATAS_FOIL * c.Yf, 0)


def gambar_langkah9(K, U):
    c = K.c
    w, h = c.w, c.h
    T = K.t_dc * D.SKALA_KROMA / 255.0
    deret([(K.foto_b(), "a. Foto kapsul merah-putih", None),
           (im_abu(w, h, K.dc8), "b. Jarak kroma ke foil (dK)", {"cmap": "magma"}),
           (im_mask(w, h, K.berwarna), "c. dK > T = %.1f (dan cukup terang)" % T, None)], "L09_kroma", kolom=3)
    cu = U.c
    deret([(U.foto_b(), "Foto utama (obat PUTIH)", None),
           (im_abu(cu.w, cu.h, U.dc8), "dK hampir gelap semua: obat putih tidak berwarna", {"cmap": "magma"})],
          "L09_kroma_putih", kolom=2, lebar=LEBAR * 0.8)
    N["L9_T"] = f1(T)
    N["L9_c1f"], N["L9_c2f"] = f1(c.c1f), f1(c.c2f)
    # contoh angka: satu piksel merah
    merah = [i for i in range(w * h) if c.roi[i] and c.S[i] > 0.5]
    if merah:
        i = merah[len(merah) // 2]
        N["L9_pc1"], N["L9_pc2"] = f1(c.c1[i]), f1(c.c2[i])
        N["L9_pdk"] = f1(K.dc[i])
        N["L9_prgb"] = "(%d, %d, %d)" % (c.R[i], c.G[i], c.B[i])


def gambar_langkah10(U):
    c = U.c
    w, h = c.w, c.h
    kotor = U.gabungan
    deret([(im_mask(w, h, c.roi), "a. ROI (di dalam blister)", None),
           (im_mask(w, h, U.halus), "b. Halus (std <= T)", None),
           (im_mask(w, h, U.terang), "c. Lebih terang (top-hat > T1)", None),
           (im_mask(w, h, U.berwarna), "d. Beda warna (dK > T2)", None),
           (im_mask(w, h, kotor), "e. b AND (c OR d)", None),
           (im_mask(w, h, U.kand), "f. Opening 3x3 + isi lubang", None)], "L10_kandidat", kolom=3)


# =============================== LANGKAH 11-13 ==============================
def gambar_langkah11(U, R6):
    c = U.c
    w, h = c.w, c.h
    peta, daftar = label_region(U.kand, w, h, 8)
    besar = [d for d in daftar if d["luas"] >= c.min_luas]
    R = [15] * (w * h)
    G = [23] * (w * h)
    B = [42] * (w * h)
    for k, d in enumerate(besar):
        r, g, b = warna_label(k + 1)
        for i in d["piksel"]:
            R[i], G[i], B[i] = r, g, b
    fig, axs = plt.subplots(1, 2, figsize=(LEBAR, 2.25))
    axs[0].imshow(im_mask(w, h, U.kand), cmap="gray", vmin=0, vmax=255)
    axs[0].set_title("Kandidat (semua putih, belum bernomor)")
    axs[1].imshow(im_rgb(w, h, R, G, B))
    for k, d in enumerate(besar):
        cx = sum(i % w for i in d["piksel"]) / float(d["luas"])
        cy = sum(i // w for i in d["piksel"]) / float(d["luas"])
        axs[1].text(cx, cy, str(k + 1), ha="center", va="center", fontsize=7, fontweight="bold", color="black")
    axs[1].set_title("Setelah LABELING N8: %d region bernomor" % len(besar))
    for ax in axs:
        tanpa_sumbu(ax)
    fig.tight_layout(pad=0.3)
    simpan(fig, "L11_label")
    N["L11_nregion"] = str(len(besar))
    N["L11_minluas"] = str(c.min_luas)
    # cincin pembanding di sekitar satu obat
    d = U.hasil["_obat_lengkap"][0]
    r = D.LEBAR_CINCIN
    x0, y0, bw, bh, m = D.kotak_lokal(d["piksel"], r + 1, w, h)
    besar_m = dilasi(m, bw, bh, 2 * r + 1)
    kecil_m = dilasi(m, bw, bh, 3)
    cincin = D.ke_global([q for q in range(bw * bh) if besar_m[q] and not kecil_m[q]], x0, y0, bw, w)
    foto = U.foto_b()
    t = foto.copy()
    mo = [0] * (w * h)
    for i in d["piksel"]:
        mo[i] = 1
    mc = [0] * (w * h)
    for i in cincin:
        mc[i] = 1
    t = warnai_mask(t, w, h, mo, (34, 197, 94), 0.45)
    t = warnai_mask(t, w, h, mc, (250, 204, 21), 0.6)
    pad = r + 8
    kot = (max(0, d["x0"] - pad), max(0, d["y0"] - pad), min(w, d["x1"] + pad + 1), min(h, d["y1"] + pad + 1))
    z1 = foto.crop(kot)
    z2 = t.crop(kot)
    s = 260.0 / z1.size[0]
    uk = (260, int(z1.size[1] * s))
    deret([(z1.resize(uk, Image.NEAREST), "Satu obat (diperbesar)", {"interp": "nearest"}),
           (z2.resize(uk, Image.NEAREST), "Hijau = region obat, kuning = CINCIN", {"interp": "nearest"})],
          "L11_cincin", kolom=2, lebar=LEBAR * 0.62)
    N["L11_yin"], N["L11_ycin"], N["L11_dy"] = f1(d["Yin"], 0), f1(d["Ycin"], 0), f1(d["dY"], 0)
    N["L11_isi"], N["L11_lonjong"], N["L11_luas"] = f1(d["isi"], 2), f1(d["lonjong"], 2), str(d["luas"])
    N["L11_tf"] = f1(D.TERANG_FOIL * c.Yf, 0)
    # tabel fitur region dari foto dengan banyak penolakan
    baris = []
    semua = [(e, "diterima") for e in R6.hasil["_obat_lengkap"]][:3] + \
            [(e, "ditolak") for e in sorted(R6.hasil["_tolak_lengkap"], key=lambda e: -e["luas"])][:7]
    for e, st in semua:
        baris.append("<tr class='%s'><td>(%d, %d)</td><td>%d</td><td>%.2f</td><td>%.2f</td><td>%.0f</td>"
                     "<td>%.0f</td><td>%.2f</td><td>%.2f</td><td><b>%s</b></td></tr>" %
                     ("ok" if st == "diterima" else "tolak", e["cx"], e["cy"], e["luas"], e["isi"], e["lonjong"],
                      e["dY"], e["dK"], e["S"], e.get("cin_latar", 0), e["alasan"]))
    H["tabel_fitur"] = ("<table class='angka kecil'><tr><th>pusat (x, y)</th><th>luas</th><th>isi</th>"
                        "<th>lonjong</th><th>dY</th><th>dK</th><th>S</th><th>cin_latar</th><th>alasan</th></tr>" +
                        "".join(baris) + "</table>")
    # region DITERIMA / DITOLAK seperti di GUI
    fig, ax = plt.subplots(figsize=(LEBAR * 0.8, LEBAR * 0.8 * R6.c.h / R6.c.w + 0.3))
    gambar_hasil(ax, R6.hasil, True)
    ax.set_title("Elips hijau = diterima, lingkaran merah putus-putus = ditolak (+ alasannya)")
    simpan(fig, "L11_alasan")


def cari_belah(daftar_jalan):
    # cari satu region yang ditolak lalu DIBELAH dan sebagian belahannya lolos
    for J in daftar_jalan:
        c = J.c
        _, daftar = label_region(J.kand, c.w, c.h, 8)
        for d0 in sorted(daftar, key=lambda d: -d["luas"]):
            if d0["luas"] < 3 * c.min_luas:
                continue
            d = D.fitur(c, d0["piksel"])
            d["alasan"] = D.nilai(c, d)
            if d["alasan"] not in ("bentuk", "kontras", "latar", "besar"):
                continue
            bagian = D.belah(c, d)
            hasil = []
            for b in bagian:
                e = D.fitur(c, b)
                e["alasan"] = D.nilai(c, e)
                hasil.append(e)
            if any(e["alasan"] == "ok" for e in hasil) and len(hasil) >= 2:
                return J, d, hasil
    return None


def gambar_belah(daftar_jalan):
    hasil = cari_belah(daftar_jalan)
    if hasil is None:
        print("  (tidak menemukan contoh region splitting)")
        return
    J, d, bagian = hasil
    c = J.c
    w, h = c.w, c.h
    foto = J.foto_b()
    m = [0] * (w * h)
    for i in d["piksel"]:
        m[i] = 1
    a = warnai_mask(foto, w, h, m, (239, 68, 68), 0.5)
    b = foto
    for e in bagian:
        mm = [0] * (w * h)
        for i in e["piksel"]:
            mm[i] = 1
        b = warnai_mask(b, w, h, mm, (34, 197, 94) if e["alasan"] == "ok" else (148, 163, 184), 0.6)
    pad = 12
    kot = (max(0, d["x0"] - pad), max(0, d["y0"] - pad), min(w, d["x1"] + pad + 1), min(h, d["y1"] + pad + 1))
    s = 300.0 / (kot[2] - kot[0])
    uk = (300, int((kot[3] - kot[1]) * s))
    deret([(foto.crop(kot).resize(uk, Image.NEAREST), "a. Foto", {"interp": "nearest"}),
           (a.crop(kot).resize(uk, Image.NEAREST), "b. Satu region, DITOLAK '%s'" % d["alasan"],
            {"interp": "nearest"}),
           (b.crop(kot).resize(uk, Image.NEAREST), "c. Dibelah (Otsu pada %s): hijau = lolos" % d["fitur_belah"],
            {"interp": "nearest"})], "L11_belah", kolom=3)
    N["L11b_foto"] = J.nama
    N["L11b_alasan"], N["L11b_fitur"] = d["alasan"], d["fitur_belah"]
    N["L11b_luas"] = str(d["luas"])
    N["L11b_bagian"] = ", ".join("%d px (%s)" % (e["luas"], e["alasan"]) for e in bagian)


def gambar_langkah12(daftar_kapsul):
    J = None
    for P in daftar_kapsul:
        if any(e.get("kapsul") for e in P.hasil["_obat_lengkap"]):
            J = P
            break
    if J is None:
        print("  (tidak ada contoh kapsul)")
        return None
    c = J.c
    d = next(e for e in J.hasil["_obat_lengkap"] if e.get("kapsul"))
    g11 = J.langkah(11)["gambar"]
    g12 = J.langkah(12)["gambar"]
    pad = 14
    kot = (max(0, int(d["x0"]) - pad), max(0, int(d["y0"]) - pad), min(c.w, int(d["x1"]) + pad + 1),
           min(c.h, int(d["y1"]) + pad + 1))
    s = 250.0 / (kot[2] - kot[0])
    uk = (250, int((kot[3] - kot[1]) * s))
    i11 = im_rgb(g11["w"], g11["h"], g11["R"], g11["G"], g11["B"]).crop(kot).resize(uk, Image.NEAREST)
    i12 = im_rgb(g12["w"], g12["h"], g12["R"], g12["G"], g12["B"]).crop(kot).resize(uk, Image.NEAREST)
    deret([(J.foto_b().crop(kot).resize(uk, Image.NEAREST), "a. Kapsul merah-putih", {"interp": "nearest"}),
           (i11, "b. Langkah 11: terbaca 2 bagian", {"interp": "nearest"}),
           (i12, "c. Langkah 12: disatukan (kuning)", {"interp": "nearest"})], "L12_kapsul", kolom=3,
          lebar=LEBAR * 0.85)
    N["L12_foto"] = J.nama
    N["L12_lonjong"], N["L12_isi"] = f1(d["lonjong"], 2), f1(d["isi"], 2)
    # contoh closing dengan bentuk mainan: dua belahan dengan celah
    W, Hh = 26, 12
    m = [0] * (W * Hh)
    for y in range(3, 9):
        for x in range(3, 12):
            m[y * W + x] = 1
        for x in range(14, 23):
            m[y * W + x] = 1
    for (x, y) in ((3, 3), (3, 8), (22, 3), (22, 8)):
        m[y * W + x] = 0
    dl = dilasi(m, W, Hh, 5)
    cl = erosi(dl, W, Hh, 5)
    fig, axs = plt.subplots(1, 3, figsize=(LEBAR, 1.55))
    for ax, data, judul in ((axs[0], m, "a. Dua belahan, celah 2 piksel"), (axs[1], dl, "b. Dilasi 5x5 (menebal)"),
                            (axs[2], cl, "c. Lalu erosi 5x5 = CLOSING: satu region")):
        gambar_grid(ax, data, W, Hh, asli=m)
        ax.set_title(judul)
    fig.tight_layout(pad=0.3)
    simpan(fig, "L12_closing", jpg=False)
    return J


def gambar_grid(ax, data, W, Hh, asli=None, warna1="#1e3a8a", warna_baru="#60a5fa", angka=False):
    for y in range(Hh):
        for x in range(W):
            v = data[y * W + x]
            if v:
                fc = warna1 if (asli is None or asli[y * W + x]) else warna_baru
            else:
                fc = "white" if (asli is None or not asli[y * W + x]) else "#fecaca"
            ax.add_patch(Rectangle((x, y), 1, 1, facecolor=fc, edgecolor="#cbd5e1", linewidth=0.4))
            if angka:
                ax.text(x + 0.5, y + 0.5, str(v), ha="center", va="center", fontsize=5.5,
                        color="white" if v else "#64748b")
    ax.set_xlim(0, W)
    ax.set_ylim(Hh, 0)
    ax.set_aspect("equal")
    tanpa_sumbu(ax)


def gambar_langkah13(U, LB):
    # ukuran: luas semua region yang diterima di langkah 11-12
    luas = sorted([e["luas"] for e in U.hasil["_obat_lengkap"]] +
                  [e["luas"] for e in U.hasil["_tolak_lengkap"] if e["alasan"] in ("kecil", "besar")])
    acuan = U.hasil["acuan_luas"]
    fig, ax = plt.subplots(figsize=(LEBAR * 0.75, 2.0))
    warna = [HIJAU if D.KECIL_ACUAN * acuan <= v <= D.BESAR_ACUAN * acuan else MERAH for v in luas]
    ax.bar(range(1, len(luas) + 1), luas, color=warna)
    ax.axhline(acuan, color=BIRU, linewidth=1.3)
    ax.axhline(D.KECIL_ACUAN * acuan, color=MERAH, linewidth=1, linestyle="--")
    ax.axhline(D.BESAR_ACUAN * acuan, color=MERAH, linewidth=1, linestyle="--")
    ax.text(len(luas) + 0.7, acuan, "acuan %d" % acuan, color=BIRU, va="bottom", fontsize=7.5)
    ax.text(len(luas) + 0.7, D.KECIL_ACUAN * acuan, "0.4 x acuan", color=MERAH, va="bottom", fontsize=7)
    ax.text(len(luas) + 0.7, D.BESAR_ACUAN * acuan, "2.2 x acuan", color=MERAH, va="bottom", fontsize=7)
    ax.set_xlim(0.3, len(luas) + 3.4)
    ax.set_ylim(0, D.BESAR_ACUAN * acuan * 1.12)
    ax.set_xlabel("region (diurutkan dari luas terkecil)")
    ax.set_ylabel("luas (piksel)")
    ax.set_title("Luas setiap obat di foto utama dibanding luas ACUAN")
    fig.tight_layout(pad=0.3)
    simpan(fig, "L13_ukuran", jpg=False)
    N["L13_acuan"] = str(acuan)
    N["L13_kecil"], N["L13_besar"] = f1(D.KECIL_ACUAN * acuan, 0), f1(D.BESAR_ACUAN * acuan, 0)
    # benda berlubang (stopkontak sintetis)
    c = LB.c
    w, h = c.w, c.h
    ber = [e for e in LB.hasil["_tolak_lengkap"] if e["alasan"] in ("berlubang", "di benda berlubang")]
    ber.sort(key=lambda e: -e["luas"])
    if not ber:
        return
    d = ber[0]
    lub = [0] * (w * h)
    reg = [0] * (w * h)
    for i in d["piksel"]:
        reg[i] = 1
        if c.Y[i] < D.GELAP_LUBANG * d["Yin"] and c.S[i] < D.JENUH:
            lub[i] = 1
    foto = LB.foto_b()
    a = warnai_mask(foto, w, h, reg, (59, 130, 246), 0.35)
    a = warnai_mask(a, w, h, lub, (239, 68, 68), 0.85)
    pad = 10
    kot = (max(0, d["x0"] - pad), max(0, d["y0"] - pad), min(w, d["x1"] + pad + 1), min(h, d["y1"] + pad + 1))
    s = 280.0 / (kot[2] - kot[0])
    uk = (280, int((kot[3] - kot[1]) * s))
    deret([(foto.crop(kot).resize(uk), "a. Stopkontak (foto sintetis)", None),
           (a.crop(kot).resize(uk), "b. Biru = region, merah = LUBANG gelap (%.1f%%)" % (100 * d["lubang"]), None)],
          "L13_lubang", kolom=2, lebar=LEBAR * 0.75)
    N["L13_lubang"] = f1(100 * d["lubang"], 1)
    N["L13_alasan_lb"] = LB.hasil["alasan_kosong"]


# =============================== LANGKAH 14-15 ==============================
def gambar_chain():
    # bentuk mainan + chain code (fungsi chain_code dari dip/)
    W, Hh = 9, 7
    isi = [".........",
           "..XXX....",
           ".XXXXX...",
           ".XXXXXX..",
           "..XXXXX..",
           "...XX....",
           "........."]
    piksel = [y * W + x for y in range(Hh) for x in range(W) if isi[y][x] == "X"]
    kode, titik = chain_code(piksel, W)
    P = keliling(kode)
    fig, axs = plt.subplots(1, 2, figsize=(LEBAR, 2.9), gridspec_kw={"width_ratios": [1, 2.3]})
    ax = axs[0]
    arah = {0: (1, 0), 1: (1, -1), 2: (0, -1), 3: (-1, -1), 4: (-1, 0), 5: (-1, 1), 6: (0, 1), 7: (1, 1)}
    ax.add_patch(Rectangle((-1.5, -1.5), 3, 3, facecolor="#f1f5f9", edgecolor="none"))
    for k, (dx, dy) in arah.items():
        ax.add_patch(FancyArrowPatch((0, 0), (dx * 1.05, dy * 1.05), arrowstyle="-|>", mutation_scale=10,
                                     color="#1d4ed8", linewidth=1.2))
        ax.text(dx * 1.38, dy * 1.38, str(k), ha="center", va="center", fontsize=11, fontweight="bold",
                color="#b91c1c")
    ax.plot(0, 0, "ko", markersize=4)
    ax.set_xlim(-1.75, 1.75)
    ax.set_ylim(1.75, -1.75)
    ax.set_aspect("equal")
    tanpa_sumbu(ax)
    ax.set_title("8 arah chain code\n(sumbu y ke BAWAH)")
    ax = axs[1]
    for y in range(Hh):
        for x in range(W):
            ax.add_patch(Rectangle((x, y), 1, 1, facecolor="#86efac" if isi[y][x] == "X" else "white",
                                   edgecolor="#cbd5e1", linewidth=0.6))
    for k in range(len(kode)):
        (x1, y1), (x2, y2) = titik[k], titik[k + 1]
        ax.add_patch(FancyArrowPatch((x1 + 0.5, y1 + 0.5), (x2 + 0.5, y2 + 0.5), arrowstyle="-|>",
                                     mutation_scale=8, color="#1d4ed8", linewidth=1.1, shrinkA=2, shrinkB=2))
        mx, my = (x1 + x2) / 2.0 + 0.5, (y1 + y2) / 2.0 + 0.5
        ax.text(mx, my, str(kode[k]), fontsize=7.5, color="#b91c1c", fontweight="bold", ha="center", va="center",
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.4, "alpha": 0.85})
    ax.plot(titik[0][0] + 0.5, titik[0][1] + 0.5, "*", color=KUNING, markersize=13, markeredgecolor="black")
    ax.set_xlim(0, W)
    ax.set_ylim(Hh, 0)
    ax.set_aspect("equal")
    tanpa_sumbu(ax)
    ax.set_title("Batas ditelusuri dari bintang: kode = " + "".join(str(k) for k in kode))
    fig.tight_layout(pad=0.3)
    simpan(fig, "L14_chain", jpg=False)
    genap = sum(1 for k in kode if k % 2 == 0)
    N["L14_kode"] = "".join(str(k) for k in kode)
    N["L14_genap"], N["L14_ganjil"] = str(genap), str(len(kode) - genap)
    N["L14_P"] = f1(P, 2)
    N["L14_luas"] = str(len(piksel))


def gambar_bentuk(daftar_bentuk):
    # 1) signature 4 bentuk  2) grid semua foto bentuk
    pilih = {"01_bulat_putih.jpg": "bulat", "08_segitiga_merah_muda.jpg": "segitiga",
             "15_persegi_putih.jpg": "persegi", "13_hati_merah_muda.jpg": "hati"}
    contoh = []
    for J in daftar_bentuk:
        if J.nama in pilih:
            for d in J.hasil["_obat_lengkap"]:
                if d["bentuk"] == pilih[J.nama]:
                    contoh.append((J, d))
                    break
    contoh.sort(key=lambda t: list(pilih).index(t[0].nama))
    fig, axs = plt.subplots(2, len(contoh), figsize=(LEBAR, 3.4), gridspec_kw={"height_ratios": [1.15, 1]})
    for k, (J, d) in enumerate(contoh):
        e = d["rapi"]
        c = J.c
        ax = axs[0][k]
        pad = 6
        kot = (max(0, d["x0"] - pad), max(0, d["y0"] - pad), min(c.w, d["x1"] + pad + 1), min(c.h, d["y1"] + pad + 1))
        ax.imshow(J.foto_b().crop(kot), extent=(kot[0] - 0.5, kot[2] - 0.5, kot[3] - 0.5, kot[1] - 0.5))
        bx = [p[0] for p in e["titik_batas"]]
        by = [p[1] for p in e["titik_batas"]]
        ax.plot(bx, by, color=HIJAU, linewidth=1.1)
        hull = e["hull"] + [e["hull"][0]]
        ax.plot([p[0] for p in hull], [p[1] for p in hull], color=KUNING, linewidth=1.1, linestyle="--")
        ax.plot(e["cx"], e["cy"], "+", color=MERAH, markersize=8)
        batas = e["titik_batas"][:-1]
        _, idx_sig = signature(batas, e["cx"], e["cy"], D.N_SIGNATURE)
        for p in d["puncak"]:
            q = idx_sig[p]
            ax.plot(batas[q][0], batas[q][1], "o", color=MERAH, markersize=4)
        ax.set_title("%s (%d puncak)" % (d["bentuk"], len(d["puncak"])))
        tanpa_sumbu(ax)
        ax2 = axs[1][k]
        hs = d["sig_halus"]
        ax2.plot(range(len(hs)), hs, color=BIRU, linewidth=1.3)
        for p in d["puncak"]:
            ax2.plot(p, hs[p], "o", color=MERAH, markersize=4)
        ax2.set_xlim(0, len(hs) - 1)
        ax2.set_ylim(0.7, 1.35)
        ax2.set_xlabel("posisi di sepanjang batas", fontsize=7)
        if k == 0:
            ax2.set_ylabel("r / r rata-rata", fontsize=7)
        ax2.tick_params(labelsize=6.5)
        ax2.set_title("signature r(s)", fontsize=8)
    fig.tight_layout(pad=0.3, h_pad=0.6)
    simpan(fig, "L14_signature", jpg=False)
    # grid hasil 16 foto bentuk
    fig, axs = plt.subplots(4, 4, figsize=(LEBAR, 4.6))
    for k, J in enumerate(daftar_bentuk):
        ax = axs[k // 4][k % 4]
        gambar_hasil(ax, J.hasil, False)
        hitung = {}
        for o in J.hasil["obat"]:
            hitung[o["bentuk"]] = hitung.get(o["bentuk"], 0) + 1
        utama = max(hitung, key=hitung.get) if hitung else "-"
        ax.set_title("%s: %d obat, %s %d" % (J.nama[:2], J.hasil["jumlah"], utama, hitung.get(utama, 0)), fontsize=7.2)
        tanpa_sumbu(ax)
    fig.tight_layout(pad=0.2, h_pad=0.4, w_pad=0.3)
    simpan(fig, "L14_semua_bentuk")


def gambar_langkah15(U):
    c = U.c
    d = U.hasil["_obat_lengkap"][0]
    pad = 8
    kot = (max(0, d["x0"] - pad), max(0, d["y0"] - pad), min(c.w, d["x1"] + pad + 1), min(c.h, d["y1"] + pad + 1))
    fig, axs = plt.subplots(1, 2, figsize=(LEBAR, 2.9), gridspec_kw={"width_ratios": [1, 1.7]})
    ax = axs[0]
    ax.imshow(U.foto_b().crop(kot), extent=(kot[0] - 0.5, kot[2] - 0.5, kot[3] - 0.5, kot[1] - 0.5))
    t = math.radians(d["sudut"])
    ax.add_patch(Ellipse((d["cx"], d["cy"]), 2 * d["a"], 2 * d["b"], angle=d["sudut"], fill=False,
                         edgecolor=HIJAU, linewidth=2))
    ax.plot([d["cx"], d["cx"] + d["a"] * math.cos(t)], [d["cy"], d["cy"] + d["a"] * math.sin(t)], color=MERAH,
            linewidth=1.6)
    ax.plot([d["cx"], d["cx"] - d["b"] * math.sin(t)], [d["cy"], d["cy"] + d["b"] * math.cos(t)], color=BIRU,
            linewidth=1.6)
    ax.plot(d["cx"], d["cy"], "o", color=KUNING, markeredgecolor="black", markersize=5)
    ax.text(d["cx"] + d["a"] * math.cos(t) * 0.5, d["cy"] + d["a"] * math.sin(t) * 0.5 - 1.5, "a", color=MERAH,
            fontsize=10, fontweight="bold")
    ax.text(d["cx"] - d["b"] * math.sin(t) * 0.5 + 1, d["cy"] + d["b"] * math.cos(t) * 0.5, "b", color=BIRU,
            fontsize=10, fontweight="bold")
    ax.set_title("Elips setara: pusat (kuning), a, b")
    tanpa_sumbu(ax)
    gambar_hasil(axs[1], U.hasil, False)
    axs[1].set_title("Hasil akhir: SISA OBAT = %d" % U.hasil["jumlah"])
    tanpa_sumbu(axs[1])
    fig.tight_layout(pad=0.3)
    simpan(fig, "L15_elips")
    N["L15_cx"], N["L15_cy"] = f1(d["cx"]), f1(d["cy"])
    N["L15_a"], N["L15_b"], N["L15_sudut"] = f1(d["a"]), f1(d["b"]), f1(d["sudut"])
    N["L15_m20"], N["L15_m02"], N["L15_m11"] = f1(d["m20"], 2), f1(d["m02"], 2), f1(d["m11"], 2)
    N["L15_lonjong"], N["L15_isi"] = f1(d["lonjong"], 2), f1(d["isi"], 2)
    N["L15_jumlah"] = str(U.hasil["jumlah"])
    hitung = {}
    for o in U.hasil["obat"]:
        hitung[o["bentuk"]] = hitung.get(o["bentuk"], 0) + 1
    N["L15_bentuk"] = ", ".join("%s %d" % kv for kv in hitung.items())


# =============================== KAMUS & BAB LAIN ===========================
def gambar_kamus():
    # morfologi biner pada bentuk mainan
    W, Hh = 22, 13
    pola = ["......................",
            "..XXXXXX..............",
            "..XXXXXXX.......X.....",
            "..XXX.XXX.............",
            "..XXXXXXXXXXXXXXXXX...",
            "..XXXXXX......XXXXXX..",
            "...XXXX.......XXXXXX..",
            "..............XXXXXX..",
            "......X.......XX.XXX..",
            "..............XXXXXX..",
            "...............XXXX...",
            "......................",
            "......................"]
    m = [1 if pola[y][x] == "X" else 0 for y in range(Hh) for x in range(W)]
    hasil = [(m, "a. Asli", None), (erosi(m, W, Hh, 3), "b. Erosi 3x3 (menipis)", m),
             (dilasi(m, W, Hh, 3), "c. Dilasi 3x3 (menebal)", m), (opening(m, W, Hh, 3), "d. Opening 3x3", m),
             (closing(m, W, Hh, 3), "e. Closing 3x3", m), (isi_lubang(m, W, Hh), "f. Isi lubang (hole filling)", m)]
    fig, axs = plt.subplots(2, 3, figsize=(LEBAR, 3.3))
    for k, (data, judul, asli) in enumerate(hasil):
        ax = axs[k // 3][k % 3]
        gambar_grid(ax, data, W, Hh, asli=asli)
        ax.set_title(judul)
    fig.tight_layout(pad=0.3)
    simpan(fig, "K_morfologi", jpg=False)
    # N4 vs N8
    W, Hh = 10, 7
    pola = ["..........",
            ".XX.......",
            ".XX.......",
            "...XX.....",
            "...XX..XX.",
            "......XXX.",
            ".........."]
    m = [1 if pola[y][x] == "X" else 0 for y in range(Hh) for x in range(W)]
    fig, axs = plt.subplots(1, 2, figsize=(LEBAR * 0.85, 1.9))
    for ax, kon in ((axs[0], 4), (axs[1], 8)):
        peta, daftar = label_region(m, W, Hh, kon)
        for y in range(Hh):
            for x in range(W):
                lb = peta[y * W + x]
                fc = "white" if not lb else tuple(v / 255.0 for v in warna_label(lb + 2))
                ax.add_patch(Rectangle((x, y), 1, 1, facecolor=fc, edgecolor="#cbd5e1", linewidth=0.6))
                if lb:
                    ax.text(x + 0.5, y + 0.5, str(lb), ha="center", va="center", fontsize=7, fontweight="bold")
        ax.set_xlim(0, W)
        ax.set_ylim(Hh, 0)
        ax.set_aspect("equal")
        tanpa_sumbu(ax)
        ax.set_title("Konektivitas N%d: %d region" % (kon, len(daftar)))
    fig.tight_layout(pad=0.3)
    simpan(fig, "K_konektivitas", jpg=False)


def gambar_bitplane(U):
    c = U.c
    w, h = c.w, c.h
    Y8 = ke_int(c.Y)
    panel = [(im_abu(w, h, Y8), "Grayscale Y (8 bit)", None)]
    for k in range(7, -1, -1):
        panel.append((im_mask(w, h, [(v >> k) & 1 for v in Y8]),
                      "bit %d%s (nilai %d)" % (k, " = MSB" if k == 7 else (" = LSB" if k == 0 else ""), 2 ** k), None))
    deret(panel, "B8_bitplane", kolom=3)
    # tabel contoh piksel
    d = U.hasil["_obat_lengkap"][0]
    i_obat = int(d["cy"]) * w + int(d["cx"])
    kas = [i for i in range(w * h) if U.kasar[i]]
    kas.sort(key=lambda i: Y8[i])
    i_foil = kas[len(kas) // 2]
    i_gelap = kas[len(kas) // 10]
    baris = []
    for nm, i in (("obat putih", i_obat), ("foil (median)", i_foil), ("foil gelap / tepi kantong", i_gelap)):
        v = Y8[i]
        baris.append("<tr><td>%s</td><td>%d</td><td class='mono'>%s</td></tr>" % (nm, v, format(v, "08b")))
    H["tabel_bit"] = "<table class='angka'><tr><th>piksel</th><th>Y</th><th>biner (bit 7 ... bit 0)</th></tr>" + \
                     "".join(baris) + "</table>"


def gambar_tidak_dipakai(U):
    c = U.c
    w, h = c.w, c.h
    Y8 = ke_int(c.Y)
    hist = histogram(Y8)
    eq = pakai_lut(Y8, lut_equalization(hist))
    sb = sobel(c.Y, w, h)
    deret([(im_abu(w, h, Y8), "Grayscale asli", None),
           (im_abu(w, h, eq), "Histogram equalization", None),
           (im_abu(w, h, [min(255, v / 2.0) for v in sb]), "Sobel |Gx| + |Gy| (tepi)", None)],
          "B8_lain", kolom=3)


def gambar_kasus(daftar):
    fig, axs = plt.subplots(2, 3, figsize=(LEBAR, 4.3))
    for k, (J, judul) in enumerate(daftar):
        ax = axs[k // 3][k % 3]
        gambar_hasil(ax, J.hasil, True)
        ax.set_title(judul + "  ->  %d" % J.hasil["jumlah"], fontsize=8)
        tanpa_sumbu(ax)
    fig.tight_layout(pad=0.3)
    simpan(fig, "B7_kasus")
    for J, judul in daftar:
        N["kasus_" + J.nama] = J.hasil.get("alasan_kosong", "") or ("sisa obat %d" % J.hasil["jumlah"])


# ================================== UTAMA ===================================
def buat_semua():
    U = Jalan(FOTO_UTAMA)
    A = detail_tahap_a(U)
    KK = [Jalan(p) for p in FOTO_KAPSUL]
    S = Jalan(FOTO_STOP)
    DM = Jalan(FOTO_DOMINO)
    KO = Jalan(FOTO_KOIN)
    LB = Jalan(FOTO_LUBANG)
    R6 = Jalan(FOTO_ALASAN)
    BT = [Jalan(os.path.join(FOLDER_BENTUK, f)) for f in sorted(os.listdir(FOLDER_BENTUK)) if f.endswith(".jpg")]
    N["utama_nama"] = U.nama
    N["utama_jumlah"] = str(U.hasil["jumlah"])
    gambar_bab1(U)
    gambar_bab2(U)
    gambar_alur(U)
    gambar_langkah1(U, A)
    gambar_langkah2(A)
    gambar_langkah3(A, U)
    gambar_langkah4(U, A)
    gambar_langkah5(U)
    gambar_langkah6(U)
    gambar_langkah7(U, S, DM)
    gambar_langkah8(U)
    gambar_langkah9(KK[0], U)
    gambar_langkah10(U)
    gambar_langkah11(U, R6)
    gambar_belah([U, R6] + KK)
    J12 = gambar_langkah12(KK)
    gambar_langkah13(U, LB)
    gambar_chain()
    gambar_bentuk(BT)
    gambar_langkah15(U)
    gambar_kamus()
    gambar_bitplane(U)
    gambar_tidak_dipakai(U)
    gambar_kasus([(U, "Blister obat putih"), (J12 or KK[0], "Kapsul merah-putih"), (S, "Stopkontak (Gagal1)"),
                  (DM, "Domino (DataSalah)"), (KO, "Koin (sintetis)"), (LB, "Stopkontak (sintetis)")])
    N["kapsul_nama"] = KK[0].nama
    N["kapsul_jumlah"] = str(KK[0].hasil["jumlah"])
    N["R6_nama"] = R6.nama
    N["R6_jumlah"] = str(R6.hasil["jumlah"])

    with open(os.path.join(ROOT, "angka.json"), "w", encoding="utf-8") as f:
        json.dump({"N": N, "H": H}, f, ensure_ascii=False, indent=1)
    return N, H


if __name__ == "__main__":
    buat_semua()
