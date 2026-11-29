# =============================================================================
# uji_bentuk/buat_bentuk.py  -  membuat FOTO SINTETIS blister untuk menguji
# deteksi berbagai BENTUK obat (alat bantu uji, bukan program utama; boleh
# memakai Pillow + numpy).
#
#   python uji_bentuk/buat_bentuk.py   -> uji_bentuk/gambar/*.jpg + kunci.txt
#
# Setiap foto: meja (bergradasi + noise), lembar blister foil perak bertekstur
# (diputar sedikit), kantong dalam grid, satu obat per kantong dengan bentuk &
# warna tertentu, beberapa kantong kosong (utuh atau sobek menampakkan meja),
# gradasi cahaya, pantulan (silau), dan noise kamera.
# =============================================================================
import math
import os
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

FOLDER = os.path.dirname(os.path.abspath(__file__))
KELUAR = os.path.join(FOLDER, "gambar")
W, H = 1000, 750
SS = 4                      # supersampling untuk tepi halus

# nama, bentuk, warna1, warna2 (kapsul 2 warna), baris, kolom, ukuran (px),
# kantong kosong (indeks), sudut putar, warna meja
DAFTAR = [
    ("01_bulat_putih", "bulat", (238, 238, 232), None, 2, 5, 62, [3, 7], -4, (120, 85, 55)),
    ("02_bulat_kuning", "bulat", (235, 200, 60), None, 2, 5, 58, [1], 6, (70, 70, 75)),
    ("03_oval_putih", "oval", (240, 238, 230), None, 2, 5, 60, [0, 8], 3, (150, 120, 90)),
    ("04_kaplet_putih", "kaplet", (242, 242, 238), None, 2, 5, 74, [4], -7, (60, 60, 68)),
    ("05_kapsul_merah_putih", "kapsul2", (200, 40, 45), (240, 240, 235), 2, 5, 84, [2, 6], 5, (130, 95, 65)),
    ("06_kapsul_biru", "kapsul", (60, 90, 200), None, 2, 5, 84, [9], -3, (150, 110, 70)),
    ("07_softgel_amber", "softgel", (215, 150, 40), None, 2, 5, 72, [5], 8, (60, 60, 65)),
    ("08_segitiga_merah_muda", "segitiga", (235, 150, 175), None, 2, 5, 64, [1, 7], -5, (120, 85, 55)),
    ("09_persegi_oranye", "persegi", (240, 140, 40), None, 2, 5, 56, [6], 4, (80, 80, 85)),
    ("10_belah_ketupat_hijau", "belah ketupat", (90, 180, 100), None, 2, 5, 64, [0, 9], -2, (150, 120, 90)),
    ("11_segi_lima_kuning", "segi lima", (240, 215, 90), None, 2, 5, 62, [3], 7, (60, 60, 68)),
    ("12_segi_enam_putih", "segi enam", (240, 240, 236), None, 2, 5, 62, [2, 5], -6, (130, 95, 65)),
    ("13_hati_merah_muda", "hati", (230, 110, 140), None, 2, 5, 64, [8], 3, (70, 75, 85)),
    ("14_bulat_coklat_tua", "bulat", (95, 55, 35), None, 2, 5, 60, [4], -4, (140, 105, 70)),
    ("15_persegi_putih", "persegi", (240, 240, 236), None, 2, 5, 56, [1, 8], 9, (90, 65, 45)),
    # kasus sulit di luar soal bentuk: meja abu-abu terang mirip foil
    ("16_bulat_putih_meja_terang", "bulat", (240, 240, 236), None, 2, 5, 60, [6], 2, (170, 168, 160)),
]


def titik_bentuk(bentuk, ukuran):
    # titik-titik batas obat (pusat 0,0), sumbu panjang mendatar
    s = ukuran / 2.0
    p = []
    if bentuk == "bulat":
        p = [(s * math.cos(t), s * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 96, False)]
    elif bentuk in ("oval", "softgel"):
        r = 1.75 if bentuk == "oval" else 1.7
        p = [(s * math.cos(t), s / r * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 96, False)]
    elif bentuk in ("kapsul", "kapsul2"):
        lebar = s * 0.78                          # stadion: dua setengah lingkaran
        r = lebar / 2
        d = s - r
        for t in np.linspace(-math.pi / 2, math.pi / 2, 40):
            p.append((d + r * math.cos(t), r * math.sin(t)))
        for t in np.linspace(math.pi / 2, 3 * math.pi / 2, 40):
            p.append((-d + r * math.cos(t), r * math.sin(t)))
    elif bentuk == "kaplet":
        lebar = s * 0.85                          # persegi panjang, sudut membulat
        hb = lebar / 2
        r = hb * 0.75
        for cx, cy, t0 in ((s - r, hb - r, 0), (-s + r, hb - r, 90), (-s + r, -hb + r, 180), (s - r, -hb + r, 270)):
            for t in np.linspace(t0, t0 + 90, 12):
                a = math.radians(t)
                p.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    elif bentuk in ("segitiga", "persegi", "segi lima", "segi enam", "belah ketupat"):
        n = {"segitiga": 3, "persegi": 4, "belah ketupat": 4, "segi lima": 5, "segi enam": 6}[bentuk]
        t0 = {"segitiga": -90, "persegi": 45, "belah ketupat": 0, "segi lima": -90, "segi enam": 0}[bentuk]
        rr = s * (1.15 if n == 3 else 1.0)
        sudut = [math.radians(t0 + 360.0 * k / n) for k in range(n)]
        bul = rr * 0.05                           # sudut sedikit membulat
        for a in sudut:
            for t in np.linspace(-0.25, 0.25, 5):
                p.append(((rr - bul * (1 - 4 * t * t)) * math.cos(a + t * 0.6 / n),
                          (rr - bul * (1 - 4 * t * t)) * math.sin(a + t * 0.6 / n)))
        if bentuk == "belah ketupat":
            p = [(x, y * 0.72) for x, y in p]
    elif bentuk == "hati":
        for t in np.linspace(0, 2 * math.pi, 120, False):
            x = 16 * math.sin(t) ** 3
            y = -(13 * math.cos(t) - 5 * math.cos(2 * t) - 2 * math.cos(3 * t) - math.cos(4 * t))
            p.append((x * s / 16.5, (y + 2) * s / 16.5))
    return p


def putar(p, sudut, cx, cy):
    a = math.radians(sudut)
    ca, sa = math.cos(a), math.sin(a)
    return [(cx + x * ca - y * sa, cy + x * sa + y * ca) for x, y in p]


def mask_poligon(w, h, p):
    im = Image.new("L", (w * SS, h * SS), 0)
    ImageDraw.Draw(im).polygon([(x * SS, y * SS) for x, y in p], fill=255)
    return np.asarray(im.resize((w, h), Image.LANCZOS), dtype=np.float32) / 255.0


def blur(a, r):
    im = Image.fromarray(np.clip(a * 255, 0, 255).astype(np.uint8))
    return np.asarray(im.filter(ImageFilter.GaussianBlur(r)), dtype=np.float32) / 255.0


def noise_halus(h, w, skala, rng):
    kecil = rng.standard_normal((max(2, h // skala), max(2, w // skala))).astype(np.float32)
    im = Image.fromarray(((kecil - kecil.min()) / (np.ptp(kecil) + 1e-6) * 255).astype(np.uint8))
    return np.asarray(im.resize((w, h), Image.BICUBIC), dtype=np.float32) / 255.0 - 0.5


def buat_satu(spek, rng):
    nama, bentuk, w1, w2, baris, kolom, ukuran, kosong, sudut, meja = spek
    ukuran = int(ukuran * 1.35)
    # --- meja
    img = np.zeros((H, W, 3), np.float32)
    img[:] = meja
    img *= (1 + 0.25 * noise_halus(H, W, 120, rng))[..., None]
    img += rng.normal(0, 3, (H, W, 1))
    # --- lembar blister (digambar tegak di kanvas sendiri lalu diputar)
    lonjong = bentuk in ("oval", "softgel", "kapsul", "kapsul2", "kaplet")
    jarak_x = ukuran * (1.45 if not lonjong else 1.4)
    jarak_y = ukuran * (1.45 if not lonjong else 1.0)
    bw = int(jarak_x * kolom + ukuran * 0.6)
    bh = int(jarak_y * baris + ukuran * 0.6)
    pad = 60
    cw, ch = bw + 2 * pad, bh + 2 * pad
    yy, xx = np.mgrid[0:ch, 0:cw].astype(np.float32)
    foil = 188 + 10 * np.sign(np.sin((xx + yy) / 3.0) * np.sin((xx - yy) / 3.0))   # pola emboss belah ketupat
    foil = foil + rng.normal(0, 7, (ch, cw)) + 25 * noise_halus(ch, cw, 60, rng)
    kanvas = np.stack([foil, foil, foil * 1.02], -1)
    alfa = np.zeros((ch, cw), np.float32)
    lembar = mask_poligon(cw, ch, [(pad, pad), (pad + bw, pad), (pad + bw, pad + bh), (pad, pad + bh)])
    alfa = np.maximum(alfa, lembar)
    benar = 0
    for k in range(baris * kolom):
        r_, k_ = divmod(k, kolom)
        cx = pad + ukuran * 0.3 + jarak_x * (k_ + 0.5)
        cy = pad + ukuran * 0.3 + jarak_y * (r_ + 0.5)
        # kantong: kubah plastik -> isi foil lebih halus & gelap, tepi gelap + tepi terang
        bentuk_kantong = "kapsul" if lonjong else "bulat"
        pk = putar(titik_bentuk(bentuk_kantong, ukuran * 1.22), 0, cx, cy)
        mk = mask_poligon(cw, ch, pk)
        dalam = blur(mk, 3)
        isi = 165 + 8 * noise_halus(ch, cw, 30, rng)
        for j in range(3):
            kanvas[..., j] = kanvas[..., j] * (1 - dalam) + isi * dalam
        tepi = np.clip(mk - blur(mk, 2.5), 0, 1) * 2 + np.clip(blur(mk, 2.5) - mk, 0, 1) * 2
        kanvas -= (tepi * 70)[..., None]
        kilau = putar(titik_bentuk("bulat", ukuran * 0.25), 0, cx - ukuran * 0.35, cy - ukuran * 0.3)
        kanvas += (blur(mask_poligon(cw, ch, kilau), 4) * 45)[..., None]
        if k in kosong:
            if k % 2 == 0:                         # kantong sobek: tampak meja
                lub = [(x + rng.normal(0, ukuran * 0.04), y + rng.normal(0, ukuran * 0.04))
                       for x, y in putar(titik_bentuk("bulat", ukuran * 0.8), 0, cx, cy)]
                ml = mask_poligon(cw, ch, lub)
                alfa = alfa * (1 - ml)
            continue
        benar += 1
        sd = rng.uniform(-12, 12)
        p = putar(titik_bentuk(bentuk, ukuran), sd, cx + rng.normal(0, 2), cy + rng.normal(0, 2))
        mp = mask_poligon(cw, ch, p)
        warna = np.zeros((ch, cw, 3), np.float32)
        warna[:] = w1
        if bentuk == "kapsul2":                   # separuh dengan warna kedua
            a = math.radians(sd)
            sisi = (xx - cx) * math.cos(a) + (yy - cy) * math.sin(a)
            warna[sisi < 0] = w2
            garis = np.abs(sisi) < 1.2
            warna[garis] *= 0.8
        # bayangan tepi (kubah) + cahaya dari kiri atas
        tepi_obat = blur(mp, ukuran * 0.08)
        terang = 0.80 + 0.22 * tepi_obat - 0.0012 * ((xx - cx) + (yy - cy))
        warna *= terang[..., None]
        if bentuk == "softgel":                   # tembus pandang: sedikit foil terlihat
            warna = 0.8 * warna + 0.2 * kanvas
        mk2 = putar(titik_bentuk("bulat", ukuran * 0.18), 0, cx - ukuran * 0.15, cy - ukuran * 0.15)
        warna += (blur(mask_poligon(cw, ch, mk2), 3) * mp * 50)[..., None]
        kanvas = kanvas * (1 - mp[..., None]) + warna * mp[..., None]
        # bayangan obat di kantong
        bay = np.clip(blur(mp, 4) - mp, 0, 1)
        kanvas -= (bay * 40)[..., None]
    # --- putar lembar dan tempel di meja
    rgba = np.dstack([np.clip(kanvas, 0, 255), alfa * 255]).astype(np.uint8)
    im = Image.fromarray(rgba, "RGBA").rotate(sudut, Image.BICUBIC, expand=True)
    ox = (W - im.width) // 2 + int(rng.integers(-30, 30))
    oy = (H - im.height) // 2 + int(rng.integers(-20, 20))
    dasar = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    bayang = Image.new("RGBA", im.size, (0, 0, 0, 0))
    bayang.putalpha(im.getchannel("A").point(lambda v: v * 0.35).filter(ImageFilter.GaussianBlur(8)))
    dasar.paste(bayang, (ox + 8, oy + 10), bayang)
    dasar.paste(im, (ox, oy), im)
    a = np.asarray(dasar, dtype=np.float32)
    # --- gradasi cahaya, silau, noise kamera
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    arah = rng.uniform(0, 2 * math.pi)
    grad = 1 + 0.15 * (((xx - W / 2) * math.cos(arah) + (yy - H / 2) * math.sin(arah)) / (W / 2))
    a *= grad[..., None]
    for _ in range(2):
        gx, gy = rng.uniform(0.3, 0.7) * W, rng.uniform(0.3, 0.7) * H
        silau = np.exp(-(((xx - gx) / 60) ** 2 + ((yy - gy) / 25) ** 2))
        a += (silau * 40)[..., None]
    a += rng.normal(0, 4, a.shape)
    Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(os.path.join(KELUAR, nama + ".jpg"), quality=88)
    return benar


def main():
    os.makedirs(KELUAR, exist_ok=True)
    rng = np.random.default_rng(7)
    random.seed(7)
    baris_kunci = ["# nama_file | jumlah obat | bentuk yang benar (dipisah koma bila boleh lebih dari satu)"]
    harap = {"bulat": "bulat", "oval": "oval", "kaplet": "kaplet", "kapsul2": "kapsul", "kapsul": "kapsul,kaplet",
             "softgel": "oval", "segitiga": "segitiga", "persegi": "persegi", "belah ketupat": "belah ketupat",
             "segi lima": "segi lima", "segi enam": "segi enam", "hati": "hati"}
    for spek in DAFTAR:
        n = buat_satu(spek, rng)
        baris_kunci.append(spek[0] + ".jpg|" + str(n) + "|" + harap[spek[1]])
        print(spek[0], n)
    with open(os.path.join(FOLDER, "kunci.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(baris_kunci) + "\n")


if __name__ == "__main__":
    main()
