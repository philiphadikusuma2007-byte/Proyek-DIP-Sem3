# =============================================================================
# uji_negatif/buat_negatif.py  -  MEMBUAT FOTO SINTETIS "BUKAN OBAT"
#   python uji_negatif/buat_negatif.py
#
# Alat bantu pengujian (bukan bagian program utama, boleh memakai Pillow).
# Setiap gambar meniru foto HP benda yang BUKAN blister obat: stopkontak,
# saklar, koin, kancing, dadu, meja polos, HP, keyboard, permen, dll.
# Supaya mirip foto asli diberi: gradasi cahaya, bayangan lembut, noise,
# dan kompresi JPEG. Semua jawaban yang benar = 0 obat.
# =============================================================================
import os
import random

from PIL import Image, ImageDraw, ImageFilter

FOLDER = os.path.dirname(os.path.abspath(__file__))
W, H = 1000, 750


def meja(warna, variasi=12, serat=True):
    # latar meja kayu / kain: warna dasar + serat horizontal acak
    img = Image.new("RGB", (W, H), warna)
    d = ImageDraw.Draw(img)
    if serat:
        for y in range(0, H, 3):
            k = random.randint(-variasi, variasi)
            d.line([(0, y), (W, y + random.randint(-6, 6))],
                   fill=tuple(max(0, min(255, c + k)) for c in warna), width=3)
    return img.filter(ImageFilter.GaussianBlur(1.2))


def bayangan(img, kotak, radius=18, kuat=90, geser=(14, 14)):
    # bayangan lembut di bawah sebuah benda (digambar sebelum bendanya)
    m = Image.new("L", img.size, 0)
    x0, y0, x1, y1 = kotak
    ImageDraw.Draw(m).rounded_rectangle([x0 + geser[0], y0 + geser[1], x1 + geser[0], y1 + geser[1]],
                                        radius=20, fill=kuat)
    m = m.filter(ImageFilter.GaussianBlur(radius))
    gelap = Image.new("RGB", img.size, (0, 0, 0))
    return Image.composite(gelap, img, m)


def bayangan_elips(img, kotak, radius=8, kuat=110, geser=(6, 6)):
    m = Image.new("L", img.size, 0)
    x0, y0, x1, y1 = kotak
    ImageDraw.Draw(m).ellipse([x0 + geser[0], y0 + geser[1], x1 + geser[0], y1 + geser[1]], fill=kuat)
    m = m.filter(ImageFilter.GaussianBlur(radius))
    return Image.composite(Image.new("RGB", img.size, (0, 0, 0)), img, m)


def akhir(img, nama, kuat_cahaya=0.25, noise=6, mutu=82):
    # gradasi cahaya (lampu dari satu sisi), noise sensor, kompresi JPEG
    import numpy as np
    a = np.asarray(img).astype(np.float32)
    yy, xx = np.mgrid[0:H, 0:W]
    sudut = random.random() * 6.28
    g = (np.cos(sudut) * (xx / W - 0.5) + np.sin(sudut) * (yy / H - 0.5))
    a *= (1.0 + kuat_cahaya * g)[:, :, None]
    a += np.random.normal(0, noise, a.shape)
    a = np.clip(a, 0, 255).astype(np.uint8)
    out = Image.fromarray(a).filter(ImageFilter.GaussianBlur(0.6))
    out.save(os.path.join(FOLDER, nama + ".jpg"), quality=mutu)
    print("dibuat", nama + ".jpg")


def lubang_stopkontak(d, cx, cy, r):
    # cekungan bundar abu muda + dua lubang bundar gelap (stopkontak tipe C/F)
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(205, 205, 200), outline=(170, 170, 165), width=3)
    rl = r // 6
    for dx in (-r // 2.6, r // 2.6):
        d.ellipse([cx + dx - rl, cy - rl, cx + dx + rl, cy + rl], fill=(25, 25, 25))
    # klip arde logam di atas & bawah
    d.rectangle([cx - r // 5, cy - r + 4, cx + r // 5, cy - r + 14], fill=(160, 160, 150))
    d.rectangle([cx - r // 5, cy + r - 14, cx + r // 5, cy + r - 4], fill=(160, 160, 150))


def stopkontak():
    img = meja((200, 190, 170), 4, False)                    # dinding krem
    img = bayangan(img, (330, 170, 670, 580))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([330, 170, 670, 580], radius=30, fill=(238, 238, 234), outline=(200, 200, 195), width=4)
    lubang_stopkontak(d, 500, 375, 120)
    akhir(img, "neg01_stopkontak")


def stopkontak_ganda():
    img = meja((225, 222, 215), 3, False)
    img = bayangan(img, (140, 230, 860, 520))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([140, 230, 860, 520], radius=30, fill=(242, 242, 240), outline=(205, 205, 200), width=4)
    lubang_stopkontak(d, 320, 375, 115)
    lubang_stopkontak(d, 680, 375, 115)
    akhir(img, "neg02_stopkontak_ganda")


def terminal_kabel():
    # terminal / colokan kabel: banyak lubang bulat seukuran di plastik putih
    img = meja((120, 85, 55), 14)
    img = bayangan(img, (90, 260, 910, 490))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([90, 260, 910, 490], radius=40, fill=(235, 235, 232), outline=(190, 190, 185), width=3)
    for k in range(4):
        lubang_stopkontak(d, 210 + k * 180, 375, 75)
    d.rounded_rectangle([860, 340, 900, 410], radius=6, fill=(200, 30, 30))   # tombol merah
    akhir(img, "neg03_terminal_kabel")


def saklar():
    img = meja((215, 210, 200), 3, False)
    img = bayangan(img, (360, 180, 640, 570))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([360, 180, 640, 570], radius=20, fill=(240, 240, 236), outline=(200, 200, 196), width=4)
    d.rounded_rectangle([430, 260, 570, 490], radius=12, fill=(250, 250, 248), outline=(185, 185, 180), width=4)
    d.line([(435, 375), (565, 375)], fill=(200, 200, 196), width=3)
    d.ellipse([492, 290, 508, 306], fill=(230, 120, 40))     # lampu kecil indikator
    akhir(img, "neg04_saklar")


def koin():
    img = meja((60, 45, 35), 10)
    random.seed(4)
    for k in range(7):
        r = random.randint(55, 75)
        cx, cy = 150 + (k % 4) * 220 + random.randint(-20, 20), 230 + (k // 4) * 280 + random.randint(-20, 20)
        img = bayangan_elips(img, (cx - r, cy - r, cx + r, cy + r))
        d = ImageDraw.Draw(img)
        emas = k % 2 == 0
        isi = (200, 165, 80) if emas else (190, 190, 195)
        tepi = (150, 120, 50) if emas else (140, 140, 145)
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=isi, outline=tepi, width=5)
        d.ellipse([cx - r + 12, cy - r + 12, cx + r - 12, cy + r - 12], outline=tepi, width=2)
        d.text((cx - 10, cy - 8), str(100 * (k + 1)), fill=tepi)
    akhir(img, "neg05_koin")


def kancing():
    img = meja((40, 60, 110), 8)                              # kain biru
    random.seed(5)
    for k in range(8):
        r = 48
        cx, cy = 160 + (k % 4) * 220, 240 + (k // 4) * 270
        img = bayangan_elips(img, (cx - r, cy - r, cx + r, cy + r))
        d = ImageDraw.Draw(img)
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(235, 232, 225), outline=(200, 196, 190), width=4)
        for dx, dy in ((-12, -12), (12, -12), (-12, 12), (12, 12)):
            d.ellipse([cx + dx - 6, cy + dy - 6, cx + dx + 6, cy + dy + 6], fill=(40, 55, 100))
    akhir(img, "neg06_kancing")


def dadu():
    img = meja((140, 100, 65), 14)
    titik = {1: [(0, 0)], 2: [(-1, -1), (1, 1)], 3: [(-1, -1), (0, 0), (1, 1)],
             4: [(-1, -1), (1, -1), (-1, 1), (1, 1)], 5: [(-1, -1), (1, -1), (0, 0), (-1, 1), (1, 1)],
             6: [(-1, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (1, 1)]}
    for k in range(5):
        s = 130
        x0, y0 = 120 + k * 160 + (k % 2) * 20, 250 + (k % 2) * 160
        img = bayangan(img, (x0, y0, x0 + s, y0 + s), 12, 110, (10, 10))
        d = ImageDraw.Draw(img)
        d.rounded_rectangle([x0, y0, x0 + s, y0 + s], radius=18, fill=(245, 245, 242), outline=(205, 205, 200), width=3)
        for tx, ty in titik[k + 1]:
            cx, cy = x0 + s // 2 + tx * 36, y0 + s // 2 + ty * 36
            d.ellipse([cx - 11, cy - 11, cx + 11, cy + 11], fill=(20, 20, 20))
    akhir(img, "neg07_dadu")


def meja_polos():
    img = meja((165, 120, 80), 18)
    akhir(img, "neg08_meja_polos", 0.35)


def hp():
    img = meja((175, 135, 95), 14)
    img = bayangan(img, (330, 90, 670, 680))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([330, 90, 670, 680], radius=45, fill=(25, 25, 30), outline=(90, 90, 95), width=5)
    d.rounded_rectangle([350, 130, 650, 640], radius=20, fill=(15, 18, 25))
    # pantulan lampu di layar
    d.polygon([(380, 140), (470, 140), (360, 420), (352, 330)], fill=(70, 75, 85))
    d.ellipse([490, 103, 510, 120], fill=(50, 50, 60))   # kamera depan
    akhir(img, "neg09_hp")


def keyboard():
    img = meja((50, 50, 55), 6, False)
    d = ImageDraw.Draw(img)
    huruf = "QWERTYUIOPASDFGHJKLZXCVBNM"
    k = 0
    for baris in range(4):
        for kol in range(10):
            x0, y0 = 40 + kol * 93 + baris * 20, 120 + baris * 125
            d.rounded_rectangle([x0 + 4, y0 + 8, x0 + 83, y0 + 108], radius=10, fill=(20, 20, 22))
            d.rounded_rectangle([x0, y0, x0 + 80, y0 + 100], radius=10, fill=(215, 215, 218), outline=(170, 170, 175), width=3)
            d.text((x0 + 12, y0 + 10), huruf[k % len(huruf)], fill=(40, 40, 40))
            k += 1
    akhir(img, "neg10_keyboard")


def permen():
    img = meja((230, 228, 220), 4, False)                     # meja putih
    random.seed(11)
    warna = [(220, 40, 50), (250, 200, 30), (60, 160, 70), (240, 120, 30), (150, 60, 160), (40, 110, 210)]
    for k in range(10):
        r = 42
        cx, cy = 140 + (k % 5) * 180 + random.randint(-25, 25), 250 + (k // 5) * 250 + random.randint(-25, 25)
        img = bayangan_elips(img, (cx - r, cy - r, cx + r, cy + r), 7, 80)
        d = ImageDraw.Draw(img)
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=warna[k % 6])
        d.ellipse([cx - r // 2, cy - r // 2 - 8, cx - r // 6, cy - r // 6 - 8], fill=(255, 255, 255))  # kilap
    akhir(img, "neg11_permen")


def kertas_teks():
    img = meja((150, 110, 75), 14)
    img = bayangan(img, (200, 80, 800, 690))
    d = ImageDraw.Draw(img)
    d.rectangle([200, 80, 800, 690], fill=(245, 245, 240))
    random.seed(12)
    for y in range(120, 660, 26):
        x = 240
        while x < 750:
            p = random.randint(20, 70)
            d.rectangle([x, y, min(x + p, 760), y + 9], fill=(60, 60, 70))
            x += p + 12
    for k in range(3):
        d.ellipse([225, 180 + k * 200, 255, 210 + k * 200], fill=(150, 110, 75))   # lubang binder
    akhir(img, "neg12_kertas_berlubang")


def tutup_botol():
    img = meja((90, 95, 100), 8, False)                       # meja abu-abu
    for k in range(6):
        r = 60
        cx, cy = 200 + (k % 3) * 300, 230 + (k // 3) * 290
        img = bayangan_elips(img, (cx - r, cy - r, cx + r, cy + r))
        d = ImageDraw.Draw(img)
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(240, 240, 238), outline=(190, 190, 188), width=6)
        d.ellipse([cx - r + 18, cy - r + 18, cx + r - 18, cy + r - 18], fill=(225, 225, 222))
    akhir(img, "neg13_tutup_botol")


def muka_terang(d, cx, cy, r, plat):
    # muka stopkontak putih mengkilap (lebih terang dari pelat) + 2 lubang
    d.ellipse([cx - r - 8, cy - r - 8, cx + r + 8, cy + r + 8], fill=tuple(int(v * 0.8) for v in plat))
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(250, 250, 248))
    rl = r // 6
    for dx in (-r // 2.6, r // 2.6):
        d.ellipse([cx + dx - rl, cy - rl, cx + dx + rl, cy + rl], fill=(30, 28, 25))


def stopkontak_kuning():
    # lampu kuning, pelat krem, muka stopkontak putih mengkilap
    img = meja((150, 120, 80), 4, False)
    img = bayangan(img, (200, 200, 800, 560))
    d = ImageDraw.Draw(img)
    plat = (205, 190, 160)
    d.rounded_rectangle([200, 200, 800, 560], radius=30, fill=plat, outline=(170, 155, 130), width=4)
    muka_terang(d, 360, 380, 100, plat)
    muka_terang(d, 640, 380, 100, plat)
    akhir(img, "neg14_stopkontak_lampu_kuning", 0.3, 7, 75)


def stopkontak_dinding_gelap():
    img = meja((45, 60, 85), 3, False)                        # dinding biru tua, redup
    img = bayangan(img, (380, 190, 620, 560))
    d = ImageDraw.Draw(img)
    plat = (190, 190, 188)
    d.rounded_rectangle([380, 190, 620, 560], radius=20, fill=plat, outline=(150, 150, 150), width=3)
    muka_terang(d, 500, 300, 75, plat)
    muka_terang(d, 500, 455, 75, plat)
    akhir(img, "neg15_stopkontak_dinding_gelap", 0.35, 8, 75)


def kancing_putih():
    # kancing putih berlubang di kain abu-abu muda (mirip obat di foil!)
    img = meja((165, 165, 168), 6)
    for k in range(6):
        r = 45
        cx, cy = 230 + (k % 3) * 270, 250 + (k // 3) * 250
        img = bayangan_elips(img, (cx - r, cy - r, cx + r, cy + r), 6, 70, (4, 4))
        d = ImageDraw.Draw(img)
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(240, 240, 236))
        for dx, dy in ((-11, -11), (11, -11), (-11, 11), (11, 11)):
            d.ellipse([cx + dx - 6, cy + dy - 6, cx + dx + 6, cy + dy + 6], fill=(70, 70, 72))
    akhir(img, "neg16_kancing_putih", 0.25, 6, 80)


if __name__ == "__main__":
    random.seed(1)
    import numpy
    numpy.random.seed(1)
    for f in (stopkontak, stopkontak_ganda, terminal_kabel, saklar, koin, kancing, dadu, meja_polos,
              hp, keyboard, permen, kertas_teks, tutup_botol, stopkontak_kuning, stopkontak_dinding_gelap,
              kancing_putih):
        f()
