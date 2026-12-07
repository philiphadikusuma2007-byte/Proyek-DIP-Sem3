# =============================================================================
# deteksi.py  -  MENGHITUNG SISA OBAT DI DALAM BLISTER DARI SEBUAH FOTO
#
# PROGRAM UTAMA PENGOLAHAN CITRA. File ini hanya meng-import modul buatan
# sendiri di folder dip/ (satu file per materi kuliah). Library pengolahan
# citra / array (numpy, opencv, scipy, dll.) TIDAK dipakai. Satu-satunya
# library standar yang dipakai adalah `math` (di dip/dasar.py, hanya untuk
# sqrt, atan2, acos, cos, pi) - diizinkan oleh aturan proyek.
# Tidak ada Machine Learning: semua keputusan memakai rumus dan aturan yang
# bisa dijelaskan (threshold, morfologi, deskriptor region).
#
# Masukan : lebar, tinggi, data (bytes R,G,B,R,G,B,... dari masukan.py)
# Keluaran: dict hasil -> jumlah obat, posisi & bentuk setiap obat, region
#           yang ditolak beserta alasannya, dan DAFTAR LANGKAH (gambar +
#           rumus + penjelasan) untuk ditampilkan satu per satu di GUI.
#
# ALUR BESAR (15 langkah, SAMA untuk semua foto)
#   TAHAP A (foto utuh diperkecil)       -> di mana letak blister?
#     1 sampling  2 warna latar (YIQ) + Otsu
#     3 ROI blister = petunjuk WARNA  U  petunjuk TEKSTUR (pantulan cahaya
#       halus tidak ikut) + cek keberadaan blister (bila tidak ada -> 0)
#     4 potong blister dari foto asli
#   TAHAP B (potongan blister)           -> berapa obat yang masih ada?
#     5 cek noise -> restorasi  6 grayscale & histogram  7 tekstur (std lokal)
#     8 top-hat (lebih terang dari foil)  9 beda warna dari foil
#     10 kandidat obat  11 labeling + penilaian + region splitting
#     12 gabung belahan kapsul  13 konsistensi ukuran + cek benda berlubang
#        + cek area foil (bukan blister bila foil bertekstur < 10%)
#     14 chain code & deskripsi bentuk  15 hasil akhir
# =============================================================================
from dip.dasar import sampling, sampling_kotak, faktor_sampling, akar, nilai_tengah, ke_int
from dip.m02_enhancement import histogram, rata_dan_std, skala_8bit
from dip.m03_spasial import std_lokal, rata_dan_std_lokal, konvolusi3, median3, LOWPASS_32
from dip.m05_warna import ke_abu, rgb_ke_hsi, median_warna, jarak_warna
from dip.m06_restorasi import cek_salt_pepper, estimasi_noise
from dip.m08_segmentasi import otsu, label_region, mask_dari_region
from dip.m09_representasi import (opening, closing, dilasi, erosi, isi_lubang, momen, top_hat,
                                  chain_code, keliling, selubung_cembung, luas_poligon,
                                  cekungan_terdalam, signature, hitung_puncak, lengkung_sisi)
from dip.dasar import PI, arctan2, kosinus


# ============================== NAMA LANGKAH =================================
# 15 langkah yang dijalankan (dan ditampilkan di GUI) untuk SETIAP foto.
# Nama langkah = nama METODE pengolahan citra yang dipakai. Nama di sini
# dipakai sebagai judul langkah, jadi cukup diubah di satu tempat.
NAMA_LANGKAH = [
    "Sampling (Downsampling Rata-rata)",                            # 1  (TAHAP A)
    "Konversi Ruang Warna YIQ & Thresholding Otsu",                 # 2
    "Segmentasi ROI: Threshold Warna & Tekstur + Morfologi",        # 3
    "Cropping & Resampling",                                        # 4
    "Restorasi Citra: Median Filter / Lowpass Filter",              # 5  (TAHAP B)
    "Grayscale (Luminance Y) & Histogram",                          # 6
    "Simpangan Baku Lokal (Analisis Tekstur)",                      # 7
    "Top-Hat Transform (Morfologi Graylevel)",                      # 8
    "Jarak Kroma (Euclidean Distance Warna)",                       # 9
    "Thresholding, Operasi Logika & Opening",                       # 10
    "Connected Component Labeling, Momen & Region Splitting",       # 11
    "Closing Morfologi (Penggabungan Belahan Kapsul)",              # 12
    "Analisis Ukuran (Median) & Deteksi Lubang (Bilangan Euler)",   # 13
    "Chain Code, Convex Hull & Signature (Deskripsi Bentuk)",       # 14
    "Elips Setara dari Momen Orde 2 (Hasil Akhir)",                 # 15
]

# Penjelasan SEDERHANA tiap langkah untuk orang awam (tanpa istilah teknis).
# Ditampilkan di GUI di atas penjelasan teknis (rumus + angka).
PENJELASAN_AWAM = [
    # 1
    "Foto dari HP berisi jutaan titik warna (piksel), terlalu banyak untuk dihitung satu per satu. "
    "Jadi foto DIPERKECIL dulu: setiap kotak kecil piksel diganti dengan warna rata-ratanya, seperti "
    "melihat foto dari jauh. Bentuk blister dan obat masih jelas, tetapi prosesnya jauh lebih cepat.",
    # 2
    "Komputer perlu tahu mana MEJA (latar) dan mana BLISTER. Warna setiap titik dipisah menjadi "
    "'terang-gelap' dan 'jenis warna', supaya bayangan tidak membuat warna terlihat berbeda. Warna "
    "meja diambil dari pinggir foto. Lalu komputer memilih SENDIRI batas 'mirip meja' dan 'beda dari "
    "meja' dari grafik sebaran warna (metode Otsu), tanpa angka yang ditebak.",
    # 3
    "Di sini dicari LETAK blister. Ada dua petunjuk: (1) bagian yang warnanya beda dari meja, dan "
    "(2) bagian yang permukaannya BERTEKSTUR. Foil blister punya pola titik-titik kecil, sedangkan "
    "PANTULAN LAMPU di meja mengkilap itu halus, jadi pantulan tidak ikut dianggap blister. Hasilnya "
    "dirapikan: bintik kecil dibuang, celah ditutup, lubang di dalamnya diisi. Kalau tidak ada area "
    "perak/bening yang cukup besar (misalnya foto koin atau stopkontak), program berhenti: obat = 0.",
    # 4
    "Bagian foto yang berisi blister DIPOTONG dari foto asli (bukan dari foto kecil tadi), supaya "
    "obat terlihat lebih detail. Meja dan benda lain di luar blister tidak diproses lagi.",
    # 5
    "Foto kadang berbintik (noise), misalnya karena gelap. Program MEMERIKSA dulu seberapa banyak "
    "bintiknya. Kalau banyak, foto dihaluskan; kalau sedikit, foto dibiarkan supaya pinggiran obat "
    "tetap tajam. Pemeriksaan ini dijalankan di semua foto.",
    # 6
    "Foto berwarna diubah menjadi hitam-putih (abu-abu) dengan rumus kecerahan mata manusia. Lalu "
    "dihitung grafik sebaran kecerahan di dalam blister. Karena tiap foto berbeda terang-gelapnya, "
    "langkah berikutnya selalu MEMBANDINGKAN obat dengan foil di foto yang sama, bukan memakai angka tetap.",
    # 7
    "Di setiap titik dihitung seberapa 'kasar' daerah sekitarnya. Foil aluminium kasar (berpola "
    "titik dan kerutan), sedangkan permukaan obat halus. Bagian yang kasar dipakai sebagai CONTOH "
    "FOIL: dari situ program tahu seberapa terang dan apa warna foil di foto ini. Program juga "
    "mengukur LUAS area foil. Plastik stopkontak, saklar, atau domino permukaannya halus, jadi area "
    "foilnya hampir tidak ada; ini dipakai di langkah 13 untuk menolak foto yang bukan blister.",
    # 8
    "Mencari bagian yang LEBIH TERANG dari foil di sekitarnya, cocok untuk obat putih. Caranya: "
    "dibuat perkiraan 'foto tanpa obat' (benda kecil yang terang dihapus), lalu foto asli dikurangi "
    "perkiraan itu. Yang tersisa terang adalah benda kecil yang menonjol, yaitu calon obat.",
    # 9
    "Mencari bagian yang WARNANYA BEDA dari foil, cocok untuk obat berwarna (kuning, krem, merah, "
    "oranye). Setiap titik diukur 'jarak warnanya' ke warna foil: makin jauh, makin mungkin itu obat.",
    # 10
    "Petunjuk dari langkah sebelumnya digabung: calon obat = di dalam blister, permukaannya halus, "
    "DAN (lebih terang dari foil ATAU warnanya beda dari foil). Hasilnya dirapikan: bintik kecil "
    "dibuang dan huruf timbul di tablet ditutup supaya obat jadi satu bentuk utuh.",
    # 11
    "Setiap gumpalan calon obat diberi NOMOR, lalu DINILAI satu per satu: bentuknya rapi? ukurannya "
    "wajar? lebih terang atau berwarna dibanding dinding kantong di sekelilingnya? Yang bukan obat "
    "ditolak, misalnya kantong kosong, pantulan, benda di meja, atau benda BERLUBANG seperti "
    "stopkontak dan kancing. Gumpalan yang ternyata gabungan obat dan foil dicoba DIBELAH lalu dinilai "
    "lagi (paling banyak 3 kali). Potongan dari belahan ketiga sudah sangat kecil, jadi hanya dipakai "
    "kalau ternyata belahan kapsul.",
    # 12
    "Kapsul dua warna (misalnya merah dan putih) sering terbaca sebagai DUA benda terpisah. Dua "
    "potongan yang berdekatan disatukan; kalau hasilnya berbentuk kapsul (lonjong dan rapi), "
    "dihitung sebagai SATU kapsul.",
    # 13
    "Obat dalam satu blister biasanya sama besar. Program mencari ukuran yang paling umum sebagai "
    "patokan. Potongan yang terlalu kecil dicoba digabung dengan potongan di sebelahnya (misalnya "
    "tablet yang terbelah oleh tulisan); kalau tetap terlalu kecil atau terlalu besar, ditolak. Selain "
    "itu, obat itu PADAT (tidak berlubang). Kalau yang dominan di foto adalah benda berlubang "
    "(stopkontak, kancing, dadu), foto dianggap bukan blister obat dan hasilnya 0. Terakhir, blister "
    "SELALU punya foil yang kasar. Kalau area foil (langkah 7) kurang dari 10% potongan, misalnya "
    "foto stopkontak atau domino, foto juga dianggap bukan blister dan hasilnya 0.",
    # 14
    "Pinggiran setiap obat ditelusuri titik demi titik (seperti menjiplak dengan pensil) untuk "
    "mengenali BENTUKNYA: dihitung jumlah sudut, lurus/lengkungnya sisi, dan seberapa lonjong. "
    "Hasilnya: bulat, oval, kaplet, kapsul, segitiga, persegi, belah ketupat, segi lima, segi enam, "
    "atau hati.",
    # 15
    "Setiap obat yang lolos ditandai dengan elips (lingkaran lonjong) yang mengikuti ukuran dan "
    "kemiringannya, lalu semuanya DIHITUNG. Angka inilah jumlah sisa obat di dalam blister.",
]


# ================================ PARAMETER ==================================
UKURAN_A = 400          # sisi terpanjang foto utuh pada tahap A (cari blister)
UKURAN_B = 640          # skala kerja tahap B: setara foto utuh 640 piksel
PITA_TEPI = 25          # pita tepi foto = 1/25 sisi terpendek (dianggap latar)
SKALA_KROMA = 60.0      # jarak kroma 0..60 dipetakan ke 0..255 untuk histogram
SKALA_STD = 40.0        # std lokal 0..40 dipetakan ke 0..255
SKALA_TOPHAT = 100.0    # top-hat 0..100 dipetakan ke 0..255
JENDELA_STD = 5         # jendela simpangan baku lokal 5 x 5

# keberadaan blister (tahap A)
MAKS_S_BLISTER = 0.3    # foil / plastik blister tidak berwarna: median S region <= 0.3
MIN_LUAS_BLISTER = 0.03 # region blister terbesar >= 3% foto (bukan benda kecil berserakan)

# keberadaan FOIL (tahap B, langkah 7 & 13): blister selalu punya foil
# aluminium yang bertekstur (pola timbul / kerutan / tepi kantong). Benda
# plastik halus (stopkontak, saklar) dan benda berwarna (domino) tidak.
TEKSTUR_RELATIF = 0.03  # piksel bertekstur: std lokal / (rata lokal + 10) > 0.03
SE_FOIL = 9             # opening 9x9: garis tepi tipis dibuang, area foil lebar tersisa
MIN_FOIL = 0.10         # area foil bertekstur >= 10% potongan; kalau tidak -> bukan blister

# restorasi (materi 06)
BATAS_SALT = 0.01       # > 1% piksel impulse -> median filter
BATAS_NOISE = 6.0       # noise patch datar > 6 -> lowpass 1/32

# kandidat (materi 02, 05, 09)
BATAS_FOIL = 0.85       # di top-hat, piksel lebih gelap dari 0.85 x foil dianggap = foil
MIN_T_TOPHAT = 12.0     # threshold top-hat minimal (gray level)
MIN_T_KROMA = 8.0       # threshold beda kroma minimal
GELAP_BOLEH = 0.6       # beda warna hanya dihitung bila Y > 0.6 x foil ...
JENUH_GELAP = 0.35      # ... atau sangat jenuh (S > 0.35) dan Y > 0.25 x foil

# penilaian region (materi 09)
MIN_LUAS = 100          # region < 100 piksel (skala kerja) bukan obat
MIN_LUAS_ROI = 0.0015   # ... atau < 0.15% luas blister
MAKS_LUAS_ROI = 0.12    # satu obat tidak mungkin > 12% luas blister
MIN_ISI = 0.82          # keterisian elips minimal (bentuk rapi)
MIN_ISI_POLIGON = 0.70  # ... obat bersudut (segitiga dll.) boleh lebih rendah bila
MIN_SOLID = 0.93        # ... soliditas (luas / luas convex hull) >= 0.93 (cembung)
MAKS_LONJONG = 5.0      # kelonjongan maksimal
LEBAR_CINCIN = 6        # lebar cincin pembanding di sekeliling region (px)
MIN_DI_ROI = 0.6        # >= 60% cincin harus di dalam blister
MAKS_CINCIN_FOIL = 20.0 # warna cincin harus mirip foil (beda kroma <= 20)
BEDA_TERANG = 15        # obat putih: lebih terang >= 15 dari cincinnya ...
TERANG_FOIL = 1.14      # ... dan >= 1.14 x kecerahan foil
BEDA_KROMA = 10         # obat berwarna: beda kroma >= 10 dari cincinnya ...
JENUH = 0.25            # ... boleh lebih gelap bila jenuh (S >= 0.25)
KROMA_KUAT = 25         # ... atau warnanya sangat beda (>= 25)
MIRIP_LATAR = 6.0       # kroma mirip latar (< 6) & tidak terang -> kantong kosong
MAKS_TINGKAT = 3        # region splitting paling dalam 3 tingkat. Potongan dari tingkat
                        # TERDALAM hanya dipakai sebagai belahan kapsul (harus punya pasangan
                        # berwarna, langkah 12); sendirian = serpihan foil / pantulan

# keabsahan obat: menolak benda BUKAN obat (stopkontak, dadu, kancing, koin,
# tuts keyboard, permen, pantulan layar HP, ...)
GELAP_LUBANG = 0.5      # piksel lubang: Y < 0.5 x Y region dan tidak jenuh (S < JENUH)
MAKS_LUBANG = 0.01      # obat padat: piksel lubang <= 1% luas region
MAKS_CIN_LATAR = 0.3    # <= 30% cincin boleh berwarna latar (obat duduk di blister)
MIN_TERANG_CIN = 0.45   # obat tidak jauh lebih gelap dari cincinnya: Y >= 0.45 x Y cincin
MIN_CIN_TERANG = 0.4    # cincin (foil/kantong) tidak hitam: Y cincin >= 0.4 x Y obat

# konsistensi ukuran (materi 09)
KECIL_ACUAN = 0.4       # luas < 0.4 x acuan -> serpihan
BESAR_ACUAN = 2.2       # luas > 2.2 x acuan -> bukan satu obat

# kapsul
WARNA_KAPSUL = 12       # belahan berwarna: beda kroma >= 12 atau S >= 0.25
LONJONG_BULAT = 1.6     # kelonjongan < 1.6 -> bulat (kaplet/kapsul >= 2.4)
ISI_KAPSUL = 0.88       # gabungan dua belahan harus rapi (keterisian elips >= 0.88)
LONJONG_KAPSUL = 2.2    # ... dan memanjang seperti kapsul (kelonjongan 2.2 .. 4)

# nama bentuk (materi 09: convex hull, signature)
N_SIGNATURE = 72        # signature diambil ulang 72 sampel (5 derajat)
HALUS_SIG = 2           # rata-rata bergerak 5 sampel
JANGKAU_SIG = 4         # puncak = maksimum dalam +-4 sampel (+-20 derajat)
TINGGI_SIG = 0.02       # dan menonjol >= 2% jari-jari rata-rata
TELUK_HATI = 0.10       # cekungan simetris >= 10% diameter -> hati
MIN_SOLID_HATI = 0.88   # ... dan selebihnya cembung (soliditas >= 0.88)
KOTAK_KAPLET = 0.80     # luas / (panjang x lebar) >= 0.80 -> kaplet, < -> oval
                        # (elips ideal pi/4 = 0.785 -> terukur ~0.75; kaplet ~0.85-0.9)
RASIO_KETUPAT = 1.2     # 4 sudut, diagonal panjang / pendek >= 1.2 -> belah ketupat
LURUS_SISI = 0.3        # sisi poligon: lengkung <= 0.3 x lengkung busur lingkaran
MIN_D_SUDUT = 16        # sudut hanya dicari bila diameter obat >= 16 px (skala kerja)
KONTRAS_SUDUT = 0.45    # tinggi puncak >= 0.45 x tinggi ideal segi-n beraturan
LONJONG_PERSEGI = 1.15  # persegi beraturan isotropik (kelonjongan ~1)


# ============================== ALAT BANTU ===================================
class Konteks:
    # wadah data potongan blister yang dipakai banyak fungsi
    pass


def ganjil(x):
    # ukuran structuring element harus ganjil (punya titik tengah)
    x = int(x + 0.5)
    if x < 1:
        x = 1
    return x if x % 2 == 1 else x + 1


def bulat(x, digit=1):
    # angka -> teks pendek untuk penjelasan
    if digit == 0:
        return str(int(x + 0.5)) if x >= 0 else str(-int(-x + 0.5))
    return str(round(x, digit))


def kotak_lokal(piksel, r, w, h):
    # kotak kecil di sekitar sekumpulan piksel (dengan margin r) + mask di
    # dalam kotak. Morfologi dikerjakan di kotak ini saja supaya cepat.
    xs = [i % w for i in piksel]
    ys = [i // w for i in piksel]
    x0 = max(min(xs) - r, 0)
    y0 = max(min(ys) - r, 0)
    x1 = min(max(xs) + r + 1, w)
    y1 = min(max(ys) + r + 1, h)
    bw = x1 - x0
    bh = y1 - y0
    m = [0] * (bw * bh)
    for x, y in zip(xs, ys):
        m[(y - y0) * bw + (x - x0)] = 1
    return x0, y0, bw, bh, m


def ke_global(daftar, x0, y0, bw, w):
    # indeks kotak lokal -> indeks gambar
    return [(y0 + q // bw) * w + x0 + q % bw for q in daftar]


def otsu_eta(nilai8):
    # Otsu pada sekumpulan nilai 0..255. Selain T, dihitung juga
    # eta = sigma_B^2 / sigma_total^2 (0..1): seberapa jelas dua kelas terpisah.
    hist = [0] * 256
    for v in nilai8:
        hist[v] += 1
    T = otsu(hist)
    n = len(nilai8)
    mu = sum(nilai8) / float(n)
    var = sum((v - mu) ** 2 for v in nilai8) / n
    a = [v for v in nilai8 if v <= T]
    b = [v for v in nilai8 if v > T]
    if var <= 0 or not a or not b:
        return T, 0.0
    ma = sum(a) / float(len(a))
    mb = sum(b) / float(len(b))
    sb = (len(a) / float(n)) * (len(b) / float(n)) * (ma - mb) ** 2
    return T, sb / var


def kroma_yiq(R, G, B):
    # YIQ (materi 05): Y = terang-gelap, I dan Q = warna.
    # Kroma TERNORMALISASI c1 = 100 I / (Y + 20), c2 = 100 Q / (Y + 20):
    # warna yang sama dengan terang berbeda (bayangan / lampu) tetap mirip.
    # (+20 supaya piksel yang sangat gelap tidak meledak nilainya.)
    Y = ke_abu(R, G, B)
    c1 = [(0.596 * r - 0.275 * g - 0.321 * b) * 100.0 / (y + 20.0) for r, g, b, y in zip(R, G, B, Y)]
    c2 = [(0.212 * r - 0.523 * g + 0.311 * b) * 100.0 / (y + 20.0) for r, g, b, y in zip(R, G, B, Y)]
    return Y, c1, c2


def langkah_baru(judul, materi, teknik, rumus, deskripsi, gambar, dipakai=True):
    # nomor = urutan langkah di NAMA_LANGKAH (1..15), sama untuk semua foto
    nomor = NAMA_LANGKAH.index(judul) + 1
    return {"nomor": nomor, "judul": judul, "awam": PENJELASAN_AWAM[nomor - 1], "materi": materi,
            "teknik": teknik, "rumus": rumus, "deskripsi": deskripsi, "gambar": gambar, "dipakai": dipakai}


# ---- gambar untuk ditampilkan GUI (data mentah, GUI yang menggambar) ----
def g_rgb(w, h, R, G, B):
    return {"jenis": "rgb", "w": w, "h": h, "R": R, "G": G, "B": B}


def g_abu(w, h, data8):
    return {"jenis": "gray", "w": w, "h": h, "data": data8}


def g_mask(w, h, mask):
    return {"jenis": "mask", "w": w, "h": h, "data": [255 if v else 0 for v in mask]}


def g_panas(w, h, data8, keterangan):
    return {"jenis": "heat", "w": w, "h": h, "data": data8, "skala": keterangan}


def g_hist(hist, garis, label, nama_garis="T"):
    return {"jenis": "hist", "hist": hist, "garis": garis, "label": label, "nama_garis": nama_garis}


def g_overlay(c, kelompok, redup=0.55):
    # foto potongan diredupkan, lalu batas region (A - erosi(A), materi 09)
    # diwarnai. kelompok = [(daftar_region, (r, g, b), isi_tipis), ...]
    R = [int(v * redup) for v in c.R]
    G = [int(v * redup) for v in c.G]
    B = [int(v * redup) for v in c.B]
    for daftar, warna, isi in kelompok:
        for d in daftar:
            x0, y0, bw, bh, m = kotak_lokal(d["piksel"], 1, c.w, c.h)
            e = erosi(m, bw, bh, 3)
            for q in range(bw * bh):
                if not m[q]:
                    continue
                i = (y0 + q // bw) * c.w + x0 + q % bw
                if not e[q]:
                    R[i], G[i], B[i] = warna
                elif isi:
                    R[i] = (R[i] + warna[0]) // 2
                    G[i] = (G[i] + warna[1]) // 2
                    B[i] = (B[i] + warna[2]) // 2
    return g_rgb(c.w, c.h, R, G, B)


# ======================= TAHAP A : MENCARI BLISTER ===========================
def mask_roi(w, h, c1, c2, R, G, B, acuan, skala):
    # Piksel dianggap BUKAN LATAR bila warnanya cukup jauh dari warna latar:
    #   jarak kroma  sqrt((c1-b1)^2 + (c2-b2)^2) > Tk     (beda warna)
    #   ATAU jarak RGB Euclid ke warna latar > Tr          (beda terang)
    # Lalu dirapikan dengan morfologi (materi 09):
    #   opening -> buang bintik kecil, closing -> satukan foil yang terputus,
    #   hole filling -> obat & kantong di dalam blister ikut menjadi ROI.
    b1, b2, latar_rgb, tk, tr = acuan
    jr = jarak_warna(R, G, B, latar_rgb)
    roi = [1 if (((a - b1) ** 2 + (b - b2) ** 2) ** 0.5 > tk or d > tr) else 0
           for a, b, d in zip(c1, c2, jr)]
    roi = opening(roi, w, h, ganjil(5 * skala))
    roi = closing(roi, w, h, ganjil(9 * skala))
    roi = isi_lubang(roi, w, h)
    return roi


def tahap_a(lebar0, tinggi0, data, langkah):
    # ===== LANGKAH 1 : Sampling (Downsampling Rata-rata)
    wa, ha, Ra, Ga, Ba, fa = sampling(lebar0, tinggi0, data, UKURAN_A)
    na = wa * ha
    langkah.append(langkah_baru(
        NAMA_LANGKAH[0], "01 Introduction to DIP I",
        "Citra digital f(x,y) + sampling (digitisasi koordinat)",
        "g(m,n) = [f(a,a) + f(a,b) + f(b,a) + f(b,b)] / 4,  blok " + str(fa) + " x " + str(fa),
        "Foto dibaca sebagai matriks " + str(lebar0) + " x " + str(tinggi0) + " piksel, 3 kanal R, G, B "
        "(8 bit, 0..255). Untuk MENCARI letak blister foto cukup kecil, jadi setiap blok " + str(fa) + " x " +
        str(fa) + " piksel diwakili rata-rata 4 titik sampel -> " + str(wa) + " x " + str(ha) + " piksel. "
        "Rata-rata 4 titik = lowpass kecil sebelum sampling sehingga noise dan pola halus foil tidak "
        "menimbulkan aliasing.",
        g_rgb(wa, ha, Ra, Ga, Ba)))

    # ===== LANGKAH 2 : Konversi Ruang Warna YIQ & Thresholding Otsu (bagian 1: YIQ & kroma)
    Ya, c1a, c2a = kroma_yiq(Ra, Ga, Ba)
    p = max(3, min(wa, ha) // PITA_TEPI)
    pita = [1 if (i % wa) < p or (i % wa) >= wa - p or (i // wa) < p or (i // wa) >= ha - p else 0
            for i in range(na)]
    tepi = [i for i in range(na) if pita[i]]
    b1 = nilai_tengah([c1a[i] for i in tepi])
    b2 = nilai_tengah([c2a[i] for i in tepi])
    latar_rgb = median_warna(Ra, Ga, Ba, tepi)
    jk = [((a - b1) ** 2 + (b - b2) ** 2) ** 0.5 for a, b in zip(c1a, c2a)]
    jk8 = skala_8bit(jk, 0, SKALA_KROMA)
    # ===== LANGKAH 2 : Konversi Ruang Warna YIQ & Thresholding Otsu (bagian 2: Otsu)
    hist_k = histogram(jk8)
    t_k = otsu(hist_k)
    hist_r = histogram(skala_8bit(jarak_warna(Ra, Ga, Ba, latar_rgb), 0, 255))
    t_r = otsu(hist_r)
    acuan = (b1, b2, latar_rgb, t_k * SKALA_KROMA / 255.0, float(t_r))
    langkah.append(langkah_baru(
        NAMA_LANGKAH[1], "05 Color + 02 Image Enhancement + 08 Segmentation",
        "RGB -> YIQ, kroma c1 = I/(Y+20), c2 = Q/(Y+20); histogram + threshold Otsu (Gonzalez)",
        "I = 0.596R - 0.275G - 0.321B;  Q = 0.212R - 0.523G + 0.311B;   "
        "T = argmax  w1(T) w2(T) [mu1(T) - mu2(T)]^2",
        "Pada YIQ, Y menyatakan terang-gelap sedangkan I dan Q menyatakan warna (slide 05). I dan Q "
        "dibagi (Y + 20) supaya warna yang sama tetap mirip walaupun terkena bayangan atau lampu. Warna "
        "latar diambil dari pita " + str(p) + " px di tepi foto (median): RGB " + str(latar_rgb) +
        ", kroma (" + bulat(b1) + ", " + bulat(b2) + "). Histogram jarak kroma ke latar mempunyai dua kelompok: latar (dekat 0) dan blister (jauh). "
        "Threshold T dipilih dengan metode Otsu (buku Gonzalez, di luar slide): T yang membuat variansi "
        "ANTAR-kelas terbesar. Otsu murni rumus statistik histogram, tidak ada data latih (bukan machine "
        "learning). Hasil: T kroma = " + bulat(acuan[3]) + ". Dengan cara yang sama untuk jarak RGB "
        "(Euclid, materi 02) didapat T = " + str(t_r) + ".",
        g_hist(hist_k, t_k, "jarak kroma ke latar (0..255)")))

    # ===== LANGKAH 3 : Segmentasi ROI: Threshold Warna & Tekstur + Morfologi
    # ROI blister dicari dengan DUA petunjuk yang selalu dihitung untuk SEMUA foto:
    #  (1) WARNA : piksel beda dari warna latar (threshold Otsu tahap A3)
    #  (2) TEKSTUR: piksel bertekstur (std lokal > Otsu) dan tidak berwarna.
    #      Foil berpola titik/kerutan -> std lokal tinggi; pantulan cahaya di
    #      meja mengkilap halus -> std rendah, jadi pantulan tidak ikut.
    # Region dari kedua petunjuk disaring: tidak berwarna (median S <= batas),
    # cukup besar, tidak menempel di pita tepi foto. ROI = gabungan keduanya.
    roi_a = mask_roi(wa, ha, c1a, c2a, Ra, Ga, Ba, acuan, 1.0)
    _, daftar = label_region(roi_a, wa, ha, 4)
    _, Sa, _ = rgb_ke_hsi(Ra, Ga, Ba)
    pilih = []
    n_berwarna = 0
    for d in daftar:
        di_pita = sum(pita[i] for i in d["piksel"])
        if d["luas"] >= 0.005 * na and di_pita <= 0.3 * d["luas"]:
            if nilai_tengah([Sa[i] for i in d["piksel"]]) > MAKS_S_BLISTER:
                n_berwarna += 1
            else:
                pilih.append(d)
    Yt = ke_abu(Ra, Ga, Ba)
    sd8a = skala_8bit(std_lokal(Yt, wa, ha, JENDELA_STD), 0, SKALA_STD)
    t_sd = otsu(histogram(sd8a))
    mt = [1 if (s <= MAKS_S_BLISTER and v > t_sd) else 0 for s, v in zip(Sa, sd8a)]
    mt = closing(mt, wa, ha, 9)
    mt = isi_lubang(mt, wa, ha)
    mt = opening(mt, wa, ha, 9)
    _, daftar_t = label_region(mt, wa, ha, 4)
    pilih_t = [d for d in daftar_t if d["luas"] >= MIN_LUAS_BLISTER * na]
    semua = pilih + pilih_t
    roi_bersih = mask_dari_region(semua, wa, ha)
    if semua:
        x0 = min(d["x0"] for d in semua)
        y0 = min(d["y0"] for d in semua)
        x1 = max(d["x1"] for d in semua) + 1
        y1 = max(d["y1"] for d in semua) + 1
    terbesar = max([d["luas"] for d in semua]) if semua else 0
    ada_blister = terbesar >= MIN_LUAS_BLISTER * na
    if ada_blister:
        alasan = ""
    elif not semua:
        alasan = "tidak ada blister: tidak ada area tak berwarna yang beda dari latar atau bertekstur foil"
    else:
        alasan = ("tidak ada blister: area terbesar hanya " + bulat(100.0 * terbesar / na, 1) +
                  "% foto (benda kecil berserakan, mis. koin / kancing / permen)")
    langkah.append(langkah_baru(
        NAMA_LANGKAH[2],
        "03 Spatial Filtering + 05 Color + 09 Morfologi + 02 Konektivitas",
        "Threshold warna (Otsu langkah 2) + threshold tekstur (std lokal, Otsu) + saturasi HSI; opening, "
        "closing, hole filling, pelabelan N4",
        "ROI = [ (jarak kroma > " + bulat(acuan[3]) + ") OR (jarak RGB > " + str(t_r) + ") ]  UNION  "
        "[ (std lokal > " + str(t_sd) + ") AND (S <= " + bulat(MAKS_S_BLISTER, 2) + ") ];  "
        "blister bila region terbesar >= " + bulat(MIN_LUAS_BLISTER * 100, 0) + "% foto",
        "Dua petunjuk dipakai untuk SEMUA foto. (1) WARNA: piksel yang tidak mirip latar, dirapikan "
        "opening 5x5, closing 9x9, isi lubang; region yang warnanya jenuh (S HSI > " +
        bulat(MAKS_S_BLISTER, 2) + ", mis. permen, kain, meja) dibuang: " + str(n_berwarna) + " region. "
        "(2) TEKSTUR: foil berpola titik dan berkerut sehingga simpangan baku lokal 5x5 tinggi, sedangkan "
        "PANTULAN CAHAYA di meja mengkilap berupa gradasi halus (std rendah) sehingga tidak ikut; piksel "
        "bertekstur DAN tidak berwarna dirapikan closing 9x9, isi lubang, opening 9x9. ROI = gabungan "
        "region dari kedua petunjuk (" + str(len(pilih)) + " dari warna, " + str(len(pilih_t)) +
        " dari tekstur). Foil dan plastik blister tidak berwarna dan berupa SATU area cukup besar; bila "
        "region terbesar < " + bulat(MIN_LUAS_BLISTER * 100, 0) + "% foto (koin, kancing, dadu) atau tidak "
        "ada, foto dianggap tidak berisi blister. Luas terbesar = " + bulat(100.0 * terbesar / na, 1) +
        "% foto -> " + ("ADA blister." if ada_blister else alasan + "."),
        g_mask(wa, ha, roi_bersih)))
    if not ada_blister:
        return acuan, fa, None, (alasan, g_rgb(wa, ha, Ra, Ga, Ba))

    # ===== LANGKAH 4 : Cropping & Resampling (bagian 1: kotak potong)
    m = max(2, (x1 - x0 + y1 - y0) // 30)
    kx0 = max((x0 - m) * fa, 0)
    ky0 = max((y0 - m) * fa, 0)
    kx1 = min((x1 + m) * fa, lebar0)
    ky1 = min((y1 + m) * fa, tinggi0)
    return acuan, fa, (kx0, ky0, kx1, ky1), None


# ======================= TAHAP B : MENGHITUNG OBAT ===========================
def tahap_b_awal(lebar0, tinggi0, data, acuan, fa, kotak, langkah):
    c = Konteks()
    kx0, ky0, kx1, ky1 = kotak
    fb = faktor_sampling(lebar0, tinggi0, UKURAN_B)
    w, h, R, G, B, f = sampling_kotak(lebar0, tinggi0, data, kx0, ky0, kx1, ky1, UKURAN_B, fb)
    c.w, c.h, c.f = w, h, f
    c.kotak = kotak
    # ===== LANGKAH 4 : Cropping & Resampling (bagian 2: potong & sampling)
    langkah.append(langkah_baru(
        NAMA_LANGKAH[3], "01 Introduction to DIP I",
        "Cropping + sampling ulang",
        "kotak ROI x " + str(fa) + " -> foto asli [" + str(kx0) + ".." + str(kx1) + "] x [" + str(ky0) +
        ".." + str(ky1) + "], blok " + str(f) + " x " + str(f),
        "Kotak pembatas ROI dikali faktor sampling tahap A (" + str(fa) + ") supaya menjadi koordinat foto "
        "ASLI, ditambah sedikit margin, lalu hanya bagian itu yang diambil dan di-sampling dengan blok " +
        str(f) + " x " + str(f) + " -> " + str(w) + " x " + str(h) + " piksel. Semua langkah berikutnya "
        "bekerja pada potongan ini (lebih detail daripada foto kecil, dan lebih cepat daripada foto utuh).",
        g_rgb(w, h, R, G, B)))

    # ===== LANGKAH 5 : Restorasi Citra: Median Filter / Lowpass Filter
    Y = ke_abu(R, G, B)
    Y8 = ke_int(Y)
    salt, med = cek_salt_pepper(Y8, w, h)
    noise = estimasi_noise(Y, w, h)
    pakai_median = salt > BATAS_SALT
    pakai_lowpass = noise > BATAS_NOISE
    if pakai_median:
        R = median3(R, w, h)
        G = median3(G, w, h)
        B = median3(B, w, h)
    if pakai_lowpass:
        R = ke_int(konvolusi3(R, w, h, LOWPASS_32, 32))
        G = ke_int(konvolusi3(G, w, h, LOWPASS_32, 32))
        B = ke_int(konvolusi3(B, w, h, LOWPASS_32, 32))
    teks = []
    if pakai_median:
        teks.append("median 3x3 dijalankan pada R, G, B")
    if pakai_lowpass:
        teks.append("lowpass (1/32)[1 3 1; 3 16 3; 1 3 1] dijalankan pada R, G, B")
    langkah.append(langkah_baru(
        NAMA_LANGKAH[4], "06 Image Restoration (+ 03 Spatial Filtering)",
        "Deteksi salt & pepper + estimasi noise di patch datar",
        "g = f + eta;  impulse = |f - median3x3| > 60 di piksel ekstrem;  "
        "noise = rata |f - rata N4| di 25% blok 8x8 terdatar",
        "Sebelum dianalisis, citra diperiksa: piksel salt & pepper = " + bulat(salt * 100, 3) +
        "% (batas " + bulat(BATAS_SALT * 100, 0) + "%), noise di patch datar = " + bulat(noise, 2) +
        " (batas " + bulat(BATAS_NOISE, 0) + "). " +
        ("Dipakai: " + "; ".join(teks) + "." if teks else
         "Keduanya di bawah batas, jadi filter TIDAK dijalankan agar tepi obat tetap tajam."),
        g_abu(w, h, Y8)))

    # ===== LANGKAH 6 : Grayscale (Luminance Y) & Histogram
    Y, c1, c2 = kroma_yiq(R, G, B)
    Y8 = ke_int(Y)
    _, S, _ = rgb_ke_hsi(R, G, B)
    c.R, c.G, c.B, c.Y, c.c1, c.c2, c.S = R, G, B, Y, c1, c2, S
    c.b1, c.b2 = acuan[0], acuan[1]
    c.acuan = acuan
    roi = mask_roi(w, h, c1, c2, R, G, B, acuan, fa / float(f))
    _, daftar = label_region(roi, w, h, 4)
    roi = mask_dari_region([d for d in daftar if d["luas"] >= 0.02 * w * h], w, h)
    luas_roi = sum(roi)
    if luas_roi == 0:
        roi = [1] * (w * h)
        luas_roi = w * h
    c.roi = roi
    c.luas_roi = luas_roi
    c.min_luas = max(MIN_LUAS, int(MIN_LUAS_ROI * luas_roi))
    hist_y = histogram(Y8, roi)
    mu, sd = rata_dan_std(hist_y)
    langkah.append(langkah_baru(
        NAMA_LANGKAH[5], "05 Color Image Processing + 02 Image Enhancement",
        "Graylevel = luminance Y dari YIQ; histogram di dalam ROI",
        "Y = 0.299 R + 0.587 G + 0.114 B;   p(r_k) = n_k / n;   mu = sum k p(k)",
        "Potongan diubah ke graylevel dengan rumus luminance Y (slide 05: Y = terang-gelap). ROI "
        "dihitung ulang di potongan dengan threshold yang sama dari tahap A. Histogram graylevel di dalam "
        "blister: rata-rata " + bulat(mu, 0) + ", simpangan baku " + bulat(sd, 1) + ". Kecerahan setiap "
        "foto berbeda (terang/gelap), karena itu langkah berikutnya tidak memakai threshold tetap, "
        "melainkan membandingkan obat dengan foil DI FOTO YANG SAMA.",
        g_hist(hist_y, int(mu + 0.5), "graylevel Y di dalam blister", "rata-rata")))
    return c


def tahap_b_peta(c, langkah):
    w, h, n = c.w, c.h, c.w * c.h
    roi = c.roi
    # ===== LANGKAH 7 : Simpangan Baku Lokal (Analisis Tekstur)
    mu, sd = rata_dan_std_lokal(c.Y, w, h, JENDELA_STD)
    sd8 = skala_8bit(sd, 0, SKALA_STD)
    t_sd = otsu(histogram(sd8, roi))
    c.sd = sd
    kasar = [i for i in range(n) if roi[i] and sd8[i] > t_sd]
    Yf = nilai_tengah([c.Y[i] for i in kasar]) if kasar else 128.0
    c1f = nilai_tengah([c.c1[i] for i in kasar]) if kasar else 0.0
    c2f = nilai_tengah([c.c2[i] for i in kasar]) if kasar else 0.0
    c.Yf, c.c1f, c.c2f = Yf, c1f, c2f
    # AREA FOIL: tekstur RELATIF = std / (rata + 10) (koefisien variasi lokal).
    # Dibagi kecerahan supaya foil di foto GELAP (std kecil karena cahaya
    # sedikit) tetap terukur bertekstur. Tepi benda halus juga ber-std tinggi,
    # tetapi hanya berupa GARIS tipis -> dibuang dengan opening 9x9 (slide 09:
    # opening memisahkan / membuang bagian sempit). Yang tersisa = area foil
    # yang LEBAR. Dipakai di langkah 13 untuk memastikan ini memang blister.
    foil = [1 if (s / (m + 10.0) > TEKSTUR_RELATIF and sat <= MAKS_S_BLISTER) else 0
            for s, m, sat in zip(sd, mu, c.S)]
    foil = opening(foil, w, h, SE_FOIL)
    c.foil = sum(foil) / float(n)
    langkah.append(langkah_baru(
        NAMA_LANGKAH[6], "03 Spatial Filtering + 08 Image Segmentation + 09 Morfologi",
        "Dua lowpass rata-rata 5x5 -> std lokal, threshold Otsu; area foil = tekstur relatif + opening",
        "std = sqrt( mean5x5(f^2) - mean5x5(f)^2 );  halus bila std <= T = " + bulat(t_sd * SKALA_STD / 255.0) +
        ";  foil = opening" + str(SE_FOIL) + "x" + str(SE_FOIL) + "[ std / (mean + 10) > " +
        bulat(TEKSTUR_RELATIF, 2) + " AND S <= " + bulat(MAKS_S_BLISTER, 1) + " ]",
        "Foil aluminium bertekstur (pola belah ketupat, tepi kantong), permukaan obat HALUS. Simpangan "
        "baku di jendela 5x5 dihitung dari dua filter rata-rata (lowpass 1/25, slide 03). Threshold Otsu "
        "membagi piksel blister menjadi halus dan kasar (T = " + bulat(t_sd * SKALA_STD / 255.0) + "). "
        "Piksel kasar dipakai sebagai CONTOH FOIL: kecerahan foil (median) Yf = " + bulat(Yf, 0) +
        ", kroma foil (" + bulat(c1f) + ", " + bulat(c2f) + "). Obat nanti dibandingkan dengan foil ini. "
        "Selain itu dihitung AREA FOIL: piksel yang tekstur relatifnya (std dibagi kecerahan rata-rata, "
        "supaya foto gelap tetap adil) > " + bulat(TEKSTUR_RELATIF, 2) + " dan tidak berwarna, lalu "
        "opening " + str(SE_FOIL) + "x" + str(SE_FOIL) + " membuang garis tepi benda yang tipis. Area foil = " +
        bulat(100.0 * c.foil, 1) + "% potongan (blister asli >= " + bulat(100 * MIN_FOIL, 0) +
        "%, dipakai di langkah 13).",
        g_panas(w, h, sd8, "std lokal (0..40)")))

    # ===== LANGKAH 8 : Top-Hat Transform (Morfologi Graylevel)
    batas = BATAS_FOIL * Yf
    g = [(y if y > batas else batas) if m else 255.0 for y, m in zip(c.Y, roi)]
    k = ganjil(0.25 * akar(c.luas_roi))
    k = max(15, min(k, ganjil(min(w, h) / 3.0)))
    th, _ = top_hat(g, w, h, k)
    th8 = skala_8bit([t if m else 0.0 for t, m in zip(th, roi)], 0, SKALA_TOPHAT)
    t_th = max(otsu(histogram(th8, roi)), int(MIN_T_TOPHAT * 255 / SKALA_TOPHAT))
    langkah.append(langkah_baru(
        NAMA_LANGKAH[7], "09 Morfologi (graylevel) + 03 filter min/maks",
        "Opening graylevel = filter minimum lalu maksimum " + str(k) + "x" + str(k) + "; top-hat = f - opening",
        "top-hat = f - max_kxk( min_kxk(f) );   f' = max(f, " + bulat(BATAS_FOIL, 2) + " x Yf) di dalam blister",
        "Opening graylevel dengan structuring element " + str(k) + "x" + str(k) + " (lebih besar dari "
        "obat) menghapus benda TERANG yang lebih kecil dari SE, sehingga hasilnya = perkiraan foil di "
        "sekitar setiap piksel. Top-hat = citra - opening = seberapa terang piksel itu DI ATAS foil di "
        "sekitarnya (tahan terhadap lampu yang tidak rata). Sebelumnya piksel gelap (tulisan, kantong "
        "kosong) dinaikkan ke " + bulat(BATAS_FOIL, 2) + " x Yf supaya tidak menurunkan perkiraan foil, dan "
        "piksel di luar blister diberi 255. Threshold Otsu = " +
        bulat(t_th * SKALA_TOPHAT / 255.0) + " gray level.",
        g_panas(w, h, th8, "top-hat (0..100)")))

    # ===== LANGKAH 9 : Jarak Kroma (Euclidean Distance Warna)
    dc = [((a - c1f) ** 2 + (b - c2f) ** 2) ** 0.5 for a, b in zip(c.c1, c.c2)]
    dc8 = skala_8bit(dc, 0, SKALA_KROMA)
    t_dc = max(otsu(histogram(dc8, roi)), int(MIN_T_KROMA * 255 / SKALA_KROMA))
    langkah.append(langkah_baru(
        NAMA_LANGKAH[8], "05 Color Image Processing",
        "Jarak Euclid kroma (c1, c2) setiap piksel ke kroma foil",
        "dK = sqrt( (c1 - " + bulat(c1f) + ")^2 + (c2 - " + bulat(c2f) + ")^2 );  T = " +
        bulat(t_dc * SKALA_KROMA / 255.0),
        "Obat kuning, krem, atau merah belum tentu lebih terang dari foil, tetapi WARNANYA beda. Jarak "
        "Euclid (De, materi 02) di bidang kroma (c1, c2) ke kroma foil menonjolkan obat berwarna. "
        "Threshold Otsu (minimal " + bulat(MIN_T_KROMA, 0) + ") = " + bulat(t_dc * SKALA_KROMA / 255.0) + ".",
        g_panas(w, h, dc8, "beda kroma dari foil (0..60)")))

    # ===== LANGKAH 10 : Thresholding, Operasi Logika & Opening
    kand = []
    for i in range(n):
        if not roi[i] or sd8[i] > t_sd:
            kand.append(0)                         # di luar blister / kasar
        elif th8[i] > t_th:
            kand.append(1)                         # lebih terang dari foil
        elif dc8[i] > t_dc and (c.Y[i] > GELAP_BOLEH * Yf or
                                (c.S[i] > JENUH_GELAP and c.Y[i] > 0.25 * Yf)):
            kand.append(1)                         # warnanya beda dari foil
        else:
            kand.append(0)
    kand = opening(kand, w, h, 3)
    kand = isi_lubang(kand, w, h)
    langkah.append(langkah_baru(
        NAMA_LANGKAH[9], "02 Enhancement (threshold) + 09 Morfologi",
        "Gabungan threshold (AND / OR), opening 3x3, hole filling",
        "kandidat = ROI AND halus AND ( top-hat > T1  OR  ( dK > T2 AND Y cukup terang ) );  opening 3x3",
        "Piksel menjadi kandidat obat bila di dalam blister, permukaannya halus, dan lebih terang dari "
        "foil ATAU warnanya beda dari foil (piksel berwarna boleh lebih gelap bila jenuh, S > " +
        bulat(JENUH_GELAP, 2) + " dari HSI, untuk belahan kapsul merah). Opening 3x3 membuang bintik, "
        "lalu lubang kecil (huruf timbul di obat) diisi.",
        g_mask(w, h, kand)))
    return kand


# ---------------------------- PENILAIAN REGION ------------------------------
def fitur(c, piksel):
    # Deskriptor sebuah region (materi 09) + pembandingnya: CINCIN di
    # sekeliling region = dilasi besar - dilasi kecil. Obat selalu duduk di
    # dalam kantong blister, jadi cincinnya berisi dinding kantong / foil.
    w, h = c.w, c.h
    d = {"piksel": piksel, "luas": len(piksel)}
    d.update(momen(piksel, w))
    r = LEBAR_CINCIN
    x0, y0, bw, bh, m = kotak_lokal(piksel, r + 1, w, h)
    besar = dilasi(m, bw, bh, 2 * r + 1)
    kecil = dilasi(m, bw, bh, 3)
    cincin = ke_global([q for q in range(bw * bh) if besar[q] and not kecil[q]], x0, y0, bw, w)
    cin_roi = [i for i in cincin if c.roi[i]]
    d["di_roi"] = len(cin_roi) / float(len(cincin) + 1)
    # piksel cincin yang warnanya = warna LATAR (meja / dinding di tepi foto),
    # mis. meja yang terlihat lewat kantong sobek: jarak kroma <= Tk DAN jarak
    # RGB <= Tr (threshold Otsu langkah 2)
    b1, b2, latar_rgb, tk, tr = c.acuan
    latar = set()
    for i in cincin:
        dk = akar((c.c1[i] - b1) ** 2 + (c.c2[i] - b2) ** 2)
        dr = akar((c.R[i] - latar_rgb[0]) ** 2 + (c.G[i] - latar_rgb[1]) ** 2 + (c.B[i] - latar_rgb[2]) ** 2)
        if dk <= tk and dr <= tr:
            latar.add(i)
    d["cin_latar"] = len(latar) / float(len(cincin) + 1)
    # PEMBANDING = cincin di dalam blister yang BUKAN latar (dinding kantong /
    # foil). Latar yang gelap tidak boleh membuat benda tampak "lebih terang".
    acuan = [i for i in cin_roi if i not in latar]
    if len(acuan) <= 10:
        acuan = cin_roi if len(cin_roi) > 10 else cincin
    d["Yin"] = nilai_tengah([c.Y[i] for i in piksel])
    a1 = nilai_tengah([c.c1[i] for i in piksel])
    a2 = nilai_tengah([c.c2[i] for i in piksel])
    k1 = nilai_tengah([c.c1[i] for i in acuan])
    k2 = nilai_tengah([c.c2[i] for i in acuan])
    d["dY"] = d["Yin"] - nilai_tengah([c.Y[i] for i in acuan])      # beda terang dg cincin
    d["dK"] = akar((a1 - k1) ** 2 + (a2 - k2) ** 2)                 # beda kroma dg cincin
    d["dKlatar"] = akar((a1 - c.b1) ** 2 + (a2 - c.b2) ** 2)         # beda kroma dg latar
    d["cinfoil"] = akar((k1 - c.c1f) ** 2 + (k2 - c.c2f) ** 2)       # cincin mirip foil?
    d["S"] = nilai_tengah([c.S[i] for i in piksel])
    d["Ycin"] = nilai_tengah([c.Y[i] for i in acuan])
    # lubang gelap di dalam region (mis. lubang stopkontak, titik dadu)
    n_gelap = 0
    for i in piksel:
        if c.Y[i] < GELAP_LUBANG * d["Yin"] and c.S[i] < JENUH:
            n_gelap += 1
    d["lubang"] = n_gelap / float(len(piksel))
    d["warna"] = [nilai_tengah([K[i] for i in piksel]) for K in (c.R, c.G, c.B)]
    xs = [i % w for i in piksel]
    ys = [i // w for i in piksel]
    d["x0"], d["x1"], d["y0"], d["y1"] = min(xs), max(xs), min(ys), max(ys)
    return d


def soliditas(c, d):
    # SOLIDITAS = luas region / luas convex hull (Gonzalez). Batas ditelusuri
    # dengan chain code, hull dibangun dari titik batas (monotone chain).
    # Hull melewati PUSAT piksel batas, padahal luas region dihitung per
    # piksel utuh -> luas hull ditambah setengah piksel di sepanjang
    # kelilingnya (+ P/2 + 1, seperti rumus Pick).
    if "sol" not in d:
        kode, titik = chain_code(d["piksel"], c.w)
        hull = selubung_cembung(titik)
        p_hull = 0.0
        for k in range(len(hull)):
            dx = hull[(k + 1) % len(hull)][0] - hull[k][0]
            dy = hull[(k + 1) % len(hull)][1] - hull[k][1]
            p_hull += akar(dx * dx + dy * dy)
        luas_hull = luas_poligon(hull) + p_hull / 2.0 + 1.0
        d["sol"] = d["luas"] / luas_hull if luas_hull > 0 else 0.0
        d["chain"], d["titik_batas"], d["hull"] = kode, titik, hull
    return d["sol"]


def bentuk_rapi(c, d):
    # Bentuk obat yang wajar: elips/bulat/kaplet -> keterisian elips tinggi.
    # Obat BERSUDUT (segitiga, segi-n) keterisian elipsnya lebih rendah
    # (segitiga sama sisi = 0.83) tetapi tetap CEMBUNG -> diterima bila
    # soliditasnya tinggi. Bentuk aneh (L, U, gabungan dua benda) tidak cembung.
    if d["lonjong"] > MAKS_LONJONG:
        return False
    if d["isi"] >= MIN_ISI:
        return True
    return d["isi"] >= MIN_ISI_POLIGON and soliditas(c, d) >= MIN_SOLID


def nilai(c, d):
    # aturan keputusan (urut). Hasil "ok" atau alasan penolakan.
    if d["luas"] < c.min_luas:
        return "kecil"
    if d["lubang"] > MAKS_LUBANG:
        return "berlubang"                # obat padat; lubang = stopkontak, kancing, dadu
    if d["luas"] > MAKS_LUAS_ROI * c.luas_roi:
        return "besar"
    if not bentuk_rapi(c, d):
        return "bentuk"
    if d["di_roi"] < MIN_DI_ROI or d["cinfoil"] > MAKS_CINCIN_FOIL:
        return "luar"                     # tidak berada di dalam kantong blister
    if d["cin_latar"] > MAKS_CIN_LATAR:
        return "di latar"                 # dikelilingi meja/dinding, bukan foil
    if d["Yin"] < MIN_TERANG_CIN * d["Ycin"] and d["S"] < JENUH:
        return "gelap"                    # abu-abu/hitam jauh lebih gelap dari sekitarnya (lubang)
    if d["Ycin"] < MIN_CIN_TERANG * d["Yin"]:
        return "tepi gelap"               # benda terang di atas latar hitam (tuts, layar)
    # obat PUTIH = tidak berwarna (S kecil); benda berwarna (koin emas) harus
    # lolos lewat aturan warna, bukan hanya karena lebih terang
    terang = d["dY"] >= BEDA_TERANG and d["Yin"] >= TERANG_FOIL * c.Yf and d["S"] < JENUH
    warna = d["dK"] >= BEDA_KROMA and (d["dY"] >= -10 or d["S"] >= JENUH or d["dK"] >= KROMA_KUAT)
    if not (terang or warna):
        return "kontras"                  # tidak menonjol dari kantongnya
    if d["dKlatar"] < MIRIP_LATAR and d["dY"] < BEDA_TERANG:
        return "latar"                    # kantong kosong: yang terlihat meja
    return "ok"


def belah(c, d):
    # REGION SPLITTING (materi 08). Region yang ditolak bisa jadi gabungan
    # obat + foil + pantulan. Region dibelah dua dengan Otsu di dalam region
    # memakai fitur yang PALING memisahkan (eta Otsu terbesar):
    #   Y (kecerahan), kroma, atau tekstur (std lokal).
    piksel = d["piksel"]
    ys = [c.Y[i] for i in piksel]
    m1 = nilai_tengah([c.c1[i] for i in piksel])
    m2 = nilai_tengah([c.c2[i] for i in piksel])
    kd = [akar((c.c1[i] - m1) ** 2 + (c.c2[i] - m2) ** 2) for i in piksel]
    ss = [c.sd[i] for i in piksel]
    pilihan = []
    for nama, nilai_ in (("kecerahan", ys), ("kroma", kd), ("tekstur", ss)):
        v8 = skala_8bit(nilai_, min(nilai_), max(nilai_) + 1)
        T, eta = otsu_eta(v8)
        pilihan.append((eta, nama, T, v8))
    pilihan.sort(key=lambda t: -t[0])
    eta, nama, T, v8 = pilihan[0]
    d["fitur_belah"] = nama
    hasil = []
    for bagian in ([p for p, v in zip(piksel, v8) if v > T], [p for p, v in zip(piksel, v8) if v <= T]):
        if len(bagian) < c.min_luas:
            continue
        x0, y0, bw, bh, m = kotak_lokal(bagian, 2, c.w, c.h)
        m = opening(m, bw, bh, 3)                        # putus jembatan tipis
        m = isi_lubang(m, bw, bh, c.min_luas)            # hanya lubang kecil diisi
        _, daftar = label_region(m, bw, bh, 8)
        for r in daftar:
            if r["luas"] >= c.min_luas:
                hasil.append(ke_global(r["piksel"], x0, y0, bw, c.w))
    return hasil


def evaluasi(c, piksel, tingkat, terima, tolak, catatan):
    d = fitur(c, piksel)
    d["alasan"] = nilai(c, d)
    d["tingkat"] = tingkat
    if d["alasan"] == "ok" and tingkat >= MAKS_TINGKAT:
        d["alasan"] = "serpihan"          # hanya boleh menjadi belahan kapsul (langkah 12)
    if d["alasan"] == "ok":
        terima.append(d)
        return
    if d["alasan"] in ("bentuk", "kontras", "latar", "besar") and tingkat < MAKS_TINGKAT \
            and d["luas"] >= 3 * c.min_luas:
        bagian = belah(c, d)
        if bagian and not (len(bagian) == 1 and len(bagian[0]) == d["luas"]):
            catatan[d["fitur_belah"]] = catatan.get(d["fitur_belah"], 0) + 1
            for b in bagian:
                evaluasi(c, b, tingkat + 1, terima, tolak, catatan)
            return
    tolak.append(d)


def berwarna(d):
    # belahan kapsul berwarna (merah, dll.)
    return d["dK"] >= WARNA_KAPSUL or d["S"] >= JENUH


def coba_gabung(c, a, b):
    # Apakah a dan b dua belahan SATU kapsul? Syarat: satu berwarna, satu tidak;
    # luasnya sebanding; jaraknya dekat; dan setelah closing gabungannya satu
    # region berbentuk kapsul yang rapi (keterisian >= ISI_KAPSUL,
    # kelonjongan LONJONG_KAPSUL .. 4). Gabungan obat berwarna + pantulan / tepi kantong
    # biasanya tidak rapi (keterisian ~0.8) sehingga tidak ikut digabung.
    rasio = a["luas"] / float(b["luas"])
    if rasio < 0.4 or rasio > 2.5 or berwarna(a) == berwarna(b):
        return None
    celah = int(1.2 * min(a["b"], b["b"])) + 3
    if a["x0"] > b["x1"] + celah or b["x0"] > a["x1"] + celah or \
            a["y0"] > b["y1"] + celah or b["y0"] > a["y1"] + celah:
        return None
    w = c.w
    x0, y0, bw, bh, m = kotak_lokal(a["piksel"] + b["piksel"], celah + 2, w, c.h)
    ma = [0] * (bw * bh)
    for p in a["piksel"]:
        ma[(p // w - y0) * bw + (p % w - x0)] = 1
    da = dilasi(ma, bw, bh, 2 * celah + 1)
    if not any(da[(p // w - y0) * bw + (p % w - x0)] for p in b["piksel"]):
        return None
    mm = isi_lubang(closing(m, bw, bh, 2 * celah + 1), bw, bh)
    _, daftar = label_region(mm, bw, bh, 8)
    if len(daftar) != 1:
        return None
    px = ke_global(daftar[0]["piksel"], x0, y0, bw, w)
    mo = momen(px, w)
    if mo["isi"] < ISI_KAPSUL or mo["lonjong"] < LONJONG_KAPSUL or mo["lonjong"] > 4.0:
        return None
    d = fitur(c, px)
    d["alasan"] = "ok"
    d["kapsul"] = True
    return d


def gabung_kapsul(c, terima, tolak):
    # 1) dua region DITERIMA yang ternyata dua belahan kapsul -> satu
    # 2) belahan berwarna yang diterima sendirian dilengkapi dengan belahan
    #    putihnya yang tadi DITOLAK (tidak cukup terang dari foil)
    n_gabung = 0
    ada = True
    while ada:
        ada = False
        for i in range(len(terima)):
            for j in range(i + 1, len(terima)):
                g = coba_gabung(c, terima[i], terima[j])
                if g is not None:
                    terima = [terima[k] for k in range(len(terima)) if k != i and k != j] + [g]
                    n_gabung += 1
                    ada = True
                    break
            if ada:
                break
    n_lengkap = 0
    for i in range(len(terima)):
        a = terima[i]
        if a.get("kapsul") or not berwarna(a):
            continue
        for j in range(len(tolak)):
            b = tolak[j]
            if b["alasan"] not in ("kontras", "latar", "kecil", "serpihan") or berwarna(b) or b["dY"] < 0:
                continue
            g = coba_gabung(c, a, b)
            if g is not None:
                terima[i] = g
                tolak.pop(j)
                n_lengkap += 1
                break
    return terima, n_gabung, n_lengkap


def lengkapi_serpihan(c, a, tolak, acuan):
    # Obat yang pantulan / huruf timbulnya membuat region splitting memecah
    # obat menjadi beberapa SERPIHAN: hanya satu serpihan yang lolos penilaian
    # dan luasnya terlalu kecil. Serpihan itu dilengkapi dengan region DITOLAK
    # (kontras / bentuk, tidak lebih besar dari acuan) yang BERSENTUHAN dengannya
    # (dilasi 3x3), satu per satu, dan hanya bila gabungannya (closing 3x3 + isi
    # lubang) tetap lolos SEMUA aturan penilaian (nilai). Hasil dipakai bila
    # luasnya sudah wajar (>= KECIL_ACUAN x acuan); jika tidak, serpihan ditolak.
    w = c.w
    gabung = list(a["piksel"])
    dipakai = []
    ada = True
    while ada:
        ada = False
        x0, y0, bw, bh, m = kotak_lokal(gabung, LEBAR_CINCIN, w, c.h)
        dm = dilasi(m, bw, bh, 3)
        for j in range(len(tolak)):
            b = tolak[j]
            if j in dipakai or b["alasan"] not in ("kontras", "bentuk") or b["luas"] > acuan:
                continue
            sentuh = False
            for p in b["piksel"]:
                x = p % w - x0
                y = p // w - y0
                if 0 <= x < bw and 0 <= y < bh and dm[y * bw + x]:
                    sentuh = True
                    break
            if not sentuh:
                continue
            px = rapikan_serpihan(c, gabung + b["piksel"])
            if len(px) > BESAR_ACUAN * acuan:
                continue
            e = fitur(c, px)
            if nilai(c, e) == "ok":
                gabung = gabung + b["piksel"]
                dipakai.append(j)
                ada = True
                break
    if not dipakai:
        return None, []
    d = fitur(c, rapikan_serpihan(c, gabung))
    d["alasan"] = nilai(c, d)
    if d["alasan"] != "ok" or d["luas"] < KECIL_ACUAN * acuan:
        return None, []
    d["tingkat"] = a["tingkat"]
    d["serpihan"] = len(dipakai) + 1
    return d, dipakai


def rapikan_serpihan(c, piksel):
    # closing 3x3 + isi lubang, ambil komponen terbesar
    x0, y0, bw, bh, m = kotak_lokal(piksel, 2, c.w, c.h)
    m = isi_lubang(closing(m, bw, bh, 3), bw, bh)
    _, daftar = label_region(m, bw, bh, 8)
    terbesar = max(daftar, key=lambda r: r["luas"])
    return ke_global(terbesar["piksel"], x0, y0, bw, c.w)


def ukuran_acuan(daftar):
    # Obat dalam satu foto biasanya sejenis -> ukurannya mirip. Untuk setiap
    # region dihitung kelompok region yang luasnya 0.6..1.67 kali luasnya;
    # kelompok dengan TOTAL luas terbesar menjadi acuan (median luasnya).
    acuan = 0
    skor_terbaik = -1
    for d in daftar:
        kel = [e["luas"] for e in daftar if 0.6 * d["luas"] <= e["luas"] <= 1.67 * d["luas"]]
        if sum(kel) > skor_terbaik:
            skor_terbaik = sum(kel)
            acuan = nilai_tengah(kel)
    return acuan


def sumbu_utama(d):
    # vektor satuan sumbu panjang elips setara (eigenvector matriks kovarians
    # [mu20 mu11; mu11 mu02] untuk lambda1)
    tengah = (d["m20"] + d["m02"]) / 2
    l1 = tengah + akar(((d["m20"] - d["m02"]) / 2) ** 2 + d["m11"] ** 2)
    ux, uy = d["m11"], l1 - d["m20"]
    if abs(ux) + abs(uy) < 1e-9:
        ux, uy = l1 - d["m02"], d["m11"]
    if abs(ux) + abs(uy) < 1e-9:
        ux, uy = 1.0, 0.0
    n = akar(ux * ux + uy * uy)
    return ux / n, uy / n


def kotak_sumbu(c, d):
    # rectangularity terhadap sumbu utama: luas / (panjang x lebar), panjang &
    # lebar = rentang proyeksi piksel ke sumbu panjang & pendek.
    # Elips = pi/4 = 0.79; kaplet / kapsul (sisi lurus) ~0.9 - 0.95.
    # Juga: beda kroma dua belahan (dibelah tegak lurus sumbu panjang).
    ux, uy = sumbu_utama(d)
    w = c.w
    p_min = q_min = 1e9
    p_max = q_max = -1e9
    depan = []
    belakang = []
    for i in d["piksel"]:
        dx = i % w - d["cx"]
        dy = i // w - d["cy"]
        p = dx * ux + dy * uy
        q = -dx * uy + dy * ux
        p_min, p_max = min(p_min, p), max(p_max, p)
        q_min, q_max = min(q_min, q), max(q_max, q)
        (depan if p >= 0 else belakang).append(i)
    d["kotak"] = d["luas"] / ((p_max - p_min + 1) * (q_max - q_min + 1))
    beda = 0.0
    if depan and belakang:
        k = [(nilai_tengah([c.c1[i] for i in bag]), nilai_tengah([c.c2[i] for i in bag])) for bag in (depan, belakang)]
        beda = akar((k[0][0] - k[1][0]) ** 2 + (k[0][1] - k[1][1]) ** 2)
    d["beda_belahan"] = beda
    return d["kotak"]


def cos_pi(n):
    # cos(pi / n) untuk segi-n beraturan (n >= 2)
    return kosinus(PI / n) if n >= 2 else 1.0


def sin_pi(n):
    # sin(pi / n) = sqrt(1 - cos^2)
    return akar(1 - cos_pi(n) ** 2) if n >= 2 else 1.0


def hati(d):
    # HATI = satu lekukan dalam (>= TELUK_HATI x diameter) yang SIMETRIS:
    # tepat 3 puncak signature berjarak teratur (dua lengkung atas + ujung
    # bawah), soliditas tetap tinggi (>= MIN_SOLID_HATI), ujung
    # berada di seberang lekukan (+-40 derajat dari 180) dan dua lengkung
    # mengapit lekukan dengan jarak hampir sama. Lekukan karena benda lain
    # yang menempel (pantulan, serpihan) tidak simetris seperti ini.
    diameter = 2 * akar(d["luas"] / PI)
    if d["cekung"] < TELUK_HATI * diameter or len(d["puncak"]) != 3 or not d["jarak_teratur"]:
        return False
    if d["sol_rapi"] < MIN_SOLID_HATI:          # selain lekukan, hati cembung
        return False
    n = N_SIGNATURE
    jarak = [min((p - d["pos_cekung"]) % n, (d["pos_cekung"] - p) % n) for p in d["puncak"]]
    urut = sorted(jarak)
    ujung_seberang = abs(urut[2] - n / 2) <= n / 9
    apit_sama = abs(urut[0] - urut[1]) <= n / 12
    return ujung_seberang and apit_sama


def nama_bentuk(c, d):
    # NAMA BENTUK dari deskriptor region (materi 09), urut:
    #  1) gabungan dua belahan beda warna            -> kapsul
    #  2) cekungan (convexity defect) >= 10% diameter -> hati
    #  3) lonjong (>= LONJONG_BULAT):
    #       dua belahan beda kroma >= WARNA_KAPSUL   -> kapsul
    #       luas / (panjang x lebar) >= KOTAK_KAPLET -> kaplet (sisi lurus)
    #       selain itu                               -> oval (elips)
    #  4) jumlah SUDUT = jumlah puncak signature yang jaraknya teratur:
    #       3 segitiga, 4 persegi / belah ketupat (diagonal tidak sama),
    #       5 segi lima, 6 segi enam, lainnya bulat
    if d.get("kapsul"):
        return "kapsul"
    if hati(d):
        return "hati"
    if d["lonjong"] >= LONJONG_BULAT:
        e = d["rapi"]                           # region setelah opening
        kotak_sumbu(c, e)
        d["kotak"], d["beda_belahan"] = e["kotak"], e["beda_belahan"]
        if d["beda_belahan"] >= WARNA_KAPSUL:
            return "kapsul"
        return "kaplet" if d["kotak"] >= KOTAK_KAPLET else "oval"
    n = d["n_sudut"]
    if n == 3:
        return "segitiga"
    if n == 4:
        h = d["sig_halus"]
        pk = d["puncak"]
        diag1 = h[pk[0]] + h[pk[2]]
        diag2 = h[pk[1]] + h[pk[3]]
        rasio = max(diag1, diag2) / min(diag1, diag2)
        if rasio >= RASIO_KETUPAT:
            return "belah ketupat"
        if d["lonjong"] <= LONJONG_PERSEGI:
            return "persegi"
        return "bulat"
    if n == 5:
        return "segi lima"
    if n == 6:
        return "segi enam"
    return "bulat"


def rapikan(c, d):
    # opening biner k x k (k = diameter / 6, ganjil, minimal 3) lalu ambil
    # komponen terbesar; dipakai hanya untuk menamai bentuk
    diameter = 2 * akar(d["luas"] / PI)
    k = max(3, ganjil(diameter / 6.0))
    x0, y0, bw, bh, m = kotak_lokal(d["piksel"], k + 1, c.w, c.h)
    m = opening(m, bw, bh, k)
    _, daftar = label_region(m, bw, bh, 8)
    if not daftar:
        e = {"piksel": d["piksel"], "luas": d["luas"]}
    else:
        r = max(daftar, key=lambda t: t["luas"])
        px = ke_global(r["piksel"], x0, y0, bw, c.w)
        e = {"piksel": px, "luas": len(px)}
    e.update(momen(e["piksel"], c.w))
    soliditas(c, e)
    return e


def deskripsi_bentuk(c, d):
    # chain code 8 arah -> keliling P; pusat (centroid); jari-jari lingkaran
    # penutup = jarak Euclid terjauh dari pusat ke titik batas;
    # kebundaran 4 pi A / P^2 (Gonzalez, 1 = lingkaran sempurna)
    soliditas(c, d)                       # chain code, titik batas, convex hull
    kode, titik = d["chain"], d["titik_batas"]
    d["keliling"] = keliling(kode)
    d["kebundaran"] = 4 * PI * d["luas"] / (d["keliling"] ** 2) if d["keliling"] > 0 else 0
    r = 0.0
    for (x, y) in titik:
        jarak = akar((x - d["cx"]) ** 2 + (y - d["cy"]) ** 2)
        if jarak > r:
            r = jarak
    d["r"] = r + 2.0
    # arah sumbu panjang elips setara (momen orde 2):
    #   theta = 1/2 atan2( 2 mu11, mu20 - mu02 )   (derajat, sumbu y ke bawah)
    d["sudut"] = 0.5 * arctan2(2 * d["m11"], d["m20"] - d["m02"]) * 180.0 / PI
    # Untuk NAMA bentuk, region dirapikan dulu dengan OPENING (SE ~ 1/6
    # diameter): tonjolan tipis yang menempel (pantulan di tepi kantong)
    # terbuang, sudut obat tetap. Dari region rapi dihitung cekungan
    # terdalam (convexity defect) dan SIGNATURE r(s) -> puncak = sudut.
    e = rapikan(c, d)
    d["rapi"] = e
    d["cekung"], k_cekung = cekungan_terdalam(e["titik_batas"], e["hull"])
    d["pos_cekung"] = int(N_SIGNATURE * k_cekung / max(1, len(e["titik_batas"]) - 1)) % N_SIGNATURE
    d["sol_rapi"] = e["sol"]
    batas = e["titik_batas"][:-1]
    sig, idx_sig = signature(batas, e["cx"], e["cy"], N_SIGNATURE)
    puncak, halus = hitung_puncak(sig, HALUS_SIG, JANGKAU_SIG, TINGGI_SIG)
    d["puncak"], d["sig_halus"] = puncak, halus
    # sudut poligon beraturan berjarak SAMA di sepanjang batas: setiap jarak
    # antar puncak harus 0.6 .. 1.4 x jarak rata-rata, kalau tidak (riak
    # tepi yang tidak teratur) dianggap tidak bersudut
    n = len(puncak)
    teratur = n >= 3 and 2 * akar(d["luas"] / PI) >= MIN_D_SUDUT
    for k in range(n):
        jarak = (puncak[(k + 1) % n] - puncak[k]) % N_SIGNATURE
        if not (0.6 * N_SIGNATURE / n <= jarak <= 1.4 * N_SIGNATURE / n):
            teratur = False
    d["jarak_teratur"] = teratur
    # kontras sudut = (rata puncak - rata lembah) / rata lembah, lembah =
    # nilai terendah di antara dua puncak berurutan
    kontras = 0.0
    if n >= 2:
        lembah = []
        for k in range(n):
            a, b = puncak[k], puncak[(k + 1) % n]
            panjang = (b - a) % N_SIGNATURE
            lembah.append(min(halus[(a + j) % N_SIGNATURE] for j in range(panjang + 1)))
        rata_lembah = sum(lembah) / n
        kontras = (sum(halus[p] for p in puncak) / n - rata_lembah) / rata_lembah
    d["kontras_sudut"] = kontras
    # SISI LURUS: poligon sungguhan punya sisi lurus di antara sudutnya,
    # obat bulat yang tepinya bergelombang punya "sisi" berupa busur.
    # Syarat: lengkung sisi <= LURUS_SISI x lengkung busur lingkaran (n bagian).
    # KONTRAS: segi-n beraturan punya jari-jari sudut / jari-jari tengah
    # sisi = 1 / cos(pi/n) -> tinggi puncak ideal 1/cos(pi/n) - 1 (segitiga
    # 1.0, persegi 0.41, segi lima 0.24, segi enam 0.15); puncak harus
    # setidaknya KONTRAS_SUDUT x tinggi ideal itu.
    if teratur:
        d["lengkung"] = lengkung_sisi(batas, [idx_sig[p] for p in puncak])
        busur = (1 - cos_pi(n)) / (2 * sin_pi(n))
        ideal = 1.0 / cos_pi(n) - 1.0
        teratur = d["lengkung"] <= LURUS_SISI * busur and kontras >= KONTRAS_SUDUT * ideal
    d["n_sudut"] = n if teratur else 0
    d["bentuk"] = nama_bentuk(c, d)
    return d


# ================================ ANALISIS ===================================
def analisis_data(lebar0, tinggi0, data):
    langkah = []
    acuan, fa, kotak, kosong = tahap_a(lebar0, tinggi0, data, langkah)
    if kosong is not None:
        # tidak ada blister -> berhenti, sisa obat = 0
        alasan, foto = kosong
        langkah.append(langkah_baru(
            NAMA_LANGKAH[14], "09 Representation & Description", "Tidak ada blister",
            "sisa obat = 0", "SISA OBAT = 0 karena " + alasan + ".", {"jenis": "hasil"}))
        return {"jumlah": 0, "obat": [], "ditolak": [], "langkah": langkah, "foto": foto,
                "kotak": (0, 0, lebar0, tinggi0), "faktor": fa, "acuan_luas": 0, "Yf": 0.0,
                "alasan_kosong": alasan, "_obat_lengkap": [], "_tolak_lengkap": []}
    c = tahap_b_awal(lebar0, tinggi0, data, acuan, fa, kotak, langkah)
    kand = tahap_b_peta(c, langkah)

    # ===== LANGKAH 11 : Connected Component Labeling, Momen & Region Splitting
    _, daftar = label_region(kand, c.w, c.h, 8)
    terima = []
    tolak = []
    catatan_belah = {}
    n_awal = 0
    for d in daftar:
        if d["luas"] >= c.min_luas:
            n_awal += 1
            evaluasi(c, d["piksel"], 0, terima, tolak, catatan_belah)
    hitung = {}
    for d in tolak:
        hitung[d["alasan"]] = hitung.get(d["alasan"], 0) + 1
    teks_tolak = ", ".join(k + " " + str(v) for k, v in sorted(hitung.items())) or "-"
    teks_belah = ", ".join(k + " " + str(v) + "x" for k, v in sorted(catatan_belah.items())) or "tidak ada"
    langkah.append(langkah_baru(
        NAMA_LANGKAH[10], "02 Konektivitas + 08 Segmentasi + 09 Deskripsi",
        "Label N8, momen (luas, keterisian, kelonjongan), cincin pembanding, aturan; region splitting Otsu",
        "cincin = dilasi(A, " + str(2 * LEBAR_CINCIN + 1) + ") - dilasi(A, 3);  obat putih: dY >= " +
        str(BEDA_TERANG) + " dan Y >= " + bulat(TERANG_FOIL, 2) + " Yf;  obat berwarna: dK >= " +
        str(BEDA_KROMA),
        "Kandidat dilabeli dengan konektivitas N8: " + str(n_awal) + " region. Setiap region diberi "
        "deskriptor: luas A, keterisian A / luas elips setara dan kelonjongan (momen orde 2, Gonzalez), "
        "lalu dibandingkan dengan CINCIN di sekelilingnya (dinding kantong / foil). Piksel cincin yang "
        "warnanya = warna LATAR (meja yang terlihat lewat kantong sobek / pinggir blister) tidak dipakai "
        "sebagai pembanding, supaya meja gelap tidak membuat benda tampak 'lebih terang'. Aturan: luas wajar "
        "(<= " + bulat(MAKS_LUAS_ROI * 100, 0) + "% blister), bentuk rapi (keterisian >= " +
        bulat(MIN_ISI, 2) + ", atau untuk obat bersudut keterisian >= " + bulat(MIN_ISI_POLIGON, 2) +
        " dengan soliditas A / A_convex_hull >= " + bulat(MIN_SOLID, 2) + "; kelonjongan <= " +
        bulat(MAKS_LONJONG, 1) + "), cincinnya di dalam blister dan "
        "berwarna foil, obat putih lebih terang >= " + str(BEDA_TERANG) + " dari cincin DAN >= " +
        bulat(TERANG_FOIL, 2) + " x kecerahan foil, obat berwarna beda kroma >= " + str(BEDA_KROMA) +
        ", dan tidak berwarna latar (kantong kosong yang menampakkan meja). Region yang gagal dibelah "
        "dua dengan Otsu di dalam region pada fitur yang paling memisahkan (region splitting, slide 08), "
        "paling dalam " + str(MAKS_TINGKAT) + " tingkat: " + teks_belah + ". Potongan dari tingkat ke-" +
        str(MAKS_TINGKAT) + " sudah sangat kecil dan sering hanya pantulan foil, jadi hanya boleh dipakai "
        "sebagai belahan kapsul di langkah 12 (alasan 'serpihan'). Diterima " + str(len(terima)) + " region (hijau), ditolak: " + teks_tolak + " (merah).",
        g_overlay(c, [(tolak, (255, 70, 70), False), (terima, (60, 255, 100), True)])))

    # ===== LANGKAH 12 : Closing Morfologi (Penggabungan Belahan Kapsul)
    terima, n_gabung, n_lengkap = gabung_kapsul(c, terima, tolak)
    kapsul = [d for d in terima if d.get("kapsul")]
    langkah.append(langkah_baru(
        NAMA_LANGKAH[11], "09 Morfologi (closing) + 05 Warna",
        "Closing menyatukan dua belahan beda warna; region growing ke belahan putih",
        "syarat: satu belahan berwarna (dK >= " + str(WARNA_KAPSUL) + " atau S >= " + bulat(JENUH, 2) +
        "), luas 0.4..2.5x, closing -> 1 region, keterisian >= " + bulat(ISI_KAPSUL, 2) + ", kelonjongan " + bulat(LONJONG_KAPSUL, 1) + " .. 4",
        "Kapsul punya dua belahan dengan warna berbeda (mis. merah | putih) dan di antaranya ada garis "
        "sambungan, sehingga terdeteksi sebagai DUA region. Dua region berdekatan yang salah satunya "
        "berwarna disatukan dengan closing (dilasi lalu erosi, slide 09: 'menggabungkan 2 objek yang salah "
        "menjadi sebuah objek yang benar'); hasilnya dipakai hanya bila berbentuk kapsul. Belahan berwarna "
        "yang diterima sendirian dilengkapi dengan belahan putihnya yang tadi ditolak. Disatukan: " +
        str(n_gabung) + ", dilengkapi: " + str(n_lengkap) + ".",
        g_overlay(c, [(kapsul, (255, 200, 40), True), ([d for d in terima if not d.get("kapsul")], (60, 255, 100), True)])))

    # ===== LANGKAH 13 : Analisis Ukuran (Median) & Deteksi Lubang (Bilangan Euler) (bagian 1: ukuran)
    obat = []
    n_serpihan = 0
    acuan_luas = ukuran_acuan(terima) if terima else 0
    for d in terima:
        if d["luas"] < KECIL_ACUAN * acuan_luas:
            g, dipakai = lengkapi_serpihan(c, d, tolak, acuan_luas)
            if g is not None:
                n_serpihan += 1
                tolak = [tolak[j] for j in range(len(tolak)) if j not in dipakai]
                obat.append(g)
                continue
            d["alasan"] = "kecil"
            tolak.append(d)
        elif d["luas"] > BESAR_ACUAN * acuan_luas and not d.get("kapsul"):
            d["alasan"] = "besar"
            tolak.append(d)
        else:
            obat.append(d)
    n_ukuran = len(terima) - len(obat)
    id_obat = set(id(d) for d in obat)
    # ===== LANGKAH 13 : Analisis Ukuran (Median) & Deteksi Lubang (Bilangan Euler) (bagian 2: benda berlubang)
    # Benda berlubang (lubang gelap tak berwarna di dalam region terang) adalah
    # stopkontak, terminal kabel, kancing, dadu. Bila luas benda berlubang
    # MELEBIHI luas semua obat yang diterima, yang difoto adalah benda itu,
    # bukan blister obat -> sisa obat = 0.
    berlubang = [d for d in tolak if d["alasan"] == "berlubang"]
    luas_lubang = sum(d["luas"] for d in berlubang)
    luas_obat = sum(d["luas"] for d in obat)
    alasan_kosong = ""
    if berlubang and luas_lubang > luas_obat:
        alasan_kosong = ("bukan blister: benda berlubang (stopkontak / kancing / dadu) seluas " +
                         str(luas_lubang) + " px > luas obat " + str(luas_obat) + " px")
        for d in obat:
            d["alasan"] = "di benda berlubang"
            tolak.append(d)
        obat = []
    # ===== LANGKAH 13 (bagian 3: foil). Blister SELALU punya foil aluminium
    # bertekstur (dihitung di langkah 7). Bila area foil < MIN_FOIL, benda di
    # foto berpermukaan halus (plastik stopkontak, saklar) atau berwarna
    # (domino, kemasan cetak) -> bukan blister -> sisa obat = 0.
    if not alasan_kosong and c.foil < MIN_FOIL:
        alasan_kosong = ("bukan blister: area foil bertekstur hanya " + bulat(100.0 * c.foil, 1) +
                         "% potongan (< " + bulat(100 * MIN_FOIL, 0) + "%), permukaannya halus / berwarna")
        for d in obat:
            d["alasan"] = "tanpa foil"
            tolak.append(d)
        obat = []
    langkah.append(langkah_baru(
        NAMA_LANGKAH[12], "09 Representation & Description + 03 Spatial Filtering",
        "Luas acuan = median kelompok luas dominan; obat itu PADAT (bilangan Euler 1, tanpa lubang gelap); "
        "blister punya foil bertekstur",
        "acuan = " + str(acuan_luas) + " px;  ditolak bila A < " + bulat(KECIL_ACUAN, 1) + " x acuan atau A > " +
        bulat(BESAR_ACUAN, 1) + " x acuan;  lubang = piksel Y < " + bulat(GELAP_LUBANG, 1) + " x Y region dan S < " + bulat(JENUH, 2) +
        ";  berlubang bila > " + bulat(MAKS_LUBANG * 100, 0) + "% luas;  foto bukan blister bila "
        "luas berlubang > luas obat  ATAU  area foil < " + bulat(100 * MIN_FOIL, 0) + "%",
        "(1) UKURAN: obat dalam satu foto biasanya sejenis sehingga luasnya mirip. Untuk setiap region "
        "dicari region lain yang luasnya 0.6..1.67 kali; kelompok dengan total luas terbesar dipakai sebagai "
        "acuan (median = " + str(acuan_luas) + " piksel). Serpihan (< " + bulat(KECIL_ACUAN, 1) + "x) lebih dulu "
        "dicoba DILENGKAPI dengan region ditolak yang bersentuhan (gabungan harus lolos semua aturan): " +
        str(n_serpihan) + "; serpihan sisa dan benda terlalu besar (> " + bulat(BESAR_ACUAN, 1) + "x) ditolak: " +
        str(n_ukuran) + " region. (2) LUBANG: tablet dan kapsul adalah benda PADAT (bilangan Euler = 1, tanpa lubang). Lubang stopkontak, "
        "lubang kancing, dan titik dadu adalah bagian GELAP dan TIDAK BERWARNA di dalam region terang. Region "
        "yang lebih dari " + bulat(MAKS_LUBANG * 100, 0) + "% pikselnya berupa lubang seperti itu ditolak "
        "('berlubang') dan tidak dibelah. Region berlubang: " + str(len(berlubang)) + " (luas " +
        str(luas_lubang) + " px), luas obat diterima " + str(luas_obat) + " px. (3) FOIL: blister selalu "
        "punya foil aluminium bertekstur; area foil dari langkah 7 = " + bulat(100.0 * c.foil, 1) +
        "% potongan (minimal " + bulat(100 * MIN_FOIL, 0) + "%). " +
        ("Foto ini " + alasan_kosong + ", sisa obat = 0." if alasan_kosong else "Tidak mengubah hasil."),
        g_overlay(c, [(obat, (60, 255, 100), True),
                      ([d for d in terima if id(d) not in id_obat] + berlubang, (255, 70, 70), False)])))

    # ===== LANGKAH 14 : Chain Code, Convex Hull & Signature (Deskripsi Bentuk)
    for d in obat:
        deskripsi_bentuk(c, d)
    obat.sort(key=lambda d: (int(d["cy"] / max(1.0, 2 * d["b"])), d["cx"]))   # urut baris lalu kolom
    R = [int(v * 0.5) for v in c.R]
    G = [int(v * 0.5) for v in c.G]
    B = [int(v * 0.5) for v in c.B]
    for d in obat:
        for (x, y) in d["titik_batas"]:
            i = y * c.w + x
            R[i], G[i], B[i] = 60, 255, 100
        x, y = d["titik_batas"][0]
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if 0 <= x + dx < c.w and 0 <= y + dy < c.h:
                    i = (y + dy) * c.w + x + dx
                    R[i], G[i], B[i] = 255, 230, 0
    teks = []
    for k, d in enumerate(obat):
        teks.append("#" + str(k + 1) + " " + d["bentuk"] + ": A=" + str(d["luas"]) + ", P=" + bulat(d["keliling"], 0) +
                    ", 4piA/P^2=" + bulat(d["kebundaran"], 2) + ", lonjong=" + bulat(d["lonjong"], 2))
    langkah.append(langkah_baru(
        NAMA_LANGKAH[13], "09 Representation & Description",
        "Chain code 8 arah, keliling, convex hull, signature r(s), kelonjongan, rectangularity",
        "P = #kode genap + sqrt(2) x #kode ganjil;  soliditas = A / A_hull;  sudut = puncak signature "
        "berjarak teratur, sisi lurus;  lonjong >= " + bulat(LONJONG_BULAT, 2) + ": A / (panjang x lebar) >= " +
        bulat(KOTAK_KAPLET, 2) + " -> kaplet",
        "Batas luar setiap obat ditelusuri dengan chain code 8 arah (3 2 1 / 4 x 0 / 5 6 7, slide 09; "
        "titik kuning = titik awal). Dari chain code dihitung keliling P (kode genap = 1 langkah, kode "
        "ganjil = sqrt 2). Untuk NAMA bentuk region dirapikan dengan opening (tonjolan pantulan dibuang), "
        "lalu: (1) gabungan dua belahan beda warna -> kapsul; (2) lekukan simetris >= " +
        bulat(TELUK_HATI * 100, 0) + "% diameter (convexity defect terhadap convex hull) dengan 3 puncak -> hati; "
        "(3) kelonjongan >= " + bulat(LONJONG_BULAT, 2) + ": dua belahan beda kroma -> kapsul, "
        "luas / (panjang x lebar) >= " + bulat(KOTAK_KAPLET, 2) + " -> kaplet (sisi lurus), selain itu oval (elips); "
        "(4) jumlah SUDUT = puncak SIGNATURE (jarak pusat -> batas, Gonzalez) yang berjarak teratur, cukup "
        "tinggi dibanding segi-n beraturan dan sisi di antaranya LURUS (bukan busur): 3 segitiga, 4 persegi "
        "(diagonal tidak sama -> belah ketupat), 5 segi lima, 6 segi enam, selain itu bulat. " +
        ("; ".join(teks) + "." if teks else "Tidak ada obat."),
        g_rgb(c.w, c.h, R, G, B)))

    # ===== LANGKAH 15 : Elips Setara dari Momen Orde 2 (Hasil Akhir)
    per_bentuk = {}
    for d in obat:
        per_bentuk[d["bentuk"]] = per_bentuk.get(d["bentuk"], 0) + 1
    teks_bentuk = ", ".join(k + " " + str(v) for k, v in per_bentuk.items())
    langkah.append(langkah_baru(
        NAMA_LANGKAH[14], "09 Representation & Description",
        "Elips setara dari momen: pusat, sumbu a & b, arah theta",
        "pusat = (rata x, rata y);  a = 2 sqrt(lambda1), b = 2 sqrt(lambda2);  theta = 1/2 atan2(2 mu11, mu20 - mu02)",
        "Setiap obat ditandai ELIPS SETARA dari momen orde 2 region-nya (Gonzalez): pusat = centroid, "
        "setengah sumbu a dan b dari nilai eigen lambda1, lambda2, dan arah sumbu panjang theta. Elips ini "
        "mengikuti bentuk obat (bulat, kaplet, kapsul) dan kemiringannya. SISA OBAT = " + str(len(obat)) +
        (" (" + teks_bentuk + ")." if teks_bentuk else "."),
        {"jenis": "hasil"}))

    hasil_obat = [{"cx": d["cx"], "cy": d["cy"], "r": d["r"], "a": d["a"], "b": d["b"], "sudut": d["sudut"],
                   "bentuk": d["bentuk"], "luas": d["luas"],
                   "keliling": d["keliling"], "kebundaran": d["kebundaran"], "lonjong": d["lonjong"],
                   "x0": d["x0"], "y0": d["y0"], "x1": d["x1"], "y1": d["y1"]} for d in obat]
    hasil_tolak = []
    for d in tolak:
        if d["luas"] >= 0.5 * max(acuan_luas, c.min_luas):
            hasil_tolak.append({"cx": d["cx"], "cy": d["cy"], "alasan": d["alasan"],
                                "r": max(d["x1"] - d["x0"], d["y1"] - d["y0"]) / 2.0 + 2})
    return {"jumlah": len(obat), "obat": hasil_obat, "ditolak": hasil_tolak, "langkah": langkah,
            "foto": g_rgb(c.w, c.h, c.R, c.G, c.B), "kotak": c.kotak, "faktor": c.f,
            "acuan_luas": acuan_luas, "Yf": c.Yf, "alasan_kosong": alasan_kosong,
            "foil": c.foil, "_obat_lengkap": obat, "_tolak_lengkap": tolak}
