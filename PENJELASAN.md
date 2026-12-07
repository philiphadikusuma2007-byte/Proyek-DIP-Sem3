# Deteksi Sisa Obat dalam Blister — Penjelasan Program

Program menghitung **jumlah obat yang masih ada** di dalam kemasan blister dari sebuah foto,
lalu menampilkan **setiap langkah pengolahan citra** (gambar + rumus + penjelasan dengan angka
asli dari foto tersebut).

Dokumen ini untuk **teman satu kelompok** (cara pakai, cara kerja, hasil uji) dan untuk
**Claude / AI asisten** yang melanjutkan pengembangan (aturan, alat uji, hal yang sudah dicoba).
Terakhir diperbarui: **7 Desember 2026**.

---

## 1. Aturan proyek

| Aturan | Cara dipenuhi |
|---|---|
| **Tanpa Machine Learning** | Tidak ada model, data latih, klasifikasi terlatih, k-means, jaringan saraf, dll. Semua keputusan berupa **rumus dan aturan** dari materi DIP (threshold, morfologi, deskriptor region). Angka batas dipilih dari **pengukuran** di foto uji lalu ditulis tetap di kode, bukan "dipelajari" program. |
| **Program utama tanpa library pengolahan citra / array** | `deteksi.py` dan folder `dip/` hanya meng-import modul buatan sendiri di `dip/`. **`numpy`, `opencv`, `scipy`, `skimage`, dll. TIDAK boleh.** |
| **`math` boleh** (aturan baru) | Hanya dipakai di `dip/dasar.py` untuk `sqrt`, `atan2`, `acos`, `cos`, `pi`. Modul lain memakai fungsi pembungkusnya (`akar`, `arctan2`, `arccos`, `kosinus`, `PI`). |
| **Library hanya untuk UI & input gambar** | `masukan.py` (Pillow: membuka file gambar), `tampilan.py` (tkinter + matplotlib + Pillow: menampilkan). |
| **Rumus ditulis sendiri** | Grayscale, HSI, YIQ, histogram, Otsu, konvolusi, median, filter min/maks, morfologi, pelabelan, chain code, momen, convex hull, signature. |

Cara memeriksa: `grep -nE "^\s*(import|from)\s" deteksi.py dip/*.py` hanya menampilkan
`from dip...` dan satu `import math` di `dip/dasar.py`.

Script `uji_bentuk/buat_bentuk.py` dan `uji_negatif/buat_negatif.py` memakai numpy, tetapi
script itu **hanya membuat foto sintetis untuk pengujian**, bukan bagian dari program.

---

## 2. Cara menjalankan

```
python main.py                         # jendela GUI
python main.py gambar/foto.jpg         # hasil + daftar langkah di terminal
python uji.py                          # uji foto asli terhadap gambar/jawaban.txt
python uji.py --gambar                 # + simpan gambar hasil ke folder hasil_uji/
python uji_negatif/uji_negatif.py      # 16 foto benda BUKAN obat (harus 0)
python uji_bentuk/uji_bentuk.py        # 16 foto sintetis berbagai bentuk obat
```

Di GUI: **Pilih Gambar** → **Deteksi** → klik langkah di kiri (atau tombol ← / →). Halaman
"Hasil akhir" menampilkan elips hijau di setiap obat. Centang *Tampilkan region yang ditolak*
untuk melihat region yang ditolak beserta alasannya. **Simpan Hasil** menyimpan gambar hasil dan
seluruh penjelasan langkah (teks) ke folder `hasil/`.

---

## 3. Struktur file

| File / folder | Isi |
|---|---|
| `main.py` | Program utama: GUI atau mode terminal. Mengukur waktu proses. |
| `masukan.py` | **Input gambar** (Pillow): membuka file, memutar sesuai EXIF, mengeluarkan bytes R,G,B mentah. |
| `deteksi.py` | **Seluruh pengolahan citra**: tahap A + tahap B, aturan, penjelasan setiap langkah. |
| `dip/dasar.py` | Materi 01/02: fungsi matematika (pembungkus `math`), median, sampling, cropping. |
| `dip/m02_enhancement.py` | Materi 02: histogram, statistik, LUT stretching/gamma/equalization, threshold, slicing. |
| `dip/m03_spasial.py` | Materi 03: konvolusi 3x3, lowpass rata-rata NxN, std lokal, median 3x3, filter min/maks, Sobel. |
| `dip/m05_warna.py` | Materi 05: grayscale (Y dari YIQ), RGB→HSI, jarak warna Euclid. |
| `dip/m06_restorasi.py` | Materi 06: deteksi salt & pepper, estimasi noise di patch datar. |
| `dip/m08_segmentasi.py` | Materi 08 (+02): Otsu, pelabelan region N4/N8, region growing. |
| `dip/m09_representasi.py` | Materi 09: erosi/dilasi/opening/closing, hole filling, top-hat, chain code, keliling, momen, convex hull, signature. |
| `tampilan.py` | GUI (hanya tampilan). |
| `uji.py` | Uji otomatis foto asli terhadap `gambar/jawaban.txt`. |
| `gambar/` | Foto uji asli + `jawaban.txt` (kunci jawaban). |
| `gambar/di_luar_cakupan/` | Gambar yang **sengaja tidak diuji** (lihat bagian 5). |
| `uji_negatif/` | Foto sintetis benda bukan obat + script uji. |
| `uji_bentuk/` | Foto sintetis 10 bentuk obat + `kunci.txt` + script uji. |
| `penjelasan_pdf/` | **Materi belajar** `Penjelasan_Program_Deteksi_Sisa_Obat.pdf` untuk pemula: 15 langkah dengan gambar sebelum/sesudah, rumus, angka asli, potongan kode, kamus teknik, bitplane slicing. Bukan bagian program; dibuat ulang dengan `python penjelasan_pdf/buat_pdf.py` (butuh Pillow, matplotlib, pypdf, dan Edge/Chrome). Teks ada di `naskah/*.html`; kode di PDF diambil otomatis dari file program, jadi jalankan ulang setelah kode berubah. |

Satu kanal citra disimpan sebagai list Python 1 dimensi, baris demi baris: piksel (x, y) ada di
indeks `y * lebar + x`, tetangga kanan `+1`, tetangga bawah `+lebar` (konsep N4/N8, materi 02).

---

## 4. Kunci jawaban (`gambar/jawaban.txt`)

**"Kunci" = jumlah obat yang benar, dihitung manual oleh manusia** untuk setiap foto uji.
`uji.py` menjalankan program di setiap foto lalu membandingkan hasilnya dengan angka kunci.

Format satu baris per foto (baris yang diawali `#` adalah komentar):

```
nama_file|jumlah_obat_yang_terlihat
IMG_20261109_080312.jpg|6
DataSalah.jpg|0
```

- Hitung obat yang **terlihat**. Obat yang tertutup jari tidak dihitung.
- Foto benda **bukan blister** (stopkontak, domino, dll.) kuncinya `0`.
- **Setiap foto baru di `gambar/` WAJIB diberi kunci.** Foto tanpa kunci tetap diproses
  `uji.py` tetapi selalu dihitung SALAH, jadi skor terlihat lebih rendah dari aslinya.
- `uji.py` hanya membaca `.jpg`, `.jpeg`, `.png` langsung di folder `gambar/` (tidak masuk subfolder).

### Cara menambah foto uji

1. Salin foto ke `gambar/`.
2. Hitung obatnya sendiri, lalu tambahkan baris `nama_file|jumlah` di `jawaban.txt`.
3. Jalankan ketiga uji (bagian 2). Kalau ada perubahan program, **ketiganya tidak boleh turun**.

---

## 5. Foto yang perlu diketahui

| Foto | Catatan |
|---|---|
| `Coba2.jpeg` | **Duplikat persis** (MD5 sama) dari `WhatsApp Image 2026-11-09 at 11.14.53 PM (1).jpeg`. |
| `CobaNew.jpeg` | 1 kapsul merah-putih. Potongan merah di kantong lain adalah sobekan kertas/foil, bukan obat. |
| `DataSalah.jpg` | Domino (bulatan merah). Bukan blister, jadi kuncinya 0. |
| `Gagal1.jpg`, `gagal2.png` | Stopkontak. Bukan blister, jadi kuncinya 0. |
| `gambar/di_luar_cakupan/diapet_*.{jpg,webp}` | Gambar **katalog/iklan** DIAPET (ilustrasi kemasan, alas kertas cetak berwarna, bukan foto blister asli). Atas keputusan kelompok, **tidak diuji**. Program saat ini menghasilkan 3 (gambar 4 kapsul) dan 0 (gambar 10 kapsul). |

---

## 6. Alur pengolahan (15 langkah, SAMA untuk semua foto)

Setiap foto melewati 15 langkah yang sama dengan urutan yang sama. Langkah pemeriksaan
(restorasi, gabung kapsul, ukuran, benda berlubang, area foil) selalu dijalankan, dan hasil
pemeriksaannya ditulis di deskripsi langkah. Satu-satunya pengecualian: bila di langkah 3
**tidak ada blister**, program langsung ke langkah 15 (sisa obat = 0).

Nama setiap langkah = nama metodenya (daftar `NAMA_LANGKAH` di `deteksi.py`). Di GUI, setiap
langkah punya kotak **Penjelasan sederhana** (untuk orang awam, `PENJELASAN_AWAM`) dan
**Detail teknis** (rumus + angka hasil di foto itu). Angka dalam kurung = nomor materi dosen.

### Tahap A — mencari letak blister (foto utuh, diperkecil ke 400 px)

1. **Sampling (Downsampling Rata-rata)** (01). Setiap blok f×f piksel diwakili rata-rata 4 titik
   sampel `g = [f(a,a)+f(a,b)+f(b,a)+f(b,b)]/4`, yaitu lowpass kecil sebelum sampling agar tidak aliasing.
2. **Konversi Ruang Warna YIQ & Thresholding Otsu** (05 + 02 + 08). Kroma `c1 = I/(Y+20)`,
   `c2 = Q/(Y+20)` (tahan bayangan). Warna latar = median pita tepi foto. T dipilih Otsu dari
   histogram jarak kroma dan jarak RGB ke latar.
3. **Segmentasi ROI: Threshold Warna & Tekstur + Morfologi** (03 + 05 + 09 + 02). Ada dua
   petunjuk, dan keduanya dihitung untuk semua foto:
   - **Warna**: `(jarak kroma > T1) OR (jarak RGB > T2)`, lalu opening 5×5, closing 9×9 dan hole
     filling. Region yang berwarna jenuh (S HSI > 0.3: permen, kain, meja) dibuang.
   - **Tekstur**: `(std lokal 5×5 > T_Otsu) AND (S ≤ 0.3)`, lalu closing, hole filling dan opening.
     Foil berpola titik/kerutan sehingga std lokalnya tinggi. **Pantulan cahaya** di meja mengkilap
     berupa gradasi halus sehingga std lokalnya rendah dan tidak ikut.

   ROI = gabungan kedua petunjuk. Bila region terbesar < 3% foto (koin, kancing, dadu) atau tidak
   ada region, foto dianggap tidak berisi blister dan sisa obat = 0.
4. **Cropping & Resampling** (01). Kotak ROI × faktor sampling = koordinat di foto asli.

### Tahap B — menghitung obat (potongan blister, skala kerja 640 px)

5. **Restorasi Citra: Median Filter / Lowpass Filter** (06 + 03). Program mengukur persentase
   piksel impulse dan noise di blok datar. Median 3×3 / lowpass 1/32 **hanya** diterapkan bila
   melewati batas (menerapkan filter ke semua foto membuat tepi obat kabur dan skor turun).
6. **Grayscale (Luminance Y) & Histogram** (05 + 02). ROI dihitung ulang di potongan, lalu statistik histogram.
7. **Simpangan Baku Lokal (Analisis Tekstur)** (03 + 08 + 09). `std = sqrt(mean5x5(f²) − mean5x5(f)²)`
   dari dua lowpass rata-rata. Foil bertekstur, obat halus. Piksel kasar (Otsu) dipakai sebagai
   **contoh foil** → kecerahan `Yf` dan kroma foil. **Baru:** dihitung juga **AREA FOIL** =
   `opening9x9[ std/(mean+10) > 0.03 AND S ≤ 0.3 ]` sebagai persentase potongan (dipakai di langkah 13).
8. **Top-Hat Transform (Morfologi Graylevel)** (09 + 03). `f − max(min(f))` = seberapa terang piksel
   di atas foil sekitarnya.
9. **Jarak Kroma (Euclidean Distance Warna)** (05). Jarak kroma ke foil, untuk obat kuning/krem/merah.
10. **Thresholding, Operasi Logika & Opening** (02 + 09). `ROI AND halus AND (top-hat > T OR beda kroma > T)`,
    lalu opening dan hole filling.
11. **Connected Component Labeling, Momen & Region Splitting** (02 + 08 + 09). Label N8, lalu tiap
    region dinilai dengan momen, soliditas dan **cincin** pembanding di sekelilingnya
    (`dilasi(A,13) − dilasi(A,3)`):
    - bentuk rapi: keterisian elips ≥ 0.82, atau ≥ 0.70 dengan soliditas ≥ 0.93 untuk obat bersudut;
    - obat putih lebih terang ≥ 15 dari cincin dan ≥ 1.14 × Yf, tidak berwarna;
    - obat berwarna: beda kroma ≥ 10 dari cincin;
    - **bukan obat**: berlubang (stopkontak/kancing), cincinnya warna latar (benda di meja), dll.
    - **Baru:** piksel cincin yang warnanya = **warna latar** (meja yang terlihat lewat kantong
      sobek / pinggir blister) **tidak dipakai** sebagai pembanding terang/warna.

    Region yang gagal dibelah dengan Otsu di dalam region (split, slide 08), paling dalam 3 tingkat.
    **Baru:** potongan dari tingkat ke-3 diberi alasan `serpihan`; ia hanya boleh dipakai sebagai
    belahan kapsul di langkah 12, tidak boleh dihitung sendirian.
12. **Closing Morfologi (Penggabungan Belahan Kapsul)** (09 closing + 05). Dua belahan beda warna
    disatukan bila hasilnya berbentuk kapsul (kelonjongan 2.2–4).
13. **Analisis Ukuran (Median) & Deteksi Lubang (Bilangan Euler)** (09 + 03):
    1. Luas acuan = median kelompok luas dominan. Serpihan dicoba dilengkapi dengan region
       tetangganya; yang tetap < 0.4× atau > 2.2× acuan ditolak.
    2. Bila luas benda berlubang > luas obat, yang difoto adalah stopkontak/kancing, jadi hasilnya 0.
    3. **Baru:** bila **area foil < 10%** potongan, yang difoto bukan blister (permukaannya halus /
       berwarna), jadi hasilnya 0 (alasan region: `tanpa foil`).
14. **Chain Code, Convex Hull & Signature (Deskripsi Bentuk)** (09). Chain code 8 arah memberi
    keliling. Convex hull, signature r(s) (jumlah sudut), kelengkungan sisi dan kelonjongan
    memberi nama bentuk: bulat, oval, kaplet, kapsul, segitiga, persegi, belah ketupat, segi lima,
    segi enam, hati.
15. **Elips Setara dari Momen Orde 2 (Hasil Akhir)**. Pusat, sumbu a & b, arah θ dari momen orde 2.

### Alasan penolakan region (label merah di GUI)

| Alasan | Arti |
|---|---|
| `kecil`, `besar` | luas terlalu kecil / terlalu besar (langkah 11 / 13) |
| `bentuk` | keterisian / soliditas / kelonjongan tidak seperti obat |
| `kontras` | tidak cukup lebih terang / berwarna dibanding cincinnya |
| `luar` | cincinnya tidak di dalam blister atau warnanya tidak seperti foil |
| `latar`, `di latar` | region / cincinnya berwarna latar (benda di meja, jari) |
| `gelap` | abu-abu/hitam jauh lebih gelap dari sekitarnya (lubang, kantong kosong) |
| `tepi gelap` | benda terang di atas latar hitam (tuts keyboard, layar HP) |
| `berlubang`, `di benda berlubang` | ada lubang gelap (stopkontak, kancing, dadu) |
| `serpihan` | potongan dari split tingkat terdalam, tidak menjadi belahan kapsul |
| `tanpa foil` | foto bukan blister (area foil < 10%) |

---

## 7. Hubungan dengan materi dosen (`D:\DIP`)

| Materi (file) | Konsep yang dipakai | Di langkah |
|---|---|---|
| `01 - Introduction to DIP I.pptx` | sampling, kuantisasi, cropping | 1, 4 |
| `02 - Introduction to DIP II.pptx`, `02_IMAGE_ENHANCEMENT.PPT` | N4/N8, konektivitas, histogram, threshold, operasi logika | 2, 6, 10, 11 |
| `03-Spatial Filtering.ppt` | lowpass rata-rata, median, filter min/maks, std lokal dari dua lowpass | 3, 5, 7, 8 |
| `05_COLOR_IMAGE_PROCESSING.PPT` | YIQ (grayscale Y, kroma I/Q), HSI (saturasi S), jarak warna Euclid | 2, 3, 6, 9, 12 |
| `06_IMAGE_RESTORATION.PPT` | model noise salt & pepper / gaussian, median filter | 5 |
| `08_IMAGE_SEGMENTATION.PPT` | thresholding, region growing, **split & merge**, labeling | 2, 3, 10, 11 |
| `09_REPRESENTATION_IMAGE.PPT` | chain code, keliling, convex hull, signature, momen, erosi/dilasi/opening/closing, batas `A − erosi(A)`, bilangan Euler | 3, 7, 8, 11–15 |
| `visualisasi_morfologi_interaktif_v2.html` | dilasi, erosi, opening (buang bagian sempit), closing (gabung objek berdekatan) | 3, 7, 10, 12 |
| `04_FREQUENCY_DOMAIN.PPT` | **tidak dipakai**: foto uji tidak punya noise periodik, dan DFT Python murni untuk ~300 ribu piksel terlalu lambat | — |
| `07_IMAGE_COMPRESSION.PPT` | tidak relevan untuk menghitung obat | — |

### Teori di luar slide (perluasan dari buku Gonzalez)

| Teknik | Alasan | Kenapa bukan ML |
|---|---|---|
| Otsu (optimum global thresholding) | Memilih T otomatis untuk foto terang/gelap yang berbeda | Rumus tertutup dari histogram, tanpa data latih |
| Hole filling | Huruf timbul di obat, obat di dalam ROI | Flood fill dari tepi |
| Top-hat graylevel | "Lebih terang dari foil di sekitarnya" | Erosi/dilasi graylevel = filter min/maks (slide 03) |
| Momen & elips setara | Keterisian, kelonjongan, arah | Rumus statistik koordinat piksel |
| Kroma ternormalisasi I/(Y+20) | Warna tidak terpengaruh bayangan (perluasan YIQ slide 05) | Pembagian sederhana |
| Koefisien variasi lokal std/(mean+10) | Tekstur foil terukur adil di foto gelap maupun terang | Pembagian dua hasil lowpass |
| Region splitting dengan Otsu | Memisahkan obat yang menempel ke foil terang (split, slide 08) | Threshold di dalam region |

---

## 8. Perubahan Desember 2026 (dan buktinya)

Tujuan: foto baru (stopkontak, domino) yang tadinya salah menjadi benar, **tanpa merusak** foto
yang sudah benar. Setiap aturan baru dipilih dari **pengukuran** di semua foto uji.

### 8.1 Area foil → menolak stopkontak & domino asli (langkah 7 + 13)

Masalah: `Gagal1.jpg` (hasil 4), `gagal2.png` (hasil 1), `DataSalah.jpg` (hasil 2). Lubang
stopkontak, sekrup, dan bulatan domino lolos sebagai "obat".

Ide: **blister selalu punya foil aluminium bertekstur**. Plastik stopkontak/saklar halus, domino
berwarna. Tekstur relatif `std/(mean+10)` dipakai, bukan std biasa, supaya foil di foto gelap
(mis. 3.36.48, Yf = 48) tetap terukur. Opening 9×9 membuang garis tepi benda yang tipis.

Hasil pengukuran area foil (persentase potongan):

| Kelompok | Nilai |
|---|---|
| Benda bukan blister (foto asli + sintetis yang sampai tahap B) | 0.0% – **4.3%** (saklar 0.0, domino 0.3, gagal2 1.9, stopkontak 2.0–4.3, Gagal1 4.0) |
| Foto blister asli | **21.4%** – 94% (terendah: 3.47.07 (1) karena separuh tertutup jari) |
| Foto sintetis bentuk obat | ≥ 42% |

Batas `MIN_FOIL = 10%` ada di tengah, dengan jarak aman ±2× ke kedua sisi.

Catatan: `neg09_hp`, `neg10_keyboard`, `neg12_kertas_berlubang` punya area "foil" tinggi
(28–56%), tetapi sudah ditolak oleh aturan lain (benda berlubang / tidak ada obat yang lolos).

### 8.2 Kedalaman split: potongan tingkat ke-3 = `serpihan` (langkah 11)

Masalah: foto sintetis 06 (hasil 11 dari 9) dan 07 (10 dari 9). Semua kelebihan berasal dari
potongan yang baru lolos setelah region dibelah **3 kali**: pantulan foil yang kecil.

Kenapa tidak langsung `MAKS_TINGKAT = 2`? Sudah dicoba: foto 5.32.38 menjadi 4 dari 5, karena
belahan kapsul merah-putih menempel pada region foil besar dan baru terpisah setelah dibelah 3 kali.
Jadi potongan tingkat 3 **tetap dibuat**, tetapi hanya boleh dipakai sebagai pasangan belahan kapsul
(langkah 12).

### 8.3 Cincin pembanding tanpa piksel latar (langkah 11)

Masalah: foto sintetis 05 (hasil 9 dari 8). Sebuah pantulan foil dibandingkan dengan cincin yang
14% pikselnya berisi **meja gelap**, sehingga tampak cukup "lebih terang dari sekitarnya" (dY tepat
di atas 15). Sekarang piksel cincin yang warnanya = warna latar (jarak kroma ≤ Tk DAN jarak RGB ≤ Tr
dari langkah 2) tidak dipakai sebagai pembanding. dY region itu menjadi 13.4 (< 15) sehingga ditolak
`kontras`. Bila sisa cincin terlalu sedikit (≤ 10 piksel), dipakai cincin lama.

### 8.4 `math` diizinkan

`dip/dasar.py`: `akar` = `math.sqrt`, `arctan2` = `math.atan2` (sebelumnya deret Taylor),
`arccos` = `math.acos` (dengan jepit ke [−1, 1]), `kosinus` = `math.cos`, `PI` = `math.pi`.
Hasil uji tidak berubah karena perubahan ini.

---

## 9. Percobaan yang DITOLAK (untuk Claude: jangan diulang tanpa data baru)

Semua ide di bawah sudah **diukur** di semua foto uji dan **tidak** bisa memisahkan obat dari
bukan-obat, atau menimbulkan kesalahan baru:

| Ide | Hasil pengukuran |
|---|---|
| Isi lubang region ("cincin", benda berbentuk cincin) | Nilai untuk pantulan foil ≈ 0, sama dengan obat. Tidak memisahkan. |
| Soliditas / rasio keliling (chain code vs elips Ramanujan) | Rentang obat asli dan pantulan saling tumpang tindih. |
| Persentase cincin bertekstur | Tumpang tindih. |
| Ketebalan D8 / sumbu pendek b | Tumpang tindih. |
| Tekstur absolut (std biasa) untuk area foil | Gagal di foto gelap 3.36.48 → diganti tekstur relatif. |
| Ketajaman tepi Sobel ≤ 4·dY ("tepi loncatan ideal") | Menolak pantulan di foto 05, tetapi juga menolak obat asli di 3.47.20 (rasio 6.3). Dihapus, diganti 8.3. |
| `MAKS_TINGKAT = 2` tanpa pengecualian | Merusak 5.32.38 (belahan kapsul tingkat 3 hilang). Diganti aturan `serpihan`. |
| Koreksi pencahayaan lokal (Y × Yf / Yf_lokal) | 3.47.07 (1) tetap salah, dan 8 foto lain jadi salah. |
| Batas top-hat lokal (0.85 × Yf_lokal), jendela kecil maupun besar | Tetap gagal di 3.47.07 (1) (rasio foil lokal di obat itu 0.89, tidak terdeteksi sebagai bayangan), dan 3–6 foto lain jadi salah. |

---

## 10. Hasil uji (7 Desember 2026)

| Uji | Hasil |
|---|---|
| Foto asli berkunci (`python uji.py`) | **24 dari 25 benar**, total selisih 1 butir, ±1.4 detik/foto |
| Benda bukan obat, sintetis (`uji_negatif`) | **16 dari 16** menghasilkan 0 |
| Bentuk obat, sintetis (`uji_bentuk`) | jumlah benar di **16 dari 16** foto, nama bentuk benar **124 dari 137** obat |

Sebelum perubahan Desember: foto asli 21/25 (domino & 2 stopkontak salah), bentuk 13/16.

Yang masih salah / perlu diketahui:

- **WA 3.47.07 (1)**: hasil 9 dari 10. Satu obat di kanan bawah ada di **bayangan tangan yang
  kuat**. Kecerahannya (±155) di bawah foil rata-rata (Yf = 171), sehingga tidak lolos top-hat
  maupun aturan obat putih. Koreksi pencahayaan sudah dicoba (bagian 9) dan merusak foto lain.
- **WA 5.32.39**: jumlahnya benar (2), tetapi **kebetulan**. Yang ditandai hijau adalah 2 pantulan
  foil di dekat jari, sedangkan 2 kapsul asli terlewat. Kapsul merah-putih menyatu dengan tepi foil
  menjadi satu region yang ditolak `bentuk`, dan kapsul krem di kantong yang penuh pantulan plastik
  tidak menjadi kandidat. Perlu perbaikan split/kandidat yang lebih besar.
- **CobaNew.jpeg**: benar (1), tetapi yang ditandai hanya belahan **putih** kapsul. Belahan merah
  ditolak `luar`, jadi penggabungan kapsul (langkah 12) tidak terjadi.

---

## 11. Keterbatasan & saran pengambilan foto

- Obat yang hanya sedikit terlihat (tertutup sobekan foil > ±60%) atau berada di **bayangan kuat**
  bisa terlewat.
- Kantong sobek dengan **plastik mengkilap** (5.32.39) bisa menghasilkan pantulan yang terang,
  halus, dan kompak seperti obat putih.
- Ukuran minimal obat 100 piksel pada skala kerja (sisi terpanjang foto ≈ 640 px): blister jangan
  difoto terlalu jauh.
- Gambar katalog/iklan (alas kertas cetak, bukan foil) di luar cakupan program.
- Saran: foto dari atas, cahaya merata, latar polos yang warnanya beda dari foil (kayu/kain),
  tangan tidak menutupi kantong dan tidak membuat bayangan.

---

## 12. Parameter penting (`deteksi.py`, bagian PARAMETER)

| Parameter | Nilai | Arti |
|---|---|---|
| `UKURAN_A` / `UKURAN_B` | 400 / 640 | skala tahap A (cari blister) / tahap B (hitung obat) |
| `JENDELA_STD` | 5 | jendela simpangan baku lokal |
| `MAKS_S_BLISTER` | 0.3 | foil / plastik tidak berwarna: S ≤ 0.3 |
| `TEKSTUR_RELATIF` | 0.03 | piksel foil: std / (mean + 10) > 0.03 |
| `SE_FOIL` | 9 | opening 9×9 untuk area foil |
| `MIN_FOIL` | 0.10 | area foil minimal (bila kurang → bukan blister) |
| `BEDA_TERANG`, `TERANG_FOIL` | 15, 1.14 | syarat obat putih |
| `BEDA_KROMA` | 10 | syarat obat berwarna |
| `MIN_ISI`, `MAKS_LONJONG` | 0.82, 5.0 | syarat bentuk |
| `LEBAR_CINCIN` | 6 | lebar cincin pembanding (px) |
| `MAKS_TINGKAT` | 3 | kedalaman region splitting (tingkat terdalam = `serpihan`) |
| `KECIL_ACUAN`, `BESAR_ACUAN` | 0.4, 2.2 | konsistensi ukuran |
| `MIN_LUAS` | 100 | luas minimal satu obat (piksel skala kerja) |

---

## 13. Catatan untuk Claude / pengembang berikutnya

- **Bahasa**: kode, komentar, penjelasan langkah, dan dokumen memakai Bahasa Indonesia.
- **Batasan keras**: tanpa ML. Di `deteksi.py` + `dip/` hanya boleh `math` (lewat `dip/dasar.py`).
  numpy **belum** diizinkan. Library lain hanya di `masukan.py` / `tampilan.py`.
- **Wajib setelah mengubah program**: jalankan `uji.py`, `uji_negatif/uji_negatif.py`, dan
  `uji_bentuk/uji_bentuk.py`. Perubahan diterima hanya bila **tidak ada** foto yang tadinya benar
  menjadi salah. Lihat juga gambar hasilnya (`uji.py --gambar`): jumlah yang benar bisa saja
  kebetulan (contoh 5.32.39).
- **Struktur langkah**: GUI membaca `hasil["langkah"]`, berisi 15 dict dari `langkah_baru(...)`
  dengan kunci `nomor`, `judul`, `awam`, `materi`, dll. Jangan mengubah jumlah atau urutan langkah
  tanpa memperbarui `NAMA_LANGKAH` dan `PENJELASAN_AWAM`.
- **Menambah aturan**: taruh angka di bagian PARAMETER dengan komentar alasannya, tulis
  penjelasannya di teks langkah yang bersangkutan (detail teknis + `PENJELASAN_AWAM`), lalu tambahkan
  ke bagian 8 dokumen ini beserta angka pengukurannya.
- **Sebelum mencoba ide baru**, baca bagian 9 (percobaan yang ditolak).
- Hasil `analisis_data()` juga mengembalikan `"foil"` (area foil 0..1) dan `"Yf"` untuk diagnosis.
