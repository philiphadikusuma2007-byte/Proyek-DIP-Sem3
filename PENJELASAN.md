# Deteksi Sisa Obat dalam Blister — Penjelasan Program

Program menghitung **jumlah obat yang masih ada** di dalam kemasan blister dari sebuah foto,
dan menampilkan **setiap langkah pengolahan citra** (gambar + rumus + penjelasan dengan angka
asli dari foto tersebut).

## Aturan yang dipenuhi

| Aturan | Cara dipenuhi |
|---|---|
| Tanpa Machine Learning | Tidak ada model, data latih, klasifikasi terlatih, k-means, jaringan saraf, dll. Semua keputusan berupa **rumus dan aturan** dari materi DIP (threshold, morfologi, deskriptor region). |
| Program utama tanpa library | `deteksi.py` dan folder `dip/` **tidak meng-import apa pun** — bahkan `math` pun tidak. Yang di-import hanya modul buatan sendiri di `dip/`. |
| Library hanya untuk UI & input gambar | `masukan.py` (Pillow: membuka file JPG/PNG), `tampilan.py` (tkinter + matplotlib + Pillow: menampilkan). |
| Rumus manual | Grayscale, HSI, YIQ, histogram, Otsu, konvolusi, median, filter min/maks, morfologi, pelabelan, chain code, momen — semuanya ditulis sendiri. `akar`, `arctan`, `arccos` pun ditulis dengan rumus (deret Taylor). |

Bukti: `grep -nE "^\s*(import|from)\s" deteksi.py dip/*.py` hanya menampilkan `from dip...`.

## Cara menjalankan

```
python main.py                      # jendela GUI
python main.py gambar/foto.jpg      # hasil + daftar langkah di terminal
python uji.py                       # uji semua foto terhadap gambar/jawaban.txt
python uji.py --gambar              # + simpan gambar hasil ke folder hasil_uji/
```

Di GUI: **Pilih Gambar** → **Deteksi** → klik langkah di kiri (atau tombol ← / →). Halaman
"Hasil akhir" menampilkan elips hijau di setiap obat; centang *Tampilkan region yang ditolak*
untuk melihat region yang ditolak beserta alasannya. **Simpan Hasil** menyimpan gambar hasil +
seluruh penjelasan langkah (teks) ke folder `hasil/`.

## Struktur file

| File | Isi |
|---|---|
| `main.py` | Program utama: GUI atau mode terminal. Mengukur waktu proses. |
| `masukan.py` | **Input gambar** (Pillow): membuka file, memutar sesuai EXIF, mengeluarkan bytes R,G,B mentah. |
| `deteksi.py` | **Seluruh pengolahan citra** (tanpa library): tahap A + tahap B, aturan, penjelasan setiap langkah. |
| `dip/dasar.py` | Materi 01/02: matematika dasar tanpa `math`, sampling, cropping. |
| `dip/m02_enhancement.py` | Materi 02: histogram, statistik, LUT stretching/gamma/equalization, threshold, slicing. |
| `dip/m03_spasial.py` | Materi 03: konvolusi 3x3, lowpass rata-rata NxN, std lokal, median 3x3, filter min/maks, Sobel. |
| `dip/m05_warna.py` | Materi 05: grayscale (Y dari YIQ), RGB→HSI, jarak warna Euclid. |
| `dip/m06_restorasi.py` | Materi 06: deteksi salt & pepper, estimasi noise di patch datar. |
| `dip/m08_segmentasi.py` | Materi 08 (+02): Otsu, pelabelan region N4/N8, region growing. |
| `dip/m09_representasi.py` | Materi 09: erosi/dilasi/opening/closing, hole filling, top-hat, chain code, keliling, momen. |
| `tampilan.py` | GUI (hanya tampilan). |
| `uji.py` | Alat uji otomatis terhadap `gambar/jawaban.txt`. |

Satu kanal citra disimpan sebagai list Python 1 dimensi baris demi baris: piksel (x, y) ada di
indeks `y * lebar + x`, tetangga kanan `+1`, tetangga bawah `+lebar` (konsep N4/N8, materi 02).

## Alur pengolahan (15 langkah, SAMA untuk semua foto)

Setiap foto melewati 15 langkah yang sama, dengan urutan yang sama. Langkah pemeriksaan (restorasi,
gabung kapsul, ukuran, benda berlubang) selalu dijalankan; hasil pemeriksaannya ditulis di
deskripsi langkah. Satu-satunya pengecualian: bila di langkah 3 **tidak ada blister**, program
langsung ke langkah Hasil (sisa obat = 0), karena tidak ada yang bisa dihitung.

Nama setiap langkah = nama metodenya (daftar `NAMA_LANGKAH` di `deteksi.py`). Di GUI, setiap
langkah punya kotak **Penjelasan sederhana** (untuk orang awam, `PENJELASAN_AWAM`) dan
**Detail teknis** (rumus + angka hasil di foto itu).

### Tahap A — mencari letak blister (foto utuh, diperkecil)

1. **Sampling (Downsampling Rata-rata)** (01). Setiap blok f×f piksel diwakili rata-rata 4 titik sampel
   `g = [f(a,a)+f(a,b)+f(b,a)+f(b,b)]/4`, yaitu lowpass kecil sebelum sampling agar tidak aliasing.
2. **Konversi Ruang Warna YIQ & Thresholding Otsu** (05 + 02 + 08). Kroma `c1 = I/(Y+20)`, `c2 = Q/(Y+20)`
   (tahan bayangan). Warna latar = median pita tepi foto. T dipilih Otsu dari histogram jarak kroma
   dan jarak RGB ke latar.
3. **Segmentasi ROI: Threshold Warna & Tekstur + Morfologi** (03 + 05 + 09 + 02). Ada dua petunjuk, dan
   keduanya dihitung untuk semua foto:
   - **Warna**: `(jarak kroma > T1) OR (jarak RGB > T2)`, lalu opening 5×5, closing 9×9 dan hole
     filling. Region yang berwarna jenuh (S HSI > 0.3: permen, kain, meja) dibuang.
   - **Tekstur**: `(std lokal 5×5 > T_Otsu) AND (S ≤ 0.3)`, lalu closing, hole filling dan opening.
     Foil berpola titik/kerutan sehingga std lokalnya tinggi. **Pantulan cahaya** di meja mengkilap
     berupa gradasi halus sehingga std lokalnya rendah dan tidak ikut.

   ROI adalah gabungan kedua petunjuk itu. Bila region terbesar < 3% foto (koin, kancing, dadu)
   atau tidak ada region, foto dianggap tidak berisi blister dan sisa obat = 0.
4. **Cropping & Resampling** (01). Kotak ROI × faktor sampling memberi koordinat foto asli.

### Tahap B — menghitung obat (potongan blister)

5. **Restorasi Citra: Median Filter / Lowpass Filter** (06 + 03). Program menghitung persentase piksel impulse dan noise di
   blok datar. Median 3×3 / lowpass 1/32 hanya diterapkan bila melewati batas. (Sudah diuji:
   menerapkan filter ke semua foto menurunkan skor dari 19 menjadi 12 foto benar karena tepi obat kabur.)
6. **Grayscale (Luminance Y) & Histogram** (05 + 02). ROI dihitung ulang di potongan, lalu statistik histogram.
7. **Simpangan Baku Lokal (Analisis Tekstur)** (03 + 08). Foil bertekstur, obat halus. Piksel kasar dipakai sebagai contoh
   foil, untuk mendapat kecerahan `Yf` dan kroma foil.
8. **Top-Hat Transform (Morfologi Graylevel)** (09 + 03). `f − max(min(f))` menunjukkan seberapa terang piksel di atas foil sekitarnya.
9. **Jarak Kroma (Euclidean Distance Warna)** (05). Jarak kroma ke foil, untuk obat kuning/krem/merah.
10. **Thresholding, Operasi Logika & Opening** (02 + 09). `ROI AND halus AND (top-hat > T OR beda kroma > T)`, lalu opening dan
    hole filling.
11. **Connected Component Labeling, Momen & Region Splitting** (02 + 08 + 09). Label N8, lalu tiap region dinilai
    dengan momen, soliditas dan **cincin** di sekelilingnya. Aturannya:
    - bentuk rapi: keterisian elips ≥ 0.82, atau ≥ 0.70 dengan soliditas ≥ 0.93 untuk obat bersudut;
    - obat putih lebih terang dari cincin dan tidak berwarna;
    - obat berwarna beda kroma dari cincin;
    - **bukan obat**: berlubang (stopkontak/kancing), cincinnya warna latar (benda di meja), atau
      lubang gelap.

    Region yang gagal dibelah dengan Otsu (maksimal 3 tingkat).
12. **Closing Morfologi (Penggabungan Belahan Kapsul)** (09 closing + 05). Dua belahan beda warna disatukan bila hasilnya
    berbentuk kapsul (kelonjongan 2.2–4).
13. **Analisis Ukuran (Median) & Deteksi Lubang (Bilangan Euler)** (09):
    - Luas acuan = median kelompok luas dominan. Serpihan dicoba dilengkapi dengan region
      tetangganya; yang tetap < 0.4× atau > 2.2× acuan ditolak.
    - Bila luas benda berlubang > luas obat, yang difoto adalah stopkontak/kancing, sehingga hasilnya 0.
14. **Chain Code, Convex Hull & Signature (Deskripsi Bentuk)** (09). Chain code 8 arah memberi keliling. Convex hull,
    signature r(s) (jumlah sudut), kelengkungan sisi dan kelonjongan memberi nama bentuk: bulat,
    oval, kaplet, kapsul, segitiga, persegi, belah ketupat, segi lima, segi enam, hati.
15. **Elips Setara dari Momen Orde 2 (Hasil Akhir)**. Elips setara dari momen orde 2 (pusat, sumbu a & b, arah θ).

## Teori di luar slide (perluasan yang diizinkan)

| Teknik | Sumber | Alasan | Kenapa bukan ML |
|---|---|---|---|
| Otsu | Gonzalez (Optimum Global Thresholding) | Memilih T otomatis untuk foto terang/gelap yang berbeda | Rumus tertutup dari histogram, tanpa data latih |
| Hole filling | Gonzalez (morfologi) | Huruf timbul di obat & obat di dalam ROI | Flood fill dari tepi |
| Top-hat graylevel | Gonzalez (morfologi graylevel) | "Lebih terang dari foil di sekitarnya" | Erosi/dilasi graylevel = filter min/maks (slide 03) |
| Momen & elips setara | Gonzalez (deskriptor region) | Keterisian, kelonjongan, arah | Rumus statistik koordinat piksel |
| Kroma ternormalisasi I/(Y+20) | Perluasan YIQ (slide 05) | Warna tidak terpengaruh bayangan | Pembagian sederhana |
| Region splitting dengan Otsu | Slide 08 (split & merge) + Otsu | Memisahkan obat yang menempel ke foil terang | Threshold di dalam region |
| Deret Taylor arctan | Matematika | Tidak boleh memakai `math` | Rumus deret |
| DFT / filter frekuensi (materi 04) | — | **Tidak dipakai**: foto uji tidak punya noise periodik, dan DFT Python murni untuk ~300 ribu piksel terlalu lambat | — |

## Hasil uji

Kunci jawaban (`gambar/jawaban.txt`) = jumlah obat yang **terlihat**. Jalankan `python uji.py`.

- **Foto asli berkunci: 19 dari 20 benar** (total selisih 1 butir). Yang salah:
  - WA 3.47.07 (1): hasil 9 dari 10, karena satu obat ada di bayangan kuat.
  - WA 5.32.39: jumlahnya benar, tetapi **kebetulan** (2 pantulan plastik terdeteksi, obat asli terlewat).
- **Foto pantulan cahaya** WA 11.14.53 (1) (meja mengkilap): benar, 1 kapsul. Pantulan di meja dan
  di kantong kosong tidak dihitung.
- **Benda bukan obat** (`python uji_negatif/uji_negatif.py`, 16 foto sintetis: stopkontak, saklar,
  koin, kancing, dadu, keyboard, HP, permen, meja): 16 dari 16 menghasilkan 0.
- **Bentuk obat** (`python uji_bentuk/uji_bentuk.py`, 16 foto sintetis): jumlah benar di 13 dari 16
  foto, dan nama bentuk benar untuk 125 dari 141 obat.

## Keterbatasan & saran pengambilan foto

- Foto **5.32.39** paling sulit: cahaya sangat terang, banyak kantong sobek dengan plastik
  mengkilap — pantulannya terang, halus, dan kompak seperti obat putih.
- Obat yang hanya sedikit terlihat (tertutup sobekan foil > ±60%) atau berada di **bayangan kuat**
  bisa terlewat.
- Ukuran minimal obat 100 piksel pada skala kerja (sisi terpanjang foto ≈ 640 px): blister
  jangan difoto terlalu jauh.
- Saran: foto dari atas, cahaya merata, latar polos yang warnanya beda dari foil (kayu/kain),
  tangan tidak menutupi kantong.

## Parameter penting (`deteksi.py`, bagian PARAMETER)

| Parameter | Nilai | Arti |
|---|---|---|
| `UKURAN_A` / `UKURAN_B` | 400 / 640 | skala tahap A (cari blister) / tahap B (hitung obat) |
| `JENDELA_STD` | 5 | jendela simpangan baku lokal |
| `BEDA_TERANG`, `TERANG_FOIL` | 15, 1.14 | syarat obat putih |
| `BEDA_KROMA` | 10 | syarat obat berwarna |
| `MIN_ISI`, `MAKS_LONJONG` | 0.82, 5.0 | syarat bentuk |
| `KECIL_ACUAN`, `BESAR_ACUAN` | 0.4, 2.2 | konsistensi ukuran |
| `MIN_LUAS` | 100 | luas minimal satu obat (piksel skala kerja) |
