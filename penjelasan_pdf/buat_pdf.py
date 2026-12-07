# =============================================================================
# penjelasan_pdf/buat_pdf.py  -  MEMBUAT PDF PENJELASAN PROGRAM
#
#   python penjelasan_pdf/buat_pdf.py               (gambar dibuat ulang)
#   python penjelasan_pdf/buat_pdf.py --tanpa-gambar (pakai gambar yang ada)
#
# Alur:
#   1. siapkan_gambar.py menjalankan program deteksi pada foto contoh dan
#      menyimpan semua gambar + angka (angka.json)
#   2. naskah/*.html (teks penjelasan) digabung, lalu tanda [[...]] diisi:
#        [[n:KUNCI]]                 angka dari angka.json
#        [[h:KUNCI]]                 tabel HTML dari angka.json
#        [[gambar:FILE|keterangan|lebar%]]
#        [[fungsi:modul.nama]]       kode fungsi diambil LANGSUNG dari file
#        [[potong:FILE|POLA|n]]      n baris kode mulai dari baris berisi POLA
#        [[daftar_isi]]
#   3. HTML dicetak menjadi PDF dengan Microsoft Edge / Chrome (headless)
#   4. (bila pypdf ada) nomor halaman daftar isi diisi, lalu dicetak ulang
#
# Library di sini hanya untuk MEMBUAT DOKUMEN, bukan bagian program deteksi.
# =============================================================================
import html
import importlib
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = os.path.dirname(os.path.abspath(__file__))
PROYEK = os.path.dirname(ROOT)
sys.path.insert(0, PROYEK)
sys.path.insert(0, ROOT)

NAMA_PDF = "Penjelasan_Program_Deteksi_Sisa_Obat.pdf"
BROWSER = [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
           r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
           r"C:\Program Files\Google\Chrome\Application\chrome.exe",
           r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"]

KATA_KUNCI = set("def return if elif else for while in not and or is None True False import from as class "
                 "pass break continue lambda with try except global".split())
BAWAAN = set("len range min max sum sorted int float abs list set zip enumerate any all print str round "
             "bytes bytearray dict tuple".split())
POLA_KODE = re.compile(r'(#.*)|("(?:[^"\\]|\\.)*"|\'(?:[^\'\\]|\\.)*\')|(\b\d+(?:\.\d+)?(?:e-?\d+)?\b)|'
                       r'([A-Za-z_][A-Za-z_0-9]*)')


# ------------------------------ kode program --------------------------------
def warnai_baris(baris):
    out = []
    pos = 0
    for m in POLA_KODE.finditer(baris):
        out.append(html.escape(baris[pos:m.start()]))
        teks = html.escape(m.group(0))
        if m.group(1):
            out.append('<span class="cm">' + teks + '</span>')
        elif m.group(2):
            out.append('<span class="st">' + teks + '</span>')
        elif m.group(3):
            out.append('<span class="nu">' + teks + '</span>')
        else:
            kata = m.group(4)
            if kata in KATA_KUNCI:
                out.append('<span class="kw">' + teks + '</span>')
            elif kata in BAWAAN:
                out.append('<span class="bi">' + teks + '</span>')
            elif baris[m.end():m.end() + 1] == "(" and baris[max(0, m.start() - 4):m.start()] == "def ":
                out.append('<span class="fn">' + teks + '</span>')
            else:
                out.append(teks)
        pos = m.end()
    out.append(html.escape(baris[pos:]))
    return "".join(out)


def blok_kode(file_rel, mulai, baris, judul=None):
    akhir = mulai + len(baris) - 1
    isi = "\n".join('<span class="ln">%4d</span> %s' % (mulai + k, warnai_baris(b.rstrip("\n")))
                    for k, b in enumerate(baris))
    kelas = "kode panjang" if len(baris) > 42 else "kode"
    kepala = "%s &nbsp;&middot;&nbsp; baris %d&ndash;%d" % (html.escape(file_rel), mulai, akhir)
    if judul:
        kepala = html.escape(judul) + " &nbsp;&middot;&nbsp; " + kepala
    return '<div class="%s"><div class="kode-judul">%s</div><pre>%s</pre></div>' % (kelas, kepala, isi)


def kode_fungsi(nama_lengkap):
    modul, nama = nama_lengkap.rsplit(".", 1)
    obj = getattr(importlib.import_module(modul), nama)
    baris, mulai = inspect.getsourcelines(obj)
    file_rel = os.path.relpath(inspect.getsourcefile(obj), PROYEK).replace("\\", "/")
    return blok_kode(file_rel, mulai, baris, "fungsi " + nama + "()")


def kode_potong(arg):
    file_rel, pola, n = arg.split("|")
    with open(os.path.join(PROYEK, file_rel), encoding="utf-8") as f:
        semua = f.read().splitlines()
    for k, b in enumerate(semua):
        if pola in b:
            return blok_kode(file_rel, k + 1, semua[k:k + int(n)])
    raise ValueError("pola tidak ditemukan: " + arg)


# ------------------------------ isi naskah ----------------------------------
class Pengisi:
    def __init__(self, N, H):
        self.N, self.H = N, H
        self.no_gambar = 0

    def gambar(self, arg):
        bagian = arg.split("|")
        file = bagian[0]
        ket = bagian[1] if len(bagian) > 1 else ""
        lebar = bagian[2] if len(bagian) > 2 else "100"
        if not os.path.exists(os.path.join(ROOT, "gambar", file)):
            raise FileNotFoundError(file)
        self.no_gambar += 1
        return ('<figure style="width:%s%%"><img src="gambar/%s"><figcaption><b>Gambar %d.</b> %s</figcaption>'
                '</figure>' % (lebar, file, self.no_gambar, ket))

    def ganti(self, m):
        jenis, arg = m.group(1), m.group(2)
        if jenis == "n":
            return html.escape(self.N[arg])
        if jenis == "h":
            return self.H[arg]
        if jenis == "gambar":
            return self.gambar(arg)
        if jenis == "fungsi":
            return kode_fungsi(arg)
        if jenis == "potong":
            return kode_potong(arg)
        raise ValueError("tanda tidak dikenal: " + m.group(0))

    def isi(self, teks):
        # angka/tabel dulu (bisa berada DI DALAM keterangan gambar), lalu gambar & kode
        teks = re.sub(r"\[\[(n|h):(.+?)\]\]", self.ganti, teks)
        teks = re.sub(r"\[\[(gambar|fungsi|potong):(.+?)\]\]", self.ganti, teks, flags=re.S)
        sisa = re.findall(r"\[\[(?!daftar_isi).{0,40}", teks)
        if sisa:
            raise ValueError("tanda [[...]] tidak terisi: %s" % sisa[:5])
        return teks


def judul_heading(teks):
    # (id, tingkat, nomor bab, judul) setiap <h1>/<h2> ber-id; label materi tidak ikut
    hasil = []
    for m in re.finditer(r'<h([12])[^>]*id="([^"]+)"[^>]*>(.*?)</h\1>', teks, re.S):
        isi = re.sub(r'<span class="materi">.*?</span>', "", m.group(3))
        nomor = re.search(r'<span class="nomor">(.*?)</span>', isi)
        isi = re.sub(r'<span class="nomor">.*?</span>', "", isi)
        judul = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", isi)).strip()
        hasil.append((m.group(2), m.group(1), nomor.group(1) if nomor else "", judul))
    return hasil


def daftar_isi(heading, halaman):
    baris = []
    for idn, tingkat, nomor, judul in heading:
        teks = (nomor.title() + " &middot; " + judul) if nomor and nomor != "ISI" else judul
        if nomor == "ISI":
            continue
        baris.append('<div class="di-%s"><a href="#%s"><span class="di-judul">%s</span>'
                     '<span class="di-titik"></span><span class="di-hal">%s</span></a></div>' %
                     (tingkat, idn, teks, halaman.get(idn, "")))
    return '<div class="daftar-isi">' + "\n".join(baris) + '</div><div class="penanda">AKHIRDAFTARISI</div>'


def kunci_cari(teks):
    # huruf & angka saja, 28 pertama: tahan terhadap spasi, tanda baca, dan simbol
    return re.sub(r"[^a-z0-9]", "", html.unescape(teks).lower())[:28]


# ------------------------------ mencetak ------------------------------------
def cari_browser():
    for p in BROWSER:
        if os.path.exists(p):
            return p
    raise RuntimeError("Microsoft Edge / Google Chrome tidak ditemukan")


PROFIL = os.environ.get("EDGE_PROFIL") or os.path.join(ROOT, "_profil_cetak")   # sementara, dihapus di akhir


def cetak(html_path, pdf_path):
    profil = PROFIL
    if os.path.exists(pdf_path):
        os.remove(pdf_path)
    perintah = [cari_browser(), "--headless=new", "--disable-gpu", "--no-first-run", "--no-default-browser-check",
                "--user-data-dir=" + profil, "--no-pdf-header-footer", "--virtual-time-budget=20000",
                "--print-to-pdf=" + pdf_path, Path(html_path).as_uri()]
    subprocess.run(perintah, check=False, timeout=300)
    if not os.path.exists(pdf_path):
        raise RuntimeError("PDF gagal dibuat")


def nomor_halaman(pdf_path, heading):
    try:
        from pypdf import PdfReader
    except ImportError:
        return {}
    teks = [re.sub(r"[^a-z0-9]", "", (p.extract_text() or "").lower()) for p in PdfReader(pdf_path).pages]
    mulai = next((k for k, t in enumerate(teks) if "akhirdaftarisi" in t), 0) + 1
    hasil = {}
    for idn, tingkat, nomor, judul in heading:
        if nomor == "ISI":
            continue
        kunci = kunci_cari(judul)
        for k in range(mulai, len(teks)):
            if kunci in teks[k]:
                hasil[idn] = k + 1
                mulai = k
                break
    return hasil


def main():
    if "--tanpa-gambar" in sys.argv:
        with open(os.path.join(ROOT, "angka.json"), encoding="utf-8") as f:
            data = json.load(f)
        N, H = data["N"], data["H"]
    else:
        import siapkan_gambar
        N, H = siapkan_gambar.buat_semua()
    folder = os.path.join(ROOT, "naskah")
    bagian = []
    for nama in sorted(os.listdir(folder)):
        if nama.endswith(".html") and not nama.startswith("_"):
            with open(os.path.join(folder, nama), encoding="utf-8") as f:
                bagian.append(f.read())
    with open(os.path.join(folder, "_kepala.html"), encoding="utf-8") as f:
        kepala = f.read()
    isi = Pengisi(N, H).isi("\n".join(bagian))
    heading = judul_heading(isi)
    html_path = os.path.join(ROOT, "penjelasan.html")
    pdf_path = os.path.join(ROOT, NAMA_PDF)
    halaman = {}
    for putaran in (1, 2):
        dokumen = kepala + isi.replace("[[daftar_isi]]", daftar_isi(heading, halaman)) + "\n</body></html>"
        with open(html_path, "w", encoding="utf-8") as f:
            f.write(dokumen)
        cetak(html_path, pdf_path)
        print("putaran %d: PDF dibuat (%d KB)" % (putaran, os.path.getsize(pdf_path) // 1024))
        if putaran == 1:
            halaman = nomor_halaman(pdf_path, heading)
            if not halaman:
                break
            hilang = [j for i, t, n, j in heading if i not in halaman and n != "ISI"]
            print("  nomor halaman ditemukan untuk %d judul; tidak ketemu: %s" % (len(halaman), hilang or "-"))
    if not os.environ.get("EDGE_PROFIL"):
        shutil.rmtree(PROFIL, ignore_errors=True)
    print("selesai:", pdf_path)


if __name__ == "__main__":
    main()
