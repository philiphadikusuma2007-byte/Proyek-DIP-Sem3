# =============================================================================
# uji_bentuk/uji_bentuk.py  -  UJI BENTUK pada foto sintetis
#   python uji_bentuk/uji_bentuk.py            -> jumlah & ketepatan nama bentuk
#   python uji_bentuk/uji_bentuk.py --gambar   -> juga simpan gambar hasil ke uji_bentuk/hasil/
#
# Kunci: uji_bentuk/kunci.txt  (nama | jumlah | bentuk benar, boleh beberapa dipisah koma)
# Nama bentuk dinilai per obat yang terdeteksi: benar bila namanya termasuk
# bentuk yang boleh. Alat bantu pengujian (bukan bagian program utama).
# =============================================================================
import os
import sys

FOLDER = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(FOLDER))

from main import analisis          # noqa: E402
from uji import simpan_gambar      # noqa: E402


def baca_kunci():
    kunci = []
    with open(os.path.join(FOLDER, "kunci.txt"), encoding="utf-8") as berkas:
        for baris in berkas:
            baris = baris.strip()
            if baris and not baris.startswith("#"):
                nama, jumlah, bentuk = baris.split("|")
                kunci.append((nama, int(jumlah), [b.strip() for b in bentuk.split(",")]))
    return kunci


def main():
    folder_hasil = None
    if "--gambar" in sys.argv:
        folder_hasil = os.path.join(FOLDER, "hasil")
        os.makedirs(folder_hasil, exist_ok=True)
    n_jumlah = 0
    n_label = 0
    n_obat = 0
    for nama, jumlah, boleh in baca_kunci():
        hasil = analisis(os.path.join(FOLDER, "gambar", nama))
        label = [o["bentuk"] for o in hasil["obat"]]
        benar_label = sum(1 for b in label if b in boleh)
        n_jumlah += hasil["jumlah"] == jumlah
        n_label += benar_label
        n_obat += len(label)
        hitung = {}
        for b in label:
            hitung[b] = hitung.get(b, 0) + 1
        print("%-5s %-28s hasil %2d | kunci %2d | bentuk %2d/%2d benar (%s) | %s" % (
            "OK" if hasil["jumlah"] == jumlah else "SALAH", nama, hasil["jumlah"], jumlah, benar_label,
            len(label), "/".join(boleh), ", ".join(k + " " + str(v) for k, v in sorted(hitung.items()))))
        if folder_hasil:
            simpan_gambar(hasil, folder_hasil)
    print("-" * 80)
    print("Jumlah benar %d dari %d foto; nama bentuk benar %d dari %d obat terdeteksi" % (
        n_jumlah, len(baca_kunci()), n_label, n_obat))


if __name__ == "__main__":
    main()
