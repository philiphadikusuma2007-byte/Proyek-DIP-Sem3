# =============================================================================
# uji_negatif/uji_negatif.py  -  UJI FOTO "BUKAN OBAT" (jawaban benar = 0)
#   python uji_negatif/uji_negatif.py            -> proses semua foto di folder ini
#   python uji_negatif/uji_negatif.py --gambar   -> simpan overlay ke uji_negatif/hasil/
#
# Alat bantu pengujian (bukan bagian program utama).
# =============================================================================
import os
import sys

FOLDER = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(FOLDER))

from main import analisis      # noqa: E402


def main():
    folder_hasil = None
    if "--gambar" in sys.argv:
        from uji import simpan_gambar
        folder_hasil = os.path.join(FOLDER, "hasil")
        os.makedirs(folder_hasil, exist_ok=True)
    benar = 0
    nama_file = sorted(f for f in os.listdir(FOLDER) if f.lower().endswith((".jpg", ".jpeg", ".png")))
    for nama in nama_file:
        hasil = analisis(os.path.join(FOLDER, nama))
        cocok = hasil["jumlah"] == 0
        benar += cocok
        alasan = hasil.get("alasan_kosong", "")
        print("%-5s %-32s hasil %2d | kunci  0 | %.1f s %s" % ("OK" if cocok else "SALAH", nama, hasil["jumlah"],
                                                            hasil["waktu"], alasan))
        if folder_hasil:
            simpan_gambar(hasil, folder_hasil)
    print("-" * 80)
    print("Benar %d dari %d foto bukan obat" % (benar, len(nama_file)))


if __name__ == "__main__":
    main()
