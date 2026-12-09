"""Langkah 22d Glukosa (protokol Artikel_Glukosa_Rencana.md §F langkah 22, PASCA-HASIL): kontrol negatif di dalam kelompok
tidak dilihat. SMD kesesuaian segmen `valid` − `test` (penyebut gabungan keduanya) untuk ECG-FM, ECG-JEPA dan ECGFounder,
dan selisih ECG-FM − model bersih, pada tiga himpunan unit: cek keanggotaan langkah 16, segar langkah 19, segar layak
langkah 20. Membaca simpanan kosinus langkah 16–19; tidak menghitung skor baru. stdout hanya agregat.

Pakai lingkungan utama (README), dari akar repo, sekali:
    python -u glukosa_audit2/kontrol_valid_test.py [--boot 2000]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

AKAR_EKG = Path(__file__).resolve().parent.parent
FOLDER_PAKAI = ("glukosa_audit", "glukosa_kontrol", "glukosa_replikasi", "glukosa_perluasan", "glukosa_test",
                "glukosa_m3", "glukosa_m2", "glukosa_m1")
sys.path[:0] = [str(AKAR_EKG / d) for d in FOLDER_PAKAI]
from uji_audit import sel  # noqa: E402
from cetak import tabel, tampil_hitungan  # noqa: E402
from jalankan_bersih_segar import BERKAS_KOSINUS_BERSIH  # noqa: E402
from jalankan_fm_segar import BERKAS_KOSINUS_FM  # noqa: E402
from jalankan_kesesuaian import BERKAS_KESESUAIAN  # noqa: E402
from kelayakan_sama import tandai_layak  # noqa: E402
from penugasan_kontrol import BERKAS_UNIT, FOLDER_KONTROL, FOLDER_REPLIKASI, muat_unit, pilihan_satu_per_pasien  # noqa: E402
from statistik_audit import muat_plasebo, smd  # noqa: E402
from statistik_keanggotaan import BENIH, bootstrap  # noqa: E402
from unit_segar import BERKAS_UNIT_SEGAR, FOLDER_AUDIT  # noqa: E402

MODEL = {"ecgfm": "ECG-FM", "ecgjepa": "ECG-JEPA", "ecgfounder": "ECGFounder"}
BERSIH = ("ecgjepa", "ecgfounder")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    argumen = baca_argumen()
    print(f"\nLangkah 22d (pasca-hasil); bootstrap {argumen.boot} atas unit, benih {BENIH}.")
    segar = kosinus_segar(Path(argumen.keluaran), Path(argumen.replikasi))
    himpunan = {"Cek keanggotaan (langkah 16)": kosinus_cek(Path(argumen.replikasi), Path(argumen.kontrol)),
                "Segar (langkah 19)": segar, "Segar layak (langkah 20)": segar[segar.layak].reset_index(drop=True)}
    for judul, unit in himpunan.items():
        cetak_valid_test(judul, unit[unit.split_ecgfm.ne("train")].reset_index(drop=True), argumen.boot)


def baca_argumen():
    pengurai = argparse.ArgumentParser()
    pengurai.add_argument("--replikasi", default=str(FOLDER_REPLIKASI))
    pengurai.add_argument("--kontrol", default=str(FOLDER_KONTROL))
    pengurai.add_argument("--keluaran", default=str(FOLDER_AUDIT))
    pengurai.add_argument("--boot", type=int, default=2000)
    return pengurai.parse_args()


def kosinus_cek(replikasi, kontrol):
    unit = muat_unit(replikasi)
    pop = muat_plasebo(pilihan_satu_per_pasien(unit), unit, replikasi, kontrol / BERKAS_KESESUAIAN)
    return pd.DataFrame({**{m: pop.nilai[m] for m in MODEL}, "split_ecgfm": pop.split})


def kosinus_segar(folder_audit, replikasi):
    unit = tandai_layak(pd.read_csv(folder_audit / BERKAS_UNIT_SEGAR), replikasi / BERKAS_UNIT)
    uji = unit[unit.peran.eq("uji")].reset_index(drop=True)
    fm, bersih = np.load(folder_audit / BERKAS_KOSINUS_FM), np.load(folder_audit / BERKAS_KOSINUS_BERSIH)
    for simpanan in (fm, bersih):
        if not np.array_equal(simpanan["baris_gelombang"], uji.baris_gelombang.to_numpy()):
            raise SystemExit("Simpanan kesesuaian tidak sejajar dengan unit uji segar.")
    nilai = pd.DataFrame({"ecgfm": fm["kosinus_ecgfm"].astype(float),
                          **{m: bersih[f"kosinus_{m}"].astype(float) for m in BERSIH},
                          "split_ecgfm": uji.split_ecgfm, "layak": uji.layak})
    return nilai[np.isfinite(nilai[list(MODEL)]).all(axis=1)].reset_index(drop=True)


def cetak_valid_test(judul, unit, boot):
    valid = unit.split_ecgfm.eq("valid").to_numpy()
    hasil = bootstrap(statistik_valid_test(unit, valid), len(unit), boot)
    print(f"\n## {judul}: {tampil_hitungan(valid.sum())} `valid`, {tampil_hitungan((~valid).sum())} `test`\n")
    tabel(["Bacaan, `valid` − `test`", "Nilai [95 % CI]", "Selang memuat 0"],
          [[nama, sel(nilai), "ya" if nilai[1] <= 0 <= nilai[2] else "tidak"] for nama, nilai in hasil.items()])


def statistik_valid_test(unit, valid):
    hasil = {f"SMD {nama}": smd(unit[m].to_numpy(float), valid, ~valid) for m, nama in MODEL.items()}
    for m in BERSIH:
        hasil[f"SMD ECG-FM − SMD {MODEL[m]}"] = (lambda w, m=m: hasil["SMD ECG-FM"](w) - hasil[f"SMD {MODEL[m]}"](w))
    return hasil


if __name__ == "__main__":
    main()
