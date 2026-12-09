"""Langkah 22c Glukosa (protokol Artikel_Glukosa_Rencana.md §F langkah 22, PASCA-HASIL): keseimbangan dilihat − tidak
dilihat (SMD) pada (i) sampel cek keanggotaan M2, satu rekaman per pasien langkah 16, untuk usia dan laki-laki dari berkas
kohort (pasien yang ada di kohort saja), dan (ii) kedua strata replikasi, pasien kohort dan pasien tanpa EKG di kohort,
untuk denyut, durasi QRS, rekaman per pasien, prevalensi tujuh tugas, serta usia dan laki-laki bila tersedia. Membaca
unit replikasi, label lepas plafon, dan berkas kohort; stdout hanya agregat (hitungan 1–10 disamarkan).

Pakai lingkungan utama (README), dari akar repo, sekali:
    python -u glukosa_lepas_plafon/keseimbangan_diagnostik.py
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

AKAR_EKG = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(AKAR_EKG / d) for d in ("glukosa_kontrol", "glukosa_replikasi", "glukosa_perluasan", "glukosa_test",
                                            "glukosa_m3", "glukosa_m2", "glukosa_m1")]
from cetak import tabel, tampil_hitungan  # noqa: E402
from keseimbangan_paparan import smd  # noqa: E402
from muat import BERKAS, muat_pasangan  # noqa: E402
from penugasan_kontrol import BERKAS_UNIT, pilihan_satu_per_pasien  # noqa: E402
from siapkan_lepas_plafon import BERKAS_UNIT_BARU  # noqa: E402
from tugas_pernyataan import POLA_TUGAS  # noqa: E402

TUGAS = (*POLA_TUGAS, "infark", "mutu")
AMBANG_SEIMBANG = 0.1


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    argumen = baca_argumen()
    unit = muat_unit_berlabel(Path(argumen.replikasi))
    demografi = demografi_pasien(Path(argumen.kohort) / BERKAS)
    print("\nLangkah 22c (pasca-hasil).")
    cek = pilihan_satu_per_pasien(unit)
    cetak_keseimbangan("(i) Sampel cek keanggotaan M2", cek, peubah_demografi(cek, demografi))
    luar = unit.lepas_pasien.to_numpy(bool)
    for judul, pilih in (("(ii) Pasien kohort", ~luar), ("(ii) Pasien tanpa EKG di kohort", luar)):
        bagian = unit[pilih].reset_index(drop=True)
        cetak_keseimbangan(judul, bagian, peubah_strata(bagian) | peubah_demografi(bagian, demografi))


def baca_argumen():
    pengurai = argparse.ArgumentParser()
    pengurai.add_argument("--replikasi", default="data/replikasi")
    pengurai.add_argument("--kohort", default="data/mimic-iv-ext-ecg-glucose")
    return pengurai.parse_args()


def muat_unit_berlabel(folder):
    baru = pd.read_csv(folder / BERKAS_UNIT_BARU).drop(columns="study_id")
    return pd.read_csv(folder / BERKAS_UNIT).merge(baru, on="baris_gelombang", how="left", validate="one_to_one")


def demografi_pasien(berkas_kohort):
    return muat_pasangan(berkas_kohort).groupby("subject_id")[["age", "laki"]].mean()


def peubah_demografi(bagian, demografi):
    return {"usia": bagian.subject_id.map(demografi.age), "laki-laki": bagian.subject_id.map(demografi.laki)}


def peubah_strata(bagian):
    peubah = {"denyut": bagian.denyut, "durasi QRS": bagian.qrs_ms,
              "rekaman per pasien": bagian.groupby("subject_id").subject_id.transform("size")}
    return peubah | {f"positif {kode}": bagian[f"y_{kode}"] for kode in TUGAS}


def cetak_keseimbangan(judul, bagian, peubah):
    dilihat = bagian.split_ecgfm.eq("train").to_numpy()
    print(f"\n## {judul}: {tampil_hitungan(dilihat.sum())} dilihat, {tampil_hitungan((~dilihat).sum())} tidak "
          f"dilihat, {tampil_hitungan(bagian.subject_id.nunique())} pasien\n")
    tabel(["Peubah", "Tersedia", "Rerata dilihat", "Rerata tidak dilihat", "SMD", f"|SMD| ≥ {AMBANG_SEIMBANG}"],
          [baris_smd(nama, nilai, dilihat) for nama, nilai in peubah.items()])


def baris_smd(nama, nilai, dilihat):
    nilai = np.asarray(nilai, dtype=float)
    ada = np.isfinite(nilai)
    if not (ada & dilihat).any() or not (ada & ~dilihat).any():
        return [nama, tampil_hitungan(ada.sum()), "—", "—", "—", "—"]
    terlihat, tak_terlihat = nilai[ada & dilihat], nilai[ada & ~dilihat]
    beda = smd(terlihat, tak_terlihat)
    return [nama, tampil_hitungan(ada.sum()), f"{terlihat.mean():.3f}", f"{tak_terlihat.mean():.3f}", f"{beda:.3f}",
            "ya" if abs(beda) >= AMBANG_SEIMBANG else "tidak"]


if __name__ == "__main__":
    main()
