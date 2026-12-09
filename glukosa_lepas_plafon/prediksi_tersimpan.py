"""Unit replikasi berlabel (langkah 15 dan 21) dan prediksi di luar lipatan tersimpan, tanpa memuat embedding: berhenti
bila simpanan suatu tugas dan model tidak ada atau barisnya tidak sejajar. Pemanggil memasang sys.path ke
glukosa_replikasi."""
import pandas as pd

from prediksi_replikasi import MODEL, Konteks
from siapkan_lepas_plafon import BERKAS_UNIT_BARU
from silang_lipatan import muat_simpanan


def muat_konteks_tersimpan(folder, boot):
    baru = pd.read_csv(folder / BERKAS_UNIT_BARU).drop(columns="study_id")
    unit = pd.read_csv(folder / "unit_replikasi.csv").merge(baru, on="baris_gelombang", how="left",
                                                            validate="one_to_one")
    return Konteks(unit, {}, folder, boot)


def prediksi_tersimpan(konteks, daftar_tugas, benih):
    simpanan = konteks.folder / f"prediksi_b{benih}"
    peluang = {}
    for kode in daftar_tugas:
        bagian = pd.DataFrame({"y": konteks.unit[f"y_{kode}"].values, "subject_id": konteks.unit.subject_id.values})
        peluang[kode] = {m.kode: muat_wajib(simpanan / f"{kode}_{m.kode}.npz", bagian) for m in MODEL}
    return peluang


def muat_wajib(jalur, bagian):
    tersimpan = muat_simpanan(jalur, bagian)
    if tersimpan is None:
        raise SystemExit(f"Prediksi tersimpan tidak ada: {jalur.name}")
    return tersimpan[0]
