"""Langkah 22a–b Glukosa (protokol Artikel_Glukosa_Rencana.md §F langkah 22, PASCA-HASIL): heterogenitas DiD antara pasien
kohort dan pasien tanpa EKG di kohort (bootstrap bergugus pasien per strata, kontras = selisih ulangan), dan kontras
berpasangan L = DiD fine-tuned − DiD pretrained pada tugas lepas plafon di replikasi gabungan. Hanya membaca prediksi di
luar lipatan tersimpan langkah 15 dan 21 (tanpa embedding, tanpa probe baru; berhenti bila simpanan tidak ada atau tidak
sejajar). stdout hanya agregat.

Pakai lingkungan utama (README), dari akar repo, sekali:
    python -u glukosa_lepas_plafon/diagnostik_did.py [--boot 2000]
"""
import argparse
import sys
from pathlib import Path

import numpy as np

AKAR_EKG = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(AKAR_EKG / d) for d in ("glukosa_replikasi", "glukosa_audit")]
from prediksi_tersimpan import muat_konteks_tersimpan, prediksi_tersimpan  # noqa: E402
from statistik_replikasi import rerata_did, sampel, statistik  # noqa: E402
from uji_audit import sel  # noqa: E402
from cetak import tabel, tampil_hitungan  # noqa: E402
from kontras_perluasan import KUANTIL  # noqa: E402
from model_fondasi import ECGFM, ECGFM_FT  # noqa: E402
from tugas_pernyataan import LABEL_FINETUNED, POLA_TUGAS  # noqa: E402

FM, FT = ECGFM.kode, ECGFM_FT.kode
LEPAS_PLAFON = ("infark", "mutu")
TUGAS = (*POLA_TUGAS, *LEPAS_PLAFON)
KELOMPOK = {"Rerata empat pernyataan berlabel": tuple(k for k in POLA_TUGAS if k in LABEL_FINETUNED),
            "LVH": ("lvh",), "Rerata keluarga lepas plafon": LEPAS_PLAFON, "Infark": ("infark",),
            "Mutu data buruk": ("mutu",)}
KELOMPOK_BERPASANGAN = ("Rerata keluarga lepas plafon", "Infark", "Mutu data buruk")
BENIH_LIPATAN = 20261120


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    argumen = baca_argumen()
    konteks = muat_konteks_tersimpan(Path(argumen.folder), argumen.boot)
    print(f"\nLangkah 22a–b (pasca-hasil); bootstrap {argumen.boot}, benih lipatan {BENIH_LIPATAN}.\n")
    peluang = prediksi_tersimpan(konteks, TUGAS, BENIH_LIPATAN)
    luar = konteks.unit.lepas_pasien.to_numpy(bool)
    strata = {"Pasien kohort": sampel(konteks, peluang, ~luar, TUGAS),
              "Pasien tanpa EKG di kohort": sampel(konteks, peluang, luar, TUGAS)}
    cetak_ukuran(konteks.unit, luar, strata)
    cetak_heterogenitas(strata)
    cetak_berpasangan(sampel(konteks, peluang, np.ones(len(luar), bool), TUGAS))


def baca_argumen():
    pengurai = argparse.ArgumentParser()
    pengurai.add_argument("--folder", default="data/replikasi")
    pengurai.add_argument("--boot", type=int, default=2000)
    return pengurai.parse_args()


def cetak_ukuran(unit, luar, strata):
    print("\n## Strata (pasien terpisah)\n")
    tabel(["Strata", "Rekaman", "Pasien", "Ulangan bootstrap terpakai"],
          [[nama, tampil_hitungan(len(unit[pilih])), tampil_hitungan(unit.subject_id[pilih].nunique()),
            len(sampel_.ulangan)] for (nama, sampel_), pilih in zip(strata.items(), (~luar, luar))])


def cetak_heterogenitas(strata):
    kohort, luar = strata.values()
    print(f"\n## (a) Heterogenitas: subset − kohort, {min(len(kohort.ulangan), len(luar.ulangan))} ulangan "
          "dipasangkan\n")
    baris = []
    for nama, anggota in KELOMPOK.items():
        for model, fungsi in fungsi_did(anggota).items():
            baris.append([nama, model, sel(statistik(kohort, fungsi)), sel(statistik(luar, fungsi)),
                          sel(kontras_strata(luar, kohort, fungsi))])
    tabel(["Kelompok", "DiD", *strata, "Subset − kohort"], baris)


def fungsi_did(anggota):
    return {"ECG-FM pretrained": rerata_did(anggota, TUGAS, FM, "AUROC"),
            "ECG-FM fine-tuned": rerata_did(anggota, TUGAS, FT, "AUROC")}


def kontras_strata(luar, kohort, fungsi):
    selisih = [fungsi(a) - fungsi(b) for a, b in zip(luar.ulangan, kohort.ulangan)]
    return fungsi(luar.titik) - fungsi(kohort.titik), *np.quantile(selisih, KUANTIL)


def cetak_berpasangan(gabungan):
    print(f"\n## (b) Kontras berpasangan L = DiD fine-tuned − DiD pretrained (replikasi gabungan, "
          f"{len(gabungan.ulangan)} ulangan)\n")
    baris = []
    for nama in KELOMPOK_BERPASANGAN:
        nilai = statistik(gabungan, selisih_paparan(KELOMPOK[nama]))
        baris.append([nama, sel(nilai), "terpisah" if nilai[1] > 0 else "tidak terpisah"])
    tabel(["Kelompok", "L [95 % CI]", "Batas bawah L > 0"], baris)


def selisih_paparan(anggota):
    did = fungsi_did(anggota)
    return lambda auroc: did["ECG-FM fine-tuned"](auroc) - did["ECG-FM pretrained"](auroc)


if __name__ == "__main__":
    main()
