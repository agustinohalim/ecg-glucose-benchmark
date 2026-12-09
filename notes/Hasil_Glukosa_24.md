# Hasil Glukosa 24 — diagnostik pemalsuan (protokol §F langkah 22, PASCA-HASIL), 28 November 2026

Sumber angka: keluaran tiga skrip, masing-masing dijalankan sekali dengan venv-gpu di CPU (bootstrap 2000, benih
20261120):

- `glukosa_lepas_plafon/keseimbangan_diagnostik.py`, untuk bagian (c), pada komit bce3e96;
- `glukosa_audit2/kontrol_valid_test.py`, untuk bagian (d), pada komit bce3e96;
- `glukosa_lepas_plafon/diagnostik_did.py`, untuk bagian (a) dan (b), pada komit 2d14cf8.

Protokol langkah 22 dikomit bersama kode pertamanya (bce3e96) sebelum skrip mana pun dijalankan. Langkah ini dibuka atas
keputusan penulis sesudah telaah internal 17: "buka 21(g) secara sempit, hanya untuk keempat pemeriksaan di atas".

Skrip hanya membaca simpanan langkah 15 sampai 21 yang ada di luar repo: prediksi di luar lipatan, skor kesesuaian
segmen, dan berkas kohort untuk usia dan jenis kelamin. Tidak ada probe, tugas, model, skor keanggotaan, atau lipatan
baru. Isi simpanan tidak dibuka di sesi asisten; yang keluar dari skrip hanya agregat. Bagian "Keluaran skrip" disambung
langsung dari log, kecuali baris kemajuan ("… selesai"); jangan diketik ulang.

**Status: PASCA-HASIL, deskriptif.** Tidak ada vonis konfirmatori yang berubah. Akibat yang diterapkan ke naskah adalah
akibat yang tertulis di protokol 22(a)–(d).

## 0. Catatan pembacaan

- **(a) Heterogenitas tidak terdeteksi pada keluarga yang menentukan klaim.**
  - Rerata keluarga lepas plafon, pretrained: subset − kohort 0,0232 [−0,0021; 0,0491]. Selang memuat 0, tetapi
    tipis; titiknya positif.
  - Rerata empat pernyataan berlabel, pretrained: 0,0007 [−0,0023; 0,0038].
  - Menurut 22(a): batas gabungan tetap (0,0012 dekat plafon, 0,008 lepas plafon), "heterogenitas tidak terdeteksi"
    dilaporkan dengan selangnya, dan batas komplemen ditambahkan.
  - Batas komplemen untuk pasien kohort, 87 % rekaman: lepas plafon −0,0026 [−0,0105; 0,0054], jadi batas atas
    0,0054; dekat plafon 0,0004 [−0,0004; 0,0013], jadi batas atas 0,0013.
  - Satu kontras memang terdeteksi: **LVH** pada kedua checkpoint, pretrained 0,0260 [0,0048; 0,0506] dan fine-tuned
    0,0188 [0,0048; 0,0339]. LVH bukan label fine-tuning. Kontras ini satu dari sepuluh sel tanpa koreksi dan tidak
    termasuk aturan keputusan 22(a). Hasilnya sejalan dengan pemecahan pasca-hasil LVH di 3.7 (Tabel S15).
- **(b) Kedua paparan terpisah pada ketiga kelompok.** L = DiD fine-tuned − DiD pretrained di replikasi gabungan:
  - rerata keluarga lepas plafon 0,0258 [0,0180; 0,0332];
  - infark 0,0056 [0,0006; 0,0107];
  - mutu data buruk 0,0460 [0,0314; 0,0594].

  Kalimat "not shown to separate on infarction" (4.1, 4.2, Pendahuluan, Kesimpulan) diganti: pada infark kedua paparan
  terpisah, dengan batas bawah tipis 0,0006.
- **(c) Keseimbangan: tidak ada |SMD| ≥ 0,1.**
  - M2: usia 61,404 lawan 61,389 (SMD 0,001); laki-laki 0,492 lawan 0,500 (SMD −0,015). Cakupannya 32.393 dari 44.116
    pasien (73 %), karena usia adalah rerata pasangan kohort per pasien.
  - Strata kohort: semua |SMD| ≤ 0,025.
  - Subset: semua |SMD| ≤ 0,037 (LBBB −0,037, AV blok derajat satu 0,035). Subset tidak punya data usia dan jenis
    kelamin.
  - Akibat menurut 22(c): tidak ada. Kalimat 4.6 "not reported for age and sex" diganti angkanya.
- **(d) Beda `valid` − `test` adalah beda undian bersama, bukan jejak khusus ECG-FM.**
  - Unit cek keanggotaan: ketiga encoder memuat 0.
  - Unit segar: ketiga encoder tidak memuat 0 dan bertanda sama (ECG-FM −0,0395, ECG-JEPA −0,0418, ECGFounder −0,0541).
    Selisih ECG-FM − model bersih memuat 0: 0,0022 [−0,0431; 0,0464] dan 0,0146 [−0,0307; 0,0588].
  - Unit segar layak identik dengan unit segar, karena semua unit uji segar memenuhi aturan kelayakan langkah 20.
  - Menurut 22(d), cabang "model bersih juga tidak memuat 0": beda undian bersama, dicatat. Dukungan daftar tidak
    dilemahkan, karena Δ_c (ECG-FM dikurangi model bersih) meniadakan beda itu. Kalimat "unexplained" di 3.9 dan 4.6
    diganti dengan selang ini.

## 1. Catatan proses

- Jalan pertama `diagnostik_did.py` (komit bce3e96) memuat embedding replikasi lalu melatih ulang probe dari simpanan.
  Host menghentikannya karena RAM habis sesudah bagian (a) tercetak dan sebelum (b) selesai. Prosesnya tidak
  dimulai ulang tanpa persetujuan penulis. Atas "go" penulis, skrip diubah agar hanya membaca prediksi di luar lipatan
  yang tersimpan, tanpa embedding (komit 2d14cf8, `prediksi_tersimpan.py`), lalu dijalankan sekali. Bagian (a) jalan
  kedua identik angka demi angka dengan jalan pertama.
- Unit segar `kontrol_valid_test.py` hanya memakai baris dengan kosinus terhingga di ketiga encoder. Himpunan ini bisa
  sedikit berbeda dari unit uji langkah 19, yang membuang baris menurut skor densitas.
- Semua keluar dengan kode 0.

## 2. Keluaran skrip

### 2.1 `keseimbangan_diagnostik.py` (22c)

```
Langkah 22c (pasca-hasil).

## (i) Sampel cek keanggotaan M2: 22058 dilihat, 22058 tidak dilihat, 44116 pasien

| Peubah | Tersedia | Rerata dilihat | Rerata tidak dilihat | SMD | |SMD| ≥ 0.1 |
| --- | --- | --- | --- | --- | --- |
| usia | 32393 | 61.404 | 61.389 | 0.001 | tidak |
| laki-laki | 32393 | 0.492 | 0.500 | -0.015 | tidak |

## (ii) Pasien kohort: 290533 dilihat, 72557 tidak dilihat, 80580 pasien

| Peubah | Tersedia | Rerata dilihat | Rerata tidak dilihat | SMD | |SMD| ≥ 0.1 |
| --- | --- | --- | --- | --- | --- |
| denyut | 362788 | 75.863 | 75.615 | 0.013 | tidak |
| durasi QRS | 362679 | 100.896 | 101.472 | -0.024 | tidak |
| rekaman per pasien | 363090 | 13.135 | 13.148 | -0.001 | tidak |
| positif af | 363090 | 0.111 | 0.112 | -0.005 | tidak |
| positif lbbb | 363090 | 0.040 | 0.042 | -0.011 | tidak |
| positif rbbb | 363090 | 0.087 | 0.090 | -0.009 | tidak |
| positif avb1 | 363090 | 0.088 | 0.095 | -0.025 | tidak |
| positif lvh | 363090 | 0.094 | 0.096 | -0.007 | tidak |
| positif infark | 363090 | 0.240 | 0.244 | -0.010 | tidak |
| positif mutu | 363090 | 0.024 | 0.024 | -0.003 | tidak |
| usia | 363090 | 63.750 | 63.915 | -0.010 | tidak |
| laki-laki | 363090 | 0.524 | 0.528 | -0.006 | tidak |

## (ii) Pasien tanpa EKG di kohort: 42585 dilihat, 10828 tidak dilihat, 29391 pasien

| Peubah | Tersedia | Rerata dilihat | Rerata tidak dilihat | SMD | |SMD| ≥ 0.1 |
| --- | --- | --- | --- | --- | --- |
| denyut | 53400 | 72.494 | 72.725 | -0.014 | tidak |
| durasi QRS | 53394 | 93.107 | 93.334 | -0.014 | tidak |
| rekaman per pasien | 53413 | 4.210 | 4.224 | -0.003 | tidak |
| positif af | 53413 | 0.040 | 0.042 | -0.011 | tidak |
| positif lbbb | 53413 | 0.011 | 0.015 | -0.037 | tidak |
| positif rbbb | 53413 | 0.053 | 0.052 | 0.006 | tidak |
| positif avb1 | 53413 | 0.058 | 0.050 | 0.035 | tidak |
| positif lvh | 53413 | 0.039 | 0.036 | 0.012 | tidak |
| positif infark | 53413 | 0.117 | 0.119 | -0.008 | tidak |
| positif mutu | 53413 | 0.014 | 0.016 | -0.009 | tidak |
| usia | 0 | — | — | — | — |
| laki-laki | 0 | — | — | — | — |
```

### 2.2 `kontrol_valid_test.py` (22d)

```
Langkah 22d (pasca-hasil); bootstrap 2000 atas unit, benih 20261120.

## Cek keanggotaan (langkah 16): 10986 `valid`, 11072 `test`

| Bacaan, `valid` − `test` | Nilai [95 % CI] | Selang memuat 0 |
| --- | --- | --- |
| SMD ECG-FM | -0.0048 [-0.0302, 0.0211] | ya |
| SMD ECG-JEPA | -0.0088 [-0.0347, 0.0175] | ya |
| SMD ECGFounder | -0.0001 [-0.0272, 0.0262] | ya |
| SMD ECG-FM − SMD ECG-JEPA | 0.0040 [-0.0274, 0.0352] | ya |
| SMD ECG-FM − SMD ECGFounder | -0.0047 [-0.0332, 0.0240] | ya |

## Segar (langkah 19): 5096 `valid`, 5011 `test`

| Bacaan, `valid` − `test` | Nilai [95 % CI] | Selang memuat 0 |
| --- | --- | --- |
| SMD ECG-FM | -0.0395 [-0.0794, -0.0003] | tidak |
| SMD ECG-JEPA | -0.0418 [-0.0811, -0.0028] | tidak |
| SMD ECGFounder | -0.0541 [-0.0917, -0.0145] | tidak |
| SMD ECG-FM − SMD ECG-JEPA | 0.0022 [-0.0431, 0.0464] | ya |
| SMD ECG-FM − SMD ECGFounder | 0.0146 [-0.0307, 0.0588] | ya |

## Segar layak (langkah 20): 5096 `valid`, 5011 `test`

| Bacaan, `valid` − `test` | Nilai [95 % CI] | Selang memuat 0 |
| --- | --- | --- |
| SMD ECG-FM | -0.0395 [-0.0794, -0.0003] | tidak |
| SMD ECG-JEPA | -0.0418 [-0.0811, -0.0028] | tidak |
| SMD ECGFounder | -0.0541 [-0.0917, -0.0145] | tidak |
| SMD ECG-FM − SMD ECG-JEPA | 0.0022 [-0.0431, 0.0464] | ya |
| SMD ECG-FM − SMD ECGFounder | 0.0146 [-0.0307, 0.0588] | ya |
```

### 2.3 `diagnostik_did.py` (22a–b), jalan kedua

```
Langkah 22a–b (pasca-hasil); bootstrap 2000, benih lipatan 20261120.


## Strata (pasien terpisah)

| Strata | Rekaman | Pasien | Ulangan bootstrap terpakai |
| --- | --- | --- | --- |
| Pasien kohort | 363090 | 80580 | 2000 |
| Pasien tanpa EKG di kohort | 53413 | 29391 | 2000 |

## (a) Heterogenitas: subset − kohort, 2000 ulangan dipasangkan

| Kelompok | DiD | Pasien kohort | Pasien tanpa EKG di kohort | Subset − kohort |
| --- | --- | --- | --- | --- |
| Rerata empat pernyataan berlabel | ECG-FM pretrained | 0.0004 [-0.0004, 0.0013] | 0.0012 [-0.0018, 0.0040] | 0.0007 [-0.0023, 0.0038] |
| Rerata empat pernyataan berlabel | ECG-FM fine-tuned | 0.0025 [0.0016, 0.0033] | 0.0001 [-0.0023, 0.0025] | -0.0024 [-0.0049, 0.0002] |
| LVH | ECG-FM pretrained | -0.0000 [-0.0054, 0.0053] | 0.0260 [0.0052, 0.0496] | 0.0260 [0.0048, 0.0506] |
| LVH | ECG-FM fine-tuned | -0.0002 [-0.0041, 0.0041] | 0.0186 [0.0052, 0.0331] | 0.0188 [0.0048, 0.0339] |
| Rerata keluarga lepas plafon | ECG-FM pretrained | -0.0026 [-0.0105, 0.0054] | 0.0206 [-0.0040, 0.0453] | 0.0232 [-0.0021, 0.0491] |
| Rerata keluarga lepas plafon | ECG-FM fine-tuned | 0.0245 [0.0185, 0.0309] | 0.0395 [0.0203, 0.0575] | 0.0150 [-0.0054, 0.0342] |
| Infark | ECG-FM pretrained | 0.0008 [-0.0047, 0.0058] | 0.0063 [-0.0084, 0.0214] | 0.0055 [-0.0098, 0.0220] |
| Infark | ECG-FM fine-tuned | 0.0072 [0.0018, 0.0128] | 0.0028 [-0.0110, 0.0156] | -0.0044 [-0.0190, 0.0099] |
| Mutu data buruk | ECG-FM pretrained | -0.0061 [-0.0212, 0.0094] | 0.0348 [-0.0095, 0.0794] | 0.0409 [-0.0064, 0.0891] |
| Mutu data buruk | ECG-FM fine-tuned | 0.0418 [0.0308, 0.0535] | 0.0763 [0.0406, 0.1110] | 0.0345 [-0.0030, 0.0709] |

## (b) Kontras berpasangan L = DiD fine-tuned − DiD pretrained (replikasi gabungan, 2000 ulangan)

| Kelompok | L [95 % CI] | Batas bawah L > 0 |
| --- | --- | --- |
| Rerata keluarga lepas plafon | 0.0258 [0.0180, 0.0332] | terpisah |
| Infark | 0.0056 [0.0006, 0.0107] | terpisah |
| Mutu data buruk | 0.0460 [0.0314, 0.0594] | terpisah |
```
