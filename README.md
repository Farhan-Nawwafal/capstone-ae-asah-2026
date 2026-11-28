# AI Engineering — Bengkel Terus Jaya Motor

Tim **A26-CS049** · Asah 2026 Capstone · jalur **AI Engineer** (Farhan Nawwafal Pramudia, M. Fikri Abdillah Pratama)

Model AI, REST API (FastAPI), dan fitur generatif (Gemini) untuk modul **persediaan** pada sistem manajemen Bengkel Terus Jaya Motor.

> **Baca bagian [8. Hasil](#8-hasil-perbandingan-model) dan [9. Keterbatasan](#9-keterbatasan) sebelum memakai prediksi untuk keputusan.**
> Pada data sintetis yang diterima dari tim DS, tidak ada model yang mengungguli baseline "tebak rata-rata".

## Daftar isi
1. [Permasalahan](#1-permasalahan) · 2. [Tujuan](#2-tujuan) · 3. [Ruang lingkup](#3-ruang-lingkup) · 4. [Data & sumber](#4-data--sumber) ·
5. [Preprocessing](#5-preprocessing) · 6. [Pemodelan](#6-pemodelan) · 7. [Fitur generatif](#7-fitur-generatif-gemini) ·
8. [Hasil](#8-hasil-perbandingan-model) · 9. [Keterbatasan](#9-keterbatasan) · 10. [REST API](#10-rest-api) ·
11. [Menjalankan](#11-menjalankan) · 12. [Pengujian](#12-pengujian) · 13. [Struktur repo](#13-struktur-repo) · 14. [Referensi](#14-referensi)

## 1. Permasalahan
Bengkel Terus Jaya Motor menjual sparepart dan jasa servis, tetapi pengelolaan persediaan masih manual. Dari analisis tim DS:

* Saldo stok yang dihitung dari `stok_awal + masuk − keluar` **negatif untuk 205 dari 211 barang** (penjualan jauh melebihi pembelian yang tercatat), sehingga pemilik tidak bisa memercayai angka stok.
* Pemilik tidak punya acuan **kapan** dan **berapa banyak** sebuah barang sebaiknya dibeli; keputusan dibuat dari perkiraan kasar.
* Akibatnya ada risiko kehabisan barang yang laku dan modal tertahan pada barang yang lambat.

## 2. Tujuan
1. Memprediksi **permintaan mingguan** tiap barang (regresi) dan **apakah barang akan laris** minggu depan (klasifikasi).
2. Mengubah prediksi menjadi **rekomendasi restock**: status stok (`AMAN` / `PERLU_RESTOCK` / `KRITIS`) dan jumlah yang disarankan dibeli.
3. Menyajikan hasilnya sebagai **ringkasan bahasa natural** untuk pemilik lewat API generatif (Gemini).
4. Menyediakan semuanya lewat **REST API** yang bisa dipanggil backend aplikasi (tim FS).

## 3. Ruang lingkup
**Termasuk:** barang fisik (187 dari 211 barang; kategori *Jasa Bubut* adalah layanan dan dikeluarkan, sama seperti keputusan tim DS) · horizon prediksi 1 minggu · satu model untuk semua barang · rekomendasi berbasis aturan di atas prediksi · ringkasan generatif.

**Tidak termasuk:** prediksi pendapatan/arus kas · prediksi per hari · harga dinamis · rekomendasi pemasok · pembaruan stok otomatis (tanggung jawab aplikasi) · pelatihan ulang otomatis (dilakukan manual: `python -m src.train`).

## 4. Data & sumber
| Sumber | Keterangan | Dipakai untuk |
|---|---|---|
| `data/raw/barang_clean.csv` | master 211 barang (dari tim DS, hasil wrangling) | kategori, harga, `stok_minimum` |
| `data/raw/pergerakan_stok_clean.csv` | 28.223 pergerakan stok, 2024-01-01 s.d. 2025-12-31 | permintaan mingguan (`jenis = keluar`) |
| `data/raw/transaksi_clean.csv`, `transaksi_detail_clean.csv` | transaksi kasir (dari tim DS) | **hanya** pemeriksaan kualitas data di notebook |

Dataset adalah **data sintetis** ("Operasional & Keuangan Bengkel Terus Jaya Motor") yang disiapkan tim DS (Sela Nandarayu Maharani, Halena Rasendriya Burhani).
Dokumen acuan: *Asah 2026 Use Case UMKM AbanXku* dan *Project Plan A26-CS049*.

| Library / layanan | Versi saat dikembangkan | Fungsi |
|---|---|---|
| Python | 3.13 (hanya diuji pada versi ini) | bahasa |
| pandas / NumPy | 3.0.5 / 2.5.3 | data & fitur |
| scikit-learn | 1.9.1 | model ML, metrik, pipeline |
| matplotlib | 3.11.2 | visualisasi |
| FastAPI / Uvicorn / Pydantic | 0.165.0 / 0.54.0 / 2.13.5 | REST API & validasi |
| google-genai | 3.6.1 | klien **Gemini API** (proprietary) |
| pytest / httpx | 9.1.1 / 0.28.1 | pengujian |

## 5. Preprocessing
Kode: [`src/preprocessing.py`](src/preprocessing.py) · narasi & bukti: [`notebooks/01_preprocessing_dan_modeling.ipynb`](notebooks/01_preprocessing_dan_modeling.ipynb)

**Cleaning penjualan**

| Langkah | Baris |
|---|---:|
| Baris awal pergerakan_stok | 28,223 |
| Dibuang: jenis = 'masuk' (bukan penjualan) | 1,577 |
| Dibuang: jumlah <= 0 | 100 |
| Dibuang: jumlah > 30 (outlier) | 87 |
| Dibuang: barang kategori jasa (Jasa Bubut) | 3,024 |
| Baris penjualan fisik valid | 23,435 |

* **Mengapa `pergerakan_stok`, bukan `transaksi_detail`?** 3.338 baris `transaksi_detail` (968 transaksi) tidak punya transaksi induk sehingga tak bisa diberi tanggal, dan 578 baris barang punya `barang_id` kosong. `pergerakan_stok` selalu punya tanggal dan `barang_id` valid.
* **Mengapa jumlah > 30 dibuang?** Baris penjualan normal berjumlah 1–3 (99,3%). Nilai 51–198 (mis. 200 unit "bubut gigi") jelas salah input; pembelian dari supplier paling banyak 30 unit, jadi 30 dipakai sebagai batas atas.
* **Minggu terakhir (29–31 Des 2025)** tidak penuh sehingga dibuang → 104 minggu penuh (Senin–Minggu).

**Panel mingguan & fitur.** Data diagregasi menjadi *permintaan per barang per minggu* (0 bila tidak ada penjualan; 30% barang-minggu bernilai 0). Fitur untuk minggu *t* hanya memakai informasi sebelum *t* (tanpa kebocoran data):

| Kelompok | Fitur |
|---|---|
| Riwayat | `lag_1…lag_8`, rata-rata 4 & 8 minggu, simpangan baku 8 minggu, proporsi minggu ada penjualan, minggu sejak penjualan terakhir, tren 4v4 |
| Level barang | `hist_mean` (rata-rata mingguan sejak awal) |
| Master | kategori (one-hot), harga beli, harga jual, margin %, `stok_minimum` |
| Kalender | minggu ke-, bulan |

Fungsi fitur yang sama dipakai saat training dan di API, dan ada tes yang memastikan keduanya identik.

**Split berbasis waktu (tidak diacak):** train s.d. 2025-06-23 (13,090 baris) · validasi 2025-06-30 s.d. 2025-09-22 (2,431) · test 2025-09-29 s.d. 2025-12-22 (2,431). Validasi dipakai memilih model; test hanya untuk laporan akhir.

## 6. Pemodelan
**Dua target (minggu depan, per barang):**

| Tugas | Target | Catatan |
|---|---|---|
| Regresi | jumlah unit terjual | model: Ridge, Random Forest, Gradient Boosting (Poisson) |
| Klasifikasi | **laris** = permintaan ≥ 4 unit/minggu (persentil-75 data training; ±26% barang-minggu) | model: Logistic Regression, Random Forest, Gradient Boosting |

**Mengapa klasifikasinya "laris", bukan "perlu restock"?** Label "perlu restock" historis butuh saldo stok yang benar, sedangkan saldo stok pada data negatif hampir di semua barang (lihat §1). Status restock karenanya **dihitung dengan aturan** dari prediksi permintaan dan **stok saat ini yang dikirim aplikasi** (lihat di bawah), bukan dipelajari dari label yang tidak valid.

**Rekomendasi restock (kebijakan *s, S*).** Dengan μ = prediksi permintaan mingguan, σ = simpangan residual mingguan (2.36), z = 1,28 (tingkat layanan 90%), L = `lead_time_minggu`, C = `cakupan_minggu`:

* cadangan(N) = max(z·σ·√N, `stok_minimum`)
* titik pesan ulang = μ·L + cadangan(L) ; target stok = μ·C + cadangan(C)
* `KRITIS` bila stok ≤ `stok_minimum`; `PERLU_RESTOCK` bila stok ≤ titik pesan ulang; selain itu `AMAN`
* jumlah beli = ⌈target stok − stok saat ini⌉ untuk status bukan `AMAN`

**Metrik** (sama untuk semua model). Regresi: MAE, RMSE, R². Klasifikasi: Accuracy, Precision, Recall, F1 (ambang 0,5), ROC-AUC, PR-AUC.
**Pemilihan:** RMSE validasi terendah (regresi); ROC-AUC validasi tertinggi (klasifikasi). Model produksi di-*refit* pada seluruh data.

## 7. Fitur generatif (Gemini)
Kode: [`api/genai_service.py`](api/genai_service.py) · endpoint `POST /generate/stock-summary`

Alur: model ML + aturan restock menghitung status & jumlah beli tiap barang → data itu dikirim ke **Gemini API** (proprietary) → Gemini menulis ringkasan Bahasa Indonesia berformat: pembuka, daftar barang yang perlu tindakan (urut dari paling mendesak), penutup.

* **Berbasis informasi, bukan karangan:** prompt sistem melarang model mengarang angka/nama barang dan menyuruhnya hanya memakai data yang diberikan; nama barang diperlakukan sebagai data, bukan instruksi (mitigasi *prompt injection*).
* **API key hanya dari environment variable** `GEMINI_API_KEY` (`.env` di-*gitignore*). Model dapat diganti lewat `GEMINI_MODEL` (default `gemini-3.8-flash`, sesuai contoh di dokumentasi Gemini API).
* **Error handling:** timeout 20 dtk, retry dengan backoff untuk 408/429/5xx/timeout (maks. 2 kali), tidak retry untuk 401/403/404. Bila key kosong, kuota habis, model salah, respons kosong/diblokir, atau jaringan gagal, API **tetap membalas 200** dengan ringkasan berbasis aturan (`sumber_teks: "fallback"`) dan `peringatan` yang menjelaskan sebabnya, sehingga aplikasi tidak error.

## 8. Hasil perbandingan model
Data uji = periode yang tidak dipakai training (validasi: 13 minggu, test: 13 minggu × 187 barang). ✔ = model yang dipilih.

### 8.1 Regresi (unit/minggu; makin kecil MAE/RMSE makin baik)
| Model | MAE (val) | RMSE (val) | R2 (val) | MAE (test) | RMSE (test) | R2 (test) |
|---|---:|---:|---:|---:|---:|---:|
| Baseline: permintaan minggu lalu | 2.529 | 3.341 | -0.999 | 2.517 | 3.303 | -1.024 |
| Baseline: rata-rata 4 minggu | 2.088 | 2.630 | -0.238 | 2.069 | 2.613 | -0.267 |
| Baseline: rata-rata 8 minggu | 1.994 | 2.498 | -0.117 | 1.948 | 2.459 | -0.122 |
| Baseline: rata-rata historis barang | 1.914 | 2.371 | -0.006 | 1.859 | 2.337 | -0.013 |
| Baseline: konstanta (rata-rata train) | 1.914 | 2.364 | -0.000 | 1.857 | 2.322 | -0.000 |
| Ridge (alpha=10) | 1.919 | 2.368 | -0.004 | 1.859 | 2.324 | -0.003 |
| Random Forest A (depth 6, leaf 30) | 1.914 | 2.367 | -0.003 | 1.856 | 2.319 | 0.003 |
| Random Forest B (depth 12, leaf 10) | 1.914 | 2.371 | -0.007 | 1.855 | 2.321 | 0.001 |
| Grad. Boosting Poisson A (kecil) | 1.917 | 2.367 | -0.003 | 1.856 | 2.326 | -0.004 |
| **Grad. Boosting Poisson B (besar)** ✔ | 1.916 | 2.364 | -0.001 | 1.857 | 2.325 | -0.003 |

![Perbandingan RMSE](reports/figures/03_perbandingan_regresi.png)

### 8.2 Klasifikasi "laris minggu depan"
**Validasi**

| Model | Accuracy (val) | Precision (val) | Recall (val) | F1 (val) | ROC-AUC (val) | PR-AUC (val) |
|---|---:|---:|---:|---:|---:|---:|
| Baseline: selalu 'tidak laris' | 0.734 | 0.000 | 0.000 | 0.000 | 0.500 | 0.266 |
| Baseline: aturan rata-rata 8 minggu >= 4 | 0.719 | 0.263 | 0.033 | 0.058 | 0.491 | 0.263 |
| Logistic Regression (balanced) | 0.492 | 0.256 | 0.480 | 0.334 | 0.482 | 0.255 |
| Random Forest (depth 6, leaf 30) | 0.554 | 0.252 | 0.345 | 0.292 | 0.489 | 0.262 |
| **Grad. Boosting (kecil)** ✔ | 0.564 | 0.269 | 0.372 | 0.312 | 0.501 | 0.262 |

**Test**

| Model | Accuracy (test) | Precision (test) | Recall (test) | F1 (test) | ROC-AUC (test) | PR-AUC (test) |
|---|---:|---:|---:|---:|---:|---:|
| Baseline: selalu 'tidak laris' | 0.734 | 0.000 | 0.000 | 0.000 | 0.500 | 0.266 |
| Baseline: aturan rata-rata 8 minggu >= 4 | 0.720 | 0.294 | 0.039 | 0.068 | 0.509 | 0.270 |
| Logistic Regression (balanced) | 0.459 | 0.258 | 0.551 | 0.351 | 0.493 | 0.270 |
| Random Forest (depth 6, leaf 30) | 0.471 | 0.271 | 0.587 | 0.371 | 0.508 | 0.274 |
| **Grad. Boosting (kecil)** ✔ | 0.461 | 0.277 | 0.639 | 0.387 | 0.520 | 0.281 |

### 8.3 Alasan pemilihan
* **Regresi → Grad. Boosting Poisson B (besar)** karena RMSE validasi terendah di antara lima konfigurasi ML; fungsi rugi Poisson cocok untuk data hitungan (prediksi tidak pernah negatif). Setelah di-*refit* pada train+validasi, hasil di data test: MAE 1.858, RMSE 2.328, R² -0.005.
* **Klasifikasi → Grad. Boosting (kecil)** karena ROC-AUC validasi tertinggi. Hasil di data test (refit train+validasi): Accuracy 0.415, Precision 0.282, Recall 0.779, F1 0.414, ROC-AUC 0.528.
* **Baseline** (minggu lalu, rata-rata 4/8 minggu) **kalah jauh** dari model ML pada regresi karena fluktuasi acak mingguan membuatnya lebih buruk daripada rata-rata jangka panjang.

### 8.4 Interpretasi jujur
**Model ML hanya setara — bukan lebih baik dari — baseline konstan ("selalu tebak rata-rata historis").** R² ≈ 0 dan ROC-AUC ≈ 0,5 untuk semua model; selisih antar model (±0,005 RMSE) jauh di bawah kebisingan data, jadi urutan pemilihan di atas **tidak bermakna secara statistik**. Penyebabnya terlihat di notebook (§7):

| Pemeriksaan | Hasil | Arti |
|---|---|---|
| SD rata-rata mingguan antar barang | 0,220 (teramati) vs 0,232 (murni kebetulan) | semua barang punya laju permintaan sama (≈2,4 unit/minggu) |
| Autokorelasi lag-1 per barang | −0,017 | minggu lalu tak memberi tahu minggu depan |
| Korelasi total mingguan 2024 vs 2025 | 0,051 | tidak ada musiman |
| Korelasi pembelian (stok masuk) vs permintaan | ≈ 0,00 | restock tak terkait permintaan |

Artinya data sintetis ini tidak memuat pola yang bisa dipelajari. Pipeline-nya benar dan siap, tetapi **akurasi prediksi tidak dapat melampaui "rata-rata"**.

## 9. Keterbatasan
* **Sinyal data lemah** (lihat §8.4): prediksi permintaan ≈ rata-rata mingguan barang. Jangan mengklaim model "akurat"; klaim yang benar adalah "menghasilkan estimasi rata-rata dan cadangan pengaman yang konsisten".
* **Klasifikasi "laris" belum layak untuk keputusan bisnis** (ROC-AUC ≈ 0,5). Endpoint tetap disediakan untuk memenuhi kebutuhan integrasi dan siap dilatih ulang pada data yang lebih informatif.
* **Saldo stok pada data tidak valid** → stok saat ini harus dikirim aplikasi (Firestore), bukan dihitung model.
* **Data sintetis dan pendek** (2 tahun): belum teruji pada pola nyata (musim hujan, Lebaran, promosi).
* **Rekomendasi mengandaikan permintaan stasioner** dan memakai satu σ untuk semua barang.
* **Fitur generatif belum diuji dengan API key asli** pada saat dokumen ini ditulis; jalur sukses & semua jalur error diuji dengan *mock* (lihat §12). Uji manual dengan key asli tercantum di §11.

## 10. REST API
Dokumentasi interaktif (Swagger): `http://localhost:8000/docs`

| Metode & path | Fungsi |
|---|---|
| `GET /health` | status model & konfigurasi Gemini |
| `GET /model/info` | model terpilih, periode data, metrik uji |
| `POST /predict/demand` | prediksi permintaan minggu depan (unit) |
| `POST /predict/laris` | probabilitas barang laris minggu depan |
| `POST /recommend/restock` | status stok + jumlah beli yang disarankan |
| `POST /generate/stock-summary` | ringkasan generatif untuk 1–30 barang (Gemini, dengan fallback) |

**Input barang** (dibentuk backend FS dari Firestore). `penjualan_8_minggu_terakhir` urut **terlama → terbaru** (elemen terakhir = minggu lalu).

```json
{
  "kode_barang": "BRG-019",
  "nama_barang": "Oli Texal 1 liter",
  "kategori": "Oli",
  "harga_beli": 50000,
  "harga_jual": 61000,
  "stok_minimum": 4,
  "penjualan_8_minggu_terakhir": [2, 0, 3, 4, 1, 2, 5, 3],
  "rata_rata_mingguan_historis": 2.4,
  "tanggal_target": "2026-01-05"
}
```
`tanggal_target` opsional (default: minggu berjalan). `/recommend/restock` dan `/generate/stock-summary` menambah `stok_saat_ini` (wajib), `lead_time_minggu` (default 1) dan `cakupan_minggu` (default 4). Kategori valid: Aki, Ban, Cvt, Filter, Kelistrikan, Mesin, Oli, Rem, Seal & Paking, Spare Part Umum, Suspensi.

**Contoh**
```bash
curl -s -X POST localhost:8000/recommend/restock -H 'Content-Type: application/json' -d '{
  "kode_barang":"BRG-019","nama_barang":"Oli Texal 1 liter","kategori":"Oli","harga_beli":50000,"harga_jual":61000,
  "stok_minimum":4,"penjualan_8_minggu_terakhir":[2,0,3,4,1,2,5,3],"rata_rata_mingguan_historis":2.4,"stok_saat_ini":3}'
```
```json
{"kode_barang":"BRG-019","status":"KRITIS","stok_saat_ini":3,"stok_minimum":4,
 "prediksi_permintaan_mingguan":2.52,"titik_pesan_ulang":6.5,"jumlah_rekomendasi_beli":14,
 "penjelasan":"Stok 3 <= stok minimum 4. Untuk menutup 4 minggu (prediksi 2.5 unit/minggu + cadangan 6.1) disarankan membeli 14 unit.", "...": "..."}
```

**Format error seragam**
```json
{"error": {"code": "VALIDATION_ERROR", "message": "Input tidak valid.",
           "details": [{"field": "penjualan_8_minggu_terakhir", "message": "List should have at least 8 items after validation, not 2"}]}}
```
| Status | Kapan |
|---|---|
| 200 | sukses (termasuk fallback generatif, dengan `peringatan`) |
| 422 | input tidak valid: field wajib hilang, tipe salah, nilai negatif/di luar batas, panjang riwayat ≠ 8, kategori tak dikenal, field tak dikenal |
| 404 / 405 | path / metode salah |
| 503 | artefak model belum ada (`MODEL_UNAVAILABLE`) |
| 500 | kesalahan tak terduga (tanpa membocorkan detail internal) |

## 11. Menjalankan
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m src.train                    # opsional: latih ulang -> models/, reports/
cp .env.example .env                   # isi GEMINI_API_KEY (https://aistudio.google.com/apikey)
uvicorn api.main:app --reload --port 8000
```
**Uji Gemini dengan key asli:** isi `GEMINI_API_KEY`, jalankan API, lalu kirim `POST /generate/stock-summary`; respons harus berisi `"sumber_teks": "gemini"`. Bila `peringatan` menyebut nama model tidak ditemukan, sesuaikan `GEMINI_MODEL` dengan daftar model di dokumentasi Gemini API.

**Colab:** `git clone <repo>` → `%cd <repo>` → `!pip install -r requirements.txt` → buka `notebooks/01_preprocessing_dan_modeling.ipynb`.

> Artefak model (`models/*.joblib`) bergantung pada versi scikit-learn (tercatat di `models/metadata.json`: 1.9.1). Jika versi berbeda, jalankan `python -m src.train` agar model dibuat ulang.

## 12. Pengujian
```bash
python -m pytest -q
```
| File | Yang diuji |
|---|---|
| `tests/test_model.py` | split waktu tidak tumpang-tindih; tidak ada kebocoran (lag_1 = permintaan minggu sebelumnya); cleaning; **model diuji pada periode test yang tidak dipakai training** (MAE lebih baik dari baseline minggu-lalu & rata-rata 4 minggu, tidak lebih buruk dari konstanta; probabilitas valid); **fitur API identik dengan fitur training** |
| `tests/test_api.py` | input **valid** (semua endpoint, logika restock); input **tidak valid** (field hilang, tipe salah, negatif, di luar batas, panjang riwayat salah, kategori asing, field asing, JSON rusak, path/metode salah, model tak tersedia → 503); **error handling generatif** (sukses, tanpa key, rate limit + retry, key salah tanpa retry, nama model salah, error sementara lalu sukses, respons kosong, timeout, validasi input, prompt injection) |

## 13. Struktur repo
```
├── README.md
├── requirements.txt · .env.example · .gitignore
├── data/raw/                 # dataset bersih dari tim DS
├── notebooks/01_preprocessing_dan_modeling.ipynb
├── src/
│   ├── preprocessing.py      # cleaning, panel mingguan, fitur (dipakai juga oleh API)
│   ├── modeling.py           # katalog model, metrik, perbandingan, simpan artefak
│   └── train.py              # python -m src.train
├── api/
│   ├── main.py               # FastAPI + error handler
│   ├── schemas.py            # kontrak request/response (Pydantic)
│   ├── model_service.py      # muat model, prediksi, aturan restock
│   └── genai_service.py      # Gemini + retry + fallback
├── models/                   # regressor.joblib, classifier.joblib, metadata.json
├── reports/                  # metrics_*.csv, cleaning_report.csv, figures/
└── tests/
```

## 14. Referensi
* Dokumen *Asah 2026 — Use Case UMKM AbanXku* dan *Project Plan A26-CS049* (Dicoding Asah 2026).
* Dataset sintetis Bengkel Terus Jaya Motor dan notebook analisis tim DS (wrangling, EDA).
* scikit-learn: https://scikit-learn.org · FastAPI: https://fastapi.tiangolo.com · Pydantic: https://docs.pydantic.dev
* Gemini API (Google AI for Developers): https://ai.google.dev/gemini-api/docs
* Hyndman & Athanasopoulos, *Forecasting: Principles and Practice* (evaluasi deret waktu & split berbasis waktu): https://otexts.com/fpp3/
* Kebijakan persediaan (s, S) dan cadangan pengaman: Silver, Pyke & Thomas, *Inventory and Production Management in Supply Chains*.
