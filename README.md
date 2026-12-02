# Analisis Hubungan Berita Geopolitik terhadap Fluktuasi Nilai Tukar USD/IDR

Final project mata kuliah **Pemrosesan Bahasa Alami** (Ilmu Komputer UGM) oleh kelompok **Trio Bertiga**.

Proyek ini menguji hipotesis bahwa **berita geopolitik global membantu memprediksi pergerakan kurs USD/IDR harian**. Pipeline end-to-end menggabungkan dua modalitas: teks berita CNBC dan kurs JISDOR Bank Indonesia. Kontribusi fitur teks diukur lewat studi ablasi, mulai dari model time-series murni, lalu ditambah fitur NLP dasar (VADER, Loughran-McDonald, TF-IDF), hingga embedding transformer (FinBERT).

**Hasil singkat:** hipotesis **tidak didukung**. Tidak ada model TS + NLP yang konsisten mengalahkan baseline naive maupun model time-series saja. Penambahan fitur teks juga tidak memberi perbedaan yang signifikan secara statistik (lihat [Ringkasan Hasil](#ringkasan-hasil)).

📄 Laporan: [Google Docs](https://docs.google.com/document/d/1gSzEec034cF5-Nc7oC9RpcPgGYAbddeIT7HeYXylh-M/edit?usp=sharing)

---

## Tim

| Anggota | Peran utama |
|---|---|
| **Mikail Achmad** (24/542370/PA/23026), Project Manager | Akuisisi & cleaning kurs JISDOR, temporal alignment, formulasi target, split, naive baseline, fusion, studi ablasi, analisis error |
| **Widad Muhammad Rafi** (24/545635/PA/23190) | Scraping berita, align/merge, transformer embedding (FinBERT), eksperimen 2 label |
| **Pratama Nanindra Aji** (24/533677/PA/22604) | Cleaning & filtering teks, fitur NLP dasar, static embedding, LDA, XGBoost |

---

## Ringkasan Hasil

Semua angka berasal dari data uji (test). Metrik primer klasifikasi adalah **Macro-F1**, metrik primer regresi adalah **RMSE** (dalam rupiah).

### Formulasi utama: 3 kelas (NAIK / STABIL / TURUN), test 179 hari bursa

Sumber: `results/04b_ablasi_comparison.csv`, satu run dengan hyperparameter XGBoost identik.

| Model | Fitur | Macro-F1 | RMSE |
|---|---|---|---|
| Tebak acak (referensi) | – | ≈ 0,33 | – |
| Naive Majority-Class | – | 0,2005 | – |
| Naive Persistence / Random Walk | – | 0,3562 | 51,12 |
| **A**: TS saja | 4 fitur return & volatilitas | **0,3636** | 51,10 |
| **B**: TS + NLP dasar | + 11 leksikon + 50 TF-IDF SVD | 0,2612 | 50,91 |
| **C**: TS + FinBERT | + 50 komponen PCA FinBERT | 0,3835 | 50,97 |
| **C+**: semua fitur | B + C | 0,3404 | 50,92 |

Model tambahan:
- A+ (TS diperkaya + tuning): Macro-F1 0,3346, RMSE 50,81. Sumber: `05b_ts_tuned_*`.
- Early Fusion (TS + NLP dasar): Macro-F1 0,3291, RMSE 50,89. Sumber: `10_fusion_early_basic_*`.
- Late Fusion (TS + NLP dasar): Macro-F1 0,3192, RMSE 51,20. Sumber: `11_fusion_late_basic_*`.

### Eksperimen tambahan: 2 kelas (NAIK / TURUN), test 175 hari bursa

Sumber: `notebook/binary_classifier_naik_turun.ipynb`. Hari dengan perubahan kurs tepat Rp0 dikeluarkan (13 hari, 4 di antaranya di test).

| Model | XGBoost | LSTM |
|---|---|---|
| Naive Persistence | 0,5260 | 0,5260 |
| A: TS saja | 0,5079 | 0,5599 |
| B: TS + NLP dasar | 0,4944 | 0,5029 |
| C: TS + FinBERT | 0,5371 | **0,5652** |

> Skor 2 kelas **tidak bisa dibandingkan langsung** dengan skor 3 kelas. Batas tebak acak Macro-F1 di 2 kelas ≈ 0,50, sedangkan di 3 kelas ≈ 0,33. Nilai Cohen's kappa di eksperimen 2 kelas hanya 0,00–0,15.

### Uji signifikansi (`results/12_errcorr_*_summary.json`)

| Perbandingan vs TS saja | NLP membantu | NLP merusak | McNemar p | Korelasi error regresi |
|---|---|---|---|---|
| Early Fusion | 18 hari | 23 hari | 0,53 | 0,994 |
| Late Fusion | 31 hari | 38 hari | 0,47 | 0,9996 |

**Interpretasi:**
- Semua model berada di sekitar baseline naive dan batas tebak acak.
- Perbaikan RMSE terhadap random walk kurang dari 0,7%, dan sebagian besar setara dengan efek tren pelemahan rupiah.
- Hasil di atas berasal dari satu run (seed 42). Skor bisa bergeser cukup besar antar-seed, jadi selisih kecil antar-model sebaiknya tidak ditafsirkan sebagai keunggulan.

---

## Data

| | Berita | Kurs |
|---|---|---|
| Sumber | CNBC (bahasa Inggris), ditemukan via Google News RSS | JISDOR Bank Indonesia (`data/raw/Informasi Kurs Jisdor.xlsx`) |
| Periode | 1 Sep 2021 – 1 Sep 2026 | 1 Sep 2021 – 1 Sep 2026 |
| Jumlah | 9.500 hasil penelusuran → 7.800 berhasil di-scrape → **5.312** artikel bersih | **1.202** hari bursa (1.196 setelah lag & target) |
| Cakupan | 91,4% hari bursa memiliki ≥ 1 artikel, median 4 artikel/hari | – |

Kamus Loughran-McDonald (`data/raw/Loughran-McDonald_MasterDictionary_1993-2025.csv`) berasal dari Notre Dame SRAF.

---

## Pipeline

```
Google News RSS ─► scrape CNBC ─► cleaning & filtering ─┐
                                                        ├─► alignment (cutoff 10.00 WIB) ─► split 70/15/15 ─► fitur ─► model
JISDOR (BI) ─────► validasi & cleaning ─► target ───────┘
```

### Tugas 1: Akuisisi data & preprocessing

1. **Scraping** (`src/scrapping/Scrapping.ipynb`): Google News RSS dengan 20 kata kunci geopolitik/moneter dalam jendela 7 hari. Setiap URL CNBC diambil dengan `requests` + BeautifulSoup. Judul, waktu terbit, dan penulis diambil dari JSON-LD.
2. **Cleaning & filtering teks** (`src/cleaning/Cleaning_article.ipynb`):
   - Buang artikel bertemplat (pola judul).
   - Filter relevansi geopolitik: ±50 istilah; lolos jika ≥ 1 istilah di judul atau ≥ 2 istilah berbeda di judul + isi.
   - Buang outlier panjang (100 kata s.d. Q3 + 3×IQR).
   - Deduplikasi 4 lapis: URL, judul + tanggal, isi identik, cosine TF-IDF ≥ 0,90.
   - Normalisasi teks: entity HTML, Unicode NFKC, tanda kutip, hapus URL/email/boilerplate/dateline, `U.S.` → `US`.
   - Disimpan dua versi teks:
     - `title_clean` / `body_clean`: kapital, tanda baca, dan negasi dipertahankan (untuk VADER).
     - `title_bow` / `body_bow`: lowercase, tanpa angka, tanda baca, dan stopword; kata negasi dan "us" dipertahankan; tanpa stemming (untuk TF-IDF dan Loughran-McDonald).
3. **Cleaning kurs** (`src/jisdor/preprocess_jisdor.py`): parsing tanggal dan angka format Indonesia, cek rentang nilai, hapus tanggal ganda, urutkan kronologis.
4. **Temporal alignment** (`src/01_align_merge.ipynb`):
   - Daftar hari bursa diambil dari tanggal di data JISDOR, jadi libur otomatis tertangani.
   - Artikel dipasangkan dengan `merge_asof` ke hari bursa pertama yang batas waktunya (**10.00 WIB**) belum terlewati. Berita akhir pekan dan libur menumpuk ke hari bursa berikutnya.

### Tugas 2: Target, baseline & model gabungan awal

- **Target** (`src/jisdor/target_formulation.py`, `docs/target_formulation.md`):
  - Klasifikasi 3 kelas berdasarkan `pct_change` hari berikutnya: NAIK jika > +0,1%, TURUN jika < −0,1%, sisanya STABIL.
  - Regresi `kurs_besok`, dilatih pada selisih kurs.
  - Fitur hari t dipasangkan dengan label hari t+1 (`shift(-1)`).
- **Split** (`src/02_split_data.ipynb`): kronologis 70/15/15 (train 836, val 178, test 179 hari bursa di dataset model), dengan embargo 1 baris di setiap batas split.
- **Fitur NLP dasar** (`src/03_feature_extraction.ipynb`): 11 fitur leksikon harian (VADER + Loughran-McDonald + indikator `no_news`) dan TF-IDF harian yang di-fit di train lalu direduksi SVD menjadi 50 komponen.
- **Model** (`src/04_modeling.ipynb`, `src/models/xgb_*.py`): XGBoost TS-only, NLP-only, dan gabungan, dibandingkan dengan naive baseline (`src/models/naive_baseline*.py`).

### Tugas 3: Fitur lanjutan & multimodal

- **Static embedding** (`src/models/static_embeddings/`): Word2Vec, FastText, GloVe 100d (NLP-only).
- **Topic modeling** (`src/models/lda_nlp_only.py`, `notebook/lda_geopolitical_topics.ipynb`): LDA 8 topik + visualisasi t-SNE (`src/models/t_sne.py`).
- **Transformer** (`src/03b_transformer_embedding.ipynb`): FinBERT, mean-pooling per artikel, agregasi harian, PCA 50 komponen.
- **Fusion** (`src/models/fusion_early.py`, `src/models/fusion_late.py`).
- **Studi ablasi** (`src/04b_ablation_study.ipynb`): Model A / B / C / C+ dengan hyperparameter identik. Model A+ ada di `src/models/xgb_ts_tuned.py`, dan matriks terpadu di `src/models/build_ablation_matrix.py`.
- **Analisis error** (`src/models/error_correlation.py`): uji McNemar, korelasi error, dan daftar tanggal saat NLP membantu atau merusak.
- **Eksperimen tambahan** (`notebook/`):
  - Klasifikasi 2 label (`binary_classifier_naik_turun.ipynb`).
  - FinBERT + LSTM (`finbert_lstm_fusion_validation.ipynb`).
  - MiniLM vs FinBERT (`minilm_headline_embedding.ipynb`).
  - Seleksi judul dengan E5 (`e5_headline_relevance.ipynb`).

---

## Struktur Repositori

```
.
├── main.ipynb                      # master notebook Tugas 1–3 (alur lengkap, membaca cache)
├── data/
│   ├── raw/                        # JISDOR xlsx, kamus Loughran-McDonald, berita mentah
│   ├── interim/                    # hasil antara alignment
│   ├── processed/                  # cnbc_articles_clean, jisdor_clean/target, articles_aligned, daily_kurs/merged
│   ├── split/                      # articles_split, daily_kurs_split, split_info.json (70/15/15)
│   │                               # + train/val/test.csv (split 80/10/10 lama, lihat Catatan)
│   ├── features/                   # artefak model embedding & TF-IDF per split
│   └── feature_extracted/          # model_dataset(.csv / _transformer.csv), leksikon, TF-IDF, FinBERT, LDA, static embedding
├── src/
│   ├── scrapping/Scrapping.ipynb   # scraping CNBC via Google News RSS (Colab)
│   ├── cleaning/Cleaning_article.ipynb   # cleaning + filtering + dua versi teks (dipakai pipeline utama)
│   ├── jisdor/                     # preprocess, target, split, temporal_alignment (demo), visualisasi kurs
│   ├── 01_align_merge.ipynb        # alignment berita ↔ hari bursa
│   ├── 02_split_data.ipynb         # split kronologis + embargo
│   ├── 03_feature_extraction.ipynb # VADER, Loughran-McDonald, TF-IDF + SVD
│   ├── 03b_transformer_embedding.ipynb   # FinBERT + PCA
│   ├── 04_modeling.ipynb           # XGBoost gabungan awal (Tugas 2)
│   ├── 04b_ablation_study.ipynb    # studi ablasi A/B/C/C+ (Tugas 3)
│   ├── models/                     # naive baseline, xgb_*, fusion, LDA, static embedding, ablasi, error, metrik
│   ├── filtering/, preprocessing/  # pipeline teks alternatif (lihat Catatan)
│   └── visualization/              # plot perbandingan model
├── notebook/                       # eksperimen tambahan (2 label, LSTM, MiniLM, E5, LDA, static embedding, naive baseline)
├── results/                        # metrik (json/csv) & grafik; 00_tampilkan_semua_hasil.ipynb = dashboard
├── docs/                           # target_formulation.md, temporal_alignment_strategy.md, link laporan
├── output/pdf/                     # arsip laporan
└── requirements.txt
```

Prefix file di `results/`: `04` gabungan TS + NLP, `04b` ablasi, `05`/`05b` TS-only & tuned, `06` NLP-only, `07`–`09` static embedding, `10` LDA & early fusion, `11` late fusion, `12` analisis error.

---

## Cara Menjalankan

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Cara cepat:** buka `main.ipynb` dan jalankan dari atas. Sesi berat (scraping, FinBERT, GloVe, LDA) default membaca cache. Set `RUN_HEAVY = True` di Sesi 0 untuk menghitung ulang.

**Urutan manual** (dijalankan dari root repo):

| # | Langkah | Perintah / notebook |
|---|---|---|
| 1 | Scraping berita (opsional, berat) | `src/scrapping/Scrapping.ipynb` |
| 2 | Cleaning kurs & target | `python -m src.jisdor.preprocess_jisdor` lalu `python -m src.jisdor.target_formulation` |
| 3 | Cleaning & filtering berita | `src/cleaning/Cleaning_article.ipynb` |
| 4 | Alignment & split | `src/01_align_merge.ipynb` → `src/02_split_data.ipynb` |
| 5 | Fitur NLP dasar & FinBERT | `src/03_feature_extraction.ipynb` → `src/03b_transformer_embedding.ipynb` |
| 6 | Baseline & model | `python -m src.models.naive_baseline`, `python -m src.models.naive_baseline_regression`, `python -m src.models.xgb_ts_only`, `xgb_nlp_only`, `xgb_combined`, `xgb_ts_tuned` |
| 7 | Ablasi & fusion | `src/04b_ablation_study.ipynb`, `python -m src.models.fusion_early`, `python -m src.models.fusion_late` |
| 8 | Matriks ablasi & analisis error | `python -m src.models.build_ablation_matrix`, `python -m src.models.error_correlation` |
| 9 | Eksperimen Tugas 3 lain | `python -m src.models.static_embeddings.{word2vec,fasttext,glove}_nlp_only`, `python -m src.models.lda_nlp_only --n-topics 8`, `python -m src.models.t_sne` |

Setiap skript di `src/models/` punya opsi `--help` untuk mengubah path input/output dan hyperparameter. Contoh: GloVe bisa memakai arsip lokal dengan `--archive-path ... --no-download`, dan versi 1.000 dimensi tersedia di `python -m src.models.static_embeddings.gensim_1000d`.

---

## Catatan & Keterbatasan

- **Dua skema split.**
  - Model (Tugas 2–3) memakai split **70/15/15** dari `src/02_split_data.ipynb` (`model_dataset.csv`, kolom `split`).
  - File `data/split/{train,val,test}.csv` adalah split **80/10/10** lama dari `src/jisdor/split_dataset.py`. Angka naive baseline di `results/naive_baseline_*.json` (Macro-F1 0,3637, RMSE 57,47) berasal dari split ini, jadi **tidak sebanding** dengan hasil model. Untuk perbandingan, pakai baseline di `04b_ablasi_comparison.csv` (0,3562 / 51,12).
- **Cutoff alignment 10.00 WIB.** Sejak April 2021, JISDOR dibentuk dari transaksi 09.00–15.00 WIB dan terbit pukul 15.15 WIB. Cutoff 10.00 bersifat konservatif (aman dari leakage), bukan jam penetapan JISDOR. Fungsi `src/jisdor/temporal_alignment.py` (cutoff 16.00) hanya dipakai sebagai demo di `main.ipynb`, tidak masuk pipeline.
- **Pipeline teks alternatif.** `src/filtering/text_filtering.py` dan `src/preprocessing/text_preprocessing.py` (filter keyword ≥ 1 + lematisasi → `news_preprocessed.csv`) tidak dipakai untuk hasil model. Pipeline utama adalah `Cleaning_article.ipynb`. `main.ipynb` sesi 1.3 masih mengimpor `src/cleaning/text_cleaning.py` yang sudah dihapus, jadi sesi itu akan error jika `RUN_HEAVY = True`.
- **Matriks ablasi terpadu.** `results/ablation_matrix_tugas2_vs_tugas3.csv` mengambil Model A dari `05_ts_only` dan Model B dari `06_nlp_only` (model **NLP saja**), bukan dari run `04b`. Untuk perbandingan A/B/C yang adil, gunakan `04b_ablasi_comparison.csv`.
- `src/03a_feature_extraction.ipynb` identik dengan `src/03_feature_extraction.ipynb`.
- Seluruh hasil adalah satu jendela uji (179 hari bursa) dan satu seed. Evaluasi multi-seed atau walk-forward disarankan sebelum menarik kesimpulan dari selisih kecil antar-model.
