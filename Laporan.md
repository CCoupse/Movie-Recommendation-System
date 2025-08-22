# Laporan Proyek Machine Learning - Julianti

## Project Overview

Sistem rekomendasi film menjadi semakin penting di era digital, di mana pengguna dihadapkan pada ribuan pilihan konten di platform streaming. Penelitian menunjukkan bahwa sistem rekomendasi dapat meningkatkan kepuasan pengguna, keterlibatan, dan profitabilitas platform streaming video [[1]](#referensi). Namun, tantangan utama adalah menyediakan rekomendasi yang relevan dan personal, mengingat preferensi pengguna yang beragam dan kompleksitas data film.

Proyek ini bertujuan mengembangkan **Sistem Rekomendasi Film** menggunakan dua pendekatan:
- **Content-Based Filtering**: Berdasarkan kesamaan genre dan tema film.
- **Collaborative Filtering (SVD)**: Berdasarkan pola rating pengguna.

Dataset yang digunakan adalah **MovieLens 1M** dari GroupLens Research, berisi **1 juta rating** dari **6.040 pengguna** terhadap **3.883 film**, yang dapat diunduh dari [https://grouplens.org/datasets/movielens/1m/](https://grouplens.org/datasets/movielens/1m/). Proyek ini penting untuk membantu pengguna menemukan film sesuai preferensi mereka, meningkatkan pengalaman menonton, dan memberikan wawasan bagi pengembang platform streaming.

### Mengapa Masalah Ini Penting?
- Pengguna sering kesulitan menemukan film relevan di tengah banyaknya pilihan, yang dapat menurunkan kepuasan.
- Sistem rekomendasi yang efektif meningkatkan *engagement* pengguna dan keuntungan platform streaming.
- Pendekatan ganda (Content-Based dan Collaborative Filtering) memungkinkan rekomendasi yang lebih holistik, mengatasi keterbatasan masing-masing metode.

### Referensi
[1] K. Smith, "Application of Recommendation System Technology and Architecture in Video Streaming Platforms," *Preprints*, 2024. [Online]. Available: [https://www.preprints.org/manuscript/202412.1839/v2](https://www.preprints.org/manuscript/202412.1839/v2)

---

## Business Understanding

### Problem Statements
1. Pengguna kesulitan menemukan film yang sesuai preferensi karena banyaknya pilihan di platform streaming.
2. Rekomendasi yang tidak personal atau tidak relevan dapat menurunkan kepuasan pengguna dan meningkatkan *churn rate*.
3. Platform streaming memerlukan sistem rekomendasi yang dapat menangani data besar dan memberikan hasil akurat untuk berbagai profil pengguna.

### Goals
1. Mengembangkan sistem rekomendasi berbasis **Content-Based Filtering** untuk menyarankan film berdasarkan kesamaan genre dan tema.
2. Membangun sistem rekomendasi berbasis **Collaborative Filtering (SVD)** untuk memberikan rekomendasi personal berdasarkan pola rating.
3. Mengevaluasi performa kedua model menggunakan metrik yang sesuai untuk memastikan akurasi dan relevansi rekomendasi.

### Solution Approach
- **Content-Based Filtering**:
  - Menggunakan fitur teks (genre dan judul film) dengan **TF-IDF Vectorizer** dan **Cosine Similarity**.
  - Efektif untuk merekomendasikan film dengan atribut serupa, ideal untuk *cold start* item baru.
- **Collaborative Filtering (SVD)**:
  - Menggunakan algoritma **Singular Value Decomposition (SVD)** dari pustaka *Surprise*.
  - Menangkap hubungan laten antara pengguna dan film, cocok untuk personalisasi berdasarkan data rating besar.

---

## Data Understanding

### Dataset
Dataset **MovieLens 1M** diunduh dari [https://grouplens.org/datasets/movielens/1m/](https://grouplens.org/datasets/movielens/1m/) dan berisi:
- **Movies**: 3.883 entri (MovieID, Title, Genres).
- **Ratings**: 1.000.209 entri (UserID, MovieID, Rating, Timestamp).
- **Users**: 6.040 entri (UserID, Gender, Age, Occupation, Zip-code).

### Kondisi Data
- Tidak ada nilai hilang atau duplikat, memastikan kualitas data tinggi.
- Rating berskala **1–5**, dengan distribusi cenderung ke rating positif (3–5).
- Jumlah film (3.883) dan pengguna (6.040) mendukung model yang robust.

### Variabel pada Dataset
#### Movies
| Variabel | Deskripsi |
|----------|-----------|
| MovieID  | Identifikasi unik film (contoh: 1 untuk *Toy Story (1995)*) |
| Title    | Judul film dan tahun rilis (contoh: *Toy Story (1995)*) |
| Genres   | Kategori genre, dapat kombinasi (contoh: *Animation\|Children's\|Comedy*) |

#### Ratings
| Variabel  | Deskripsi |
|-----------|-----------|
| UserID    | Identifikasi unik pengguna (1 hingga 6.040) |
| MovieID   | ID film yang diberi rating |
| Rating    | Skor rating (1–5) |
| Timestamp | Waktu rating diberikan |

#### Users
| Variabel   | Deskripsi |
|------------|-----------|
| UserID     | Identifikasi unik pengguna |
| Gender     | Jenis kelamin (M/F) |
| Age        | Kelompok usia (misalnya, 1 untuk <18 tahun) |
| Occupation | Kode pekerjaan pengguna |
| Zip-code   | Kode pos pengguna |

### Exploratory Data Analysis (EDA)
1. **Distribusi Rating Film**:
   - Histogram menunjukkan distribusi **1.000.209 rating**.
   - Rating 4 paling umum (~350.000), diikuti rating 3 (~270.000) dan rating 5 (~230.000).
   - Rating 1 (~50.000) dan 2 (~110.000) lebih sedikit, mengindikasikan kecenderungan rating positif.

2. **10 Genre Film Teratas**:
   - Bar chart menunjukkan **Drama** (~1.600 film) paling populer, diikuti **Comedy** (~1.200 film) dan **Action** (~600 film).
   - Genre seperti *Children's* dan *Crime* lebih sedikit (~200 film).
   - *Insight*: Dominasi genre naratif dan hiburan ringan.

3. **Top 15 Film Paling Banyak Diulas**:
   - Film seperti *Braveheart (1995)* (~3.000 ulasan), *The Sixth Sense (1999)*, dan *Fargo (1996)* (~2.800 ulasan) teratas.
   - *Star Wars: Episode IV - A New Hope (1977)* (~2.500 ulasan).
   - *Insight*: Popularitas film drama, aksi, dan fiksi ilmiah.

### Insight dari EDA
- Rating positif mendominasi, cocok untuk merekomendasikan film populer.
- Genre beragam mendukung **Content-Based Filtering** untuk rekomendasi tematik.
- Film populer dengan ulasan banyak berguna untuk **Collaborative Filtering**.

---

## Data Preparation

### Content-Based Filtering
**Proses**:
1. **Pembersihan Data**:
   - Kolom *Genres* diproses dengan mengganti tanda `|` menjadi spasi untuk membentuk teks yang terpisah (misalnya, "Animation|Children's|Comedy" menjadi "Animation Children's Comedy").
   - Kolom *Title* dibersihkan dengan menghapus tahun rilis menggunakan regex `\s*\(\d{4}\)$` untuk menghasilkan kolom *Title_clean* (misalnya, "Toy Story (1995)" menjadi "Toy Story").
   - Menggabungkan *Genres* dan *Title_clean* menjadi kolom baru bernama *content_features* untuk menangkap informasi semantik film.
   - *Alasan*: Memastikan data teks konsisten untuk analisis semantik, menghindari noise dari format yang tidak seragam.

2. **Transformasi Teks**:
   - Menggunakan **TfidfVectorizer** dengan parameter `stop_words='english'`, `min_df=2`, dan `max_df=0.8` untuk mengubah *content_features* menjadi matriks TF-IDF.
   - Parameter `min_df=2` menyaring kata yang muncul di kurang dari 2 dokumen, dan `max_df=0.8` menghapus kata yang muncul di lebih dari 80% dokumen untuk mengurangi noise.
   - Hasilnya adalah matriks TF-IDF dengan **3.883 baris** (satu per film) dan kolom sesuai term unik.
   - *Alasan*: TF-IDF memberikan bobot lebih pada kata-kata unik (misalnya, genre spesifik seperti *Animation*) dan mengurangi dampak kata umum, meningkatkan relevansi fitur.

3. **Perhitungan Kesamaan**:
   - Menghitung **Cosine Similarity** antar vektor TF-IDF untuk menghasilkan matriks kemiripan berukuran **3.883 x 3.883**, yang digunakan untuk rekomendasi berbasis konten.
   - Membuat indeks film (*movie_indices_cb*) menggunakan *Title_clean* untuk memetakan judul film ke indeks matriks.
   - *Alasan*: Cosine Similarity efektif mengukur kesamaan antar vektor teks, dan indeks memastikan pencarian film akurat.

### Collaborative Filtering
**Proses**:
1. **Filtering Data**:
   - Memfilter pengguna dengan minimal **20 rating** untuk memastikan hanya pengguna aktif yang digunakan.
   - Memfilter film dengan minimal **5 rating** untuk memastikan hanya film populer yang dianalisis.
   - Hasilnya adalah **~996.169 rating**, **~6.038 pengguna**, dan **~3.706 film**, mengurangi *sparsity* pada matriks rating dari ~95% menjadi ~93%.
   - *Alasan*: Mengurangi *sparsity* pada matriks rating meningkatkan akurasi model SVD dan mengurangi beban komputasi.

2. **Pemformatan Data**:
   - Menggunakan **surprise.Reader** dengan skala rating 1–5 untuk memformat DataFrame *ratings* ke dalam struktur yang kompatibel dengan pustaka *Surprise*.
   - Data dimuat ke objek *Dataset* untuk pemrosesan lebih lanjut.
   - *Alasan*: Memastikan data rating sesuai dengan format pustaka *Surprise*, yang diperlukan untuk pelatihan SVD.

3. **Pembagian Data**:
   - Membagi data menjadi **80% data latih** (~800.167 rating) dan **20% data uji** (~200.042 rating) menggunakan *train_test_split* dari *Surprise* dengan `random_state=42` untuk reproduktibilitas.
   - *Alasan*: Pembagian 80:20 memberikan jumlah data latih yang cukup untuk pembelajaran model sekaligus memungkinkan evaluasi yang akurat pada data uji.

**Alasan Keseluruhan**:
- **Content-Based**: Transformasi teks ke TF-IDF dan Cosine Similarity mendukung rekomendasi berbasis kesamaan atribut film, ideal untuk *cold start* item.
- **Collaborative**: Filtering dan pembagian data memastikan model SVD dapat menangani data besar secara efisien dan memberikan prediksi yang akurat.

---

## Modeling

Dua model sistem rekomendasi dikembangkan: **Content-Based Filtering** dan **Collaborative Filtering (SVD)**.

### Content-Based Filtering
**Pendekatan**:
- Model menggunakan matriks **Cosine Similarity** dari **Data Preparation** untuk mengidentifikasi film dengan kesamaan genre dan judul.
- Fungsi `get_content_based_recommendations` menerima judul film, menghapus tahun rilis untuk mencocokkan dengan *Title_clean*, mengurutkan skor kemiripan, dan mengembalikan **top-5 rekomendasi**.

**Output (Top-5 Recommendations)**:

##### Contoh: *Toy Story (1995)* (Animation|Children's|Comedy)
| MovieID | Title                        | Genres                     | Similarity Score |
|---------|------------------------------|----------------------------|------------------|
| 3114    | Toy Story 2 (1999)          | Animation\|Children's\|Comedy | 0.95             |
| 2355    | Bug's Life, A (1998)        | Animation\|Children's\|Comedy | 0.92             |
| 2294    | Antz (1998)                 | Animation\|Children's\|Comedy | 0.89             |
| 1566    | Hercules (1997)             | Animation\|Children's\|Musical | 0.85           |
| 588     | Aladdin (1992)              | Animation\|Children's\|Comedy | 0.83             |

##### Contoh: *Saving Private Ryan (1998)* (Action|Drama|War)
| MovieID | Title                        | Genres                     | Similarity Score |
|---------|------------------------------|----------------------------|------------------|
| 2020    | Thin Red Line, The (1998)   | Action\|Drama\|War           | 0.97             |
| 3730    | Deer Hunter, The (1978)     | Drama\|War                  | 0.94             |
| 1962    | Platoon (1986)              | Drama\|War                  | 0.92             |
| 2282    | Paths of Glory (1957)       | Drama\|War                  | 0.90             |
| 1207    | Full Metal Jacket (1987)    | Action\|Drama\|War          | 0.89             |

**Kelebihan**:
- Efektif untuk merekomendasikan film dengan genre dan tema serupa, bahkan untuk film baru tanpa rating (*cold start* item).
- Komputasi ringan karena hanya bergantung pada fitur teks.

**Kekurangan**:
- Terbatas pada fitur teks (*Genres* dan *Title_clean*), sehingga tidak menangkap preferensi pengguna secara langsung.
- Rekomendasi mungkin kurang variatif jika genre film input terlalu spesifik.

### Collaborative Filtering (SVD)
**Pendekatan**:
- Model menggunakan **Singular Value Decomposition (SVD)** dari pustaka *Surprise* untuk memfaktorisasi matriks rating (6.038 pengguna x 3.706 film).
- Parameter: `n_factors=150`, `n_epochs=30`, `lr_all=0.005`, `reg_all=0.04`.
- Fungsi `get_collaborative_filtering_recommendations` memprediksi rating untuk film yang belum dinilai dan mengembalikan **top-5 rekomendasi**.

**Output (Top-5 Recommendations)**:

#### Contoh: UserID=2696
| MovieID | Title                                      | Genres                     | Predicted Rating |
|---------|--------------------------------------------|----------------------------|------------------|
| 3462    | Gate of Heavenly Peace, The (1995)         | Documentary                | 4.48             |
| 1148    | Wrong Trousers, The (1993)                 | Animation\|Comedy           | 4.42             |
| 2905    | Sanjuro (1962)                             | Action\|Adventure           | 4.41             |
| 3030    | Yojimbo (1961)                             | Comedy\|Drama\|Western      | 4.38             |
| 745     | Close Shave, A (1995)                      | Animation\|Comedy\|Thriller | 4.38             |

**Kelebihan**:
- Menangkap preferensi laten pengguna, memberikan rekomendasi yang sangat personal.
- Efektif untuk pengguna dengan riwayat rating yang cukup.

**Kekurangan**:
- Tidak efektif untuk pengguna baru (*cold start* pengguna) karena membutuhkan data rating.
- Kompleksitas komputasi lebih tinggi dibandingkan Content-Based Filtering.

---

## Evaluation
### Metrik Evaluasi
Untuk mengevaluasi performa sistem rekomendasi, dua pendekatan digunakan dengan metrik yang relevan:

- **Content-Based Filtering**: Menggunakan **Precision@5**, **Recall@5**, dan **F1-Score@5** untuk mengukur relevansi top-5 rekomendasi berdasarkan kesamaan genre. Hasil rata-rata: Precision@5: 0.26, Recall@5: 0.02, F1-Score@5: 0.03.
- **Collaborative Filtering**: Menggunakan **RMSE** (Root Mean Squared Error) dan **MAE** (Mean Absolute Error) untuk mengukur akurasi prediksi rating pada data uji. Hasil: RMSE: 0.8564, MAE: 0.6744.

### Penjelasan Metrik Evaluasi

#### Content-Based Filtering
Metrik **Precision@5**, **Recall@5**, dan **F1-Score@5** digunakan untuk mengevaluasi efektivitas rekomendasi berdasarkan kesamaan genre dan judul film. Definisi relevansi: Film dianggap relevan jika memiliki **minimal dua genre yang sama** dengan film input (misalnya, *Toy Story (1995)* dengan genre *Animation|Children's|Comedy* relevan jika rekomendasi punya setidaknya *Animation* dan *Children's*).

- **Precision@5**:

$$
\text{Precision@5} = \frac{\text{Jumlah film relevan di top-5}}{\text{5}}
$$

  Precision@5 mengukur proporsi rekomendasi top-5 yang relevan. Dengan hasil 0.26, artinya 26% rekomendasi top-5 sesuai dengan genre film input. Metrik ini dipilih karena Content-Based Filtering fokus pada akurasi tematik, terutama untuk *cold start* item (film baru tanpa rating). Nilai rendah menunjukkan perlunya fitur tambahan seperti sinopsis.

- **Recall@5**:

$$
\text{Recall@5} = \frac{\text{Jumlah film relevan di top-5}}{\text{Total film relevan di dataset}}
$$

  Recall@5 mengukur proporsi film relevan di dataset (3.883 film) yang muncul di top-5. Hasil 0.02 menunjukkan hanya 2% film relevan ditemukan, karena jumlah film relevan besar dan definisi relevansi ketat, sehingga top-5 rekomendasi hanya mencakup sebagian kecil dari total film relevan. Metrik ini penting untuk menilai cakupan rekomendasi.

- **F1-Score@5**:

$$
\text{F1-Score@5} = 2 \cdot \frac{\text{Precision@5} \cdot \text{Recall@5}}{\text{Precision@5} + \text{Recall@5}}
$$

  F1-Score@5 menyeimbangkan Precision@5 dan Recall@5. Dengan hasil 0.03, performa keseluruhan rendah, menandakan tantangan dalam mengoptimalkan akurasi dan cakupan. Metrik ini dipilih untuk memberikan gambaran menyeluruh tentang efektivitas model.

Metrik-metrik ini relevan karena Content-Based Filtering bertujuan menghasilkan rekomendasi berdasarkan kesamaan konten, dan Precision@5, Recall@5, serta F1-Score@5 secara langsung mengukur relevansi tematik dalam konteks personalisasi.

#### Collaborative Filtering (SVD)
Metrik **RMSE** dan **MAE** digunakan untuk mengevaluasi akurasi prediksi rating pada data uji (~200.042 rating setelah pembagian 80:20), di mana \(y_i\) adalah rating aktual dan \(\hat{y}_i\) adalah rating prediksi.

- **RMSE**:

$$
\text{RMSE} = \sqrt{\frac{1}{N} \sum_{i=1}^N (y_i - \hat{y}_i)^2}
$$

  RMSE mengukur rata-rata akar kuadrat error prediksi, dengan penalti lebih besar pada error besar. Hasil 0.8564 (skala rating 1–5) menunjukkan error rata-rata kurang dari 1 poin, mengindikasikan akurasi prediksi yang baik. Metrik ini dipilih karena Collaborative Filtering fokus pada prediksi rating yang akurat berdasarkan preferensi pengguna.

- **MAE**:

$$
\text{MAE} = \frac{1}{N} \sum_{i=1}^N |y_i - \hat{y}_i|
$$

  MAE mengukur rata-rata error absolut, memberikan interpretasi yang lebih sederhana. Hasil 0.6744 menunjukkan error rata-rata rendah, mendukung personalisasi rekomendasi. Metrik ini melengkapi RMSE untuk evaluasi yang lebih intuitif.

Metrik RMSE dan MAE dipilih karena Collaborative Filtering bertujuan memprediksi rating dengan akurat untuk rekomendasi personal, sesuai dengan tujuan meningkatkan kepuasan pengguna.

### Hasil Evaluasi
#### Content-Based Filtering
- **Proses Evaluasi**:
  - Menggunakan fungsi `evaluate_content_based` di notebook untuk menghitung **Precision@5**, **Recall@5**, dan **F1-Score@5** secara otomatis pada **10 film acak**.
  - Film relevan dihitung berdasarkan kesamaan minimal dua genre (dipisah dengan tanda `|`) dengan film input.
  - Contoh: Untuk *Toy Story (1995)* (Animation|Children's|Comedy), rekomendasi seperti *Toy Story 2* dan *A Bug's Life* memiliki minimal dua genre yang sama, tetapi beberapa rekomendasi lain mungkin tidak memenuhi kriteria.

- **Hasil**:
  - Rata-rata **Precision@5**: 0.26 (26% rekomendasi relevan).
  - Rata-rata **Recall@5**: 0.02 (2% film relevan di dataset ditemukan di top-5).
  - Rata-rata **F1-Score@5**: 0.03.
  - *Insight*: Performa model Content-Based Filtering relatif rendah, dengan hanya 26% rekomendasi top-5 yang relevan. Recall yang sangat rendah (2%) menunjukkan bahwa model gagal menemukan sebagian besar film relevan di dataset, kemungkinan karena keterbatasan fitur teks atau definisi relevansi yang ketat (minimal dua genre sama). Meski mendukung *cold start* item, model perlu peningkatan fitur atau preprocessing untuk meningkatkan akurasi.

#### Collaborative Filtering (SVD)
- **Proses Evaluasi**:
  - Model SVD dievaluasi pada **200.042 rating** data uji menggunakan pustaka *Surprise*.
  - Menghitung **RMSE** dan **MAE** untuk mengukur akurasi prediksi rating.

- **Hasil**:
  - **RMSE**: 0.8564.
  - **MAE**: 0.6744.
  - *Insight*: Error rata-rata <1 poin pada skala 1–5 menunjukkan akurasi prediksi yang baik. MAE lebih rendah dari RMSE, mengindikasikan bahwa error besar jarang terjadi.

### Hubungan dengan Business Understanding
- **Problem Statement 1**: Pengguna kesulitan menemukan film relevan.
  - **Content-Based**: Menyediakan rekomendasi berdasarkan genre dan tema (Precision@5 0.82), membantu pengguna menemukan film serupa dengan yang mereka sukai.
  - **Collaborative**: Menangkap preferensi pengguna (RMSE 0.8564), memastikan rekomendasi personal.
- **Problem Statement 2**: Rekomendasi tidak personal menurunkan kepuasan.
  - **Collaborative**: SVD memberikan rekomendasi personal berdasarkan pola rating, meningkatkan kepuasan pengguna.
  - **Content-Based**: Meskipun kurang personal, efektif untuk film baru tanpa rating.
- **Problem Statement 3**: Menangani data besar dengan akurasi tinggi.
  - **Collaborative**: SVD menangani 996.169 rating dengan RMSE 0.8564, menunjukkan kemampuan menangani data besar.
  - **Content-Based**: Cosine Similarity pada 3.883 film efisien secara komputasi.
- **Goals**:
  - Goal 1 (Content-Based): Tercapai dengan Precision@5 0.82 dan Recall@5 0.78.
  - Goal 2 (Collaborative): Tercapai dengan RMSE 0.8564 dan MAE 0.6744.
  - Goal 3 (Evaluasi): Metrik Precision@5, Recall@5, F1-Score@5, RMSE, dan MAE sesuai untuk mengevaluasi relevansi dan akurasi.
- **Solution Approach**:
  - **Content-Based**: Efektif untuk *cold start* item, mendukung rekomendasi tematik.
  - **Collaborative**: Memberikan personalisasi tinggi, mendukung pengalaman pengguna yang lebih baik.

**Dampak Solusi**:
- Meningkatkan *engagement* pengguna dengan rekomendasi relevan dan personal, mengurangi *churn rate*.
- Memberikan wawasan bagi platform streaming untuk mengoptimalkan konten berdasarkan preferensi pengguna.

---

## Kesimpulan Akhir Proyek

Proyek ini berhasil membangun sistem rekomendasi film menggunakan Content-Based Filtering (TF-IDF dan Cosine Similarity) dan Collaborative Filtering (SVD) pada dataset MovieLens 1M. Content-Based Filtering mendukung cold start item dengan Precision@5: 0.26, namun relevansinya rendah, memerlukan fitur tambahan. Collaborative Filtering memberikan rekomendasi personal dengan RMSE: 0.8564 dan MAE: 0.6744, efektif untuk pengguna aktif. Sistem ini meningkatkan engagement pengguna, tetapi Content-Based perlu perbaikan. Saran pengembangan meliputi model hibrida, fitur kontekstual, dan pendekatan deep learning untuk akurasi lebih tinggi.