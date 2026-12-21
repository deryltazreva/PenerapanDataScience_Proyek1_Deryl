# Proyek Akhir: Menyelesaikan Permasalahan Perusahaan Jaya Jaya Maju

- **Nama**: Muhammad Deryl Tazreva Mukti
- **Email**: deryltazreva@student.ub.ac.id
- **Id Dicoding**: deryltazreva

## Business Understanding

**Jaya Jaya Maju** merupakan perusahaan multinasional yang telah berdiri sejak tahun 2000 dan memiliki lebih dari 1.000 karyawan yang tersebar di seluruh penjuru negeri. Meskipun telah berkembang menjadi perusahaan berskala besar, Jaya Jaya Maju masih menghadapi tantangan serius dalam pengelolaan sumber daya manusia, yang tercermin dari tingginya *attrition rate* (rasio jumlah karyawan yang keluar terhadap total karyawan) hingga melampaui angka 10%.

Tingginya *attrition rate* menimbulkan biaya rekrutmen dan *onboarding* yang tinggi, hilangnya pengetahuan institusional, serta terganggunya produktivitas tim. Oleh karena itu, manajer departemen HR membutuhkan analisis berbasis data untuk mengidentifikasi faktor-faktor utama pendorong *attrition*, sebuah *business dashboard* untuk memonitor indikator retensi secara berkala, serta sistem prediksi dini untuk mendeteksi karyawan yang berisiko tinggi keluar.

### Permasalahan Bisnis

1. Apa saja faktor demografi, pekerjaan, kompensasi, dan kepuasan kerja yang paling berpengaruh terhadap tingginya *attrition rate* di Jaya Jaya Maju (>10%)?
2. Bagaimana cara memonitor faktor-faktor penyebab *attrition* serta daftar karyawan berisiko tinggi secara visual dan terpusat bagi departemen HR?
3. Bagaimana membangun model *machine learning* yang dapat memprediksi risiko *attrition* karyawan secara akurat agar tim HR dapat melakukan intervensi retensi sebelum karyawan memutuskan keluar?

### Cakupan Proyek

Saya menganalisis data historis dan membangun dashboard untuk membantu tim HR menentukan prioritas retensi. Tahapan proyek meliputi:
1. **Data Understanding & Exploratory Data Analysis (EDA)**: Audit kualitas data (1.470 baris, 35 kolom) dan analisis faktor penyebab *attrition* pada 1.058 karyawan berlabel serta pemisahan 412 karyawan yang belum berlabel (`notebook.ipynb`).
2. **Data Preparation & Feature Engineering**: Pembersihan kolom konstan/pengidentifikasi (`EmployeeId`, `EmployeeCount`, `Over18`, `StandardHours`), pembuatan fitur rasio & indeks kepuasan (`src/features.py`), *stratified train-test split* (80:20), dan *preprocessing pipeline* (`StandardScaler` + `OneHotEncoder`).
3. **Modeling & Evaluation**: Perbandingan 5 algoritma klasifikasi (*Logistic Regression*, *Random Forest*, *Gradient Boosting*, *XGBoost*, *LightGBM*) menggunakan *5-Fold Stratified Cross-Validation*, optimasi *decision threshold*, serta evaluasi pada *hold-out test set* (ROC-AUC, PR-AUC, Confusion Matrix, dan interpretasi koefisien).
4. **Deployment Lokal (Script Prediksi)**: Penyimpanan model terbaik ke `models/attrition_model.joblib` dan penyediaan script CLI sederhana (`predict.py`) untuk memprediksi risiko karyawan baru maupun secara *batch* (CSV), termasuk pemberian skor risiko pada 412 karyawan yang belum berlabel (`data/employee_unlabeled_predictions.csv`).
5. **Business Dashboard (Metabase)**: Penyusunan database SQLite (`data/employee_dashboard.db`), pembuatan *dashboard* interaktif berisi 18 kartu, dan ekspor database aplikasi Metabase ke `metabase.db.mv.db`.

### Persiapan

**Sumber data:**
Dataset karyawan Jaya Jaya Maju dari repositori Dicoding: [dicoding_dataset/employee](https://github.com/dicodingacademy/dicoding_dataset/tree/main/employee) (`data/employee_data.csv`).

**Setup environment:**
1. Gunakan Python 3.13. Dari direktori proyek, buat *virtual environment* dan pasang dependensi dengan versi di [requirements.txt](requirements.txt).
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt
   ```
2. Jalankan [notebook.ipynb](notebook.ipynb) dengan kernel dari lingkungan tersebut untuk mengulang analisis, pelatihan model, dan pembuatan data dashboard. Untuk langsung mencoba prediksi, jalankan [predict.py](predict.py) dengan model yang sudah tersimpan di [models/attrition_model.joblib](models/attrition_model.joblib).
   ```powershell
   # Demo prediksi profil sampel dan Top 10 karyawan berisiko tinggi (data belum berlabel)
   python predict.py

   # Prediksi batch dari file CSV dan simpan hasilnya
   python predict.py --input data/employee_data.csv --output predictions.csv

   # Mode interaktif untuk mengecek risiko satu karyawan
   python predict.py --interactive
   ```
3. Jalankan dashboard dari direktori proyek dengan [Docker Compose](docker-compose.yml). Database dashboard sudah tersedia sehingga langkah ini dapat dijalankan langsung.
   ```powershell
   docker compose up -d
   docker compose logs -f metabase
   ```
   Compose memuat otomatis [ekspor Metabase](metabase.db.mv.db) ke volume pada penggunaan pertama dan memasang [database SQLite](data/employee_dashboard.db) di `/data/employee_dashboard.db`. Dashboard dapat dibuka setelah log menampilkan `Metabase Initialization COMPLETE`. Tekan `Ctrl+C` untuk keluar dari tampilan log.

   Jika sudah pernah menjalankan revisi ini, gunakan nama proyek Compose baru untuk menguji ekspor dengan volume baru. Contoh berikut memakai port 3001 agar dapat dijalankan saat port 3000 masih dipakai.
   ```powershell
   $env:METABASE_PORT = "3001"
   docker compose -p jjm-lokal-baru up -d
   docker compose -p jjm-lokal-baru logs -f metabase
   ```
   Untuk contoh ini, buka [dashboard lokal pada port 3001](http://localhost:3001/dashboard/2).

## Business Dashboard

Saya membuat **Jaya Jaya Maju - HR Attrition Monitoring Dashboard** di Metabase untuk memantau retensi. Sumber datanya adalah tabel historis karyawan berlabel (`employees_historical`) dan tabel hasil prediksi untuk karyawan tanpa label (`employees_risk_predictions`).

Buka [dashboard lokal](http://localhost:3000/dashboard/2) dan masuk menggunakan akun demo yang tersimpan dalam ekspor `metabase.db.mv.db`. Compose menggunakan image `metabase/metabase:v0.65.9.4`.

| Kredensial demo lokal | Nilai |
| --- | --- |
| Email | `root@mail.com` |
| Password | `JjmReview26!Local` |

Gunakan filter **Departemen** dan **Peran Pekerjaan** di bagian atas untuk memperbarui KPI dan grafik. Sebagai contoh, pilihan **Sales** mengubah KPI historis menjadi 319 karyawan berlabel, 66 karyawan keluar, dan attrition rate 20,69%. Hapus pilihan filter untuk kembali ke ringkasan perusahaan.

1. **Ringkasan eksekutif.** Ada **1.058 karyawan berlabel**, **179 karyawan keluar**, dan **attrition rate 16,92%**. KPI historis dan grafik rate hanya menghitung baris dengan `Attrition IS NOT NULL`. KPI **Prediksi High Risk** menampilkan 42 dari 412 karyawan belum berlabel.
2. **Perbandingan antarkelompok.** Grafik batang menampilkan attrition rate per status lembur, peran, departemen, frekuensi perjalanan dinas, jenjang, status pernikahan, keseimbangan kerja, kepuasan lingkungan, dan opsi saham. Rate tiap kategori memakai jumlah karyawan berlabel dalam kategori tersebut sebagai penyebut.
3. **Distribusi pendapatan dan masa kerja.** Histogram berkelompok membandingkan karyawan bertahan dan keluar pada interval pendapatan bulanan sebesar 2.000 dolar dan interval masa kerja lima tahun. Tiap kelompok status dijadikan 100% agar bentuk distribusi dapat dibandingkan. Grafik tambahan memperlihatkan rata-rata pendapatan per jenjang.
4. **Pemantauan risiko.** Grafik donat menampilkan 326 prediksi risiko rendah, 44 sedang, dan 42 tinggi. Tabel pelengkap menampilkan hingga 20 karyawan dengan skor tertinggi dari kategori risiko sedang dan tinggi untuk ditinjau HR.

![Jaya Jaya Maju - HR Attrition Monitoring Dashboard](deryltazreva-dashboard.png)

## Conclusion

Berdasarkan hasil eksplorasi data, analisis dashboard, dan pemodelan *machine learning*, faktor di bawah ini menunjukkan hubungan dengan attrition pada data historis. Hubungan ini membantu HR memilih area yang perlu ditinjau lebih lanjut.

1. **Tingkat Attrition Kritis**: Dari 1.058 karyawan dengan label historis, **179 karyawan (16,92%)** mengalami *attrition* (melampaui target batas perusahaan sebesar 10%). Sementara itu, 412 karyawan lainnya belum memiliki label status *attrition*.
2. **Faktor yang Berkaitan dengan Attrition Tinggi**
   - **Lembur (`OverTime`)**: Faktor terkuat secara statistik maupun operasional. Karyawan yang bekerja lembur mencatat *attrition rate* **31,92%**, hampir **3 kali lipat** dibanding karyawan yang tidak lembur (**10,79%**).
   - **Peran & Departemen**: **Sales Representative** memiliki *attrition rate* tertinggi (**43,10%**), disusul **Laboratory Technician** (**26,06%**) dan **Human Resources** (**20,00%**). Pada level departemen, **Sales** mencatat *attrition rate* tertinggi (**20,69%**, atau 66 dari 319 karyawan; berkontribusi 36,87% dari total kasus). Namun secara volume, departemen **Research & Development** menjadi penyumbang **jumlah kasus keluar terbanyak** yaitu **107 dari 179 kasus attrition (59,78%)** meskipun *attrition rate*-nya lebih rendah (**15,26%** dari 701 karyawan). Oleh karena itu, strategi retensi perlu memprioritaskan Sales (risiko per individu tertinggi) maupun R&D (volume kehilangan karyawan terbesar).
   - **Jenjang Awal & Kompensasi**: **Job Level 1** mengalami *attrition rate* **27,41%** dan menyumbang **108 dari 179 kasus keluar (60,3%)**. Pada histogram pendapatan bulanan, **51,40%** karyawan yang keluar berada di rentang **$2.000–$3.999**, dibanding **31,51%** karyawan yang bertahan. Karyawan tanpa kepemilikan saham (`StockOptionLevel = 0`) mencatat tingkat keluar **25,69%**.
   - **Keseimbangan Kerja & Kepuasan**: Karyawan dengan `JobInvolvement` rendah (**40,00%**), `WorkLifeBalance` rendah (**32,14%**), `EnvironmentSatisfaction` rendah (**27,27%**), dan `JobSatisfaction` rendah (**22,44%**) sangat rentan keluar.
   - **Perjalanan Dinas, Status Pernikahan, & Masa Kerja**. Karyawan yang sering bepergian dinas mencatat attrition rate **24,88%**, dan kategori `Single` mencatat **26,70%**. Histogram masa kerja menunjukkan bahwa **59,22%** karyawan yang keluar memiliki masa kerja **0–4 tahun**, dibanding **35,72%** karyawan yang bertahan.
3. **Kinerja & Interpretasi Bisnis Model Prediksi**: Model **Logistic Regression (`alpha=3.0`)** dengan *feature engineering* dan *threshold* terkalibrasi `0.27` mencapai performa terbaik pada *hold-out test set* dengan **ROC-AUC = 0,8442**, **PR-AUC = 0,6500**, **Accuracy = 80,19%**, **Recall = 63,89%**, dan **Precision = 44,23%**.
   - **Trade-off Recall vs Precision**: Dengan *Recall* 63,89% (mendeteksi 23 dari 36 kasus keluar aktual pada *test set*) dan *Precision* 44,23% (29 karyawan bertahan ikut terprediksi berisiko sebagai *false positive*), pendekatan ini memprioritaskan pencegahan kehilangan talenta kunci karena biaya *false negative* jauh lebih tinggi daripada intervensi suportif (*stay interview*, evaluasi beban lembur). Untuk menjaga efisiensi sumber daya HR, hasil prediksi pada 412 karyawan belum berlabel dibagi menjadi **42 karyawan *High Risk*** ($\ge 50\%$ probabilitas) untuk tindakan prioritas dan **44 karyawan *Medium Risk*** ($27\% - 50\%$ probabilitas) untuk pemantauan berkala.
   - **Pertimbangan Manusia**: Skor prediksi hanya digunakan sebagai bahan pertimbangan awal guna memberi dukungan dan evaluasi kondisi kerja; keputusan final tetap melalui pertimbangan manusia (*human-in-the-loop*).

### Rekomendasi Action Items

- **Pengendalian Lembur & Rotasi Perjalanan Dinas**: Lakukan audit distribusi beban kerja di divisi *Sales* dan *R&D* (khususnya posisi *Laboratory Technician*), batasi jam lembur berlebih, terapkan skema kompensasi lembur/cuti pengganti (*time-off in lieu*), serta rotasikan jadwal perjalanan dinas bagi karyawan `Travel_Frequently`.
- **Evaluasi Struktur Kompensasi & Insentif Job Level 1 / Sales Representative**: Tinjau ulang daya saing gaji pokok, skema komisi, serta perluas akses insentif jangka panjang (`StockOptionLevel` atau bonus retensi berbasis pencapaian) untuk karyawan *Job Level 1* yang menyumbang 60% total *attrition*.
- **Program Peningkatan Kepuasan Kerja, Work-Life Balance, & Onboarding**: Adakan *stay interview* rutin dan survei keterlibatan kerja berkala, lakukan intervensi manajerial pada unit dengan skor `EnvironmentSatisfaction` dan `WorkLifeBalance` rendah, serta perkuat program *mentoring* bagi karyawan baru di 2 tahun pertama masa kerja.
- **Operasionalisasi Sistem Peringatan Dini HR (`predict.py` + Metabase)**: Jadwalkan penilaian risiko kuartalan menggunakan `predict.py` dan pantau daftar prioritas di Metabase Dashboard agar tim HR dapat melakukan konseling karier dan penyesuaian beban kerja secara proaktif bagi kelompok *High Risk*.
