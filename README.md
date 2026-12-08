# HoaxDetection

## 1. Latar Belakang

Berita hoaks yang beredar menyebabkan pembaca berita kesusahan untuk membedakan berita hoaks dan non-hoaks. Masalah ini dapat diselesaikan dengan Natural Language Processing (NLP) karena berhubungan dengan pembacaan text, pemahaman konteks suatu kalimat, pengenalan pola, dan klasifikasi. Oleh karena itu, proyek ini akan menggunakan, membandingkan, dan melatih beberapa model NLP yang dapat membedakan berita hoaks dan non-hoaks dengan harapan pembaca berita (pengguna) tidak tertipu dengan berita hoaks yang sedang beredar.

### Rumusan Masalah:
- Bagaimana model-model NLP dapat mengklasifikasi berita hoaks dan non-hoaks?
- Bagaimana melatih (fine-tuning) model-model NLP untuk memahami bahasa dalam konteks berita?
- Bagaimana kualitas model-model NLP dalam mengklasifikasi berita hoaks dan non-hoaks setelah fine-tuning dibandingkan dengan sebelum fine-tuning?

### Model yang dibandingkan:
1. **BiLSTM (Bidirectional Long Short-Term Memory)** – Model yang membaca teks dari dua arah sehingga dapat memahami urutan, konteks, dan hubungan antar kata, serta dijadikan sebagai baseline.
2. **IndoBERT** – Model transformer self-attention yang memiliki pengetahuan bahasa indonesia dan akan di-fine-tune untuk mengklasifikasi berita hoaks dan non-hoaks.
3. **IndoBERT-DAPT** – DAPT pada IndoBERT-DAPT adalah Mask Language Modeling yang akan mengadaptasi pengetahuan yang dimiliki IndoBERT pada domain teks berita Indonesia,

Tujuan utama proyek ini adalah mengeksplorasi bagaimana perbedaan arsitektur dan penerapan domain adaptation memengaruhi performa model dalam mendeteksi berita hoaks berbahasa Indonesia.

### Hipotesis Awal:

IndoBERT-DAPT diharapkan dapat menghasilkan kualitas klasifikasi yang lebih baik dari IndoBERT.

## 2. Dataset

Dataset yang digunakan terdiri dari artikel berita berbahasa Indonesia yang dikumpulkan dari empat sumber:

| Sumber | Deskripsi | Label |
|---|---|---|
| ANTARA | Artikel berita dari ANTARA | Non-Hoaks (0) |
| Detik | Artikel berita dari Detik | Non-Hoaks (0) |
| Kompas | Artikel berita dari Kompas | Non-Hoaks (0) |
| TurnBackHoax | Artikel pemeriksaan fakta (fact-checking) | Hoaks (1) |

**Tautan Dataset:** [Tautan Dataset](https://www.kaggle.com/datasets/mochamadabdulazis/deteksi-berita-hoaks-indo-dataset?resource=download)

**Karakteristik Dataset:**
- Bahasa: Indonesia
- Tugas: Klasifikasi teks biner
- Fitur input: `clean_text`
- Target klasifikasi: `label`
- Label 0: Non-Hoaks
- Label 1: Hoaks

### Struktur Dataset

Dataset memiliki beberapa kolom berikut:

| Kolom | Deskripsi |
|---|---|
| `url` | URL artikel asli |
| `judul` | Judul berita |
| `narasi` | Isi artikel berita |
| `clean_text` | Teks yang telah melalui preprocessing dan digunakan sebagai input model |
| `label` | Label klasifikasi |
| `source` | Sumber artikel berita |

Dalam proses training, hanya `clean_text` dan `label` yang digunakan. Kolom lainnya dipertahankan sebagai metadata untuk pemeriksaan dan analisis data.

### Catatan Temuan:
- Judul pada label hoaks sudah diberi kata-kata yang mendukung bahwa berita tersebut adalah hoaks, seperti "[SALAH]", "[PENIPUAN]", "Tidak Benar", dll.
- Kebanyakan data yang berlabel asli sudah memiliki template pada narasinya, seperti "JAKARTA KOMPAS.com" dan "Jakarta (ANTARA)".
- Setiap sumber berita memiliki pola kalimat yang khas

## 4. Exploratory Data Analysis (EDA)

Exploratory Data Analysis dilakukan untuk memahami karakteristik dataset sebelum proses pengembangan model.

Analisis yang dilakukan meliputi:

- Distribusi label secara keseluruhan.
- Keseimbangan jumlah data antara kelas hoaks dan non-hoaks.
- Distribusi panjang teks.

## 5. Log Keputusan

[Tautan_Log_Keputusan](https://drive.google.com/file/d/1cA_7zagJJ-Iaj-kKuEakOwdDA19TyIqE/view?usp=drive_link)

## 6. Arsitektur Model

### 6.1 BiLSTM

BiLSTM digunakan sebagai baseline sequence-based deep learning model.
Model ini memproses urutan token dalam dua arah, yaitu maju dan mundur, untuk menangkap hubungan kontekstual dalam artikel berita berbahasa Indonesia.

**Konfigurasi:**
- Tokenizer: Keras TextVectorization
- Maximum sequence length: 100
- Batch size: 32
- Learning rate: 2e-5
- Epoch: 2 (konfigurasi yang dipilih)

**Model terlatih:** [Model BiLSTM](https://drive.google.com/drive/folders/12XrAZqF--ePcTxBbzCWjFTS0_OxlLnKj)

### 6.2 IndoBERT

IndoBERT digunakan sebagai model Transformer pretrained untuk klasifikasi teks.
Model bahasa Indonesia yang telah melalui proses pretraining kemudian di-fine-tuning menggunakan artikel berita berlabel agar dapat beradaptasi dengan tugas klasifikasi berita hoaks.

**Base model:** `indobenchmark/indobert-base-p2`

**Konfigurasi:**
- Tokenizer: BertTokenizer
- Maximum sequence length: 128
- Batch size: 16
- Learning rate: 2e-5
- Epoch: 3

**Pretrained model:** [IndoBERT Base P2](https://huggingface.co/indobenchmark/indobert-base-p2)

**Model hasil fine-tuning:** [Model IndoBERT](https://drive.google.com/drive/folders/1XM9V_E0pYdX82-rqi9FULGAy7d4Z8pc1)

### 6.3 IndoBERT-DAPT

IndoBERT-DAPT menerapkan Domain-Adaptive Pretraining sebelum proses supervised fine-tuning.

Proses ini terdiri dari dua tahap:

1. **Domain-Adaptive Pretraining:** Model IndoBERT pretrained dilatih kembali menggunakan teks berita berbahasa Indonesia tanpa label dengan pendekatan Masked Language Modeling (MLM).
2. **Supervised Fine-Tuning:** Model yang telah melalui DAPT kemudian di-fine-tuning menggunakan artikel berita berlabel hoaks dan non-hoaks untuk melakukan klasifikasi biner.

Pendekatan ini bertujuan untuk mengadaptasi representasi bahasa model terhadap karakteristik teks berita berbahasa Indonesia sebelum digunakan untuk tugas klasifikasi.

**Base model:** `indobenchmark/indobert-base-p2`

**Konfigurasi:**
- Tokenizer: BertTokenizer
- Maximum sequence length: 128
- Batch size: 16
- Learning rate: 2e-5
- Epoch fine-tuning: 3

**Model hasil DAPT:** [Model DAPT](https://drive.google.com/drive/folders/1mC1a57vClFl3Yg9rYw2lt7d6vOA9RFIL)

**Model hasil fine-tuning:** [Tautan Model IndoBERT-DAPT](https://drive.google.com/drive/folders/1bKi7Go_AsAF6iG-3PTC1IlwVwXkJNt9Q)

## 7. Log Eksperimen

[Tautan_Log_Eksperimen](https://drive.google.com/file/d/1kV8E9wo0ocxJ3PaZ8bUsc7VI8jBdy4nC/view?usp=drive_link)

## 8. Metrik Evaluasi

Ketiga model dievaluasi menggunakan dataset testing yang sama.

Metrik evaluasi yang digunakan meliputi:

| Metrik | Tujuan |
|---|---|
| Accuracy | Mengukur proporsi keseluruhan prediksi yang benar. |
| Precision | Mengukur berapa banyak artikel yang diprediksi sebagai hoaks dan benar-benar merupakan hoaks. |
| Recall | Mengukur berapa banyak artikel hoaks yang berhasil diidentifikasi oleh model. |
| F1-score | Mengukur keseimbangan antara precision dan recall. |
| Confusion Matrix | Menampilkan jumlah prediksi benar dan salah pada masing-masing kelas. |

F1-score digunakan sebagai metrik evaluasi utama karena mempertimbangkan keseimbangan antara precision dan recall.

Selain itu, dilakukan error analysis dengan memeriksa minimal 15 sampel data testing yang mengalami kesalahan klasifikasi, termasuk False Positive dan False Negative.

## 9. Hasil dan Perbandingan Model

Proyek ini membandingkan performa BiLSTM, IndoBERT, dan IndoBERT-DAPT pada dataset testing yang sama.

### Model Evaluation Results

| Model | Accuracy | Precision (Hoaks) | Recall (Hoaks) | F1-Score (Hoaks) | Macro F1 |
|---|---:|---:|---:|---:|---:|
| BiLSTM | 0.9804 | 0.9922 | 0.9678 | 0.9799 | 0.9804 |
| IndoBERT | **0.9937** | 0.9949 | **0.9924** | **0.9936** | **0.9937** |
| DAPT + IndoBERT | 0.9912 | **0.9957** | 0.9865 | 0.9911 | 0.9912 |

## 11. Keterbatasan



## 12. Pengembangan Selanjutnya



## 13. Referensi

