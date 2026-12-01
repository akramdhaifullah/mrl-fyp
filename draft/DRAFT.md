BAB I
PENDAHULUAN

1.1 Latar Belakang

Kecelakaan lalu lintas yang menimbulkan korban luka dan jiwa merupakan persoalan kesehatan masyarakat serta pembangunan global, khususnya dalam mendukung pencapaian target Sustainable Development Goals (SGDs) poin 3.6 untuk menekan angka korban jiwa di jalan raya serta meminimalisir kerugian sosio-ekonomi masyarakat. World Health Organization (WHO) melaporkan sekitar 1,19 juta kematian akibat kecelakaan lalu lintas pada 2021. Kecelakaan lalu lintas juga menjadi penyebab utama kematian pada anak dan remaja berusia 5–29 tahun serta menempati urutan ke-12 sebagai penyebab kematian pada seluruh kelompok usia [1]. Dalam tingkat nasional, jumlah korban kecelakaan lalu lintas tercatat sebanyak 25.266 pada 2021 dan 94.617 pada Januari–September 2022 [2]. Untuk merancang strategi pencegahan dan mengurangi jumlah korban, faktor-faktor yang berkontribusi terhadap kecelakaan lalu lintas perlu diidentifikasi.
Kelelahan saat mengemudi dapat menurunkan kewaspadaan, memperlambat waktu reaksi, serta mengganggu pengambilan keputusan dan kendali kendaraan. Risiko kecelakaan juga meningkat ketika pengemudi kurang tidur, mengemudi dalam durasi panjang, atau berkendara pada malam hingga dini hari. Kelelahan dapat menyebabkan kantuk, mengurangi konsentrasi, dan menyulitkan pengemudi mempertahankan perhatian terhadap kondisi lalu lintas. Jika kelelahan tidak terdeteksi, pengemudi dapat keliru merespons perubahan kondisi jalan, keberadaan pengguna jalan lain, atau situasi yang menuntut tindakan cepat. Oleh karena itu, sistem yang mendeteksi kondisi mata dapat membantu mengenali tanda kantuk dan mendukung pencegahan kecelakaan akibat kelelahan.
Sejumlah penelitian telah menerapkan pendekatan deep learning dan model hibrida yang dilatih menggunakan MRL Eye Dataset untuk mendeteksi kantuk pada pengemudi, termasuk melalui klasifikasi kondisi mata dan deteksi perilaku menguap. Jahan et al. (2023) mengembangkan Convolutional Neural Network (CNN) khusus yang disebut model 4D dan membandingkan kinerjanya dengan arsitektur VGG16 dan VGG19 yang telah dilatih sebelumnya. Model 4D yang diusulkan memperoleh akurasi sebesar 97,53%, lebih tinggi dibandingkan dengan VGG16 (95,93%) dan VGG19 (95,03%) [3]. Selanjutnya, Lim et al. (2023) mengusulkan pendekatan CNN ensembel yang dikombinasikan dengan 68 titik penanda wajah (facial landmarks) dari Dlib untuk menganalisis kondisi mata dan perilaku menguap. Model ensembel yang dikembangkan memperoleh akurasi sekitar 97,4% untuk klasifikasi kondisi mata dan 96,5% untuk deteksi menguap [4].
Dixith et al. (2025) memperkenalkan pendekatan hibrida yang menggabungkan CNN khusus dengan Support Vector Machine (SVM), serta model berbasis transfer learning. Pendekatan CNN-SVM memperoleh akurasi validasi sebesar 99,7%, sedangkan model transfer learning mencapai 99,1% [5]. Pada penelitian lainnya, Ersoy et al. (2026) mengusulkan kerangka kerja deteksi kantuk pada pengemudi yang dipersonalisasi dengan membandingkan metode berbasis facial landmarks menggunakan ambang batas EAR dan MAR dengan metode klasifikasi kondisi mata dan perilaku menguap berbasis CNN. Hasil penelitian menunjukkan bahwa model CNN mencapai akurasi sebesar 99,1% untuk deteksi kondisi mata dan 98,8% untuk deteksi menguap [6]. Secara keseluruhan, penelitian-penelitian tersebut menunjukkan efektivitas berbagai pendekatan, termasuk arsitektur CNN, pembelajaran ensembel, dan analisis fitur wajah yang dipersonalisasi dalam mendeteksi kantuk pada pengemudi.
Walaupun demikian, hasil penelitian tersebut diraih menggunakan skema *image-level train/test split* secara acak sehingga citra dari subjek yang sama dapat tersebar di data latih dan data uji. Fenomena ini, yang dikenal sebagai *data leakage*, merupakan salah satu masalah metodologis yang dapat terjadi dalam klasifikasi berbasis CNN. Citra dari subjek yang sama dapat memiliki karakteristik visual serupa, seperti pola iris, morfologi kelopak mata, warna kulit, serta ciri yang dipengaruhi proses akuisisi, misalnya sudut kamera dan pencahayaan. Ciri-ciri tersebut dapat membuat model CNN mengenali ciri spesifik subjek alih-alih mempelajari representasi yang dapat membedakan kondisi mata terbuka dan tertutup pada subjek yang belum pernah ditemui. Kebocoran ini dapat mengurangi independensi data uji, membuat estimasi kinerja terlalu optimistis, dan membatasi kemampuan model untuk menggeneralisasi ke subjek baru.
Pemisahan data berdasarkan subjek (*subject-independent data splitting*) memastikan seluruh citra dari setiap individu hanya ditempatkan pada satu kelompok data (data latih atau data uji) dan memungkinkan evaluasi kemampuan generalisasi model yang lebih andal.

1.2 Rumusan Masalah

Rumusan masalah penelitian ini meliputi:
1. Seberapa besar perbedaan akurasi klasifikasi kondisi mata antara skema *random image-level train/test split* dan skema *subject-independent split*?
2. Apakah kinerja klasifikasi berbeda secara sistematis menurut jenis kelamin, penggunaan kacamata, tingkat pantulan cahaya, kondisi pencahayaan, dan jenis sensor setelah *data leakage* dikendalikan?
3. Apakah strategi mitigasi standar dengan kompleksitas rendah, seperti penyeimbangan distribusi sampel (balanced sampling) dan augmentasi data terarah (targeted augmentation), mampu mengurangi penurunan akurasi pada RQ1 dan kesenjangan kinerja antarkelompok pada RQ2, jika diuji secara terpisah maupun dalam kombinasi?

1.3 Tujuan Penelitian

Berdasarkan rumusan masalah yang telah diidentifikasi, tujuan penelitian ini adalah sebagai berikut:
1. Membandingkan akurasi klasifikasi kondisi mata antara skema *random image-level train/test split* dan skema *subject-independent split*.
2. Menganalisis perbedaan kinerja klasifikasi menurut jenis kelamin, penggunaan kacamata, tingkat pantulan cahaya, kondisi pencahayaan, dan jenis sensor setelah *data leakage* dikendalikan.
3. Mengevaluasi kemampuan penyeimbangan distribusi sampel (*balanced sampling*) dan augmentasi data terarah (*targeted augmentation*), secara terpisah maupun kombinasi, dalam mengurangi penurunan akurasi antara kedua skema pembagian data serta kesenjangan kinerja antarkelompok.

1.4 Batasan Masalah

Batasan masalah yang perlu diperhatikan dalam penelitian ini adalah sebagai berikut:
1. Dataset yang digunakan adalah MRL Eye Dataset yang berisi citra inframerah mata manusia.
2. Implementasi dilakukan menggunakan bahasa pemrograman Python dengan framework PyTorch.

BAB II
TINJAUAN PUSTAKA

2.1 Studi Literatur

Berbagai penelitian sebelumnya mengenai klasifikasi kondisi mata manusia menggunakan deep learning telah dilakukan dengan metode yang berbeda-beda. Tabel berikut menjelaskan ringkasan dari penelitian-penelitian tersebut yang digunakan sebagai referensi dalam penelitian ini.

|Penulis|Judul|Dataset|Metode|Hasil|
|------|-----|------|------|-----|
| | | | |

BAB III
METODOLOGI PENELITIAN

3.1 Rancangan Penelitian

Lorem ipsum dolor sit amet..

3.2 Dataset

Dataset yang digunakan pada penelitian ini menggunakan MRL Eye Dataset, sebuah dataset berskala besar yang berisi citra mata manusia yang dikembangkan oleh Machine Recognition Laboratory, VŠB – Technical University of Ostrava, Republik Ceko [7]. Dataset ini dirancang untuk mendukung penelitian di bidang deteksi mata, estimasi arah pandang, dan analisis frekuensi kedipan mata, khususnya dalam konteks perilaku pengemudi. Seluruh citra dalam dataset diakuisisi menggunakan kamera inframerah (*near-infrared*) pada kondisi nyata, sehingga merepresentasikan variasi lingkungan yang realistis.
Dataset terdiri dari 84.898 citra mata yang dikumpulkan dari 37 subjek berbeda (33 laki-laki dan 4 perempuan). Setiap citra dilengkapi dengan anotasi yang ditandai langsung pada nama file dengan format terstruktur, mencakup delapan atribut: identitas subjek, nomor citra, gender, penggunaan kacamata, kondisi mata, tingkat refleksi, kondisi pencahayaan, dan jenis sensor yang digunakan. Kondisi mata dianotasi dalam dua kelas, yaitu mata terbuka (*open*) dan mata tertutup (*closed*), yang menjadi label utama untuk tugas klasifikasi deteksi kantuk dalam penelitian ini. Gambar 3.2 mengilustrasikan hasil distribusi citra dari kondisi mata.
Berdasarkan hasil eksplorasi data, distribusi kelas kondisi mata relatif seimbang dengan 42.952 citra mata terbuka (50,6%) dan 41.946 citra mata tertutup (49,4%). Distribusi gender menunjukkan 63.173 citra (74,4%) berasal dari subjek laki-laki dan 21.725 citra (25,6%) dari subjek perempuan. Sebanyak 60.897 citra (71,7%) diambil tanpa kacamata, sedangkan 24.001 citra (28,3%) dengan kacamata. Terkait kondisi pencahayaan, 53.630 citra (63,2%) diperoleh pada pencahayaan buruk dan 31.268 citra (36,8%) pada pencahayaan baik. Variasi ini memungkinkan model yang dilatih untuk lebih robust terhadap perbedaan kondisi akuisisi. Gambar 3.3 menunjukkan contoh gambar mata tertutup dan mata terbuka dari subjek pria dan wanita, dengan dan tanpa kacamata. Hal ini menggambarkan variabilitas visual yang ada dalam dataset dan tantangan yang terkait dengan klasifikasi kondisi mata dalam kondisi penampilan yang berbeda.
Citra dalam dataset diakuisisi menggunakan tiga jenis sensor dengan resolusi yang berbeda, yaitu Intel RealSense SR300 dengan resolusi 640×480 piksel (70.142 citra; 82,6%), IDS Imaging dengan resolusi 1280×1024 piksel (11.992 citra; 14,1%), dan Aptina Imaging dengan resolusi 752×480 piksel (2.764 citra; 3,3%). Penggunaan beragam sensor ini menambah variasi resolusi dan karakteristik citra dalam dataset, sehingga model yang dilatih diharapkan mampu menggeneralisasi pada berbagai kondisi perangkat keras. Jumlah citra per subjek bervariasi antara 382 hingga 10.257 citra dengan rata-rata 2.295 citra per subjek, yang mengindikasikan adanya ketidakseimbangan jumlah sampel antar individu yang perlu dipertimbangkan dalam pembagian data pelatihan dan pengujian.

DAFTAR PUSTAKA

[1]	“Global status report on road safety 2023,” Geneva, 2023.
[2]	S. F. E. Mubalus, “ANALISIS FAKTOR-FAKTOR PENYEBAB KECELAKAAN LALU LINTAS DI KABUPATEN SORONG DAN PENANGGULANGANNYA,” SOSCIED, vol. 6, no. 1, pp. 182–197, Jun. 2023, Accessed: Nov. 14, 2025. [Online]. Available: https://www.poltekstpaul.ac.id/jurnal/index.php/jsoscied/article/view/624
[3]	I. Jahan et al., “4D: A Real-Time Driver Drowsiness Detector Using Deep Learning,” Electronics (Basel)., vol. 12, no. 1, p. 235, Jan. 2023, doi: 10.3390/electronics12010235.
[4]	B.-E. Belle Lim, K. W. Ng, and S. L. Ng, “Drowsiness Detection System Through Eye and Mouth Analysis,” JOIV : International Journal on Informatics Visualization, vol. 7, no. 4, p. 2489, Dec. 2023, doi: 10.62527/joiv.7.4.2288.
[5]	S. Vidyanathan Dixith, S. Jadhav, Y. Kim, and N. Jayakumar, “Deep Learning-Based Drowsiness Detection System for Driver’s Safety,” IEEE Access, vol. 13, pp. 154080–154102, 2025, doi: 10.1109/ACCESS.2025.3604728.
[6]	G. Ersoy, M. A. Tatar, E. Tonbul, and S. Kırbız, “Improving Driver Drowsiness Detection via Personalized EAR/MAR Thresholds and CNN-Based Classification,” 2026. [Online]. Available: https://arxiv.org/abs/2604.22479.
[7]	R. Fusek, “Pupil Localization Using Geodesic Distance,” in Advances in Visual Computing, G. Bebis, R. Boyle, B. Parvin, D. Koracin, M. Turek, S. Ramalingam, K. Xu, S. Lin, B. Alsallakh, J. Yang, E. Cuervo, and J. Ventura, Eds., Cham: Springer International Publishing, 2018, pp. 433–444. doi: 10.1007/978-3-030-03801-4_38.
