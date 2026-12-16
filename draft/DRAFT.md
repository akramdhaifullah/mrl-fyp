Analisis Skema Subject-Independent Split Terhadap Kinerja Klasifikasi Kondisi Mata pada MRL Eye Dataset menggunakan Deep Learning

BAB I
PENDAHULUAN

1.1 Latar Belakang

Kecelakaan lalu lintas yang menimbulkan korban luka dan jiwa merupakan persoalan kesehatan masyarakat serta pembangunan global, khususnya dalam mendukung pencapaian target Sustainable Development Goals (SGDs) poin 3.6 untuk menekan angka korban jiwa di jalan raya serta meminimalisir kerugian sosio-ekonomi masyarakat. World Health Organization (WHO) melaporkan sekitar 1,19 juta kematian akibat kecelakaan lalu lintas pada 2021. Kecelakaan lalu lintas juga menjadi penyebab utama kematian pada anak dan remaja berusia 5–29 tahun serta menempati urutan ke-12 sebagai penyebab kematian pada seluruh kelompok usia [1]. Dalam tingkat nasional, jumlah korban kecelakaan lalu lintas tercatat sebanyak 25.266 pada 2021 dan 94.617 pada Januari–September 2022 [2]. Untuk merancang strategi pencegahan dan mengurangi jumlah korban, faktor-faktor yang berkontribusi terhadap kecelakaan lalu lintas perlu diidentifikasi.

Kelelahan saat mengemudi dapat menurunkan kewaspadaan, memperlambat waktu reaksi, serta mengganggu pengambilan keputusan dan kendali kendaraan. Risiko kecelakaan juga meningkat ketika pengemudi kurang tidur, mengemudi dalam durasi panjang, atau berkendara pada malam hingga dini hari. Kelelahan dapat menyebabkan kantuk, mengurangi konsentrasi, dan menyulitkan pengemudi mempertahankan perhatian terhadap kondisi lalu lintas. Jika kelelahan tidak terdeteksi, pengemudi dapat keliru merespons perubahan kondisi jalan, keberadaan pengguna jalan lain, atau situasi yang menuntut tindakan cepat. Oleh karena itu, sistem yang mendeteksi kondisi mata dapat membantu mengenali tanda kantuk dan mendukung pencegahan kecelakaan akibat kelelahan.

Sejumlah penelitian telah menerapkan pendekatan deep learning dan model hibrida yang dilatih menggunakan MRL Eye Dataset untuk mendeteksi kantuk pada pengemudi, termasuk melalui klasifikasi kondisi mata dan deteksi perilaku menguap. Jahan et al. (2023) mengembangkan Convolutional Neural Network (CNN) khusus yang disebut model 4D dan membandingkan kinerjanya dengan arsitektur VGG16 dan VGG19 yang telah dilatih sebelumnya. Model 4D yang diusulkan memperoleh akurasi sebesar 97,53%, lebih tinggi dibandingkan dengan VGG16 (95,93%) dan VGG19 (95,03%) [3]. Selanjutnya, Lim et al. (2023) mengusulkan pendekatan CNN ensembel yang dikombinasikan dengan 68 titik penanda wajah (facial landmarks) dari Dlib untuk menganalisis kondisi mata dan perilaku menguap. Model ensembel yang dikembangkan memperoleh akurasi sekitar 97,4% untuk klasifikasi kondisi mata dan 96,5% untuk deteksi menguap [4].

Dixith et al. (2025) memperkenalkan pendekatan hibrida yang menggabungkan CNN khusus dengan Support Vector Machine (SVM), serta model berbasis transfer learning. Pendekatan CNN-SVM memperoleh akurasi validasi sebesar 99,7%, sedangkan model transfer learning mencapai 99,1% [5]. Pada penelitian lainnya, Ersoy et al. (2026) mengusulkan kerangka kerja deteksi kantuk pada pengemudi yang dipersonalisasi dengan membandingkan metode berbasis facial landmarks menggunakan ambang batas EAR dan MAR dengan metode klasifikasi kondisi mata dan perilaku menguap berbasis CNN. Hasil penelitian menunjukkan bahwa model CNN mencapai akurasi sebesar 99,1% untuk deteksi kondisi mata dan 98,8% untuk deteksi menguap [6]. Secara keseluruhan, penelitian-penelitian tersebut menunjukkan efektivitas berbagai pendekatan, termasuk arsitektur CNN, pembelajaran ensembel, dan analisis fitur wajah yang dipersonalisasi dalam mendeteksi kantuk pada pengemudi.

Walaupun demikian, hasil penelitian tersebut diraih menggunakan skema *random image-level split* sehingga citra dari subjek yang sama dapat tersebar di data latih dan data uji. Fenomena ini, yang dikenal sebagai *data leakage*, merupakan salah satu masalah metodologis yang dapat terjadi dalam klasifikasi berbasis CNN. Citra dari subjek yang sama dapat memiliki karakteristik visual serupa, seperti pola iris, morfologi kelopak mata, warna kulit, serta ciri yang dipengaruhi proses akuisisi, misalnya sudut kamera dan pencahayaan. Ciri-ciri tersebut dapat membuat model CNN mengenali ciri spesifik subjek alih-alih mempelajari representasi yang dapat membedakan kondisi mata terbuka dan tertutup pada subjek yang belum pernah ditemui, sehingga dapat mengurangi independensi data uji, membuat estimasi kinerja terlalu optimistis, dan membatasi kemampuan model untuk menggeneralisasi ke subjek baru [7].

Skema pemisahan data berdasarkan subjek (*subject-independent split*) menempatkan seluruh citra dari setiap individu hanya pada satu bagian (data latih atau data uji), sehingga mencegah kebocoran antar-subjek dan memungkinkan evaluasi kemampuan generalisasi model yang lebih andal. Oleh karena itu, penelitian ini membandingkan kinerja klasifikasi MobileNetV2 pada skema tersebut dengan skema *random image-level split* untuk menilai dampak pembagian data terhadap hasil klasifikasi.

1.2 Rumusan Masalah

Rumusan masalah penelitian ini meliputi:
1. Seberapa tinggi kinerja klasifikasi model MobileNetV2 dalam mengklasifikasikan kondisi mata (terbuka, tertutup) pada MRL Eye Dataset sebelum *data leakage* dikendalikan?
2. Seberapa besar perbedaan kinerja klasifikasi MobileNetV2 saat *data leakage* dikendalikan dengan skema *subject-independent split*?
3. Apakah strategi mitigasi standar dengan kompleksitas rendah, seperti penyeimbangan distribusi sampel (balanced sampling) dan augmentasi data terarah (targeted augmentation), mampu mengurangi perbedaan kinerja antara kedua skema?

1.3 Tujuan Penelitian

Berdasarkan rumusan masalah yang telah diidentifikasi, tujuan penelitian ini adalah sebagai berikut:
1. Menilai kinerja klasifikasi MobileNetV2 dalam mengklasifikasikan kondisi mata terbuka dan tertutup pada MRL Eye Dataset menggunakan skema *random image-level split*.
2. Membandingkan kinerja klasifikasi MobileNetV2 antara skema *random image-level split* dan skema *subject-independent split*.
3. Mengevaluasi kemampuan *balanced sampling* dan *targeted augmentation*, secara terpisah maupun kombinasi, dalam mengurangi perbedaan kinerja antara kedua skema pembagian data.

1.4 Batasan Masalah

Batasan masalah yang perlu diperhatikan dalam penelitian ini adalah sebagai berikut:
1. Penelitian dibatasi pada klasifikasi kondisi mata terbuka dan tertutup menggunakan citra inframerah dalam MRL Eye Dataset.
2. Penelitian mengukur kinerja model pada skema *random image-level split* dan membandingkannya dengan skema *subject-independent split*.
3. Penelitian mengevaluasi *balanced sampling* dan *targeted augmentation* secara terpisah maupun kombinasi untuk mengurangi perbedaan kinerja antara kedua skema. Analisis perbedaan kinerja berdasarkan atribut subjek atau kondisi akuisisi tidak dilakukan.
4. Eksperimen menggunakan model *pretrained* MobileNetV2 pada seluruh skenario dan diimplementasikan dengan bahasa pemrograman Python serta *framework* PyTorch.

BAB II
TINJAUAN PUSTAKA

2.1 Convolutional Neural Network (CNN) untuk Klasifikasi Kondisi Mata

2.1.1 Konsep Dasar Arsitektur CNN

Convolutional Neural Network (CNN) merupakan jenis jaringan saraf (*neural network*) yang telah menunjukkan kinerja yang kuat dalam memproses data berpola grid, seperti citra [8], [9]. CNN unggul dalam kemampuannya mengekstraksi fitur dan pola visual dari citra serta mempelajari representasi fitur secara hierarkis melalui arsitektur berlapis yang menerapkan operasi konvolusi menggunakan filter yang dapat dipelajari (*learnable filters*), sehingga mampu mengidentifikasi fitur secara bertahap pada berbagai tingkat abstraksi [8], [10]. CNN memproses citra melalui rangkaian lapisan yang mengekstraksi fitur dan meneruskannya ke tahap klasifikasi. Lapisan-lapisan CNN terdiri dari lapisan input, lapisan konvolusi dan pooling yang berselang-seling, satu atau lebih lapisan *fully connected*, fungsi aktivasi, dan lapisan output di bagian akhir [9].

Lapisan konvolusi (*convolution layer*) merupakan komponen fundamental dalam arsitektur CNN yang berperan dalam mengekstraksi fitur dan pola dari data masukan (*input*) melalui operasi konvolusi menggunakan sekumpulan filter yang dapat dipelajari [8], [10]. Hasil dari lapisan ini adalah sekumpulan peta fitur (*feature maps*) yang merepresentasikan fitur-fitur yang berbeda pada data masukan [10].

Fungsi aktivasi (*activation functions*) merupakan komponen penting yang memperkenalkan sifat nonlinier ke dalam jaringan saraf, sehingga memungkinkan jaringan untuk mempelajari pola dan hubungan kompleks dari data masukan [10]. Fungsi ini diterapkan pada keluaran lapisan konvolusi dan lapisan *fully connected* untuk mentransformasikan fitur yang telah diekstraksi. Sementara itu, fungsi aktivasi pada lapisan keluaran menentukan bagaimana prediksi akhir jaringan direpresentasikan.

Lapisan pooling digunakan untuk mengurangi dimensi spasial dari sekumpulan peta fitur yang dihasilkan oleh lapisan konvolusi [8], [9], [10]. Lapisan ini beroperasi pada masing-masing peta fitur secara independen dan menghasilkan representasi dengan dimensi spasial yang lebih rendah [10], [11]. Operasi pooling membantu mengurangi kompleksitas komputasional [8], [10], [11] dan mengurangi sensitivitas jaringan terhadap perubahan posisi fitur, sehingga meningkatkan ketahanan jaringan terhadap variasi spasial dan pergeseran kecil pada data masukan [8], [10].

Lapisan *fully connected* merupakan lapisan tahap akhir jaringan saraf. Lapisan ini menghubungkan setiap neuron pada lapisan sebelumnya dengan setiap neuron pada lapisan saat ini, sehingga mengintegrasikan fitur-fitur yang telah dipelajari oleh lapisan sebelumnya untuk menghasilkan prediksi atau klasifikasi akhir [8], [9], [10].

2.1.2 Transfer Learning

Arsitektur CNN dapat memiliki jutaan parameter yang dipelajari selama pelatihan. Proses pelatihan tersebut memerlukan data pelatihan berlabel yang besar dan beragam, sedangkan variasi data yang memadai dapat membantu mengurangi risiko *overfitting* dan meningkatkan kinerja CNN. Namun, pengumpulan data tersebut memerlukan waktu dan biaya yang signifikan. Keterbatasan jumlah data berlabel merupakan salah satu tantangan utama dalam penerapan *deep learning*, sehingga *transfer learning* menjadi solusi yang efektif.

*Transfer learning* adalah pendekatan yang memanfaatkan pengetahuan yang telah dipelajari model pada domain atau sumber tugas sebelumnya untuk membantu pembelajaran pada domain atau target tugas [12]. Dalam klasifikasi citra, model yang telah dilatih pada dataset sumber dapat digunakan sebagai titik awal untuk mempelajari target tugas, sehingga model tidak perlu membangun seluruh representasinya dari awal [12].

2.2 MobileNetV2

MobileNetV2 dipilih sebagai model dasar untuk penelitian ini karena arsitekturnya yang ringan dan dirancang untuk aplikasi computer vision pada perangkat dengan sumber daya komputasi terbatas. Arsitektur ini dikembangkan oleh Sandler et al. sebagai penyempurnaan dari MobileNet generasi pertama yang diperkenalkan oleh Howard et al. [13]. MobileNet generasi pertama memperkenalkan konsep *depthwise separable convolution*, yaitu teknik dekomposisi operasi konvolusi standar menjadi dua tahap terpisah: depthwise convolution yang melakukan pemfilteran spasial pada setiap kanal input secara independen, dan pointwise convolution berupa konvolusi 1×1 yang menggabungkan keluaran antar kanal [13]. Teknik ini mengurangi jumlah parameter dan operasi komputasi secara drastis dibandingkan konvolusi konvensional.

MobileNetV2 memperkenalkan dua inovasi arsitektural utama yang membedakannya dari pendahulunya, yaitu *inverted residual block* dan *linear bottleneck* [14]. Pada blok residual konvensional seperti yang digunakan dalam arsitektur ResNet, struktur yang diterapkan mengikuti pola *wide-narrow-wide*, di mana data dikompresi terlebih dahulu kemudian diekspansi kembali. MobileNetV2 membalik pola tersebut menjadi *narrow-wide-narrow*: lapisan input berdimensi rendah (*bottleneck*) diekspansi ke dimensi yang lebih tinggi menggunakan konvolusi 1×1 untuk menangkap fitur yang lebih kaya, kemudian dilakukan pemfilteran spasial melalui *depthwise convolution*, dan akhirnya diproyeksikan kembali ke representasi berdimensi rendah [14]. Koneksi *shortcut* ditempatkan langsung antara lapisan *bottleneck* berdimensi rendah, sehingga mengurangi kebutuhan memori selama proses inferensi secara signifikan [14].

Inovasi kedua, yaitu *linear bottleneck*, menghilangkan fungsi aktivasi non-linear (ReLU) pada lapisan *bottleneck* berdimensi rendah. Sandler et al. menunjukkan bahwa penerapan aktivasi non-linear pada ruang berdimensi rendah menyebabkan kehilangan informasi karena ReLU dapat menghancurkan *manifold* data [14]. Dengan mempertahankan lapisan *bottleneck* dalam bentuk linear, kapasitas representasi model tetap terjaga meskipun dimensi fitur dikompres. Kombinasi kedua teknik ini menghasilkan arsitektur dengan sekitar 3,4 juta parameter dan memerlukan hanya 300 juta operasi *Multiply-Adds* untuk resolusi input 224×224, menjadikannya jauh lebih efisien dibandingkan arsitektur seperti VGG16 yang memiliki lebih dari 138 juta parameter [14].

Selain efisiensi arsitektural, MobileNetV2 menyediakan *width multiplier* (α) dan *resolution multiplier* sebagai hiperparameter yang memungkinkan penyesuaian ukuran model sesuai kebutuhan perangkat keras [14]. Fleksibilitas ini memungkinkan pengembang untuk melakukan *trade-off* antara ukuran model, latensi inferensi, dan akurasi klasifikasi secara langsung. Gulzar menunjukkan bahwa MobileNetV2 yang dikombinasikan dengan deep transfer learning mampu mencapai akurasi klasifikasi yang kompetitif pada tugas pengenalan citra, dengan ukuran model dan kecepatan inferensi yang jauh lebih unggul dibandingkan arsitektur berat seperti VGG16 dan ResNet [15]. Keunggulan ini menjadikan MobileNetV2 sebagai *backbone* yang ideal untuk klasifikasi kondisi mata sebagai sistem deteksi kantuk secara *real-time*, di mana kecepatan pemrosesan frame per detik menjadi faktor kritis dalam memastikan respons sistem yang tepat waktu.

2.3 MRL Eye Dataset

Dataset yang digunakan dalam penelitian ini adalah MRL Eye Dataset yang dikembangkan oleh Machine Recognition Laboratory, VŠB – Technical University of Ostrava, Republik Ceko [16]. Dataset ini memuat citra mata untuk penelitian deteksi mata, estimasi arah pandang, dan analisis frekuensi kedipan, termasuk dalam kajian perilaku pengemudi. Citra diakuisisi menggunakan kamera inframerah (*near-infrared*) dalam kondisi nyata, sehingga mencakup variasi lingkungan akuisisi.

Dataset ini terdiri atas 84.898 citra mata dari 37 subjek. Anotasi pada nama file mencakup delapan atribut: identitas subjek, nomor citra, jenis kelamin, penggunaan kacamata, kondisi mata, tingkat pantulan cahaya, kondisi pencahayaan, dan jenis sensor. Dalam penelitian ini, identitas subjek digunakan untuk membentuk skema *subject-independent split*, sedangkan atribut lainnya tidak dianalisis sebagai kelompok pembanding. Kondisi mata dibagi menjadi dua kelas, yaitu mata terbuka (*open*) dan mata tertutup (*closed*). Kedua kelas tersebut menjadi label klasifikasi kondisi mata dalam penelitian ini.

Berdasarkan eksplorasi data, terdapat 42.952 citra mata terbuka (50,6%) dan 41.946 citra mata tertutup (49,4%), sehingga distribusi kedua kelas relatif seimbang. Jumlah citra per subjek berkisar antara 382 dan 10.257, dengan rata-rata 2.295 citra per subjek. Ketimpangan jumlah sampel antar-subjek ini perlu dipertimbangkan saat membagi data latih dan data uji, terutama untuk memastikan citra dari subjek yang sama tidak tersebar pada kedua bagian.

2.4 Studi Literatur

Berbagai penelitian sebelumnya mengenai klasifikasi kondisi mata manusia pada MRL Eye Dataset telah dilakukan dengan metode yang berbeda-beda. Tabel berikut menjelaskan ringkasan dari penelitian-penelitian tersebut yang digunakan sebagai referensi dalam penelitian ini.

| Penulis                                  | Judul                                                                                                  | Dataset                                                       | Metode                                          | Hasil                                         |
| ---------------------------------------- | ------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------- | ----------------------------------------------- | --------------------------------------------- |
| Israt Jahan, et al. (2023)               | 4D: A Real-Time Driver Drowsiness Detector Using Deep Learning                                         | MRL Eye Dataset                                               | VGG16, VGG19, dan 4D-CNN yang dirancang khusus. | VGG16: 95.93%, VGG19: 95.03%, 4D-CNN: 97.53%. |
| Osama F. Hassan, et al. (2025)           | Real-time driver drowsiness detection using transformer architectures: a novel deep learning approach  | MRL Eye Dataset, NTHU-DDD, dan CEW (Closed Eyes in the Wild). | Vision Transformer (ViT), Swin Transformer      | ViT: 99.15%, Swin Transformer: 99.03%.        |
| Bey-Ee Belle Lim, et al. (2023)          | Drowsiness Detection System through Eye and Mouth Analysis                                             | MRL Eye Dataset, Yawn Dataset                                 | Ensembel 3 model CNN.                           | CNN Ensembel: 97.4%.                          |
| Gokdeniz Ersoy, et al. (2026)            | Improving Driver Drowsiness Detection via Personalized EAR/MAR Thresholds and CNN-Based Classification | MRL Eye Dataset, Yawn Dataset, Custom Dataset                 | EAR/MAR/PERCLOS threshold, CNN.                 | Metode terbaik CNN: 99.10%.                   |
| Sindhu Vidyanathan Dixith, et al. (2025) | Deep Learning-Based Drowsiness Detection System for Driver’s Safety                                    | Four-class Kaggle dataset, MRL Eye Dataset                    | CNN + SVM, Transfer learning                    | CNN + SVM: 99.7%, Transfer learning: 99.1%.   |

2.5 Pembagian Data dan Kebocoran Antar-Subjek

Meskipun penelitian terdahulu melaporkan kinerja klasifikasi yang tinggi, skema *random image-level split* memungkinkan citra dari subjek yang sama masuk ke data latih dan data uji, yang menghasilkan estimasi kinerja model yang terlalu optimistis selama proses evaluasi. Optimisme yang menyesatkan ini dapat menimbulkan persepsi yang keliru mengenai efektivitas model. Oleh karena itu, pemilihan skema pembagian data yang tepat perlu dipertimbangkan saat melatih model klasifikasi.

Skema pembagian data menentukan unit yang ditempatkan ke dalam data latih dan data uji. Pada *random image-level split*, citra dibagi secara acak sebagai sampel individual. Jika satu subjek memiliki beberapa citra, citra dari subjek yang sama dapat masuk ke kedua bagian. Akibatnya, data latih dan data uji tidak sepenuhnya independen karena keduanya dapat memiliki ciri visual khusus subjek yang sama. Model berpotensi memanfaatkan kemiripan tersebut, sehingga kinerja pada data uji dapat memberikan perkiraan yang terlalu optimistis terhadap kemampuannya mengenali subjek baru. Risiko bahwa karakteristik subjek dan strategi pembagian data memengaruhi evaluasi juga dibahas dalam penelitian kebocoran data pada analisis citra longitudinal [7].

Sebaliknya, pada *subject-independent split*, subjek menjadi unit pembagian: seluruh citra dari satu subjek hanya ditempatkan pada data latih atau data uji. Dengan demikian, tidak ada subjek yang sama pada kedua bagian, sehingga evaluasi mengukur kinerja model pada subjek yang tidak dijumpai selama pelatihan. Skema ini relevan untuk menilai generalisasi ke individu baru, tetapi tidak dengan sendirinya menjamin kinerja yang baik atau menghilangkan semua kemungkinan kebocoran data.

Dalam penelitian ini, kinerja MobileNetV2 pada *random image-level split* dibandingkan dengan kinerjanya pada *subject-independent split* untuk mengamati dampak unit pembagian data terhadap hasil klasifikasi. Agar perbandingan berfokus pada skema pembagian, pengaturan eksperimen selain skema tersebut perlu dijaga tetap sama; rincian pembagian dan pengaturan pelatihan dijelaskan pada Bab III.

BAB III
METODOLOGI PENELITIAN

3.1 Rancangan Penelitian

Lorem ipsum dolor sit amet..

3.2 Dataset

Lorem ipsum

DAFTAR PUSTAKA

[1]	“Global status report on road safety 2023,” Geneva, 2023.
[2]	S. F. E. Mubalus, “ANALISIS FAKTOR-FAKTOR PENYEBAB KECELAKAAN LALU LINTAS DI KABUPATEN SORONG DAN PENANGGULANGANNYA,” SOSCIED, vol. 6, no. 1, pp. 182–197, Jun. 2023, Accessed: Nov. 14, 2025. [Online]. Available: https://www.poltekstpaul.ac.id/jurnal/index.php/jsoscied/article/view/624
[3]	I. Jahan et al., “4D: A Real-Time Driver Drowsiness Detector Using Deep Learning,” Electronics (Basel)., vol. 12, no. 1, p. 235, Jan. 2023, doi: 10.3390/electronics12010235.
[4]	B.-E. Belle Lim, K. W. Ng, and S. L. Ng, “Drowsiness Detection System Through Eye and Mouth Analysis,” JOIV : International Journal on Informatics Visualization, vol. 7, no. 4, p. 2489, Dec. 2023, doi: 10.62527/joiv.7.4.2288.
[5]	S. Vidyanathan Dixith, S. Jadhav, Y. Kim, and N. Jayakumar, “Deep Learning-Based Drowsiness Detection System for Driver’s Safety,” IEEE Access, vol. 13, pp. 154080–154102, 2025, doi: 10.1109/ACCESS.2025.3604728.
[6]	G. Ersoy, M. A. Tatar, E. Tonbul, and S. Kırbız, “Improving Driver Drowsiness Detection via Personalized EAR/MAR Thresholds and CNN-Based Classification,” 2026. [Online]. Available: https://arxiv.org/abs/2604.22479
[7]	D. J. Rumala, “How You Split Matters: Data Leakage and Subject Characteristics Studies in Longitudinal Brain MRI Analysis,” in Clinical Image-Based Procedures,  Fairness of AI in Medical Imaging, and Ethical and Philosophical Issues in Medical Imaging, S. Wesarg, E. Puyol Antón, J. S. H. Baxter, M. Erdt, K. Drechsler, C. Oyarzun Laura, M. Freiman, Y. Chen, I. Rekik, R. Eagleson, A. Feragen, A. P. King, V. Cheplygina, M. Ganz-Benjaminsen, E. Ferrante, B. Glocker, D. Moyer, and E. Petersen, Eds., Cham: Springer Nature Switzerland, 2023, pp. 235–245.
[8]	I. D. Mienye, T. G. Swart, G. Obaido, M. Jordan, and P. Ilono, “Deep Convolutional Neural Networks in Medical Image Analysis: A Review,” Information, vol. 16, no. 3, p. 195, Mar. 2025, doi: 10.3390/info16030195.
[9]	X. Zhao, L. Wang, Y. Zhang, X. Han, M. Deveci, and M. Parmar, “A review of convolutional neural networks in computer vision,” Artif. Intell. Rev., vol. 57, no. 4, p. 99, Mar. 2024, doi: 10.1007/s10462-024-10721-6.
[10]	M. Krichen, “Convolutional Neural Networks: A Survey,” Computers, vol. 12, no. 8, p. 151, Jul. 2023, doi: 10.3390/computers12080151.
[11]	P. Purwono, A. Ma’arif, W. Rahmaniar, H. I. K. Fathurrahman, A. Z. K. Frisky, and Q. M. ul Haq, “Understanding of Convolutional Neural Network (CNN): A Review,” International Journal of Robotics and Control Systems, vol. 2, no. 4, pp. 739–748, Jan. 2023, doi: 10.31763/ijrcs.v2i4.888.
[12]	A. Hosna, E. Merry, J. Gyalmo, Z. Alom, Z. Aung, and M. A. Azim, “Transfer learning: a friendly introduction,” J. Big Data, vol. 9, no. 1, p. 102, Oct. 2022, doi: 10.1186/s40537-022-00652-w.
[13]	A. G. Howard et al., “MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications,” Apr. 2017.
[14]	M. Sandler, A. Howard, M. Zhu, A. Zhmoginov, and L.-C. Chen, “MobileNetV2: Inverted Residuals and Linear Bottlenecks,” in 2018 IEEE/CVF Conference on Computer Vision and Pattern Recognition, IEEE, Jun. 2018, pp. 4510–4520. doi: 10.1109/CVPR.2018.00474.
[15]	Y. Gulzar, “Fruit Image Classification Model Based on MobileNetV2 with Deep Transfer Learning Technique,” Sustainability, vol. 15, no. 3, p. 1906, Jan. 2023, doi: 10.3390/su15031906.
[16]	R. Fusek, “Pupil Localization Using Geodesic Distance,” in Advances in Visual Computing, G. Bebis, R. Boyle, B. Parvin, D. Koracin, M. Turek, S. Ramalingam, K. Xu, S. Lin, B. Alsallakh, J. Yang, E. Cuervo, and J. Ventura, Eds., Cham: Springer International Publishing, 2018, pp. 433–444. doi: 10.1007/978-3-030-03801-4_38.
