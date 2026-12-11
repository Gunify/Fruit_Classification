# Aplikasi Pemeriksaan Buah

Aplikasi desktop ini menggunakan foto untuk mendeteksi **jeruk, alpukat, dan semangka**, lalu memperkirakan kondisi visual setiap buah. Hasil setiap buah dapat dilihat satu per satu. Aplikasi juga menampilkan kotak pada foto, keyakinan model, rekomendasi, dan informasi diskon.

> **Catatan:** hasil hanya berdasarkan tampilan luar pada foto. Model tidak dapat memeriksa bau, tekstur, bagian dalam buah, atau kuman. Jangan gunakan hasil foto sebagai satu-satunya penentu keamanan makanan.

## Panduan menjalankan aplikasi di Windows

Ikuti langkah-langkah berikut secara berurutan. Python dan komponen aplikasi hanya perlu disiapkan satu kali di komputer yang sama.

### 1. Pasang Python

1. Buka [python.org/downloads](https://www.python.org/downloads/) dan unduh **Python 3.11 versi Windows 64-bit**.
2. Jalankan berkas pemasang yang diunduh.
3. Pada jendela pemasang, centang **Add python.exe to PATH**, lalu pilih **Install Now**.
4. Setelah selesai, buka PowerShell. Caranya: buka menu Start, ketik PowerShell, lalu pilih Windows PowerShell atau Terminal.
5. Ketik perintah berikut dan tekan Enter:

```powershell
py --version
```

Pastikan nomor versi Python muncul. Jika Windows mengatakan perintah py tidak dikenal, pasang ulang Python dan pastikan pilihan **Add python.exe to PATH** dicentang.

### 2. Unduh dan ekstrak proyek

1. Buka halaman [Fruit Classification di GitHub](https://github.com/Gunify/Fruit_Classification).
2. Klik tombol hijau **Code**, lalu pilih **Download ZIP**.
3. Setelah unduhan selesai, buka folder **Downloads** di File Explorer.
4. Klik kanan berkas ZIP proyek, lalu pilih **Extract All... / Ekstrak Semua...**.
5. Buka folder hasil ekstraksi. Di dalamnya seharusnya ada berkas **app.py**, **requirements.txt**, dan folder **models**.

**Periksa berkas model:** buka folder **models**, lalu **weights**. Di sana harus ada berkas model seperti **fruit_detector.pt**, **fruit_crop_model.keras**, **orange_ripeness_model.keras**, **avocado_condition_model.keras**, dan **watermelon_condition_model.keras**. Berkas model berukuran beberapa megabita. Jika berkas .keras hanya berukuran sangat kecil (misalnya beberapa byte atau kilobita), unduhan ZIP mungkin hanya berisi penunjuk Git LFS. Lihat bagian [Jika model tidak ditemukan atau tidak dapat dibuka](#jika-model-tidak-ditemukan-atau-tidak-dapat-dibuka).

### 3. Buka PowerShell pada folder proyek

Cara termudah:

1. Di File Explorer, buka folder proyek hasil ekstraksi—folder yang berisi **app.py**.
2. Klik bilah alamat di bagian atas jendela File Explorer.
3. Ketik powershell, lalu tekan Enter. PowerShell akan terbuka langsung pada folder proyek tersebut.

Pastikan lokasinya benar dengan menjalankan:

```powershell
dir app.py
```

Berkas app.py seharusnya muncul. Jika tidak, ulangi langkah ini pada folder proyek yang benar.

### 4. Pasang komponen yang diperlukan

> Langkah ini memerlukan koneksi internet. Komponen dipasang di folder proyek agar tidak mengubah pemasangan Python komputer Anda.

Salin dan jalankan perintah berikut **satu per satu** di PowerShell:

```powershell
py -3.11 -m venv .venv
```

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Pemasangan TensorFlow dan komponen model mungkin perlu waktu beberapa menit dan mengunduh cukup banyak data. Biarkan PowerShell terbuka sampai proses selesai. Jika muncul pesan kesalahan, lihat bagian [Masalah umum](#masalah-umum).

### 5. Jalankan aplikasi

Di jendela PowerShell yang sama, jalankan:

```powershell
.\.venv\Scripts\python.exe app.py
```

Jendela **Pemeriksaan Buah** akan terbuka. Biarkan PowerShell tetap terbuka selama aplikasi digunakan. Pada pemeriksaan pertama, pemuatan model mungkin memerlukan waktu lebih lama.

### 6. Periksa foto buah

1. Pilih **Pilih Gambar** untuk memakai foto yang tersimpan, atau pilih **Kamera** untuk mengambil foto baru.
2. Jika menggunakan kamera, izinkan akses kamera bila Windows menampilkan permintaan izin. Atur buah agar terlihat jelas, lalu tekan **Ambil Foto**.
3. Pastikan foto yang tampil adalah foto yang ingin diperiksa.
4. Tekan **Hitung / Periksa** dan tunggu sampai pemeriksaan selesai.
5. Baca panel **Hasil Pemeriksaan** di sebelah foto. Gunakan **Berikutnya** dan **Sebelumnya** untuk berpindah di antara buah yang ditemukan. Navigasi akan berulang dari hasil terakhir ke hasil pertama.
6. Kotak buah yang sedang dipilih ditandai **biru** pada foto. Kotak buah lainnya memiliki warna sesuai perkiraan kondisinya.
7. Di bagian **Harga Buah**, masukkan harga awal dalam rupiah (angka saja, misalnya `25000`). Aplikasi memperbarui harga hasil untuk buah yang sedang dipilih. Saat berpindah buah, hasil harga mengikuti prediksi buah yang dipilih.

Jenis berkas gambar yang didukung: .jpg, .jpeg, .png, dan .webp.

### Arti hasil

- **Jenis Buah**: perkiraan jenis buah oleh model.
- **Kondisi Buah**: perkiraan kondisi visual, misalnya **Matang**, **Belum matang**, **Busuk**, atau **Tidak diketahui**. Kategori yang tersedia bergantung pada jenis buah.
- **Keyakinan Jenis / Kondisi**: nilai keyakinan model dalam persen. Persentase tinggi tidak menjamin prediksi benar.
- **Rekomendasi**: saran berdasarkan keluaran model dan aturan aplikasi. Untuk buah **Matang** dengan Keyakinan Jenis di atas 90%, rekomendasi menjadi **Layak dijual, dijadikan Jus**; pada 90% atau lebih rendah, rekomendasi tetap **Layak dijual**. Tetap periksa buah secara langsung.
- **Diskon dan Tindakan Diskon**: kondisi selain **Busuk** menampilkan **Harga Normal**. Untuk buah **Busuk**, keyakinan jenis buah di bawah 80% memberikan diskon 50% dengan tindakan **Dijual dengan diskon**. Keyakinan jenis buah 80% atau lebih menampilkan **Dibuang**.
- **Masukkan harga buah**: harga awal dalam rupiah. Untuk diskon 50%, harga hasil adalah setengah harga awal; untuk **Harga Normal**, harga hasil sama dengan harga awal; untuk **Dibuang**, aplikasi menampilkan **Dibuang** tanpa menghitung harga.
- Aturan harga ini adalah aturan aplikasi, bukan rekomendasi harga atau penilaian keamanan pangan. Periksa buah secara langsung sebelum mengambil keputusan.
- **Keterangan**: penjelasan tambahan dari sistem.

Salinan foto beranotasi disimpan dalam folder **results/predictions**. Foto yang diambil dengan kamera disimpan dalam folder **results/camera**.

## Jika model tidak ditemukan atau tidak dapat dibuka

Model .keras disimpan menggunakan Git LFS. Jika berkas model yang diekstrak berukuran sangat kecil, unduh proyek menggunakan Git LFS:

1. Pasang [Git untuk Windows](https://git-scm.com/download/win).
2. Pasang [Git LFS](https://git-lfs.com/).
3. Buka PowerShell pada lokasi tempat proyek ingin disimpan, misalnya folder Downloads.
4. Jalankan perintah berikut:

```powershell
git lfs install
git clone https://github.com/Gunify/Fruit_Classification.git
cd Fruit_Classification
```

5. Pastikan berkas model dalam models\weights berukuran beberapa megabita. Setelah itu, lanjutkan dari langkah **3. Buka PowerShell pada folder proyek** di atas.

## Masalah umum

### py tidak dikenal

Python belum terpasang dengan benar atau belum ditambahkan ke PATH. Pasang Python 3.11 64-bit dan centang **Add python.exe to PATH** pada pemasang. Tutup lalu buka kembali PowerShell setelah pemasangan.

### No module named ... atau aplikasi meminta TensorFlow/Pillow/OpenCV

Pastikan PowerShell berada di folder proyek, lalu jalankan kembali:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Kamera tidak dapat dibuka

Pastikan kamera tersambung dan tidak sedang dipakai aplikasi lain. Periksa izin kamera di **Settings / Pengaturan > Privacy & security / Privasi & keamanan > Camera / Kamera** pada Windows. Anda juga dapat memakai **Pilih Gambar**.

### Aplikasi berjalan lambat

Pemeriksaan menggunakan model pembelajaran mesin dan mungkin memerlukan waktu, terutama pada komputer tanpa kartu grafis yang mendukung. Tunggu sampai pemeriksaan selesai dan jangan menekan tombol pemeriksaan berulang kali.

## Memeriksa foto dari baris perintah (opsional)

Jika ingin memeriksa satu foto tanpa jendela GUI, jalankan perintah berikut dari folder proyek. Ganti alamat contoh dengan lokasi foto Anda:

```powershell
.\.venv\Scripts\python.exe main.py "C:\Users\Nama\Pictures\foto-buah.jpg"
```

## Untuk pengembang

Pemeriksaan logika keputusan yang tersedia dapat dijalankan dengan:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Data gambar pelatihan tidak disertakan di repositori. Jangan mengunduh dataset atau menjalankan skrip pelatihan jika hanya ingin memakai aplikasi. Bobot model yang disertakan dibuat menggunakan dataset berikut; dataset tidak didistribusikan ulang oleh repositori ini:

- [Fruit](https://universe.roboflow.com/5307/fruit-qgltj), lisensi MIT.
- [Fruits](https://universe.roboflow.com/new-workspace-l2zmr/fruits-ma4dr), lisensi CC BY 4.0.
- [Orange Ripeness](https://universe.roboflow.com/rafis-workspace-9tp3d/orange-ripeness), lisensi CC BY 4.0.
- [Avocado Detect](https://universe.roboflow.com/yo-man-engm8/avocado-detect), domain publik.
- [Watermelon Ripe SemiRipe UnRipe](https://universe.roboflow.com/saysayroboflow/watermelon-ripe-semiripe-unripe), lisensi CC BY 4.0.

## Catatan evaluasi model

Pada evaluasi yang tercatat di proyek: pengenalan buah pada 471 gambar validasi memperoleh 100%; klasifikasi kondisi visual jeruk pada 246 gambar uji memperoleh 99,6%; identifikasi jenis buah pada 52 kotak buah beranotasi memperoleh 100% setelah fine-tuning; identifikasi jeruk pada 246 foto jeruk penuh memperoleh 98,4%. Detektor objek memperoleh mAP@0.5 sebesar 76,0% pada set uji 18 gambar, sehingga masih dapat melewatkan buah atau membuat kotak yang kurang tepat.

Set evaluasi relatif kecil dan berasal dari sumber terbatas. Akurasi pada foto ponsel sehari-hari dapat berbeda, khususnya bila ada beberapa buah, pencahayaan yang tidak biasa, buah tertutup sebagian, atau jenis buah yang tidak didukung.
