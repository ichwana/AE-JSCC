# ae_jscc_sdr — simulasi Channel-Aware AE-JSCC yang dapat direproduksi

Paket ini menulis ulang simulasi untuk naskah *Channel-Aware AE-JSCC (IEEE Access)* sesuai model sistem di Bagian III–V naskah. Prinsipnya: **setiap angka di paper berasal dari file log, bukan dari plot atau notebook interaktif.**

- `ae_jscc_sdr.py`: model, lapisan kanal, pelatihan, evaluasi, dan pembuatan tabel/figur (satu file)
- `configs/`: satu file YAML per eksperimen; semuanya mewarisi `base.yaml`
- `tests/test_channel.py`: uji fisika lapisan kanal (varians derau, daya fading, faktor K, rotasi CFO/Doppler, galat pilot, PA Rapp, baseline)
- `run_colab.ipynb`: notebook pemicu untuk Google Colab (GPU)

Proyek S1–S5 (CSIT-robust dynamic JSCC, `csit_jscc_all_in_one(1).ipynb`) adalah studi yang **berbeda** dan tidak dipakai di sini. Sebaiknya simpan di folder tersendiri.

## Instalasi

```bash
pip install torch torchvision pyyaml pandas matplotlib
python tests/test_channel.py      # harus berakhir dengan ALL PASS
python ae_jscc_sdr.py smoke       # ±15 detik di CPU, data sintetis; cek pipeline dan determinisme
```

CIFAR-10 diunduh otomatis ke `./data` saat pertama kali dijalankan.

## Menjalankan di Google Colab (GPU, disarankan untuk hasil paper)

1. Unggah folder `ae_jscc_sdr` ke Google Drive, di `MyDrive/ae_jscc_sdr`.
2. Buka `run_colab.ipynb` di Drive dengan Google Colaboratory.
3. Pilih Runtime → Change runtime type → **T4 GPU** (atau GPU lain yang tersedia).
4. Jalankan sel dari atas: mount Drive → tes kanal + smoke → `repro_draft_v1` → `main` per seed.
5. Semua keluaran tersimpan di `MyDrive/ae_jscc_sdr/runs/`, jadi aman bila sesi terputus. Jalankan **satu seed per sesi** (`--seeds 0`, lalu `--seeds 1`, dst.); `report` digabung di akhir.
6. Sebelum menjalankan semua seed, lihat lama satu epoch di `runs/main/seed0/train_log.csv` (kolom `seconds`), lalu kalikan dengan jumlah epoch untuk memperkirakan waktu per seed.

## Menjalankan di MacBook M1/M2/M3 (Apple Silicon)

```bash
cd ~/Documents/Penelitian-Code/2026-FTI-Autoencoder/Simulasi/ae_jscc_sdr
python3 -m venv .venv && source .venv/bin/activate     # atau: conda create -n aejscc python=3.11
pip install torch torchvision pyyaml pandas matplotlib    # wheel resmi PyTorch untuk macOS arm64 sudah mendukung MPS
python tests/test_channel.py
time python ae_jscc_sdr.py smoke --device cpu             # bandingkan dua waktu ini
time python ae_jscc_sdr.py smoke --device mps
```

- `device: auto` di konfigurasi memilih CUDA → MPS (GPU Apple) → CPU. MPS dipakai hanya bila lolos uji mandiri pada operasi kompleks lapisan kanal; bila gagal, skrip mencetak alasannya dan memakai CPU. Operasi yang belum didukung MPS dijalankan otomatis di CPU (`PYTORCH_ENABLE_MPS_FALLBACK=1`).
- Modelnya kecil (61 k parameter, citra 32×32), sehingga MPS belum tentu lebih cepat daripada CPU M1. Pilih perangkat dari hasil `time` di atas, lalu tetapkan dengan `--device cpu` atau `--device mps`.
- Agar Mac tidak tidur selama pelatihan panjang, jalankan dengan `caffeinate`, dan simpan log ke file:
  ```bash
  caffeinate -i nohup python ae_jscc_sdr.py run --config configs/repro_draft_v1.yaml > repro.log 2>&1 &
  tail -f repro.log
  ```
- **Reproduktibilitas:** hasil di MPS tidak dijamin identik bit-per-bit antar-run dan berbeda sedikit dari CUDA. Mac cocok untuk mencoba dan debugging (misalnya `repro_draft_v1`, 15 epoch). Untuk angka final paper, jalankan semua seed di satu platform yang sama (misalnya Colab), dan sebutkan GPU-nya di naskah (`config_resolved.yaml` mencatatnya).

## Urutan kerja

```bash
# 0. Cek apakah angka draf v1 bisa direproduksi (1 seed, resep 15 epoch dari naskah)
python ae_jscc_sdr.py run --config configs/repro_draft_v1.yaml

# 1. Model utama (protokol baru: 45k/5k/10k, sampai konvergen, 5 seed)
python ae_jscc_sdr.py run --config configs/main.yaml            # train + eval untuk seed 0-4, lalu report

# 2. Sapuan CBR (Tabel IV)
python ae_jscc_sdr.py run --config configs/cbr_c4.yaml
python ae_jscc_sdr.py run --config configs/cbr_c16.yaml
python ae_jscc_sdr.py report-cbr --configs configs/cbr_c4.yaml,configs/main.yaml,configs/cbr_c16.yaml

# 3. Ablation dan uji robustness (langkah 4 rencana perbaikan)
python ae_jscc_sdr.py run --config configs/ablation_nofilm.yaml
python ae_jscc_sdr.py run --config configs/ablation_awgn_train.yaml
for s in 0 1 2 3 4; do python ae_jscc_sdr.py eval --config configs/snr_mismatch.yaml --seed $s; done
python ae_jscc_sdr.py report --config configs/snr_mismatch.yaml
```

Untuk mencoba cepat, satu seed saja: `--seeds 0`. Untuk menjalankan beberapa seed paralel di GPU berbeda, panggil `train` dan `eval` per seed dengan `--seed k`, lalu `report` di akhir.

## Pemetaan ke naskah

| Naskah | Konfigurasi | File keluaran (di `runs/<experiment>/report/`) |
| --- | --- | --- |
| Tabel I, Gambar 2 | `main.yaml` | `fig_main_psnr_db.tex/.pdf`, `fig_main_ssim.*` |
| Tabel II, Gambar 4–5 | `main.yaml` | `fig_kfactor_*`, `fig_speed_*`, `summary_psnr_db.csv` |
| Tabel III, figur PA | `main.yaml` (skenario `rician_k6_rapp`) | `fig_pa_*` |
| Tabel IV, figur CBR | `cbr_c4`, `main`, `cbr_c16` | `runs/cbr_report/cbr_psnr.csv/.pdf` |
| Bagian VI-E (konstelasi) | `main.yaml` | `constellation.pdf`, `seed*/eval_latent.json` |
| PAPR (baru) | `main.yaml` | `papr_ccdf.pdf` |
| Bagian VI-F (kompleksitas) | semua | `seed*/summary.json`: `params`, `macs`, `latency_ms_per_image` |

Setiap folder `runs/<experiment>/seed<k>/` berisi `config_resolved.yaml` (konfigurasi lengkap + hash + versi torch + nama GPU), `train_log.csv`, `model_best.pt`, dan `eval_images.csv.gz` (satu baris per citra uji per skenario per SNR). Semua tabel dan figur dibangun ulang dari file-file ini oleh `report`.

## Yang berubah dari draf v1, dan alasannya

| Aspek | Draf v1 | Paket ini (`base.yaml`) | Alasan |
| --- | --- | --- | --- |
| Data latih | 10 000 citra pertama | 45 000 latih / 5 000 validasi (split tetap) | model draf jenuh di ~23,6 dB |
| Epoch | 15, lr ½ tiap 10 | hingga 300, lr ½ tiap 60, early stopping | latih sampai konvergen |
| Data uji | 64 citra pertama, 30 realisasi | 10 000 citra, satu realisasi kanal per citra | CI yang mencakup variasi citra |
| Seed | 1 (42) | 5 (0–4) | CI atas seed pelatihan |
| PSNR | dari MSE rata-rata batch | rata-rata PSNR per citra, plus SSIM | konvensi DeepJSCC |
| AWGN | tanpa CFO | CFO 0,5 ppm, sama dengan skenario lain | perbandingan setara |
| Bilangan acak kanal | bebas | *common random numbers*: semua model dan seed melihat realisasi kanal yang sama | perbandingan antarmodel lebih tajam |

`repro_draft_v1.yaml` mempertahankan resep lama hanya untuk mengecek apakah angka draf dapat dibangkitkan ulang.

## Asumsi yang tidak tertulis di naskah (periksa dan sesuaikan)

- **FiLM:** MLP 1→32→2F dengan ReLU; lapisan terakhir diinisialisasi nol (awal pelatihan = tanpa pengondisian).
- **Kanal per sampel:** jenis kanal, K, dan kecepatan diundi per citra dalam batch (`channel_draw: per_sample`). Kalimat di naskah bisa juga dibaca per batch; tersedia `per_batch`.
- **Estimasi kanal:** LS dari N_p = 16 pilot dipakai untuk semua skenario, termasuk AWGN. Pilot **tidak** termasuk dalam 256 simbol data; `summary.json` melaporkan `cbr` dan `cbr_with_pilots`.
- **Baseline 16-QAM lama:** upsampling 4× memakai nearest-neighbour, dan dekode repetisi memakai aturan OR seperti di naskah. Baseline ini hanya untuk reproduksi; **jangan dipublikasikan**. Baseline BPG/JPEG2000 + LDPC adalah langkah 3 rencana perbaikan.
- **Latensi** diukur pada batch 64, dipisah antara encoder saja dan end-to-end (termasuk simulasi kanal).

## Lisensi

Kode ini ditulis baru dan tidak menyalin kode NVIDIA/Dynamic_JSCC, jadi tidak terikat lisensi CC BY-NC-SA milik notebook S1–S5. Tambahkan lisensi pilihan Anda (misalnya MIT) sebelum dipublikasikan di GitHub/Zenodo.
