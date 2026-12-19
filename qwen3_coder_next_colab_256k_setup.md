# Setup Qwen3-Coder-Next Q6_K di Google Colab (RTX PRO 6000 Blackwell)

Panduan ini memasang dan menjalankan **Qwen3-Coder-Next GGUF Q6_K** menggunakan `llama.cpp`, menyediakan OpenAI-compatible API pada port `8081`, lalu mengekspos API melalui **Cloudflare Quick Tunnel**.

Konfigurasi target:

| Komponen | Konfigurasi |
|---|---|
| Platform | Google Colab |
| GPU yang digunakan pada sesi ini | NVIDIA RTX PRO 6000 Blackwell, sekitar 96 GB VRAM |
| Model | Qwen3-Coder-Next GGUF Q6_K |
| Context | **262144 tokens (256K)** |
| Inference server | llama.cpp `llama-server` |
| Local API | `http://127.0.0.1:8081/v1` |
| Tunnel | Cloudflare Quick Tunnel (`trycloudflare.com`) |
| Model alias | `bugbounty-qwen` |

> **Penting:** Dokumentasi ini adalah prosedur instalasi ulang dari awal. Jika model saat ini masih menjalankan recon, jangan jalankan ulang langkah instalasi, download, build, atau restart server pada sesi Colab aktif. Langkah tersebut dapat mengganggu proses recon. Simpan dokumentasi ini dan gunakan saat membuat sesi baru atau saat memang siap menghentikan server.

---

## 1. Siapkan runtime Colab

Di Google Colab:

1. Buka **Runtime → Change runtime type**.
2. Pilih GPU runtime yang menyediakan GPU yang dibutuhkan.
3. Hubungkan runtime.
4. Periksa GPU dan CUDA:

```bash
!nvidia-smi
!nvcc --version
```

Periksa ruang disk dan RAM:

```bash
!free -h
!df -h /content
```

Nama GPU dan kapasitas resource dapat berbeda antar sesi Colab. Jangan menganggap GPU selalu sama; verifikasi melalui `nvidia-smi`.

---

## 2. Install dependensi sistem

Jalankan dalam cell Colab:

```bash
!apt-get update -qq
!apt-get install -y git cmake ninja-build build-essential
```

Install Hugging Face Hub CLI:

```bash
!pip -q install -U huggingface_hub hf_transfer
```

Aktifkan transfer cepat (opsional):

```python
import os
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
```

Jika repositori model membutuhkan autentikasi, login menggunakan token Hugging Face secara aman:

```python
from huggingface_hub import login
login()
```

Untuk repositori publik, login biasanya tidak diperlukan.

---

## 3. Download llama.cpp dan build dengan CUDA

Kembali ke direktori `/content`, lalu clone repository:

```bash
%cd /content
!git clone https://github.com/ggml-org/llama.cpp.git
```

Build untuk GPU NVIDIA Blackwell:

```bash
%cd /content/llama.cpp

!cmake -B build \
  -DGGML_CUDA=ON \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=120

!cmake --build build --config Release --parallel 8
```

Verifikasi binary:

```bash
!ls -lh /content/llama.cpp/build/bin/llama-server
! /content/llama.cpp/build/bin/llama-server --version
```

Jika build gagal, periksa pesan error CMake/compiler dan kompatibilitas CUDA runtime Colab sebelum melanjutkan.

---

## 4. Download model Qwen3-Coder-Next Q6_K

Model repository:

`Qwen/Qwen3-Coder-Next-GGUF`

Download folder quantization Q6_K:

```bash
!hf download Qwen/Qwen3-Coder-Next-GGUF \
  --include "Qwen3-Coder-Next-Q6_K/*" \
  --local-dir /content/models/Qwen3-Coder-Next
```

Periksa file hasil download:

```bash
!find /content/models/Qwen3-Coder-Next -type f -name "*.gguf" -printf "%p  %s bytes\n"
```

### Temukan shard model secara otomatis

Model GGUF dapat terdiri dari beberapa shard. Jangan menebak nama file shard atau menganggap model hanya satu file.

Jalankan:

```python
from pathlib import Path

MODEL_DIR = Path("/content/models/Qwen3-Coder-Next")
MODEL_FILES = sorted(
    MODEL_DIR.rglob("Qwen3-Coder-Next-Q6_K-*.gguf")
)

print("Jumlah shard:", len(MODEL_FILES))
for file in MODEL_FILES:
    print(file)

assert len(MODEL_FILES) > 0, (
    "Shard Q6_K tidak ditemukan. Periksa hasil download dan nama file."
)

MODEL = str(MODEL_FILES[0])
print("File shard pertama untuk parameter -m:", MODEL)
```

`llama-server` akan membaca shard lain yang merupakan bagian dari model secara otomatis jika seluruh shard berada pada lokasi dan nama yang benar. Pastikan seluruh shard selesai di-download.

Jika pola nama file pada hasil download berbeda, lihat output `find` lalu sesuaikan pola `rglob`; jangan mengganti nama shard secara sembarang.

---

## 5. Siapkan API key

Buat API key acak untuk melindungi endpoint API:

```python
import secrets

API_KEY = secrets.token_urlsafe(32)
print("API key:", API_KEY)
```

Simpan key ini di tempat aman. Jangan mempublikasikannya di screenshot, log publik, atau chat yang tidak tepercaya.

API key ini digunakan untuk autentikasi `llama-server`; Cloudflare Quick Tunnel sendiri bukan lapisan autentikasi tambahan.

---

## 6. Jalankan llama-server dengan context 256K

Target context adalah **262144 tokens**, yaitu 256K. Nilai ini merupakan native context Qwen3-Coder-Next; konfigurasi ini tidak menggunakan YaRN scaling.

```python
import subprocess

SERVER_BIN = "/content/llama.cpp/build/bin/llama-server"
LOG_PATH = "/content/llama-server.log"

cmd = [
    SERVER_BIN,

    "-m", MODEL,
    "--alias", "bugbounty-qwen",

    "--host", "127.0.0.1",
    "--port", "8081",
    "--api-key", API_KEY,

    "-ngl", "99",

    # Context 256K
    "-c", "262144",
    "-np", "1",

    # Batch / GPU performance
    "-b", "1024",
    "-ub", "256",
    "-fa", "on",

    # Chat template and generation defaults
    "--jinja",
    "--temp", "1.0",
    "--top-p", "0.95",
    "--top-k", "40",
    "--min-p", "0"
]

log_file = open(LOG_PATH, "w")
server = subprocess.Popen(
    cmd,
    stdout=log_file,
    stderr=subprocess.STDOUT
)

print("Starting llama-server...")
print("Port:", 8081)
print("Target context: 262144")
```

Tunggu server siap. Startup model besar dapat memerlukan waktu:

```python
import time
import requests

LOCAL_URL = "http://127.0.0.1:8081/v1"
HEADERS = {"Authorization": f"Bearer {API_KEY}"}

ready = False

for attempt in range(180):
    if server.poll() is not None:
        print("Server berhenti. Periksa log.")
        break

    try:
        response = requests.get(
            f"{LOCAL_URL}/models",
            headers=HEADERS,
            timeout=5
        )
        if response.status_code == 200:
            print("API ready:", response.json())
            ready = True
            break
    except requests.RequestException:
        pass

    time.sleep(5)

if not ready:
    print("API belum siap. Periksa /content/llama-server.log")
```

---

## 7. Verifikasi context dan status server

Gunakan endpoint `/slots`:

```python
import requests

slots_response = requests.get(
    "http://127.0.0.1:8081/slots",
    headers=HEADERS,
    timeout=10
)

print("HTTP:", slots_response.status_code)

for slot in slots_response.json():
    print("Context:", slot.get("n_ctx"))
    print("Processing:", slot.get("is_processing"))
    print("Prompt tokens:", slot.get("n_prompt_tokens"))
```

Target:

```text
Context: 262144
```

`Processing: False` berarti slot sedang idle, bukan error.

`n_prompt_tokens` menunjukkan jumlah token prompt yang tercatat untuk slot tersebut. Nilainya dapat berubah setelah request baru.

Periksa GPU:

```bash
!nvidia-smi
```

Periksa log jika ada masalah:

```bash
!tail -100 /content/llama-server.log
```

> Context yang dikonfigurasi sebesar 262144 tidak berarti setiap request harus menggunakan seluruh context. Prompt, output, dan overhead tetap harus muat di dalam batas context. Uji prompt panjang secara bertahap dan pantau VRAM.

---

## 8. Tes API lokal

Tes daftar model:

```python
import requests

response = requests.get(
    f"{LOCAL_URL}/models",
    headers=HEADERS,
    timeout=30
)

print(response.status_code)
print(response.text)
```

Tes chat completion:

```python
payload = {
    "model": "bugbounty-qwen",
    "messages": [
        {
            "role": "user",
            "content": "Reply briefly: Qwen3-Coder-Next API is working."
        }
    ],
    "temperature": 0.2,
    "max_tokens": 128
}

response = requests.post(
    f"{LOCAL_URL}/chat/completions",
    headers={
        **HEADERS,
        "Content-Type": "application/json"
    },
    json=payload,
    timeout=300
)

print("HTTP:", response.status_code)
print(response.text)
```

Pastikan respons berhasil sebelum membuat tunnel.

---

## 9. Install cloudflared

Download binary Cloudflare Tunnel:

```bash
!wget -q \
  https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 \
  -O /usr/local/bin/cloudflared

!chmod +x /usr/local/bin/cloudflared
!cloudflared --version
```

---

## 10. Jalankan Cloudflare Quick Tunnel

Tunnel akan meneruskan trafik publik ke server lokal `127.0.0.1:8081`.

```python
import subprocess
import time
import re

TUNNEL_LOG = "/content/cloudflared.log"

tunnel_log_file = open(TUNNEL_LOG, "w")

tunnel = subprocess.Popen(
    [
        "/usr/local/bin/cloudflared",
        "tunnel",
        "--url", "http://127.0.0.1:8081",
        "--no-autoupdate"
    ],
    stdout=tunnel_log_file,
    stderr=subprocess.STDOUT
)

print("Starting Cloudflare Quick Tunnel...")
```

Tunggu URL tunnel muncul:

```python
import time
import re
from pathlib import Path

PUBLIC_URL = None

for attempt in range(60):
    if tunnel.poll() is not None:
        print("cloudflared berhenti. Periksa log.")
        break

    log_text = Path(TUNNEL_LOG).read_text(errors="ignore")
    match = re.search(
        r"https://[a-zA-Z0-9-]+\.trycloudflare\.com",
        log_text
    )

    if match:
        PUBLIC_URL = match.group(0)
        break

    time.sleep(2)

if PUBLIC_URL:
    BASE_URL = PUBLIC_URL + "/v1"
    print("Public URL:", PUBLIC_URL)
    print("OpenAI-compatible Base URL:", BASE_URL)
else:
    print("URL tunnel belum ditemukan. Periksa /content/cloudflared.log")
```

Contoh bentuk URL (URL aktual akan berbeda):

```text
https://random-words.trycloudflare.com
```

Base URL untuk aplikasi OpenAI-compatible:

```text
https://random-words.trycloudflare.com/v1
```

Quick Tunnel menggunakan URL sementara. URL dapat berubah saat tunnel atau runtime dimulai ulang.

---

## 11. Tes API melalui tunnel

Setelah `PUBLIC_URL` tersedia:

```python
import requests

PUBLIC_BASE_URL = PUBLIC_URL + "/v1"

response = requests.get(
    f"{PUBLIC_BASE_URL}/models",
    headers={"Authorization": f"Bearer {API_KEY}"},
    timeout=60
)

print("HTTP:", response.status_code)
print(response.text)
```

Tes chat completion dari tunnel:

```python
payload = {
    "model": "bugbounty-qwen",
    "messages": [
        {
            "role": "user",
            "content": "Reply briefly: public tunnel connection is working."
        }
    ],
    "max_tokens": 128
}

response = requests.post(
    f"{PUBLIC_BASE_URL}/chat/completions",
    headers={
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json"
    },
    json=payload,
    timeout=300
)

print("HTTP:", response.status_code)
print(response.text)
```

Jika tes lokal berhasil tetapi tes publik gagal, periksa proses `cloudflared`, URL tunnel terbaru, dan log tunnel.

---

## 12. Konfigurasi untuk Hermes / OpenClaw

Gunakan konfigurasi OpenAI-compatible berikut:

| Field | Value |
|---|---|
| Provider type | OpenAI-compatible / Custom OpenAI |
| Base URL | `https://<URL-TUNNEL-AKTUAL>/v1` |
| API Key | Nilai `API_KEY` |
| Model | `bugbounty-qwen` |

Ganti `<URL-TUNNEL-AKTUAL>` dengan URL yang dicetak oleh cell tunnel. Jangan menambahkan `/v1` dua kali jika aplikasi sudah menambahkannya secara otomatis.

Simpan API key secara rahasia dan batasi akses ke endpoint publik. Quick Tunnel menyediakan alamat publik; siapa pun yang memiliki URL tetap harus melewati autentikasi API key untuk request yang dilindungi server.

---

## 13. Monitoring selama recon berjalan

### GPU dan VRAM

```bash
!nvidia-smi
```

Refresh berkala:

```bash
!nvidia-smi -l 5
```

Hentikan refresh dengan menghentikan cell.

### Status slot

```python
import requests

r = requests.get(
    "http://127.0.0.1:8081/slots",
    headers=HEADERS,
    timeout=10
)

for slot in r.json():
    print({
        "context": slot.get("n_ctx"),
        "processing": slot.get("is_processing"),
        "prompt_tokens": slot.get("n_prompt_tokens"),
        "prompt_tokens_processed": slot.get("n_prompt_tokens_processed"),
        "prompt_tokens_cache": slot.get("n_prompt_tokens_cache")
    })
```

### Log model

```bash
!tail -f /content/llama-server.log
```

### Log tunnel

```bash
!tail -f /content/cloudflared.log
```

---

## 14. Troubleshooting

### A. Model tidak ditemukan

```bash
!find /content/models/Qwen3-Coder-Next -type f -name "*.gguf"
```

Pastikan variabel `MODEL` menunjuk ke shard pertama model Q6_K dan semua shard tersedia.

### B. Server berhenti atau gagal loading

```bash
!tail -150 /content/llama-server.log
!nvidia-smi
```

Periksa apakah ada pesan CUDA out-of-memory, file model hilang, atau opsi command yang tidak dikenali.

Jika VRAM tidak cukup, coba menurunkan ukuran batch:

```text
-b 512 -ub 128
```

Jangan langsung mengubah context jika tujuanmu tetap 256K. Jika masih gagal, periksa penggunaan KV cache dan kompatibilitas opsi quantization cache pada versi llama.cpp yang dibuild.

### C. Port 8081 sudah digunakan

Periksa proses:

```bash
!ps aux | grep '[l]lama-server'
```

Jangan menjalankan dua server pada port yang sama. Jika server lama masih dipakai untuk recon, jangan hentikan sebelum pekerjaan selesai.

### D. Tunnel tidak bisa diakses

Periksa:

```bash
!tail -100 /content/cloudflared.log
```

Pastikan local API masih hidup:

```python
requests.get(
    "http://127.0.0.1:8081/v1/models",
    headers=HEADERS,
    timeout=10
).status_code
```

Jika runtime Colab di-reset, proses model dan tunnel akan berhenti. Jalankan kembali server dan tunnel, kemudian gunakan URL tunnel yang baru.

### E. Model idle

`Processing: False` pada `/slots` berarti tidak ada request yang sedang diproses. Itu bukan tanda server rusak. Kirim request uji untuk memastikan model masih merespons.

---

## 15. Checklist akhir

- [ ] GPU runtime aktif dan terdeteksi.
- [ ] llama.cpp berhasil dibuild dengan CUDA.
- [ ] Semua shard Qwen3-Coder-Next Q6_K berhasil di-download.
- [ ] `llama-server` berjalan pada port `8081`.
- [ ] `/slots` menunjukkan `n_ctx = 262144`.
- [ ] API lokal `/v1/models` merespons.
- [ ] Chat completion lokal berhasil.
- [ ] Cloudflare Quick Tunnel berjalan.
- [ ] URL publik `/v1/models` merespons.
- [ ] Chat completion melalui tunnel berhasil.
- [ ] Base URL, model alias, dan API key sudah dimasukkan ke Hermes/OpenClaw.

**Target akhir:**

```text
Model:     Qwen3-Coder-Next Q6_K
Context:   262144 tokens (256K)
Server:    llama.cpp
Local:     http://127.0.0.1:8081/v1
Public:    https://<random>.trycloudflare.com/v1
API model: bugbounty-qwen
```

---

## Catatan operasional dan keamanan

1. Google Colab bukan server permanen. Runtime dapat terputus atau di-reset, sehingga proses model dan tunnel ikut berhenti.
2. Cloudflare Quick Tunnel menghasilkan URL sementara; catat URL baru setiap kali tunnel dibuat ulang.
3. Jangan membagikan `API_KEY`. Jangan menaruh key asli di dokumen yang akan dipublikasikan.
4. Endpoint publik dapat menerima trafik dari internet. Gunakan API key kuat dan hentikan tunnel ketika tidak diperlukan.
5. Gunakan model dan tools recon hanya pada target yang memang berada dalam scope dan memiliki otorisasi.
6. Context 256K adalah kapasitas maksimum konfigurasi slot, bukan jaminan setiap prompt 256K akan selesai tanpa kendala memori atau waktu.
