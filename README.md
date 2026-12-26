# Qwen3.6-35B-RTX3060-Turbo (by VuralAI)

**Qwen3.6-35B-RTX3060-Turbo (VuralAI)**, 20.23 GB boyutundaki 256 uzmanlı (MoE) `Qwen3.6-35B-Coding` modelini **12 GB VRAM'li tüketici ekran kartlarında (RTX 3060)** yüksek hız (**40.93 t/s üretim, 121.06 t/s prompt**) ve sıfır kalite bozulmasıyla çalıştırmak için geliştirilmiş hibrit optimizasyon ve sıkıştırma sürümüdür.

> **Not:** Bu depo, **VuralAI Mod** optimizasyon araçlarını, sıkıştırma tarifini, 20 görevli benchmark scriptini ve gerçek donanım sonuçlarını içerir. Temel model ağırlıkları orijinal **Qwen3.6-35B-Coding** lisansına tabidir.
>
> **Hazır Model İndirme (Hugging Face - 13.48 GB):** [vural6634/Qwen3.6-35B-Coding-VuralAI-Mod](https://huggingface.co/vural6634/Qwen3.6-35B-Coding-VuralAI-Mod) (`Qwen3.6-35B-Coding-IQ3_XS-VuralAI-Mod.gguf`)

---

## Neden VuralAI Mod?

Klasik sıkıştırma yaklaşımları 12 GB VRAM sınırında iki duvardan birine çarpar:
1. **Tam CPU/RAM Offload (20.23 GB `Q4_K_M`):** Kalite korunur ama tüm uzmanlar RAM'de kaldığı için bellek bant genişliği darboğazı yaşanır.
2. **Aşırı Düşük Bit (`IQ2_XXS` / `IQ2_XS` - 8.9–10.2 GB):** Hız artar ama **Shannon entropi sınırı** aşıldığı için dil/kodlama tutarlılığında ve denklem/EOS üretiminde bozulmalar başlar.

**VuralAI Mod Çözümü:**
* **Gereksiz Katman Budaması:** Kullanılmayan `blk.40` (NextN/MTP) katmanı temizlenir (`--prune-layers 40`).
* **Imatrix Korumalı `IQ3_XS` (3.26 BPW):** Kritik ağırlıklar önem matrisi (`imatrix`) ile korunarak boyut `20.23 GB` → **`13.48 GB`** seviyesine indirilir (**%33.4 yer tasarrufu**).
* **DNA / Kromatin Tarzı Hibrit VRAM+RAM Paylaşımı:** Dikkat (attention) katmanlarının tamamı + ilk 20 katmanın MoE uzmanları doğrudan **RTX 3060 VRAM** içinde tutulurken, yalnızca son 20 katmanın uzmanları **Sistem RAM**'inde tutulur.
* **KV-Cache `q8_0` + `--load-mode none`:** Hem VRAM taşması önlenir hem de hibrit bellek erişimi hızlandırılır.

---

## 20 Görevli Gerçek Benchmark Sonuçları

**Test Donanımı:** NVIDIA GeForce RTX 3060 (12 GB VRAM), 32 GB Sistem RAM, 16 Çekirdek CPU (`llama-server` CUDA 12.4, `--load-mode none`, `-c 2048`, `-ctk q8_0 -ctv q8_0`, `temp 0.2`, `cache_prompt: false`)

### Genel Özet
* **Model Yükleme Süresi:** `18.42s` (`Q4_K_M`) → **`11.06s`** (`VuralAI Mod IQ3_XS`) — **%40 daha hızlı yükleme**
* **Dosya Boyutu:** `20.23 GB` → **`13.48 GB`** — **%33.4 yer tasarrufu**
* **20 Görev Ortalaması (Prompt İşleme):** `86.85 t/s` → **`121.06 t/s`** (**1.39x hız artışı**)
* **20 Görev Ortalaması (Token Üretimi):** `30.67 t/s` → **`40.93 t/s`** (**1.33x hız artışı**)

### Görev Bazlı Karşılaştırma Tablosu

| # | Görev | Q4_K_M Prompt | IQ3_XS Prompt | Prompt Farkı | Q4_K_M Üretim | IQ3_XS Üretim | Üretim Farkı |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Python FastAPI | 22.84 t/s | **44.04 t/s** | **1.93x** | 31.35 t/s | **34.12 t/s** | **1.09x** |
| 2 | PostgreSQL Window | 83.25 t/s | **97.69 t/s** | **1.17x** | 32.65 t/s | **41.65 t/s** | **1.28x** |
| 3 | TypeScript Generic | 66.76 t/s | **76.68 t/s** | **1.15x** | 31.63 t/s | **37.93 t/s** | **1.20x** |
| 4 | Rust Result | **100.63 t/s** | 97.85 t/s | 0.97x | 32.46 t/s | **33.04 t/s** | **1.02x** |
| 5 | C++ Move | **105.14 t/s** | 84.07 t/s | 0.80x | 32.45 t/s | **45.19 t/s** | **1.39x** |
| 6 | PowerShell Log | 78.31 t/s | **118.82 t/s** | **1.52x** | 30.34 t/s | **45.98 t/s** | **1.52x** |
| 7 | Python Bug Fix | 65.73 t/s | **108.53 t/s** | **1.65x** | 29.14 t/s | **45.95 t/s** | **1.58x** |
| 8 | Code Refactor | 89.42 t/s | **135.60 t/s** | **1.52x** | 30.91 t/s | **31.04 t/s** | **1.00x** |
| 9 | Algorithm (Binary Search) | 86.55 t/s | **92.95 t/s** | **1.07x** | 31.83 t/s | **41.29 t/s** | **1.30x** |
| 10 | Regex | 96.20 t/s | **106.53 t/s** | **1.11x** | 29.94 t/s | **40.71 t/s** | **1.36x** |
| 11 | Pytest Unit Test | 89.97 t/s | **96.58 t/s** | **1.07x** | 32.75 t/s | **40.88 t/s** | **1.25x** |
| 12 | JSON Extraction | 80.50 t/s | **166.81 t/s** | **2.07x** | 30.05 t/s | **39.50 t/s** | **1.31x** |
| 13 | System Design (Redis) | 90.77 t/s | **96.13 t/s** | **1.06x** | 31.80 t/s | **35.15 t/s** | **1.11x** |
| 14 | Security Review (SQLi) | 91.93 t/s | **176.56 t/s** | **1.92x** | 30.87 t/s | **39.02 t/s** | **1.26x** |
| 15 | Logic Puzzle | 103.65 t/s | **193.52 t/s** | **1.87x** | 32.67 t/s | **43.28 t/s** | **1.32x** |
| 16 | Probability | 97.08 t/s | **116.77 t/s** | **1.20x** | 33.44 t/s | **44.73 t/s** | **1.34x** |
| 17 | Turkish Summary | 157.08 t/s | **319.89 t/s** | **2.04x** | 29.38 t/s | **45.27 t/s** | **1.54x** |
| 18 | Tech Translation | 83.30 t/s | **94.48 t/s** | **1.13x** | 23.70 t/s | **44.69 t/s** | **1.89x** |
| 19 | Edge Cases | 73.69 t/s | **101.78 t/s** | **1.38x** | 28.72 t/s | **44.58 t/s** | **1.55x** |
| 20 | Docker Multi-Stage | 74.22 t/s | **95.87 t/s** | **1.29x** | 27.27 t/s | **44.57 t/s** | **1.63x** |
| **ORT** | **20 Görev Ortalaması** | **86.85 t/s** | **121.06 t/s** | **1.39x** | **30.67 t/s** | **40.93 t/s** | **1.33x** |

---

## Hızlı Kullanım

### 1. Donanıma Göre Otomatik Hibrit Komut Üretme (`vuralai_mod.py`)

```bash
python vuralai_mod.py --model C:\model_lab\qwen36_35b_iq3xs.gguf --prompt "Python ile binary search yaz." --run
```

Script, GPU'nun boş VRAM miktarını ve GGUF katman yapısını okuyarak en uygun `-ot` (VRAM/RAM katman paylaşımı) ve `-ctk q8_0 -ctv q8_0` parametrelerini otomatik hesaplar.

### 2. Ollama ile Kullanım (`Modelfile.VuralAI-Mod`)

```bash
ollama create qwen3.6-35b-coding-vuralai-mod -f Modelfile.VuralAI-Mod
ollama run qwen3.6-35b-coding-vuralai-mod
```

### 3. Kendi Modelini `VuralAI Mod` Formatına Dönüştürme

```bash
# 1. Önem matrisi (imatrix) oluşturma
llama-imatrix -m qwen36_35b_q4km.gguf -f calib.txt -o imatrix.dat -ngl 99 -ot ".ffn_.*_exps.=CPU" -c 256 --chunks 8

# 2. Kullanılmayan katmanı budayıp IQ3_XS sıkıştırma
llama-quantize --allow-requantize --leave-output-tensor --prune-layers 40 --imatrix imatrix.dat qwen36_35b_q4km.gguf Qwen3.6-35B-Coding-IQ3_XS-VuralAI-Mod.gguf IQ3_XS 16
```

### 4. 20 Görevlik Benchmark'ı Tekrarlama

```bash
python benchmark_20.py
```

---

## Geliştirici
**VuralAI** — Düşük VRAM'li tüketici donanımlarında yüksek kapasiteli MoE modellerin pratik ve yüksek hızlı çalıştırılması için geliştirilmiştir.


---

## Deneysel Öngörülü Katmanlar (`predictive_addon_bench/`)

MoE hibrit motoruna ek olarak 4 deneysel öngörülü optimizasyon katmanı eklendi (Markov N+1/N+2 Lookahead Prefetch, Görev-Bazlı Kas Hafızası, Nöral Uyku Q8→Q4 KV-Cache sıkıştırması ve Yazarken Artımlı Ön-Isıtma):

![Addon Comparison](predictive_addon_bench/addon_comparison.png)

| Katman / Yapılandırma | TTFT (ms) | Decode (t/s) | Tepe VRAM / Tasarruf | PCIe/NVMe & Hit/Miss Etkisi |
| :--- | ---: | ---: | :--- | :--- |
| **Baseline (Mevcut Hibrit Motor)** | 1052.9 ms | 41.99 t/s | 10.75 GB VRAM | Reaktif uzman yükleme (`50391` miss) |
| **+1. Katman-Arası Öngörücü (Markov N+1/N+2)** | 1052.9 ms | 42.56 t/s | 10.75 GB VRAM | **%34.64** hit, PCIe bekleme **-%16.99** |
| **+2. Kas Hafızası (Görev Sabitleme)** | -85.4% stall | 41.99 t/s | 3 Profil (`profiles.json`) | Soğuk miss `3802` → **`556`** |
| **+3. Nöral Uyku (KV-Cache Q8→Q4)** | — | 41.99 t/s | **-248.2 MB (-%43.08)** | 6K bağlamda uzun sohbet VRAM koruması |
| **+4. Yazarken Ön-Isıtma (Incremental + Backspace)** | **`67.4 ms`** (**15.63x**) | 41.48 t/s | Prefix & konu değişim testi | Backspace: `42` token yeniden hesaplandı, **çıktı hatasız** |

Detaylar: [predictive_addon_bench/ADDON_SUMMARY.md](predictive_addon_bench/ADDON_SUMMARY.md) & [predictive_addon_bench/addon_results.json](predictive_addon_bench/addon_results.json)
