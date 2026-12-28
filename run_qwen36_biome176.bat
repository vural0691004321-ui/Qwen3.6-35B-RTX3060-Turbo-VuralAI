@echo off
title VuralAI Qwen3.6-35B Biome-176 + Top-6 (9.66 GB - 92.9 t/s)
echo ============================================================
echo  VuralAI Qwen3.6-35B Biome-176 (100%% 12GB VRAM) Baslatiliyor...
echo  API: http://127.0.0.1:8090/v1
echo  Web UI: http://127.0.0.1:8090
echo ============================================================
start "" http://127.0.0.1:8090
"C:\model_lab\llama_cpp\llama-server.exe" ^
  -m "C:\model_lab\qwen36_35b_biome176_iq3xs.gguf" ^
  --host 127.0.0.1 --port 8090 ^
  -ngl 99 --load-mode none ^
  -c 4096 -t 16 -ctk q8_0 -ctv q8_0 -fa on ^
  --override-kv qwen35moe.nextn_predict_layers=int:0,qwen35moe.expert_used_count=int:6
pause
