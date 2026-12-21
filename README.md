# ASMR_Lab

雙耳立體聲 ASMR 資料抓取、多語言分庫雙耳逐字稿與 CER 評測、語音淨化與氣息音效庫萃取、神經音訊雙引擎訓練與生成（無對話雙耳動作 `LoRA` ＋ 近距離繁體中文氣音語音 `F5-TTS`＋ 台灣國語發音覆寫層 `TW-G2P`）、事件驅動有機時序母帶混音，以及滑窗指紋相似度檢驗工具箱。

---

## 系統整體架構圖

```mermaid
flowchart TD
    subgraph S1["1. 資料擷取與雙耳物理體檢"]
        A1["src/tg_fetch.py + src/yt_fetch.py\n(媒體音訊 / 字幕 / 章節擷取)"]
        A2["src/audio_audit.py\n(統一 44.1kHz 無損 FLAC + ILD / HF 雙耳體檢)"]
        A3["data/manifest.db & data/audio/\n(標準化雙耳音訊資料庫)"]
        A1 --> A2 --> A3
    end

    subgraph S2["2. 多語淨化、分庫逐字稿評測與聲學分類"]
        B1["src/segment_tagger.py + src/speech_filter.py\n(波谷切片 / 分耳 Silero VAD + Whisper 多語複檢)"]
        B2["src/audio_taxonomy.py + step_clap_embed.py\n(LAION-CLAP + 聲學四軸分類)"]
        B3["src/transcribe_asmr.py + src/benchmark_transcriber.py\n(zh/ja/ko/en 嚴格分庫雙耳逐字稿 + CER/Recall 評測)"]
        B4["src/breath_sfx_bank.py\n(反金屬音篩選無字句氣息 / 輕嘆 / 喘息 SFX 庫)"]
        A3 --> B1 --> B2
        A3 --> B3
        A3 --> B4
    end

    subgraph S3A["3A. 無對話雙耳動作生成管線 (Colab GPU)"]
        C1["src/build_v4_dataset.py\n(近距濕舔 / 快速搓耳 / 精油按摩多角色資料集)"]
        C2["colab_jobs/step6_train_lora_v4.py + run_lora_v4_pipeline.sh\n(Stable Audio Open 1.0 LoRA v4 + RePaint 串流)"]
        C3["Whisper 零人聲閉環複檢 + 跨段縫合\n(models/ 匯出權重)"]
        B1 --> C1 --> C2 --> C3
    end

    subgraph S3B["3B. 近距離繁中氣音語音管線 (Colab GPU)"]
        D1["src/build_tw_whisper_v3.py + src/tw_g2p.py\n(驗證逐字稿單耳切片 + 單一主聲線反金屬音參考音 + TW-G2P)"]
        D2["colab_jobs/step5_train_tw_f5tts.py + run_tw_asmr_pipeline.sh\n(F5TTS_v1_Base 微調 + ASMR_SKIP_BED/SKIP_TRAIN)"]
        D3["nfe=48 5取1 + 反金屬音 / F0 波動 / 拼音回測挑選\n(models/ 匯出權重)"]
        B3 --> D1 --> D2 --> D3
    end

    subgraph S4["4. 有機時序事件混音與相似度檢驗"]
        E1["src/master_asmr.py\n(180Hz 互補雙頻段母帶強化與 -1.5dBFS 限幅)"]
        E2["src/mix_tw_event_asmr.py\n(有機挑逗倒數時序 / 人頭遮蔽 / 12.5kHz 柔化 LPF / 側鏈)"]
        E3["src/similarity_checker.py + src/similarity_ui.py\n(32-bit 感知雜湊 + 2D Mel 滑窗相似度檢驗)"]
        C3 --> E1
        C3 --> E2
        D3 --> E2
        B4 --> E2
        E1 --> E3
        E2 --> E3
    end
```

---

## 核心模組導覽

### 現行主力模組

- **資料抓取與音訊體檢**
  - `src/tg_fetch.py`、`src/auth_telegram.py`、`src/list_channels.py`、`src/config_loader.py`、`src/db.py`、`src/inspect_dataset.py`：支援標籤／訊息 ID 精準抓取、壓縮檔自動解包與無損 FLAC 轉檔。
  - `src/yt_fetch.py`：通用音訊抓取工具（透過 `yt-dlp` 與本地 `ffmpeg` 轉為 44.1kHz 立體聲 FLAC，同步擷取 `.vtt` 字幕與章節 JSON）。
  - `src/audio_audit.py`：計算左右聲道相關係數、Side/Mid、ILD 標準差與高頻頻寬 (`16–20 kHz`)。
- **多語轉錄、評測與資料集組裝**
  - `src/transcribe_asmr.py`：多語言雙耳 ASMR 轉錄與風格分析器，強制 `--language {zh,ja,ko,en}` 並嚴格隔離輸出至 `<out-dir>/<language>/`；採語音頻帶（200–4000 Hz）門控 AGC、45 秒長上下文視窗、原始能量門檻、跨句重複迴圈防護、雙耳獨立解碼與多對一子字串覆蓋去重。
  - `src/benchmark_transcriber.py`：計算轉錄結果對照台本之標準化 `CER`、`Recall`、`Precision` 與 `S/D/I` 分佈。
  - `src/tw_g2p.py`：繁體中文台灣國語發音覆寫層（TW-G2P），修正多音差異與句末輕聲語氣詞。
  - `src/breath_sfx_bank.py`：分耳無字句氣息／輕嘆／喘息音效萃取器，內建 `hi_4k_ratio`、`spectral_flatness` 與 `crest` 反金屬音守門及 `Whisper` 零詞彙確認。
  - `src/build_v4_dataset.py`：多角色無對話雙耳資料集組裝器（濕舔、深層高壓、快速搓耳、精油按摩），支援章節切分、頻譜指紋比對、雙耳同時配對與 `Whisper` 零語音稽核。
  - `src/build_tw_whisper_v3.py`：自驗證 `.jsonl` 逐字稿建置 24 kHz 單耳訓練集，並從單一主聲線挑選反金屬音參考音。
  - `src/segment_tagger.py`、`src/speech_filter.py`、`src/audio_taxonomy.py`、`src/build_v3_dataset.py`、`src/build_tw_whisper_dataset.py`：基礎切片、分類與早期資料集管線。
- **雲端訓練與生成管線 (`colab_jobs/`)**
  - `colab_jobs/step6_train_lora_v4.py` + `colab_jobs/run_lora_v4_pipeline.sh`：LoRA v4 (`r=32, lora_alpha=64`) 訓練、5 分鐘雙耳床軌與 30 秒快速搓耳樣本生成、零人聲複檢及重抽縫合。
  - `colab_jobs/step5_train_tw_f5tts.py` + `colab_jobs/run_tw_asmr_pipeline.sh`：`F5TTS_v1_Base` 微調（支援 `verified_text`、`TW-G2P`、`ASMR_SKIP_BED=1` 與 `ASMR_SKIP_TRAIN=1`），採 `nfe_step=48`、5 取 1、反金屬音硬門檻與表達力 (`f0_std_st`) 評選及極短裸數字倒數驗證。
  - `colab_jobs/step2_train_v3_and_gen20min.py` + `colab_jobs/run_v3_train_and_20min.sh`：LoRA v3 與 20 分鐘生成管線。
- **母帶後製、有機事件混音與相似度檢驗**
  - `src/master_asmr.py`：互補式 `180 Hz` 零相位分頻母帶強化與 `-1.5 dBFS` 限幅。
  - `src/mix_tw_event_asmr.py`：事件驅動雙耳混音器，支援 `organic_countdown_timing` 精確時間錨點（不規則挑逗留白）、柔化近麥 EQ（含 `12.5 kHz` LPF 去除數碼毛邊）、人頭遮蔽雙耳化與同耳側鏈壓低。
  - `src/similarity_checker.py`、`src/similarity_ui.py`、`src/ui/similarity.html`：32-bit 感知雜湊 + 2D Log-Mel 滑窗比對器（支援 CLI 與 Web UI）。

---

## 本機環境安裝

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
Copy-Item config.example.yaml config.yaml
# 於 .env 填入 TG_API_ID, TG_API_HASH, HF_TOKEN；於 config.yaml 填入抓取來源
```

---

## 常用指令

### 1. 多語言分庫雙耳逐字稿轉換
```powershell
.\.venv\Scripts\python.exe -m src.transcribe_asmr `
  --input data/audio `
  --out-dir data/transcripts `
  --language zh `
  --model large-v3 `
  --resume --analyze
```

### 2. 轉錄準確度 CER 評測
```powershell
.\.venv\Scripts\python.exe -m src.benchmark_transcriber `
  --ref-file path/to/script.txt `
  --hyp-jsonl "v3=data/transcripts/zh/sample.jsonl" `
  --language zh --prefix-align
```

### 3. 音訊相似度檢驗器（Web UI / CLI）
```powershell
.\.venv\Scripts\python.exe -m src.similarity_ui --port 8765

.\.venv\Scripts\python.exe -m src.similarity_checker `
  --target data/neural_demos/asmr_5min_v2_master.flac `
  --ref data/audio `
  --window-pct 2.0 `
  --json-out data/neural_demos/similarity_audit_5min_v2.json
```
