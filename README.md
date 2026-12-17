# ASMR_Lab

雙耳立體聲 ASMR 資料抓取、本機雙耳逐字稿分析、語音淨化與氣息音效庫萃取、神經音訊雙引擎訓練與生成（無對話雙耳動作 `LoRA` ＋ 近距離繁體中文氣音語音 `F5-TTS`＋ 台灣國語發音覆寫層 `TW-G2P`）、事件驅動與多頻段母帶混音，以及滑窗指紋相似度檢驗工具箱。

---

## 系統整體架構圖

```mermaid
flowchart TD
    subgraph S1["1. 資料擷取與雙耳物理體檢"]
        A1["src/tg_fetch.py + src/auth_telegram.py\n(Telegram 媒體抓取與壓縮解包)"]
        A2["src/audio_audit.py\n(統一 44.1kHz 無損 FLAC + ILD / HF 雙耳體檢)"]
        A3["data/manifest.db & data/audio/\n(標準化雙耳音訊資料庫)"]
        A1 --> A2 --> A3
    end

    subgraph S2["2. 多語淨化、本機逐字稿轉換與聲學分類"]
        B1["src/segment_tagger.py\n(波谷切片 / 左右耳與交替方向辨識)"]
        B2["src/speech_filter.py + step1b_whisper_audit.py\n(分耳 Silero VAD + Whisper 多語人聲複檢)"]
        B3["src/audio_taxonomy.py + step_clap_embed.py\n(LAION-CLAP + 22維聲學四軸分類)"]
        B4["src/transcribe_asmr.py + src/breath_sfx_bank.py\n(本機雙耳耳別時間軸逐字稿 + 風格統計 / 無字句氣息SFX庫)"]
        A3 --> B1 --> B2 --> B3
        A3 --> B4
    end

    subgraph S3A["3A. 無對話雙耳動作生成管線 (Colab GPU)"]
        C1["src/build_v3_dataset.py\n(跨來源無剪接雙耳訓練集組裝)"]
        C2["colab_jobs/step2_train_v3_and_gen20min.py\n(Stable Audio Open 1.0 LoRA 微調 + RePaint 串流生成)"]
        C3["Whisper 零人聲閉環複檢 + 跨段縫合\n(models/ 匯出權重)"]
        B2 --> C1 --> C2 --> C3
    end

    subgraph S3B["3B. 近距離繁中氣音語音管線 (Colab GPU)"]
        D1["src/build_tw_whisper_dataset.py + src/tw_g2p.py\n(分耳 Silero VAD 隔離單耳 -> 24kHz WAV + TW-G2P 發音覆寫)"]
        D2["colab_jobs/step5_train_tw_f5tts.py + run_tw_asmr_pipeline.sh\n(Whisper 繁中聽寫 -> F5TTS_v1_Base 微調 -> 支援 SKIP_TRAIN 續跑)"]
        D3["3 取 1 生成 + Whisper 拼音/幻覺回測挑選最佳軌\n(models/ 匯出權重)"]
        A3 --> D1 --> D2 --> D3
    end

    subgraph S4["4. 母帶強化、事件驅動雙耳混音與相似度檢驗"]
        E1["src/master_asmr.py\n(180Hz 互補雙頻段母帶救護與 -1.5dBFS 限幅)"]
        E2["src/mix_tw_event_asmr.py / mix_tw_3min_asmr.py\n(人頭遮蔽 ILD+ITD+LPF / 獨立氣息SFX注入 / 同耳側鏈壓低)"]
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
  - `src/tg_fetch.py`、`src/auth_telegram.py`、`src/list_channels.py`、`src/config_loader.py`、`src/db.py`、`src/inspect_dataset.py`：支援標籤／訊息 ID 精準抓取、相簿與回覆標籤繼承、壓縮檔自動解包與無損 FLAC 轉檔。
  - `src/audio_audit.py`：計算左右聲道相關係數、Side/Mid、ILD 標準差與高頻頻寬 (`16–20 kHz`)，過濾假立體聲與低音質檔案。
- **語音淨化、分類與資料集組裝**
  - `src/segment_tagger.py`、`src/speech_filter.py`、`src/prepare_whisper_pack.py`、`colab_jobs/step1b_whisper_audit.py`、`colab_jobs/run_whisper_audit.sh`：結合分耳 Silero VAD 與 Colab Whisper `turbo` 多語精篩。
  - `src/audio_taxonomy.py`、`colab_jobs/step_clap_embed.py`、`colab_jobs/run_clap_embed.sh`：`LAION-CLAP` 與聲學特徵聚類，四軸獨立標籤分類。
  - `src/transcribe_asmr.py`：獨立運作的本機雙耳逐字稿轉換與風格分析器，整合分耳 `Silero VAD`、`faster-whisper-large-v3-turbo` (`int8` CUDA) 與 `OpenCC`，產出帶 `[L]/[R]/[C]` 耳別與句間留白秒數之時間軸逐字稿及語氣助詞／停頓分布統計。
  - `src/tw_g2p.py`：繁體中文台灣國語發音覆寫層（TW-G2P），於 `F5-TTS` 訓練與推論期間修正常見差異讀音與句末輕聲語氣詞，並禁止將氣息擬聲詞直接送入 TTS 朗讀。
  - `src/breath_sfx_bank.py`：分耳無字句氣息、輕嘆與喘息音效萃取器，經 `Whisper` 複檢確認零語音洩漏後建置獨立 SFX 素材庫。
  - `src/build_v3_dataset.py`：依真實底噪與複檢結果組裝純淨無對話雙耳動作訓練集。
  - `src/build_tw_whisper_dataset.py`：專為近距離耳語設計的單耳主導通道隔離擷取器，避免雙耳異相混單聲道抵銷，產出 24 kHz 語音切片並依發聲率與動態分層（支援 `--exclude-glob`）。
- **雲端訓練與生成管線 (`colab_jobs/`)**
  - `colab_jobs/step2_train_v3_and_gen20min.py` + `colab_jobs/run_v3_train_and_20min.sh`：分階段隔離執行的 `Stable Audio Open 1.0` LoRA 訓練、無剪接長窗 RePaint 生成、Whisper 零人聲複檢與自動重抽縫合。
  - `colab_jobs/step5_train_tw_f5tts.py` + `colab_jobs/run_tw_asmr_pipeline.sh`：雲端 Whisper 繁中聽寫建表（掛載 `TW-G2P`）、`F5TTS_v1_Base` 微調、3 階語氣參考鎖定、3 取 1 生成＋拼音／幻覺回測挑選，並重用既有 LoRA 權重生成雙耳動作床軌；支援 `ASMR_SKIP_TRAIN=1` 分塊上傳既有微調權重續跑。
- **母帶後製、雙耳混音與相似度檢驗**
  - `src/master_asmr.py`：互補式 `180 Hz` 零相位分頻母帶強化（低頻耳壓 vs 唇舌口水細節獨立漸進控制）。
  - `src/mix_tw_event_asmr.py` / `src/mix_tw_3min_asmr.py`：事件驅動 4 幕雙耳混音器與兩階段防重疊編排，支援獨立氣息／喘息 SFX 插入、近麥暖聲 EQ、人頭遮蔽雙耳化 (`ILD 15 dB + ITD 0.55 ms + 2.8 kHz LPF`) 與同耳側鏈壓低。
  - `src/similarity_checker.py`、`src/similarity_ui.py`、`src/ui/similarity.html`：32-bit 感知雜湊 + 2D Log-Mel 滑窗比對器，支援 CLI 批次檢測與獨立本機 Web UI 試聽介面。

### 早期實驗模組

- `colab/stable_audio_lora.ipynb`、`colab_jobs/step1_vae_ab_test.py`、`colab_jobs/step2_train_and_gen.py`、`colab_jobs/step3_infer_10min_spatial.py`（及對應 `.sh`）與 `src/dataset_builder.py`、`src/compose_demo.py`、`blueprints/demo_3min.example.yaml`：早期雙耳 VAE 驗證與 10 分鐘實驗腳本。
- `colab_jobs/step4_gen_zh_countdown.py`、`colab_jobs/run_zh_countdown.sh`、`src/mix_countdown_asmr.py`：早期 `Qwen3-TTS` 中文倒數實驗管線。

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

## 啟動音訊相似度檢驗器

### 1. 啟動獨立 Web UI（自動開啟瀏覽器）
```powershell
.\.venv\Scripts\python.exe -m src.similarity_ui --port 8765
```

### 2. 使用 CLI 批次檢測
```powershell
.\.venv\Scripts\python.exe -m src.similarity_checker `
  --target data/neural_demos/asmr_20min_master.flac `
  --ref data/audio `
  --window-pct 2.0 `
  --json-out data/neural_demos/similarity_audit_20min.json
```

---

## 本機雙耳逐字稿轉換與風格分析

```powershell
.\.venv\Scripts\python.exe -m src.transcribe_asmr `
  --input data/audio `
  --output data/transcripts `
  --resume --analyze
```
