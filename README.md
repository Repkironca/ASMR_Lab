# ASMR_Lab

以 AI Agent 驅動的雙耳立體聲 ASMR 資料抓取、語音淨化、Diffusers DiT LoRA 訓練、無剪接長時序生成、母帶後製與抗抄襲滑窗指紋檢驗工具箱。

> 本儲存庫僅含程式碼與範本設定；所有 Telegram 憑證（`.env` / `*.session`）、私人抓取來源設定（`config.yaml`）、Training Data（`data/`）、訓練權重（`models/`）、內部分析文件（`docs/`）及生成音檔均透過 `.gitignore` 嚴格排除。

---

## 核心模組

- **Telegram 素材抓取與雙耳物理體檢**
  - `src/tg_fetch.py`：支援頻道標籤、訊息 ID 精準抓取、相簿/回覆標籤繼承與壓縮檔解包，自動轉為 `44.1kHz 16-bit` 立體聲無損 FLAC 並檢驗左右分離度（ILD Std）與高頻頻寬。
  - `src/inspect_dataset.py`：檢視 `data/manifest.db` 素材統計。
- **聲學切片、雙引擎多語去人聲與多軸主動學習分類庫**
  - `src/segment_tagger.py`：依能量波谷切段並基於 100ms／1s 雙耳包絡與相關係數自動區分左耳、右耳、雙耳交替、雙耳同時（含不對稱雙耳）與居中同源，同時標記節奏速度、口水濕度與停頓特徵。
  - `src/prepare_whisper_pack.py` + `colab_jobs/step1b_whisper_audit.py` + `colab_jobs/run_whisper_audit.sh` + `src/speech_filter.py`：結合本機分耳 `Silero VAD` 與 Colab Whisper `turbo` 中日韓英自動偵測多語聽寫精篩，識別、隔離或分耳無損回收含說話／耳語片段。
  - `src/audio_taxonomy.py` + `colab_jobs/step_clap_embed.py`：以 `LAION-CLAP` 語意嵌入與 22 維物理聲學、雙耳包絡相關與語音帶諧波特徵執行非破壞性聚類，並訓練四軸正交獨立多標籤分類器（空間方向／人聲狀態／原子動作道具／強度風格）。
- **純淨訓練集組裝與分階段雲端 LoRA 訓練／生成**
  - `src/dataset_builder.py` & `src/build_v3_dataset.py`：合併 CJK Whisper 複檢結果並依原檔真實底噪門檻過濾高底噪異常，組裝多創作者純淨無剪接長窗與雙耳配對訓練集。
  - `colab_jobs/step2_train_v3_and_gen20min.py` & `colab_jobs/run_v3_train_and_20min.sh`：將訓練、串流生成、Whisper `turbo` 零人聲檢核、異常片段重抽與純 CPU 跨段縫合拆分為獨立隔離階段（含 VRAM 自動探針、磁碟潛空間快取與同聲道防塌縮 RePaint 護欄）。
  - `colab_jobs/step4_gen_zh_countdown.py` & `colab_jobs/run_zh_countdown.sh`：透過 `Qwen3-TTS`（Built-in Voice + `sdpa`）依聲學氣音比（`voicing_ratio` / 高頻氣流能量）自動挑軌合成中文耳語語料。
  - `src/build_tw_whisper_dataset.py`：從雙耳立體聲 ASMR 音檔以分耳 `Silero VAD` 隔離主導人聲耳道（避免雙耳異相抵銷），重取樣為 `24 kHz` 近距離氣音微語資料集並依 `voicing_ratio` 與情緒動態分層抽樣。
  - `colab_jobs/step5_train_tw_f5tts.py` & `colab_jobs/run_tw_3min_pipeline.sh`：分階段雲端 `F5TTS_v1_Base` 繁中氣音微調、3 階語氣參考樣本自動挑選、3 取 1 生成與 `Whisper turbo` 拼音/數字閉環回測 QC，並重用 `LoRA v3` 生成 3 分鐘獨立雙耳舔耳床軌。
- **多頻段母帶強化與雙耳語音混音**
  - `src/master_asmr.py`：以互補式 `180 Hz` 零相位分頻獨立追蹤「低頻耳壓 (`35–180 Hz`)」與「唇舌口水細節 (`>180 Hz`)」漸進曲線，搭配雙耳連動去刺耳／噴麥抑制、門控 `7.5k–16.5kHz` 濕度激勵、睡前平滑等響與 `-1.5 dBFS` 限幅。
  - `src/mix_countdown_asmr.py`：以 RBJ 雙二階近麥 EQ、真實人頭遮蔽效應（`ILD 15 dB + ITD 0.55 ms + 2.8 kHz LPF`）、死寂壓縮與同耳側鏈壓低（sidechain ducking）混音雙耳耳語與生成舔耳床軌。
  - `src/mix_tw_3min_asmr.py`：兩階段預先測長與分章節時間錨定雙耳混音器，支援 `180 Hz` 互補式床軌清晰度救護、左↔右交替平滑融合至雙耳環繞遞進，與無重疊倒數音軌對齊。
- **音訊滑窗抄襲與相似度檢驗器（獨立 Web UI + CLI）**
  - `src/similarity_checker.py`：以 32-bit 時頻差分感知雜湊（FFT 加速滑窗）＋ 2D Log-Mel NCC 結構相關驗證是否誤抄襲任何 Training Data，支援自訂目標時長百分比滑窗。
  - `src/similarity_ui.py` + `src/ui/similarity.html`：零外部相依獨立本機網頁介面，提供視覺化時間軸熱力圖、資料夾瀏覽器與 A/B 片段即時試聽。

---

## 本機環境安裝

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
Copy-Item config.example.yaml config.yaml
# 於 .env 填入 TG_API_ID, TG_API_HASH, HF_TOKEN；於 config.yaml 填入你的抓取來源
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
  --target data/neural_demos/asmr_10min_master.flac `
  --ref data/audio `
  --window-pct 1.0 `
  --json-out data/neural_demos/similarity_audit_master.json
```
