# ASMR_Lab

以 AI Agent 驅動的雙耳立體聲 ASMR 資料抓取、語音淨化、Diffusers DiT LoRA 訓練、無剪接長時序生成、母帶後製與抗抄襲滑窗指紋檢驗工具箱。

> 本儲存庫僅含程式碼與範本設定；所有 Telegram 憑證（`.env` / `*.session`）、私人抓取來源設定（`config.yaml`）、Training Data（`data/`）、訓練權重（`models/`）、內部分析文件（`docs/`）及生成音檔均透過 `.gitignore` 嚴格排除。

---

## 核心模組

- **Telegram 素材抓取與雙耳物理體檢**
  - `src/tg_fetch.py`：支援頻道標籤、訊息 ID 精準抓取、相簿/回覆標籤繼承與壓縮檔解包，自動轉為 `44.1kHz 16-bit` 立體聲無損 FLAC 並檢驗左右分離度（ILD Std）與高頻頻寬。
  - `src/inspect_dataset.py`：檢視 `data/manifest.db` 素材統計。
- **聲學切片、雙引擎去人聲與多軸主動學習分類庫**
  - `src/segment_tagger.py`：依能量波谷切段並基於 100ms／1s 雙耳包絡與相關係數自動區分左耳、右耳、雙耳交替、雙耳同時（含不對稱雙耳）與居中同源，同時標記節奏速度、口水濕度與停頓特徵。
  - `src/prepare_whisper_pack.py` + `colab_jobs/step1b_whisper_audit.py` + `src/speech_filter.py`：結合本機分耳 `Silero VAD` 與 Colab Whisper `turbo` 聽寫掃描，識別、隔離或分耳無損回收含人聲／耳語片段。
  - `src/audio_taxonomy.py` + `colab_jobs/step_clap_embed.py`：以 `LAION-CLAP` 語意嵌入與 22 維物理聲學、雙耳包絡相關與語音帶諧波特徵執行非破壞性聚類，並訓練四軸正交獨立多標籤分類器（空間方向／人聲狀態／原子動作道具／強度風格）。
- **訓練集組裝與雲端 LoRA 訓練 / 生成**
  - `src/dataset_builder.py`：依原檔真實底噪過濾高底噪異常、整併 28–45s 無剪接長窗與雙耳同時配對訓練樣本。
  - `colab_jobs/step2_train_and_gen.py` & `colab_jobs/step3_infer_10min_spatial.py`：透過 WSL `google-colab-cli` 在 Colab GPU 訓練純 `diffusers` (`StableAudioDiTModel`) + `peft` LoRA（含 EMA 與 cosine v-prediction），並使用 RePaint 潛空間外推與 Whisper 零人聲複檢產生連續音軌。
- **母帶強化**
  - `src/master_asmr.py`：低頻切濾、門控 `7.5k–16.5kHz` 口水濕度激勵、`>250Hz` 感知響度弧線與雙耳連動防破音限幅。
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
