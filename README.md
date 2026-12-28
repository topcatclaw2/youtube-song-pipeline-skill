# youtube-song-pipeline-skill｜YouTube 歌曲下載・分離・簡譜 Skill

給一個 YouTube 網址（或本機音樂／影片檔案），由使用者選擇要做到哪一步：

1. **只下載**（`--mode download`）
2. **下載＋拆分**（`--mode split`）：拆成人聲與伴奏兩軌
3. **下載＋拆分＋簡譜**（`--mode jianpu`）：拆分後辨識人聲主旋律，產出簡譜草稿（Markdown 文字版、標準簡譜圖 SVG/PNG、音符 JSON、試聽 MIDI）

本工具本身不下載、不分離，而是串接兩個既有技能，彼此以 JSON manifest 交接檔案路徑，不猜檔名：

- [youtube-downloader-skill](https://github.com/topcatclaw2/youtube-downloader-skill)：下載影片／音訊，輸出 `download_manifest.json`
- [Voice_Remover](https://github.com/topcatclaw2/Voice_Remover)：`--mode split` 拆分人聲與伴奏，輸出兩軌 WAV 與 split manifest

## 使用方式

```bash
# 只下載（預設下載影片）
python youtube-song-pipeline/scripts/song_pipeline.py \
  "https://www.youtube.com/watch?v=VIDEO_ID" \
  --mode download --output-dir outputs/song1

# 下載＋拆分（預設只下載音訊並保留原始串流，避免 MP3 有損轉檔後再分離）
python youtube-song-pipeline/scripts/song_pipeline.py \
  "https://www.youtube.com/watch?v=VIDEO_ID" \
  --mode split --output-dir outputs/song1

# 下載＋拆分＋產生簡譜草稿
python youtube-song-pipeline/scripts/song_pipeline.py \
  "https://www.youtube.com/watch?v=VIDEO_ID" \
  --mode jianpu --output-dir outputs/song1

# 本機檔案直接拆分
python youtube-song-pipeline/scripts/song_pipeline.py \
  "local_mv.mp4" --mode split --output-dir outputs/song1
```

常用選項：

- `--download-kind video|audio`：覆寫自動選擇；想同時保留 MV 時用 `video`
- `--quality` / `--video-format`：影片畫質與容器，傳給下載器
- `--audio-format`：音訊格式，預設 `best` 保留原始串流；要 MP3 可指定 `mp3`
- `--start-time` / `--end-time`：只下載片段，適合先拿副歌測試
- `--model htdemucs`：分離速度優先（預設 `htdemucs_ft` 品質優先）
- `--stem-format mp3`：兩軌輸出 MP3（預設 WAV，適合後續分析）
- `--downloader-script` / `--splitter-script`：指定兩個技能腳本位置；未指定時依序找同層 repo、`~/.codex/skills`、`~/.agents/skills`，也可設環境變數 `YOUTUBE_DOWNLOADER_SCRIPT`、`VOCAL_REMOVER_SCRIPT`
- `--key` / `--tempo`：簡譜模式覆寫自動偵測的調性／速度，例如 `--key G`、`--key Am`、`--tempo 92`
- `--subdivision`：簡譜節奏格線；有歌詞／Whisper 時預設 4（十六分音符，歌詞完整優先），純旋律預設 2（八分音符，譜面較簡潔）
- `--lyrics-search "歌手 歌名"`：先查 LRCLIB 完整版歌詞（免費 API、含重複段落，只取文字）；或 `--lyrics 歌詞.txt` / `--lyrics-url 網址`（網路歌詞只取文字、不用其時間）
- `--whisper`：以 Whisper 辨識人聲軌取得逐字時間，作為歌詞放置位置的依據（組合方式：文字靠歌詞、位置靠 Whisper 核對；現場版與網路版段落不同時，沒唱到的字會回報未放置，不硬塞）。需先 `pip install faster-whisper`，`--whisper-model` 可選 small/medium 等，`--language` 預設 zh。找不到歌詞文字時，單用 `--whisper` 會以辨識文字當歌詞
- `--beats-per-measure`：拍號分子，預設 4（4/4）

## 輸出結構

```text
outputs/song1/
├── source/                    # 下載的來源檔
├── download_manifest.json
├── separated/
│   ├── <name>_vocals.wav
│   ├── <name>_accompaniment.wav
│   └── <name>_split_manifest.json
└── pipeline_manifest.json     # 本次模式、狀態與所有檔案路徑
```

`pipeline_manifest.json` 的 `status` 為 `downloaded`、`split-complete` 或 `jianpu-draft-complete`。簡譜模式另外在 `jianpu/` 資料夾產出樂譜 Markdown（文字代號版，方便改譜）、標準簡譜圖（SVG，ffmpeg 可用時另附 PNG；八分音符下加一線、十六分音符下加兩線，八度以數字上／下加點表示）、音符 JSON（含調性候選清單）與試聽 MIDI。

簡譜辨識方式：人聲軌以 YIN 演算法追蹤音高，伴奏軌分析速度、節拍與調性，再把節奏量化到節奏格線（有歌詞時十六分、純旋律八分）並排成小節。調性偵測可能混淆相近調（例如 G 大調與 D 大調），音符 JSON 會列出前三名候選，可用 `--key` 覆寫重跑。慢歌若伴奏是八分音符型態，速度可能被判成雙倍；程式會檢查半速的節拍相關性與旋律碎音程度，符合條件時自動折半並在音符 JSON 記錄 `tempo_correction`。產出定位為**扒譜草稿**：轉音、裝飾音與分離殘留可能造成多音或錯音，請對照原曲修正；試聽 MIDI 可快速檢查旋律是否大致正確。

同一個輸出資料夾重跑時會沿用已完成的下載與拆分（例如拆分失敗後重跑不必重新下載）；但若 `pipeline_manifest.json` 已存在，代表該次執行已完成，會拒絕覆寫，請換一個輸出資料夾。

## 專案結構

```text
youtube-song-pipeline-skill/
├── README.md
└── youtube-song-pipeline/            # skill 本體
    ├── SKILL.md
    ├── agents/
    │   └── openai.yaml
    └── scripts/
        ├── song_pipeline.py          # 串接下載／分離／簡譜
        ├── jianpu_transcribe.py      # 人聲辨識、標準簡譜圖、歌詞對齊
        └── whisper_lyrics.py         # Whisper 逐字時間
```

安裝方式：把三個 repo clone 到同一個資料夾下即可自動找到相依技能；
或把 `youtube-song-pipeline/` 放進你的 skills 目錄，並以
`--downloader-script` / `--splitter-script`（或環境變數
`YOUTUBE_DOWNLOADER_SCRIPT` / `VOCAL_REMOVER_SCRIPT`）指定相依腳本位置。

## 需求

- Python 3.10+、FFmpeg
- 下載：yt-dlp（由 youtube-downloader-skill 負責）
- 分離：Demucs（由 Voice_Remover 負責；CPU 上 `htdemucs` 約 1.8 分鐘/60 秒，
  `htdemucs_ft` 品質略佳但慢約 3.8 倍，GPU 上差距縮小）
- 簡譜辨識：numpy；歌詞時間對齊另需 faster-whisper

## 實測範例

梁靜茹《剪愛》現場版（5:16）：下載原始音訊 → htdemucs 分離 →
Whisper 逐字時間 → LRCLIB 完整版歌詞（335 字）→ 十六分格線簡譜圖，
歌詞成功對齊 311/335 字（93%），調性偵測 1=E、♩=66。

## 譜面清理與排版

- 碎音清理（寬鬆版）：只移除同時滿足「與前後音跳超過 7 個半音」且「被休止隔開」的
  單格碎片與開頭分離殘留，近音高裝飾音與有歌詞音節的音都保留；
  `--clean-jump` 可調整跳音門檻（越大越寬鬆），
  清理數量記錄在音符 JSON 的 `cleaning` 欄位
- 自適應排版：簡譜圖依每小節密度分行，十六分音符多的段落自動給更多寬度，
  不再擠在固定四小節一行的格子裡

- 調性偵測加了兩個錨點：伴奏低音根音（40–250Hz）與樂句句尾落音，
  避免五聲音階歌曲被判成屬調（基準：鄧麗君《月亮代表我的心》Db 誤判 G# → 修正後 C#）
- 全域音高偏移校正：老錄音可能整體低／高零點幾個半音，量化前先估計並補回
  （該基準偏移 −0.31 半音；音高正確率 75% → 83%）
- 裝飾音吸收：無歌詞承載的一格短音若與相鄰長音接近（≤2 半音）併入鄰音，
  承載歌詞的音永不吸收；另有經過音吸收（一格短音夾在差距 ≤3 半音的兩鄰音之間、音高介於兩者）（基準多音 156 → 106、正確率 83%；《剪愛》《幸福在歌唱》歌詞對齊同步提升）

## 記譜元素

- 樂句連音弧線：依停頓自動分句，在譜面上方畫弧線
- 三連音：偵測一拍內三個均分音，畫括號加「3」標記（文字版以 `^3` 表示）
- 重複段落：偵測完全相同的小節段落重現，在譜面標註「↻ 與第 N 小節起相同」
  （只標註、不改寫成反覆記號，避免悄悄刪掉段落）
- PDF 列印版：每次辨識自動附 A4 分頁 PDF（`_jianpu.pdf`）

## 注意事項

- 人聲分離是 AI 模型推估，和聲、合唱通常會留在人聲軌，殘響也可能串到任一軌，無法保證錄音室等級的隔離。
- 依賴（yt-dlp、FFmpeg、Demucs 與模型）由兩個被串接的技能各自負責；缺少時請先確認再安裝。
- 請只處理你擁有或獲得合法授權的內容，並遵守 YouTube 服務條款、著作權規範及所在地法律。
