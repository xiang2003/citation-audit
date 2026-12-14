<p align="right"><a href="README.md">English</a> | <b>繁體中文</b></p>

# Real but Wrong：超越「存在與否」的 LLM 引用稽核

本專案是小論文 *"Real but Wrong: How Much Do Existence Checks Miss in
LLM-Generated Citations?"*（真實卻錯誤：只檢查存在性會漏掉多少 LLM 引用錯誤？）
的程式、資料與論文。

多數研究和工具只檢查 LLM 產生的引用**是否存在**。本專案再加上第二層：對於確實
存在的引用，被引論文的摘要是否真的**支持**引用它的那句話？研究問題有三個：
只檢查存在性會漏掉多少錯誤（RQ1）、以檢索為基礎的提示能否消除這些錯誤（RQ2），
以及 LLM 判定者與人工標註的一致程度（RQ3）。

```
generate ──► verify_exist ──► verify_support ──► judge2 ──► analyze ──► figures
(LLM 撰寫      (第一層：S2 /     (第二層：LLM       (第二判定者   (比例、bootstrap  (paper/figures、
 相關研究)     Crossref/OpenAlex)  依摘要判定)       只判樣本)     信賴區間、kappa)  numbers.tex)
```

## 重現論文中的每個數字（不需 API key，約 1 分鐘）

所有 LLM 輸出與 API 回應都快取在 `data/cache/` 並已 commit，因此整個分析可以離線重跑：

```bash
python -m venv .venv
.venv/Scripts/activate          # Windows；macOS/Linux 用 source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
python scripts/run_all.py --config configs/experiment.yaml --offline
```

這會重新產生 `results/summary.json`、`results/instances.csv`、
`paper/numbers.tex`、`paper/tables/main_table.tex` 和 `paper/figures/*`。
跑完後 `git status` 應該沒有任何變更。論文中的每個結果數字都取自
`paper/numbers.tex` 和 `paper/tables/`，沒有手打的數字。

測試環境為 Windows 11 上的 Python 3.14.4；套件版本固定在 `requirements.txt`。

## 從頭重跑實驗

### 1. 模型

模型設定在 `configs/experiment.yaml`：

| 角色 | 模型 | 系列 | 執行方式 |
|---|---|---|---|
| 生成模型 | Llama 3.1 8B | Meta | 本機（Ollama） |
| 生成模型 | Qwen2.5 7B | Alibaba | 本機（Ollama） |
| 生成模型 | Gemini 3.5 Flash-Lite | Google | API 免費方案（每分鐘 15 次、每日 500 次） |
| 支持度判定者（所有引用） | Phi-4 14B | Microsoft | 本機（Ollama） |
| 第二判定者（僅人工標註樣本） | Gemini 3.5 Flash-Lite | Google | API |

主判定者與所有生成模型來自不同系列，因此沒有判定者會評自家模型的輸出。Gemini
約需 60 次生成呼叫加上約 150 次第二判定呼叫，一天的免費額度就夠用。

- **本機模型（免費）：** 安裝 [Ollama](https://ollama.com) 後執行
  ```bash
  ollama pull llama3.1:8b
  ollama pull qwen2.5:7b
  ollama pull phi4:14b
  ```
  每個模型都能放進 12 GB 的 GPU；Ollama 一次只載入一個。
- **Gemini：** 在 Google AI Studio 建立 key，設成環境變數 `GEMINI_API_KEY`。
  用 `python -m citeaudit.list_gemini_models flash-lite` 確認你的 key 能用的
  model id，若不同就更新設定檔。呼叫速度會限制在設定的 `rpm` 內；若當日額度用完，
  程式會以 `QuotaExhausted` 停止，隔天重跑會從快取接續。
- **Claude（選用）：** 把 `claude-opus-5.5` 那一項設成 `enabled: true`，並以
  `ant auth login` 登入（或設定 `ANTHROPIC_API_KEY`）。改用 `claude-haiku-5-5`
  可降低費用。

### 2. 選用的 API key（提高速率上限）

| 變數 | 用途 | 沒設定時 |
|---|---|---|
| `S2_API_KEY` | Semantic Scholar | S2 限速時改查 Crossref/OpenAlex |
| `GEMINI_API_KEY` | Gemini 生成模型與第二判定者 | Gemini 相關項目會失敗；請在設定檔停用 |
| `OPENALEX_API_KEY` | OpenAlex | 與其他人共用少量的每日免費額度 |
| `CITEAUDIT_MAILTO` | Crossref polite pool | Crossref 較慢 |

key 會隨請求送出，但絕不會寫入 `data/cache/`。

### 3. 執行

```bash
# 冒煙測試：模擬的生成模型與判定者、真實的學術 API、2 個主題（約 5 分鐘）
python scripts/run_all.py --config configs/smoke.yaml

# 論文使用的實驗：前 10 個主題 x 2 種條件 x 所有啟用的模型
python scripts/run_all.py --config configs/experiment.yaml
```

論文報告的是 `configs/topics.yaml` 30 個主題中的前 10 個（`configs/experiment.yaml`
裡的 `n_topics: 10`）。把它設成 `n_topics: null` 就會跑全部 30 個；多出來的主題不在
快取裡，所以需要模型和 API。

每個階段也可以單獨執行：`python -m citeaudit.<stage> --config ...`，
`<stage>` 可為 `generate`、`verify_exist`、`verify_support`、`analyze`、`figures`。
重跑的成本很低：已在 `data/cache/` 裡的內容不會再請求一次。

當某個來源查詢失敗時（沒有 `S2_API_KEY` 時 Semantic Scholar 常回 429），
`verify_exist` 會把該參考文獻標成 `unresolved`，而失敗的回應不會被快取。為了讓
標籤不受 API 當下忙碌程度影響，它會對這些查詢最多再重試
`verification.retry_passes` 輪，最後印出 `all lookups completed without source
errors`，或是列出仍失敗數量的警告。若看到警告，請稍後再跑一次 `verify_exist`，
再接著跑 `verify_support` 和 `analyze`。

### 4. 人工標註

兩層檢查都以人工標籤驗證。標註者看不到管線或任何判定者給的標籤。

**第一層：存在性與 metadata**（在 `verify_exist` 之後）：約 60 條被引用的參考文獻，
每種管線標籤各 15 條（`annotation.n_exist_per_label`）。工具會顯示模型寫出的參考
文獻，並附上 Google Scholar 和 DBLP 的搜尋連結；你查證後選擇 `exists_correct`、
`exists_metadata_error`、`fabricated` 或 `cannot_verify`。

```bash
python -m citeaudit.annotate sample --layer exist --config configs/experiment.yaml
python -m citeaudit.annotate label  --layer exist --config configs/experiment.yaml
```

**第二層：支持度（RQ3）**（在 `verify_support` 之後）：約 150 個引用實例，
每個「模型 × 條件」組合 25 個。

```bash
python -m citeaudit.annotate sample --config configs/experiment.yaml   # 預設為 --layer support
python -m citeaudit.annotate label  --config configs/experiment.yaml   # 互動式，可中斷後接續
python scripts/run_all.py --config configs/experiment.yaml --from judge2   # 第二判定者 + 分析
```

也可以不用 `label`，改用 `export-csv` 匯出，在 Excel 填 `human_label` 欄，再用
`import-csv` 匯入（`--layer` 參數相同）。

分析會報告：

- **第一層：** 每種管線標籤的精確率；雙方都有明確判斷時的 Cohen's kappa（排除管線的
  `unresolved` 與人工的 `cannot_verify`）；`unresolved` 中實際為捏造的比例；以及用
  人工樣本重新加權管線標籤後的各標籤比例。樣本依管線標籤分層抽樣，因此各標籤精確率
  與重新加權的比例都是不偏的。這些比例以被引用的參考文獻計，而非引用實例。
- **第二層：** 主判定者 vs. 人工、第二判定者 vs. 人工，以及兩位判定者之間的 kappa。
- **敏感度分析（`summary.json` 的 `sensitivity_exists_correct`，巨集 `\Sens*`）：**
  只用 `exists_correct` 的參考文獻重算第二層比例。有些被管線標成
  `exists_metadata_error` 的參考文獻其實是捏造的，只是籠統的標題剛好對到一篇不相干的
  論文，判定者因此讀到錯的摘要；這項分析顯示它們對第二層比例的影響有多大。

## 定義

- **分析單位：** 引用實例，即一組（句子、被引參考文獻）。
- **第一層標籤：** `exists_correct`、`exists_metadata_error`（第一作者姓氏不符，或
  年份差超過 1）、`unresolved`（最接近的標題相似度落在 [0.75, 0.90)，或查詢失敗）、
  `fabricated`（任何資料庫都找不到相似度 ≥ 0.75 的標題）。
- **第二層標籤**（僅針對存在的參考文獻）：`supported`、`topical_only`、
  `unsupported`、`cannot_judge`（找不到摘要，或判定者輸出無法解析）。
- **存在性標記：** 捏造、未確定或 metadata 錯誤。
  **完整標記：** 存在性標記或不支持（strict 版本：也包含只是主題相關）。
- **隱藏比：** 完整標記 ÷ 存在性標記。值為 1 表示只檢查存在性不會漏掉任何錯誤。
- **信賴區間：** 95% 百分位 bootstrap，以主題為單位重抽（cluster bootstrap），
  重抽 1,000 次。

## 種子與確定性

| 項目 | 種子 | 位置 |
|---|---|---|
| 標註樣本、bootstrap | `seed: 20261211` | `configs/experiment.yaml` |
| Ollama 生成（temperature 0） | `generation.seed: 0` | `configs/experiment.yaml` |
| Gemini（模型預設 temperature） | `generation.seed: 0` | `configs/experiment.yaml` |
| Claude | 目前的模型不接受取樣參數 | 輸出由快取固定 |

LLM 輸出在不同模型版本之間無法逐位元重現，因此論文數字以快取為準，而非種子。

## 專案結構

```
configs/            experiment.yaml（主設定）、smoke.yaml、topics.yaml（30 個固定主題）
prompts/            生成提示（閉卷、檢索）與判定提示
src/citeaudit/      管線各階段 + check_bib、audit_numbers、lit_search 工具
scripts/run_all.py  一個指令跑完整條管線
data/cache/         所有 LLM 與 API 回應（可重現性的紀錄）
data/retrieval/     檢索條件中提供給模型的候選論文
data/generations/   每個（模型、條件、主題）一個 JSON
data/annotations/   人工標籤
results/            exist.jsonl、support.jsonl、instances.csv、summary.json
paper/              main.tex、references.bib、自動產生的 numbers.tex、tables/、figures/
.claude/skills/     agent skills（見下方）
tests/              單元測試：python -m pytest
```

## Agent skills（加分項）

`.claude/skills/` 把管線包成四個 skill，用 Claude Code 開啟本 repo 時會自動載入：

| Skill | 功能 |
|---|---|
| `citation-check` | 對任意 `.tex` + `.bib` 做兩層檢查（存在性、metadata、支持度） |
| `results-audit` | 離線重跑全部流程，並標出論文中手打的數字 |
| `figure-regen` | 從結果重新產生圖、表與數字巨集 |
| `lit-search` | 搜尋 Semantic Scholar 並輸出附摘要、已驗證的 BibTeX |

## 編譯論文

`paper/main.tex` 使用 arXiv preprint 樣式，`paper/arxiv.sty` 已包含在 repo 中（取自
Overleaf 範本 "Style and Template for Preprints (arXiv, bio-arXiv)"）。把整個 `paper/`
資料夾上傳到任一 Overleaf 專案，並把 `main.tex` 設為主文件即可；或在 `paper/` 裡執行
`pdflatex main && bibtex main && pdflatex main && pdflatex main`。

## 授權

程式碼：MIT。快取的 API 回應依 Semantic Scholar、Crossref 與 OpenAlex 的使用條款。
