# Alimeniverse Corpus — PG + MCP 計畫書

## 目標

將 2.52 億字多語言歷史料理文獻 corpus（含原圖）導入 PostgreSQL，建立 MCP server 供 AI agent 查詢。

---

## 現有資產

| 資產 | 位置 | 大小 |
|------|------|------|
| Text corpus (all languages) | p1:`data/corpus/` | 255 MB, 12,707 files |
| Japanese page images | local:`pages/` → 待搬 p1 | 3.5 GB, 12,434 JPGs |
| Gallica/Archive.org texts | p1:`data/gallica/`, `data/archive-org/` | 66 MB |
| Reference books | p1:`data/reference/` | ~50 MB |
| VLM OCR (進行中) | local:`text/ndl-*-vlm/` | 估 ~30 MB |

## 架構

```
┌─────────────────────────────────────────────────────┐
│  MCP Client (Kiro / Claude / any agent)             │
└──────────────────────┬──────────────────────────────┘
                       │ MCP protocol (stdio / SSE)
┌──────────────────────▼──────────────────────────────┐
│  alimeniverse-mcp (Python, FastMCP)                 │
│                                                     │
│  Tools:                                             │
│    search_text(query, lang?, category?)             │
│    search_semantic(query, limit?)                   │
│    get_page(book_slug, page_num) → text + image_url │
│    get_book(slug) → metadata + full text            │
│    list_books(lang?, category?, year_range?)        │
│    compare_sources(topic, languages[])              │
└──────────────────────┬──────────────────────────────┘
                       │ SQL + pgvector
┌──────────────────────▼──────────────────────────────┐
│  PostgreSQL 16 + pgvector (on p1.lcn.tw)            │
│                                                     │
│  Tables: books, pages, chunks (optional)            │
│  Indexes: GIN (FTS), HNSW (vector), B-tree         │
└──────────────────────┬──────────────────────────────┘
                       │
┌──────────────────────▼──────────────────────────────┐
│  Filesystem (p1.lcn.tw)                             │
│  /home/felix/projets/alimeniverse/                  │
│    images/japan/  ← 12,434 page scans              │
│    data/corpus/   ← text files (backup/source)      │
└─────────────────────────────────────────────────────┘
```

## DB Schema

```sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE books (
    id SERIAL PRIMARY KEY,
    slug TEXT UNIQUE NOT NULL,
    title TEXT NOT NULL,
    title_romanized TEXT,
    language VARCHAR(10) NOT NULL,       -- ja, fr, it, en, de, la, ...
    year INTEGER,
    year_end INTEGER,                    -- for multi-year works
    source VARCHAR(20),                  -- NDL, Archive.org, Gallica, manual
    source_pid TEXT,
    source_url TEXT,
    category TEXT[] DEFAULT '{}',        -- {料理, 製糖, 漬物, ...}
    ocr_method VARCHAR(30),             -- parseq-lite, qwen3.5-9b-vlm, trocr, archive.org-ocr
    total_pages INTEGER,
    total_chars INTEGER,
    metadata JSONB DEFAULT '{}',         -- flexible extra fields
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE pages (
    id SERIAL PRIMARY KEY,
    book_id INTEGER NOT NULL REFERENCES books(id) ON DELETE CASCADE,
    page_num INTEGER NOT NULL,
    ocr_text TEXT DEFAULT '',
    ocr_method VARCHAR(30),
    char_count INTEGER GENERATED ALWAYS AS (length(ocr_text)) STORED,
    image_path TEXT,                      -- relative: "japan/tougyou-binran-v1/page_020.jpg"
    iiif_url TEXT,                        -- NDL IIIF URL for on-demand fetch
    tsv tsvector GENERATED ALWAYS AS (
        to_tsvector('simple', coalesce(ocr_text, ''))
    ) STORED,
    embedding vector(1024),              -- page-level semantic vector
    UNIQUE(book_id, page_num)
);

CREATE INDEX idx_pages_tsv ON pages USING GIN(tsv);
CREATE INDEX idx_pages_book ON pages(book_id, page_num);
CREATE INDEX idx_pages_embedding ON pages USING hnsw(embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);
CREATE INDEX idx_books_language ON books(language);
CREATE INDEX idx_books_category ON books USING GIN(category);
```

## MCP Tools 定義

### 1. `search_text`
```json
{
  "name": "search_text",
  "description": "全文搜索歷史料理文獻。支持日/法/義/英/德/拉丁等語言。",
  "parameters": {
    "query": "搜索關鍵詞（原文語言）",
    "language": "篩選語言 (optional): ja, fr, it, en, de, la",
    "category": "篩選類別 (optional): 料理, 製糖, 菓子, 漬物, ...",
    "limit": "最大結果數 (default: 10)"
  },
  "returns": "matching pages with context snippets + book metadata"
}
```

### 2. `search_semantic`
```json
{
  "name": "search_semantic",
  "description": "語義搜索 — 用自然語言查找相關段落，跨語言。",
  "parameters": {
    "query": "自然語言描述 (any language)",
    "limit": "最大結果數 (default: 5)"
  },
  "returns": "semantically similar pages with relevance scores"
}
```

### 3. `get_page`
```json
{
  "name": "get_page",
  "description": "取得特定頁面的 OCR 文字 + 原圖路徑。",
  "parameters": {
    "book_slug": "書籍 slug",
    "page_num": "頁碼"
  },
  "returns": "{ text, image_url, book_title, ocr_method }"
}
```

### 4. `list_books`
```json
{
  "name": "list_books",
  "description": "列出所有書籍，可按語言/類別/年代篩選。",
  "parameters": {
    "language": "optional",
    "category": "optional",
    "year_from": "optional",
    "year_to": "optional"
  },
  "returns": "list of { slug, title, language, year, pages, category }"
}
```

### 5. `get_book`
```json
{
  "name": "get_book",
  "description": "取得一本書的完整文字（或摘要）。",
  "parameters": {
    "slug": "書籍 slug",
    "format": "full | summary | toc (default: summary)"
  }
}
```

## 導入流程

```
1. p1 上安裝 pgvector extension
2. CREATE tables + indexes
3. 導入 books metadata (從目錄結構 + 檔名推斷)
4. 導入 pages text (逐檔讀入)
5. 搬圖片到 p1 (rsync pages/ → p1:images/japan/)
6. 生成 page embeddings (Qwen3-Embedding-4B on p1 or local)
7. 部署 MCP server
```

## 向量化策略

- **Model**: `Qwen/Qwen3-Embedding-4B` (multilingual, 1024-dim)
  - 已在本地 HF cache
  - 支持中日法義英德拉丁 — 跨語言搜索
- **粒度**: Page-level（每頁一個 vector）
  - 12,707 pages × 1024-dim × 4 bytes = 52 MB vectors
  - 短頁 truncate, 長頁取前 512 tokens
- **備選**: Chunk-level (split by paragraph, ~5 per page)
  - 63,000 chunks, 260 MB vectors
  - 更精確但 initial MVP 不需要

## 估算

| 項目 | 大小 |
|------|------|
| PG tables + overhead | 332 MB |
| GIN FTS index | 102 MB |
| Vectors + HNSW index | 130 MB |
| **PG total** | **~564 MB** |
| Images on disk | 3.5 GB |
| **Grand total** | **~4.1 GB** |

p1 剩餘空間: 156 GB — 無壓力。

## Timeline 估算

| Step | 時間 | 備註 |
|------|------|------|
| PG schema + import script | 1h | |
| 導入 text (12,707 files) | 5 min | bulk COPY |
| 搬圖片到 p1 | 15 min | rsync 3.5GB |
| 生成 embeddings | 2-4h | 12,707 pages on local MLX |
| MCP server 基本版 | 2h | search_text + get_page |
| MCP server 完整版 | 4h | semantic search + all tools |
| **Total** | **~1 day** | |

## 決策點（待確認）

1. **PG 位置**: p1 上的現有 PG？還是新建 DB？
2. **圖片服務**: 
   - A) MCP 回傳 base64（小圖 OK）
   - B) MCP 回傳 file path，client 自己讀
   - C) 簡單 HTTP server serve 圖片
3. **Embedding model**: 
   - Qwen3-Embedding-4B（本地 MLX，最強跨語言）
   - 或在 p1 上跑（如果有 GPU/足夠 RAM）
4. **MCP 部署方式**:
   - stdio (本地 agent 直接 spawn)
   - SSE over HTTP (遠端 agent 可連)
   - 或兩者都支持
5. **VLM OCR 完成後**: 是否用 VLM 版覆蓋 PARSeq 版？還是保留兩版讓 MCP 選最佳？

---

*Last updated: 2026-07-19*
