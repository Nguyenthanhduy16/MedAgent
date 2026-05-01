# MedAgent 

> **AI-Powered Medical Assistant** — Tra cứu thông tin thuốc, tư vấn triệu chứng và phân tích kho dược thông minh.

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://python.org)
[![Gradio](https://img.shields.io/badge/Gradio-5.x-F7CA18?logo=gradio&logoColor=white)](https://gradio.app)
[![OpenAI](https://img.shields.io/badge/OpenAI-GPT--4o-412991?logo=openai&logoColor=white)](https://openai.com)
[![Qdrant](https://img.shields.io/badge/Qdrant-Vector%20DB-DC244C?logo=qdrant&logoColor=white)](https://qdrant.tech)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

---

## 📖 Mục lục

- [Giới thiệu](#-giới-thiệu)
- [Tính năng](#-tính-năng)
- [Kiến trúc hệ thống](#-kiến-trúc-hệ-thống)
- [Cấu trúc dự án](#-cấu-trúc-dự-án)
- [Cài đặt](#-cài-đặt)
- [Cấu hình](#-cấu-hình)
- [Chạy ứng dụng](#-chạy-ứng-dụng)
- [Xây dựng lại cơ sở dữ liệu](#-xây-dựng-lại-cơ-sở-dữ-liệu)
- [Kiểm thử](#-kiểm-thử)
- [Lưu ý bảo mật](#-lưu-ý-bảo-mật)

---

## 🌟 Giới thiệu

**MedAgent** là chatbot y tế thông minh được xây dựng trên nền tảng **Retrieval-Augmented Generation (RAG)** kết hợp với hệ thống truy vấn kho dữ liệu dược phẩm. Hệ thống có khả năng:

- Trả lời câu hỏi y tế dựa trên nguồn dữ liệu thuốc đáng tin cậy
- Tìm kiếm web để bổ sung thông tin mới nhất khi cần thiết
- Truy vấn cơ sở dữ liệu kho thuốc SQLite và sinh biểu đồ thống kê
- Định tuyến thông minh giữa RAG y tế và truy vấn CSDL

> ⚠️ **Lưu ý**: Thông tin cung cấp chỉ mang tính chất tham khảo, không thay thế tư vấn từ bác sĩ.

---

## ✨ Tính năng

| Tính năng | Mô tả |
|-----------|-------|
| 💊 **Tra cứu thuốc** | Tìm kiếm công dụng, liều lượng, chống chỉ định của thuốc qua RAG |
| 🩺 **Tư vấn triệu chứng** | Phân tích triệu chứng và đề xuất hướng xử lý |
| ⚠️ **Cảnh báo tương tác** | Kiểm tra tương tác thuốc và tác dụng phụ |
| 🔍 **Web Search Fallback** | Tự động tìm kiếm web khi không đủ ngữ cảnh RAG |
| 📊 **Thống kê kho thuốc** | Truy vấn SQL tự động và sinh biểu đồ Matplotlib |
| 🔀 **Router thông minh** | Phân loại và định tuyến câu hỏi tự động |
| 🎨 **UI hiện đại** | Giao diện Gradio với thiết kế dark mode chuyên nghiệp |

---

## 🏗️ Kiến trúc hệ thống

```
Người dùng
    │
    ▼
┌─────────────────────┐
│   Gradio Interface  │  ← chatbot_app.py
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│   Router Pipeline   │  ← query/router_pipeline.py
└────┬────────────────┘
     │
     ├──────────────────────────────────┐
     ▼                                  ▼
┌────────────────────┐     ┌────────────────────────┐
│  Medical Pipeline  │     │   Store Pipeline       │
│  query/medical/    │     │   query/store/         │
├────────────────────┤     ├────────────────────────┤
│ • Qdrant RAG       │     │ • SQLite Query         │
│ • Web Search       │     │ • Chart Generation     │
│ • Context Gate     │     │ • Matplotlib           │
│ • Answer Gen       │     └────────────────────────┘
└────────────────────┘
          │
          ▼
┌─────────────────────┐
│   Core Utilities    │  ← query/core/
├─────────────────────┤
│ • LLM (OpenAI)      │
│ • Embedding (Gemini)│
│ • Qdrant Client     │
│ • Pydantic Schemas  │
└─────────────────────┘
```

---

## 📁 Cấu trúc dự án

```
MedChatbot/
├── chatbot_app.py              # Điểm khởi động ứng dụng Gradio
├── requirements.txt            # Các thư viện Python cần thiết
├── .env                        # Biến môi trường 
├── query/                      # Logic xử lý câu hỏi
│   ├── router_pipeline.py      # Router phân loại & định tuyến
│   ├── medical_query_pipeline.py
│   ├── router/                 # Module phân loại câu hỏi
│   ├── medical/                # Pipeline y tế (RAG + Web Search)
│   │   ├── medical_pipeline.py
│   │   ├── medical_rag.py
│   │   ├── medical_search.py   # DuckDuckGo web search
│   │   └── context_gate.py     # Kiểm soát ngữ cảnh RAG
│   ├── store/                  # Pipeline truy vấn kho thuốc
│   │   └── store_pipeline.py   # SQL generation + Chart
│   ├── core/                   # Tiện ích dùng chung
│   │   ├── llm.py              # OpenAI client wrapper
│   │   ├── embedding.py        # Google Gemini embeddings
│   │   ├── rag.py              # Qdrant retrieval
│   │   ├── structure.py        # Pydantic schemas
│   │   └── embed_to_qdrant.py  # Script nạp dữ liệu vào Qdrant
│   ├── prompt_templates/       # Prompt theo từng tính năng
│   │   ├── base.py
│   │   ├── medical.py
│   │   ├── router.py
│   │   └── store.py
│   └── drugs-data-main/        # Dữ liệu thuốc JSON (evaluation)
│
├── sqlite-db/                  # Kho cơ sở dữ liệu dược phẩm
│   ├── data/                   # CSV seed data và ERD
│   ├── database/
│   │   └── drug-warehouse.db   # SQLite database
│   └── src/                    # Script tạo lại DB
│       └── main.py
│
└── tests/                      # Kiểm thử đơn vị
    └── test_context_gate.py
```

---

## ⚙️ Cài đặt

### Yêu cầu hệ thống

- Python **3.10** trở lên
- Tài khoản OpenAI (API key)
- Tài khoản Google AI (API key)
- Qdrant instance (cloud hoặc local)

### Bước 1: Clone repository

```bash
git clone <repository-url>
cd MedChatbot
```

### Bước 2: Tạo và kích hoạt môi trường ảo

```bash
# Windows
python -m venv venv
.\venv\Scripts\Activate.ps1

# macOS/Linux
python -m venv venv
source venv/bin/activate
```

### Bước 3: Cài đặt thư viện

```bash
pip install -r requirements.txt
```

---

## 🔑 Cấu hình

Tạo file `.env` tại thư mục gốc dự án:

```env
# OpenAI Configuration
OPENAI_API_KEY=sk-...

# Google AI Configuration (for Gemini Embeddings)
GOOGLE_API_KEY=AIza...

# Qdrant Vector Database
QDRANT_URL=https://your-cluster.qdrant.tech
QDRANT_API_KEY=your-qdrant-api-key   # Bỏ qua nếu dùng local

# Optional Settings
QDRANT_COLLECTION_NAME=medical_data
```

---

## 🚀 Chạy ứng dụng

```bash
# Kích hoạt môi trường ảo (nếu chưa)
.\venv\Scripts\Activate.ps1

# Chạy chatbot
python chatbot_app.py
```

Ứng dụng sẽ khởi động tại `http://localhost:7860`

---

## 🗄️ Xây dựng lại cơ sở dữ liệu

Nếu cần tạo lại SQLite database từ dữ liệu CSV:

```bash
cd sqlite-db\src
python main.py
```

### Nạp dữ liệu thuốc vào Qdrant

```bash
python query\core\embed_to_qdrant.py
```

> Yêu cầu cấu hình `QDRANT_URL` và `GOOGLE_API_KEY` trong `.env`.

---

## 🧪 Kiểm thử

```bash
# Chạy tất cả tests
pytest tests/

# Chạy test cụ thể
pytest tests/test_context_gate.py -v
```

---

## 🛠️ Tech Stack

| Thành phần | Công nghệ |
|------------|-----------|
| **UI Framework** | [Gradio](https://gradio.app) |
| **LLM** | OpenAI GPT-4o |
| **Embeddings** | Google Gemini Embedding |
| **Vector DB** | [Qdrant](https://qdrant.tech) |
| **SQL Database** | SQLite 3 |
| **Web Search** | DuckDuckGo Search (DDGS) |
| **Data Validation** | Pydantic |
| **Visualization** | Matplotlib |

---

