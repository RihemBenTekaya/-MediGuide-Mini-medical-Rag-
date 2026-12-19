# 🏥 MediGuide - Multilingual Medical RAG Assistant

**MediGuide** is an intelligent, multilingual medical information assistant powered by Retrieval-Augmented Generation (RAG). It provides patient-friendly medical information in English and French, using the MedQuAD dataset and cross-lingual semantic search.

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

---

##  Project Overview

**Purpose:** Educational AI assistant for general medical information aimed at patients and the general public.

**Key Features:**
-  **Multilingual Support:** Ask questions in English or French
-  **Advanced Retrieval:** Hybrid search combining dense embeddings and BM25
-  **Medical Safety:** Built-in guardrails and emergency detection
-  **Grounded Answers:** Responses based on verified medical documents
-  **Cross-Lingual Search:** French queries retrieve English documents seamlessly
-  **Interactive UI:** Clean Streamlit interface with conversation history

** Important Disclaimer:** MediGuide provides general information for educational purposes only. It does **not** replace professional medical advice, diagnosis, or treatment.

---

##  Architecture

### RAG Pipeline

```
┌─────────────────┐
│  User Question  │ (English/French)
└────────┬────────┘
         │
         ▼
┌─────────────────────────────┐
│  Multilingual Embeddings    │ (E5-small)
│  "query: <question>"        │
└────────┬────────────────────┘
         │
         ▼
┌─────────────────────────────┐
│   Hybrid Retrieval          │
│  - Dense (ChromaDB)         │
│  - Sparse (BM25)            │
└────────┬────────────────────┘
         │
         ▼
┌─────────────────────────────┐
│  Top-K Documents            │ (with metadata)
└────────┬────────────────────┘
         │
         ▼
┌─────────────────────────────┐
│  Context Augmentation       │
│  + Safety Guardrails        │
└────────┬────────────────────┘
         │
         ▼
┌─────────────────────────────┐
│  LLM Generation             │ (Llama 3.1 70B via Groq)
└────────┬────────────────────┘
         │
         ▼
┌─────────────────────────────┐
│  Patient-Friendly Answer    │ + Sources + Disclaimer
└─────────────────────────────┘
```

### Technology Stack

| Component | Technology |
|-----------|-----------|
| **Language** | Python 3.8+ |
| **Dataset** | MedQuAD (Medical QA Dataset) |
| **Embeddings** | intfloat/multilingual-e5-small |
| **Vector Store** | ChromaDB |
| **Sparse Retrieval** | BM25Okapi |
| **LLM** | Llama 3.1 70B (Groq API) |
| **Frontend** | Streamlit |
| **Evaluation** | Custom metrics + scikit-learn |

---

##  Project Structure

```
MedQuAD/
├── data/
│   ├── raw/                    # Raw MedQuAD data
│   └── processed/              # Processed documents and chunks
├── src/
│   ├── ingestion.py           # Dataset loading and processing
│   ├── preprocessing.py       # Text cleaning and chunking
│   ├── embeddings.py          # Multilingual embeddings (E5)
│   ├── vector_store.py        # ChromaDB management
│   ├── retriever.py           # Dense, sparse, hybrid retrieval
│   ├── generator.py           # LLM answer generation (Groq)
│   └── evaluation.py          # Retrieval and answer metrics
├── app/
│   └── streamlit_app.py       # Interactive web interface
├── notebooks/
│   └── exploration.ipynb      # Dataset exploration notebook
├── results/                    # Evaluation results and exports
├── chroma_db/                  # Persistent vector database
├── requirements.txt            # Python dependencies
├── .env.example               # Environment variables template
└── README.md                  # This file
```

---

##  Setup Instructions

### 1. Prerequisites

- Python 3.8 or higher
- pip package manager
- Groq API key ([Get one here](https://console.groq.com))
- 4GB+ RAM recommended
- (Optional) GPU for faster embedding generation

### 2. Clone the Repository

```bash
git clone <your-repo-url>
cd MedQuAD
```

### 3. Create Virtual Environment

**Windows:**
```powershell
python -m venv venv
.\venv\Scripts\activate
```

**Linux/Mac:**
```bash
python -m venv venv
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure Environment Variables

```bash
# Copy the example file
cp .env.example .env

# Edit .env and add your Groq API key
# .env content:
GROQ_API_KEY=your_groq_api_key_here
```

### 6. Run the Data Pipeline

**Step 1: Load Dataset from HuggingFace**
```bash
python src/ingestion.py
```
- Downloads MedQuAD from HuggingFace
- Creates processed documents with metadata
- Generates evaluation set
- Output: `data/processed/documents.json`

**Step 2: Preprocess and Create Chunks**
```bash
python src/preprocessing.py
```
- Cleans text and removes duplicates
- Splits documents into chunks (500 chars with 50 overlap)
- Output: `data/processed/chunks.json`

**Step 3: Generate Embeddings**
```bash
python src/embeddings.py
```
- Loads multilingual-e5-small model
- Generates embeddings for all chunks
- Tests cross-lingual similarity
- Output: `data/processed/chunks_with_embeddings.json`

**Step 4: Create Vector Store**
```bash
python src/vector_store.py
```
- Initializes ChromaDB collection
- Indexes all document embeddings
- Enables semantic search
- Output: `chroma_db/` directory

---

## 🎮 Usage

### Launch Streamlit Application

```bash
streamlit run app/streamlit_app.py
```

The application will open in your browser at `http://localhost:8501`

### Using the Interface

1. **Select Settings** (left sidebar):
   - Response Language: Auto-detect, English, or French
   - Retrieval Method: Hybrid, Dense, or Sparse
   - Number of documents to retrieve (1-10)

2. **Ask a Question:**
   - Type your medical question in English or French
   - Click "🔍 Get Answer"

3. **View Results:**
   - See the generated answer with safety disclaimer
   - Review retrieved source documents
   - Check generation metadata

### Example Questions

**English:**
```
What are the symptoms of anemia?
How to prevent diabetes?
What is an MRI scan?
What causes high blood pressure?
```

**French:**
```
Quels sont les symptômes de l'anémie ?
Comment prévenir le diabète ?
Qu'est-ce qu'une IRM ?
Quelles sont les causes de l'hypertension ?
```

---

##  Testing Individual Modules

Each module can be tested independently:

```bash
# Test data ingestion
python src/ingestion.py

# Test preprocessing
python src/preprocessing.py

# Test embeddings
python src/embeddings.py

# Test vector store
python src/vector_store.py

# Test retrieval
python src/retriever.py

# Test answer generation (requires GROQ_API_KEY)
python src/generator.py

# Test evaluation metrics
python src/evaluation.py
```

---

##  Evaluation

### Running Evaluations

```python
from src.evaluation import RAGEvaluator
from src.embeddings import MultilingualEmbedder
from src.retriever import MedicalRetriever
from src.generator import MedicalAnswerGenerator

# Initialize evaluator
evaluator = RAGEvaluator()

# Test retrieval metrics
metrics = evaluator.evaluate_retrieval(
    retrieved_docs=retrieved_docs,
    relevant_ids=['doc1', 'doc2'],
    k_values=[1, 3, 5, 10]
)

# Test cross-lingual retrieval
cross_lingual = evaluator.evaluate_cross_lingual_retrieval(
    queries_en=['What is anemia?'],
    queries_fr=['Qu\'est-ce que l\'anémie ?'],
    retriever=retriever,
    top_k=5
)
```

### Metrics Implemented

**Retrieval Metrics:**
- Recall@K
- Precision@K
- MRR (Mean Reciprocal Rank)
- NDCG@K (Normalized Discounted Cumulative Gain)

**Answer Quality Metrics:**
- Answer Similarity (using embeddings)
- Faithfulness (context overlap)
- Coverage
- Cross-lingual retrieval overlap

---

##  Configuration

### Chunk Parameters

Modify in `src/preprocessing.py`:
```python
chunk_size = 500        # Characters per chunk
chunk_overlap = 50      # Overlapping characters
```

### Embedding Model

Change model in `src/embeddings.py`:
```python
model_name = "intfloat/multilingual-e5-small"
# Alternatives:
# - "BAAI/bge-m3" (larger, better performance)
# - "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
```

### LLM Configuration

Modify in `src/generator.py`:
```python
model_name = "llama-3.1-70b-versatile"
temperature = 0.3       # Lower = more deterministic
max_tokens = 1024       # Maximum response length
```

---

##  Troubleshooting

### Issue: "GROQ_API_KEY not found"
**Solution:** Create `.env` file with your API key:
```bash
GROQ_API_KEY=your_key_here
```

### Issue: "Chunks file not found"
**Solution:** Run the data pipeline in order:
```bash
python src/ingestion.py
python src/preprocessing.py
python src/embeddings.py
python src/vector_store.py
```

### Issue: "ChromaDB collection not found"
**Solution:** Run vector store initialization:
```bash
python src/vector_store.py
```

### Issue: "Out of memory during embedding"
**Solution:** Reduce batch size in `src/embeddings.py`:
```python
batch_size = 16  # Reduce from 32
```

### Issue: Slow embeddings generation
**Solution:** Use GPU if available, or reduce dataset size for testing

---

## 📚 Dataset Information

### MedQuAD Dataset

**Source:** [keivalya/MedQuad-MedicalQnADataset](https://huggingface.co/datasets/keivalya/MedQuad-MedicalQnADataset)

**Original Source:** [MedQuAD GitHub](https://github.com/abachaa/MedQuAD)

**Content:**
- Medical question-answer pairs
- Sourced from NIH and trusted medical institutions
- Covers 37+ question types
- Topics: symptoms, treatments, prevention, diagnosis, etc.

**Citation:**
```
@inproceedings{medquad,
  title={A Question-Entailment Approach to Question Answering},
  author={Ben Abacha, Asma and Demner-Fushman, Dina},
  booktitle={BMC bioinformatics},
  year={2019}
}
```

---

##  Safety Features

MediGuide implements several safety guardrails:

1. **Emergency Detection:** Identifies urgent medical situations and directs users to emergency services
2. **No Diagnosis:** Never provides personal medical diagnoses
3. **No Prescriptions:** Never prescribes medications or treatments
4. **Source Grounding:** Answers only based on retrieved context
5. **Explicit Disclaimers:** Every response includes safety disclaimers
6. **Refusal Capability:** Clearly states when information is unavailable

---

##  Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## License

This project is for educational purposes. The MedQuAD dataset has its own license terms. Please refer to the [original MedQuAD repository](https://github.com/abachaa/MedQuAD) for dataset licensing.

---

##  Acknowledgments

- **MedQuAD Dataset:** Asma Ben Abacha and Dina Demner-Fushman
- **E5 Embeddings:** Microsoft Research
- **ChromaDB:** Chroma team
- **Groq:** Fast LLM inference
- **HuggingFace:** Model hosting and datasets

---

##  Contact

For questions or issues:
- Open an issue in this repository
- Contact: [Your contact information]

---

##  Project Timeline

This project was developed as part of a mini-project assignment:

- **Course:** Prompt Engineering & Agentic AI
- **Academic Year:** 2026/2027
- **Institution:** 5th Year Computer Engineering
- **Instructor:** Dr. Ing. Rihab LAAJILI

---

##  Project Statistics

| Metric | Value |
|--------|-------|
| **Total Documents** | ~16,000+ from MedQuAD |
| **Chunk Size** | 500 characters |
| **Embedding Dimension** | 384 (E5-small) |
| **Languages Supported** | English, French |
| **Retrieval Methods** | 3 (Dense, Sparse, Hybrid) |
| **LLM Model** | Llama 3.1 70B |

