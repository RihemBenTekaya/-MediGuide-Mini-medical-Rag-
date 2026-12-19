# FICHE-RÉPONSE MINI-PROJET RAG

**Projet:** MediGuide - Assistant Médical Intelligent Multilingue  
**GitHub:** https://github.com/RihemBenTekaya/-MediGuide-Mini-medical-Rag-.git

## 1. Corpus documentaire

**Q1.** MediGuide est un assistant médical multilingue (EN/FR) fournissant des informations médicales fiables sur symptômes, traitements et prévention basées sur le dataset MedQuAD validé.

**Q2. Documents:**
- MedQuAD Dataset: 16,407 Q&A, 22.5MB, https://huggingface.co/datasets/keivalya/MedQuad-MedicalQnADataset

**Repérage:** `src/ingestion.py` → `MedQuADLoader.load_from_huggingface()` (lignes 68-104)

## 2. Chargement et prétraitement

**Q3.** Datasets HuggingFace + pandas + BeautifulSoup4

**Q4.** Problèmes: HTML, espaces multiples, caractères spéciaux, URLs, 598 doublons, 361 documents hors limites

**Q5.** Traitements: Nettoyage HTML, normalisation espaces, suppression URLs, Unicode standardisation, déduplication MD5, filtrage longueur

**Repérage:** `src/preprocessing.py` → `TextPreprocessor.clean_text()` (lignes 32-85)

## 3. Chunking

**Q6.** Sliding window avec RecursiveCharacterTextSplitter (LangChain)

**Q7.** chunk_size=800, chunk_overlap=100, caractères, 9,866 chunks

**Q8.** Métadonnées: id, source, question_type, language, doc_id, chunk_index, original_question

**Repérage:** `src/preprocessing_fast.py` → `create_chunks()` (lignes 148-245)

## 4. Embeddings

**Q9.** intfloat/multilingual-e5-small, dimension 384

**Q10.** ChromaDB, 9,866 vecteurs, index HNSW, distance cosinus

**Repérage:** `src/embeddings.py` → `encode_documents()` (lignes 71-134)

## 5. Retrieval et génération

**Q11.** Hybride (Dense E5 + Sparse BM25), Top-k=5, score=0.7×dense+0.3×sparse

**Q12.** Ollama llama3.1:8b (local), temperature=0.3, max_tokens=1024

**Q13. Template:**
```
System: You are MediGuide. Answer ONLY from context. Use simple language.
Context: [Document 1] symptom details... [Document 2] treatment info...
Question: What are the symptoms of anemia?
Instructions: Answer clearly, cite documents.
```

**Q14.** Détection score<0.5 → "Information non disponible, consultez un médecin"

**Repérage:** `src/retriever.py` → `hybrid_retrieve()` (lignes 199-275)

## 6. Tests

| Test | Question | Réponse | Retrieval | Sources |
|------|----------|---------|-----------|---------|
| T1 | What are symptoms of anemia? | Fatigue, weakness, pale skin... | Oui | Oui |
| T2 | Symptômes du diabète (FR)? | Soif excessive, fatigue... | Oui | Oui |
| T3 | How treat iron anemia? | Supplements + iron-rich foods | Oui | Oui |
| T4 | Toujours fatigué, anémie? | Peut être anémie, consulter médecin | Partiel | Oui |
| T5 | COVID-19 treatment? | Information not in documents | N/A | Aucune ✓ |

**Q15.** T1 réussi (score 0.924, réponse complète). T4 moins satisfaisant (trop prudent, pourrait être plus informatif).

**Q16.** Limite: Dataset réduit (30%), BM25 lent. Amélioration: scaling GPU, re-ranking, détection urgences, fine-tuning FR, cache Redis.

## Statistiques

- Corpus: 16,407 Q&A MedQuAD
- Chunks: 9,866 (800 chars, 100 overlap)
- Embeddings: E5-small 384-dim
- Vector store: ChromaDB HNSW
- LLM: Ollama llama3.1:8b local
- Retrieval: Hybrid (Dense+BM25)
- Interface: Streamlit EN/FR
- Performance: 6min indexation, 200ms retrieval, 2-5s génération
