"""
MediGuide - Streamlit Application
Multilingual patient-centered medical information assistant
"""

import os
import sys
import json
import streamlit as st
from datetime import datetime

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from embeddings import MultilingualEmbedder
from vector_store import ChromaVectorStore
from retriever import MedicalRetriever
from generator import MedicalAnswerGenerator


# Page configuration
st.set_page_config(
    page_title="MediGuide - Medical Information Assistant",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .warning-box {
        background-color: #fff3cd;
        border-left: 5px solid #ffc107;
        padding: 1rem;
        margin: 1rem 0;
    }
    .emergency-box {
        background-color: #f8d7da;
        border-left: 5px solid #dc3545;
        padding: 1rem;
        margin: 1rem 0;
    }
    .source-box {
        background-color: #e7f3ff;
        border-left: 3px solid #1f77b4;
        padding: 0.5rem;
        margin: 0.5rem 0;
        font-size: 0.9rem;
    }
    .stButton>button {
        width: 100%;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def initialize_components():
    """Initialize RAG components (cached)"""
    
    with st.spinner("Loading MediGuide components..."):
        # Initialize embedder
        embedder = MultilingualEmbedder(model_name="intfloat/multilingual-e5-small")
        
        # Initialize vector store
        vector_store = ChromaVectorStore(
            persist_directory="chroma_db",
            collection_name="medquad_collection"
        )
        vector_store.create_collection(reset=False)
        
        # Load documents for BM25
        chunks_path = "data/processed/chunks.json"
        if os.path.exists(chunks_path):
            with open(chunks_path, 'r', encoding='utf-8') as f:
                documents = json.load(f)
        else:
            documents = []
            st.warning("⚠️ BM25 documents not found. Only dense retrieval available.")
        
        # Initialize retriever
        retriever = MedicalRetriever(
            vector_store=vector_store,
            embedder=embedder,
            documents=documents
        )
        
        # Initialize generator (Ollama)
        generator = MedicalAnswerGenerator(
            model_name="llama3.1:8b",
            temperature=0.3
        )
        
        return embedder, vector_store, retriever, generator


def display_header():
    """Display application header"""
    st.markdown('<div class="main-header">🏥 MediGuide</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Your Multilingual Medical Information Assistant</div>',
        unsafe_allow_html=True
    )
    
    # Disclaimer
    st.markdown("""
    <div class="warning-box">
        ⚠️ <strong>Important Disclaimer:</strong> MediGuide provides general medical information 
        for educational purposes only. It does not replace professional medical advice, diagnosis, 
        or treatment. Always consult a qualified healthcare provider for personalized medical guidance.
    </div>
    """, unsafe_allow_html=True)


def display_sidebar():
    """Display sidebar with settings and information"""
    
    with st.sidebar:
        st.header("⚙️ Settings")
        
        # Language selection
        language = st.selectbox(
            "Response Language",
            options=["auto", "en", "fr"],
            format_func=lambda x: {
                "auto": "🌐 Auto-detect",
                "en": "🇬🇧 English",
                "fr": "🇫🇷 Français"
            }[x],
            help="Select the language for responses"
        )
        
        # Retrieval method
        retrieval_method = st.selectbox(
            "Retrieval Method",
            options=["hybrid", "dense", "sparse"],
            format_func=lambda x: {
                "hybrid": "🔀 Hybrid (Dense + BM25)",
                "dense": "🎯 Dense (Embeddings)",
                "sparse": "📝 Sparse (BM25)"
            }[x],
            help="Method for retrieving relevant documents"
        )
        
        # Number of documents to retrieve
        top_k = st.slider(
            "Documents to Retrieve",
            min_value=1,
            max_value=10,
            value=5,
            help="Number of relevant documents to retrieve"
        )
        
        # Show retrieved documents
        show_sources = st.checkbox("Show Retrieved Documents", value=True)
        
        st.divider()
        
        # Statistics
        st.header("📊 System Info")
        
        try:
            stats = st.session_state.vector_store.get_collection_stats()
            st.metric("Documents in Database", stats.get('total_documents', 'N/A'))
        except:
            st.info("Vector store not initialized")
        
        st.divider()
        
        # Example questions
        st.header("💡 Example Questions")
        
        st.markdown("""
        **English:**
        - What are the symptoms of anemia?
        - How to prevent diabetes?
        - What is an MRI?
        
        **Français:**
        - Quels sont les symptômes de l'anémie ?
        - Comment prévenir le diabète ?
        - Qu'est-ce qu'une IRM ?
        """)
        
        st.divider()
        
        # About
        with st.expander("ℹ️ About MediGuide"):
            st.markdown("""
            **MediGuide** is a multilingual RAG-powered medical information assistant.
            
            **Features:**
            - 🌐 Multilingual support (English & French)
            - 🔍 Advanced hybrid retrieval
            - 🛡️ Medical safety guardrails
            - 📚 Grounded in MedQuAD dataset
            - 🎯 Cross-lingual semantic search
            
            **Technology Stack:**
            - Embeddings: E5-multilingual-small
            - Vector Store: ChromaDB
            - LLM: Llama 3.1 70B (via Groq)
            - Retrieval: Dense + BM25 Hybrid
            """)
    
    return language, retrieval_method, top_k, show_sources


def process_question(question, language, retrieval_method, top_k, show_sources):
    """Process user question and generate answer"""
    
    retriever = st.session_state.retriever
    generator = st.session_state.generator
    
    # Check for emergency
    if generator.detect_emergency(question):
        st.markdown(
            '<div class="emergency-box">',
            unsafe_allow_html=True
        )
        st.error("⚠️ MEDICAL EMERGENCY DETECTED")
        emergency_response = generator.generate_emergency_response(question, language)
        st.markdown(emergency_response)
        st.markdown('</div>', unsafe_allow_html=True)
        return
    
    # Create columns for progress
    col1, col2 = st.columns([3, 1])
    
    with col1:
        with st.spinner("🔍 Retrieving relevant medical information..."):
            # Retrieve documents
            retrieved_docs = retriever.retrieve(
                query=question,
                method=retrieval_method,
                top_k=top_k
            )
    
    with col2:
        st.metric("Documents Retrieved", len(retrieved_docs))
    
    # Format context
    context, sources = retriever.format_retrieved_context(
        retrieved_docs,
        max_context_length=2000
    )
    
    # Show retrieved documents if enabled
    if show_sources:
        with st.expander("📚 Retrieved Documents", expanded=False):
            for i, doc in enumerate(retrieved_docs):
                st.markdown(f"""
                <div class="source-box">
                    <strong>Document {i+1}</strong> (Score: {doc['score']:.4f})<br>
                    <em>Method: {doc.get('method', 'unknown')} | 
                    Type: {doc['metadata'].get('question_type', 'general')}</em><br>
                    {doc['content'][:200]}...
                </div>
                """, unsafe_allow_html=True)
    
    # Generate answer
    with st.spinner("💡 Generating answer..."):
        result = generator.generate_answer(
            question=question,
            context=context,
            sources=sources,
            language=language
        )
    
    # Display answer
    st.markdown("### 💬 Answer")
    
    if 'error' in result:
        st.error(f"Error: {result['error']}")
        return
    
    answer = result['answer']
    
    # Add safety disclaimer
    answer_with_disclaimer = generator.add_safety_disclaimer(answer, language)
    
    st.markdown(answer_with_disclaimer)
    
    # Display sources
    st.markdown("### 📖 Sources Used")
    cols = st.columns(min(3, len(sources)))
    for i, source in enumerate(sources[:6]):
        with cols[i % 3]:
            st.info(f"""
            **Source {i+1}**  
            Score: {source['score']:.3f}  
            Type: {source['question_type']}  
            Method: {source['method']}
            """)
    
    # Display metadata
    with st.expander("ℹ️ Generation Metadata"):
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Model", result.get('model', 'N/A'))
        with col2:
            if 'usage' in result:
                st.metric("Tokens Used", result['usage']['total_tokens'])
        with col3:
            st.metric("Response Language", result.get('language', 'auto'))


def main():
    """Main application"""
    
    # Initialize session state
    if 'initialized' not in st.session_state:
        try:
            embedder, vector_store, retriever, generator = initialize_components()
            st.session_state.embedder = embedder
            st.session_state.vector_store = vector_store
            st.session_state.retriever = retriever
            st.session_state.generator = generator
            st.session_state.initialized = True
            st.session_state.history = []
        except Exception as e:
            st.error(f"❌ Failed to initialize MediGuide: {str(e)}")
            st.info("""
            **Setup Required:**
            1. Run data ingestion: `python src/ingestion.py`
            2. Run preprocessing: `python src/preprocessing.py`
            3. Generate embeddings: `python src/embeddings.py`
            4. Create vector store: `python src/vector_store.py`
            5. Set GROQ_API_KEY in .env file
            """)
            st.stop()
    
    # Display header
    display_header()
    
    # Display sidebar and get settings
    language, retrieval_method, top_k, show_sources = display_sidebar()
    
    # Main content area
    st.header("💭 Ask Your Medical Question")
    
    # Create tabs
    tab1, tab2 = st.tabs(["🔍 Ask Question", "📜 Conversation History"])
    
    with tab1:
        # Question input
        question = st.text_area(
            "Enter your medical question:",
            height=100,
            placeholder="Example: What are the symptoms of anemia? / Quels sont les symptômes de l'anémie ?",
            help="Ask questions in English or French"
        )
        
        # Submit button
        col1, col2, col3 = st.columns([2, 1, 2])
        with col2:
            submit_button = st.button("🔍 Get Answer", type="primary")
        
        # Process question
        if submit_button and question.strip():
            # Add to history
            st.session_state.history.append({
                'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                'question': question,
                'language': language,
                'method': retrieval_method,
                'top_k': top_k
            })
            
            # Process and display answer
            st.divider()
            process_question(question, language, retrieval_method, top_k, show_sources)
        
        elif submit_button:
            st.warning("⚠️ Please enter a question first.")
    
    with tab2:
        # Display conversation history
        if st.session_state.history:
            st.info(f"📊 Total questions asked: {len(st.session_state.history)}")
            
            for i, entry in enumerate(reversed(st.session_state.history[-10:])):
                with st.expander(f"Question {len(st.session_state.history) - i}: {entry['question'][:60]}..."):
                    st.markdown(f"""
                    **Time:** {entry['timestamp']}  
                    **Question:** {entry['question']}  
                    **Settings:** {entry['method']} retrieval, top-{entry['top_k']}, language: {entry['language']}
                    """)
            
            # Clear history button
            if st.button("🗑️ Clear History"):
                st.session_state.history = []
                st.rerun()
        else:
            st.info("No questions asked yet. Start by asking a medical question!")


if __name__ == "__main__":
    main()
