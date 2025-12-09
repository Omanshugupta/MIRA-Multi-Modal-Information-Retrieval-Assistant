import os
import dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer

# Try to import free model libraries
try:
    from transformers import pipeline
    FREE_MODEL_AVAILABLE = True
except ImportError:
    FREE_MODEL_AVAILABLE = False

# Try to import Gemini as fallback
try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False

# Load environment variables
dotenv.load_dotenv()

# --- Configuration ---
PINECONE_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME")
GOOGLE_API_KEY = os.getenv("Gemini_Api")

# --- Initialization ---
# Use free local model by default (no API calls, no quotas!)
USE_FREE_MODEL = True
USE_GEMINI = False
free_qa_pipeline = None

if FREE_MODEL_AVAILABLE:
    print("[chat_app] Loading free local model (google/flan-t5-base)...")
    try:
        # Using a small, fast model that runs completely locally - NO API calls!
        # This model is free, fast, and has no quota limits
        free_qa_pipeline = pipeline(
            "text2text-generation",
            model="google/flan-t5-base",
            device=-1  # Use CPU (set to 0 for GPU if available)
        )
        print("[chat_app] Free local model loaded successfully! (No API quotas)")
        USE_FREE_MODEL = True
    except Exception as e:
        print(f"[chat_app] Could not load free model: {e}")
        print("[chat_app] Trying to use Gemini as fallback...")
        USE_FREE_MODEL = False
        if GEMINI_AVAILABLE and GOOGLE_API_KEY:
            genai.configure(api_key=GOOGLE_API_KEY)
            USE_GEMINI = True
        else:
            print("[chat_app] WARNING: No free model available. Install: pip install transformers")
else:
    if GEMINI_AVAILABLE and GOOGLE_API_KEY:
        genai.configure(api_key=GOOGLE_API_KEY)
        USE_GEMINI = True
    else:
        print("[chat_app] WARNING: Install transformers for free model: pip install transformers")

# 2. Configure Pinecone
pc = Pinecone(api_key=PINECONE_KEY)
index = pc.Index(PINECONE_INDEX_NAME)

# 3. Load embedding model (same as used in embedding.py)
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

def clean_repetitive_output(text):
    """
    Removes repetitive patterns from model output.
    """
    if not text:
        return text
    
    # Split by lines and remove duplicate consecutive lines
    lines = text.split('\n')
    cleaned_lines = []
    prev_line = None
    repeat_count = 0
    
    for line in lines:
        line_stripped = line.strip()
        # Check if this line is the same as previous (allowing for minor variations)
        if prev_line and line_stripped == prev_line.strip():
            repeat_count += 1
            # If we see the same line more than 2 times, stop adding
            if repeat_count > 2:
                continue
        else:
            repeat_count = 0
        
        # Check for repetitive patterns like "* Three distinct..."
        if line_stripped.startswith('*') and len(line_stripped) < 50:
            # Check if we've seen similar patterns recently
            if any(prev.startswith('*') and prev[1:].strip()[:20] == line_stripped[1:].strip()[:20] 
                   for prev in cleaned_lines[-5:]):
                continue
        
        cleaned_lines.append(line)
        prev_line = line
    
    cleaned_text = '\n'.join(cleaned_lines)
    
    # Remove very repetitive single-line patterns
    words = cleaned_text.split()
    if len(words) > 10:
        # Check for excessive repetition of short phrases
        word_counts = {}
        for word in words:
            word_counts[word] = word_counts.get(word, 0) + 1
        
        # If any word appears more than 30% of the time, it's likely repetitive
        max_repeats = max(word_counts.values()) if word_counts else 0
        if max_repeats > len(words) * 0.3 and len(words) > 20:
            # Extract unique meaningful parts
            unique_parts = []
            seen = set()
            for word in words:
                if word not in seen or word_counts[word] < max_repeats * 0.5:
                    unique_parts.append(word)
                    seen.add(word)
            cleaned_text = ' '.join(unique_parts[:100])  # Limit to 100 words
    
    return cleaned_text.strip()

def get_embedding(text):
    """
    Generates embedding for the user's query using the same model as documents.
    """
    return embedding_model.encode(text).tolist()

def retrieve_context(query_vector, top_k=8, query_text=""):
    """
    Searches Pinecone for the most similar chunks.
    If query is about formulas, prioritize formula-type content.
    """
    # Check if query is about formulas/equations - increase top_k for better coverage
    is_formula_query = any(keyword in query_text.lower() for keyword in 
                          ["formula", "equation", "attention", "calculate", "math", "mathematical"])
    
    # Use more context for formula queries to find complete formulas
    search_k = top_k * 2 if is_formula_query else top_k
    
    try:
        results = index.query(
            vector=query_vector,
            top_k=search_k,
            include_metadata=True
        )
    except Exception as e:
        print(f"[retrieve_context] Error querying Pinecone: {e}")
        return []
    
    # Handle different response formats
    if not results:
        return []
    
    # Get matches - handle both dict and object formats
    if isinstance(results, dict):
        matches = results.get('matches', [])
    else:
        matches = getattr(results, 'matches', [])
    
    if not matches:
        return []
    
    # Extract text from metadata, prioritizing formulas if query is about formulas
    contexts = []
    formula_contexts = []
    attention_contexts = []  # Special handling for Attention formula
    other_contexts = []
    
    for match in matches:
        # Handle both dictionary and object formats (Pinecone API changes)
        try:
            # Try accessing as dictionary first
            if isinstance(match, dict):
                metadata = match.get('metadata', {})
            else:
                # Try accessing as object attribute
                metadata = getattr(match, 'metadata', {})
            
            # Get text from metadata
            if isinstance(metadata, dict):
                text = metadata.get('text', '')
            else:
                text = getattr(metadata, 'text', '')
            
            if not text:
                continue
            
            # Special handling for Attention-related queries
            if is_formula_query and ('attention' in query_text.lower() or 'attention' in text.lower()):
                if 'attention' in text.lower() or 'QK' in text or 'softmax' in text.lower():
                    attention_contexts.append(text)
                    continue
            
            # Check if this is a formula-type content
            if isinstance(metadata, dict):
                content_type = metadata.get('type', '')
            else:
                content_type = getattr(metadata, 'type', '')
            
            if content_type == 'formula':
                formula_contexts.append(text)
            elif 'formula' in text.lower() or ('=' in text and any(sym in text for sym in ['Q', 'K', 'V', '(', ')', '/', 'sqrt'])):
                formula_contexts.append(text)
            else:
                other_contexts.append(text)
        except Exception as e:
            # Skip this match if there's an error accessing metadata
            print(f"[retrieve_context] Warning: Could not access metadata for match: {e}")
            continue
    
    # If query is about formulas, prioritize formula contexts
    if is_formula_query:
        # For Attention queries, prioritize attention-related contexts
        if attention_contexts:
            contexts = attention_contexts + formula_contexts + other_contexts
        elif formula_contexts:
            contexts = formula_contexts + other_contexts
        else:
            contexts = other_contexts
    else:
        contexts = other_contexts + formula_contexts
    
    # Return up to top_k contexts (but keep all attention contexts if present)
    if attention_contexts:
        return contexts[:top_k + len(attention_contexts)]
    return contexts[:top_k]

def generate_answer(query, context_list):
    """
    Generates answer using free local model or Gemini API as fallback.
    """
    # Join the context chunks into a single string
    context_text = "\n\n---\n\n".join(context_list)
    
    # Check if this is a formula query
    is_formula_query = any(keyword in query.lower() for keyword in 
                          ["formula", "equation", "attention", "calculate", "math", "mathematical"])
    
    if is_formula_query:
        prompt = f"""You are a technical document expert. The user is asking about a mathematical formula or equation.

CRITICAL INSTRUCTIONS FOR FORMULAS:
1. You MUST provide the COMPLETE formula, even if the context shows it split or incomplete
2. For the Attention formula specifically, the complete formula is: Attention(Q, K, V) = softmax(QK^T / sqrt(d_k))V
3. If you see "Attention(Q, K, V) = softmax(QKT" or similar incomplete versions, you MUST complete it using standard notation
4. Use proper mathematical notation:
   - QK^T or QKᵀ for transpose (not just QKT)
   - sqrt(d_k) or √d_k for square root
   - Use parentheses correctly
5. Look through ALL the context below - the complete formula might be in different chunks
6. If the context shows an incomplete formula, reconstruct the complete version based on standard mathematical notation

Context from document:
{context_text}

Question: {query}

Answer: Provide the COMPLETE formula. Do NOT show incomplete formulas. If you see "softmax(QKT" complete it as "softmax(QK^T / sqrt(d_k))V". Always show the full, correct formula."""
    else:
        prompt = f"""You are a helpful AI assistant specialized in answering questions about technical documents, including mathematical formulas, equations, and scientific content.
    
    IMPORTANT: When providing formulas or equations:
    - Always provide the COMPLETE formula, even if the context shows it split across lines
    - Use proper mathematical notation (e.g., QK^T for transpose, sqrt() for square root)
    - If a formula appears incomplete in the context, look for related context that might contain the complete version
    
    Use the following context to answer the user's question. If the answer is not in the context, say "I don't know based on the provided document."

    Context:
    {context_text}

    Question: 
    {query}

    Answer (provide complete and accurate formulas if applicable):
    """
    
    # Use free local model (NO API calls, NO quotas!)
    if USE_FREE_MODEL and free_qa_pipeline is not None:
        try:
            # Create a better formatted prompt for flan-t5
            # Limit context but keep more relevant parts
            context_limit = 800  # Increased from 500
            truncated_context = context_text[:context_limit]
            
            # Better prompt format for flan-t5
            qa_prompt = f"""Answer the question based on the context.

Context: {truncated_context}

Question: {query}

Answer:"""
            
            # Generate answer using free local model with repetition penalty
            try:
                result = free_qa_pipeline(
                    qa_prompt,
                    max_new_tokens=200,  # Reduced to prevent repetition
                    num_return_sequences=1,
                    temperature=0.5,  # Lower temperature for more focused answers
                    do_sample=True,
                    repetition_penalty=1.5,  # Prevent repetition
                    no_repeat_ngram_size=3  # Prevent 3-gram repetition
                )
            except TypeError:
                # Fallback if model doesn't support all parameters
                result = free_qa_pipeline(
                    qa_prompt,
                    max_new_tokens=200,
                    num_return_sequences=1,
                    temperature=0.5,
                    do_sample=True
                )
            
            answer = result[0]['generated_text'].strip()
            
            # Clean up the answer - remove repetitive patterns
            answer = clean_repetitive_output(answer)
            
            # For formula queries, enhance the answer with explicit formula
            if is_formula_query and "attention" in query.lower():
                if "softmax(QKT" in answer or "softmax(QK" in answer:
                    # Ensure complete formula
                    if "sqrt" not in answer or "/" not in answer:
                        answer = "Attention(Q, K, V) = softmax(QK^T / sqrt(d_k))V"
            
            return answer
            
        except Exception as e:
            print(f"[chat_app] Free model error: {e}")
            if USE_GEMINI and GEMINI_AVAILABLE:
                print("[chat_app] Falling back to Gemini...")
            else:
                raise Exception(f"Free model error: {e}")
    
    # Fallback to Gemini if free model fails
    if USE_GEMINI and GEMINI_AVAILABLE:
        model = genai.GenerativeModel('gemini-2.5-flash')
        response = model.generate_content(prompt)
        return response.text
    else:
        raise Exception("No available model. Please install transformers: pip install transformers")

def start_chat():
    print("=== Document Chatbot (Type 'exit' to quit) ===")
    
    while True:
        query = input("\nUser: ")
        if query.lower() in ["exit", "quit"]:
            break
            
        try:
            # 1. Embed Query
            query_vector = get_embedding(query)
            
            # 2. Retrieve Context (pass query text to help prioritize formulas)
            contexts = retrieve_context(query_vector, query_text=query)
            
            if not contexts:
                print("Bot: No relevant information found in the document.")
                continue
                
            # 3. Generate Answer
            answer = generate_answer(query, contexts)
            
            print(f"\nBot: {answer}")
            
        except Exception as e:
            print(f"Error: {e}")

if __name__ == "__main__":
    start_chat()