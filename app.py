import os
import re
import json
import csv
from sentence_transformers import SentenceTransformer
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import BaseMessage
from dotenv import load_dotenv
from langchain.schema import Document


## hide warnings
import warnings
import logging
import os

# ----------------------------
# Silence warnings & noisy logs
# ----------------------------

# Suppress specific LangChain and other deprecation warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# Reduce TensorFlow / gRPC / absl logs
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"  # hides TensorFlow logs
logging.getLogger("absl").setLevel(logging.ERROR)
logging.getLogger("grpc").setLevel(logging.ERROR)
logging.getLogger("chromadb").setLevel(logging.ERROR)
logging.getLogger("langchain").setLevel(logging.ERROR)
logging.getLogger("sentence_transformers").setLevel(logging.ERROR)


#--------------------

# ----------------------------
# 0. Paths / Config
# ----------------------------
pdf_path = "loan_schemes_brightfuture.pdf"
persist_dir = "chroma_store"

# --- CHANGE 1: Switched to use GEMINI_API_KEY from environment variables ---
# Load environment variables from a .env file
load_dotenv()
# Get your key from https://aistudio.google.com/api-keys
API_KEY = os.getenv("GEMINI_API_KEY", "AIzaSyAs4aHnVzq-3QyYwXtvcQ6pTF2w9-WjC6M")

CUSTOMER_CSV = "customer.csv"
RESULTS_CSV = "call_results.csv"

# ----------------------------
# 1. Embeddings + Chroma setup (unchanged)
# ----------------------------
sbert = SentenceTransformer("all-MiniLM-L6-v2")

class LocalEmbeddings:
    def embed_documents(self, texts):
        return sbert.encode(texts, show_progress_bar=False).tolist()
    def embed_query(self, text):
        return sbert.encode([text])[0].tolist()


def build_chroma():
    print("⚡ Creating new Chroma database...")
    loader = PyPDFLoader(pdf_path)
    pages = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )
    docs = text_splitter.split_documents(pages)
    
    ##
    docs = [
     Document(
        page_content=re.sub(r'[^a-zA-Z0-9\s.,%:–-]', '', d.page_content),
        metadata=d.metadata
     )
    for d in docs
    ]

    ##
    vectorstore = Chroma.from_documents(
        documents=docs,
        embedding=LocalEmbeddings(),
        persist_directory=persist_dir
    )
    return vectorstore

if os.path.exists(persist_dir):
    print("✅ Using existing Chroma database...")
    vectorstore = Chroma(persist_directory=persist_dir, embedding_function=LocalEmbeddings())
else:
    vectorstore = build_chroma()

retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

# ----------------------------
# 2. LLM setup
# ----------------------------
# --- CHANGE 2: Replaced ChatOpenAI with ChatGoogleGenerativeAI for Gemini ---
llm = ChatGoogleGenerativeAI(
    google_api_key=API_KEY,
    model="gemini-flash-latest", # Powerful model, good for JSON
    temperature=0,
    # The 'base_url' parameter is removed as it's not needed for Google's API
)

# Central system instructions (unchanged, works well with Gemini)
SYSTEM_INSTRUCTIONS = (
    "You are a PDF loan assistant for BrightFuture Finance. Use ONLY the provided context when answering "
    "customer questions about loan schemes.\n\n"
    "Important: For every user turn, you MUST respond with a single valid JSON object and nothing else. "
    "The JSON MUST have these keys: 'response' (string), 'endConversation' (boolean), 'isInterested' (boolean or null).\n"
    "- 'response': the natural language reply to the customer (what the assistant would say).\n"
    "- 'endConversation': true if the conversation should end after this reply; false if the conversation should continue.\n"
    "- 'isInterested': when endConversation is true, set to true if the customer is interested in applying, false if not. "
    "When the conversation is ongoing, set 'isInterested' to null.\n\n"
    "Always follow these rules:\n"
    "1) Do NOT invent facts not present in the provided PDF context. If the answer requires information not in context, say so clearly in the 'response' and do not hallucinate extra terms.\n"
    "2) Use only the content listed in the 'Context' section below to support factual claims.\n"
    "3) Keep the JSON strictly valid. Do not include extra commentary before or after the JSON.\n"
)

# --- CHANGE 3: Updated LLM call helper for modern LangChain and to handle message objects ---
def _llm_call(prompt_text):
    """
    Invokes the LLM and reliably returns the string content from the response.
    """
    try:
        # .invoke is the standard modern method for LangChain models
        out = llm.invoke(prompt_text)
    except Exception as e:
        # bubble up, caller can handle
        raise

    # LLM response is an object (e.g., AIMessage), not a raw string. We need its content.
    if isinstance(out, BaseMessage):
        return out.content
    # Fallback for other potential response types
    return str(out)


def _extract_json_from_text(text: str) -> str:
    """
    Attempt to extract the first JSON object substring from `text`.
    Falls back to a simple brace-matching approach.
    """
    # First try a direct JSON load
    try:
        json.loads(text)
        return text
    except Exception:
        pass

    # Try to find a JSON block between ```json ... ```
    m = re.search(r"```json\s*(\{.*?\})\s*```", text, re.DOTALL)
    if m:
        return m.group(1)

    # Fallback: find the largest substring that starts with { and ends with }
    matches = re.findall(r"(\{[\s\S]*\})", text)
    if matches:
        # prefer the longest match (greedy)
        return max(matches, key=len)

    raise ValueError("No JSON object found in model output")


def call_llm_with_json(conversation_history, retrieved_docs, max_retries=1):
    """
    Sends the conversation_history + retrieved context to the LLM and expects a JSON object back.
    Returns a tuple (parsed_json, raw_text).
    """
    # Build context text from retrieved docs
    if retrieved_docs:
        ctx_parts = []
        for i, d in enumerate(retrieved_docs[:5], 1):
            page = d.metadata.get("page", "N/A")
            snippet = d.page_content.replace("\n", " ")[:800]
            ctx_parts.append(f"Document {i} (page={page}): {snippet}")
        context_text = "\n\n".join(ctx_parts)
    else:
        context_text = "(No relevant PDF context retrieved.)"

    # Compose the prompt
    history_text = []
    for m in conversation_history:
        role = m.get("role", "user")
        content = m.get("content", "")
        history_text.append(f"{role.upper()}: {content}")
    history_joined = "\n".join(history_text)

    prompt = (
        SYSTEM_INSTRUCTIONS +
        "\n\nContext:\n" + context_text +
        "\n\nConversation History (most recent last):\n" + history_joined +
        "\n\nAs the assistant, produce the JSON object now."
    )

    attempt = 0
    last_raw = None
    while attempt <= max_retries:
        attempt += 1
        raw = _llm_call(prompt)
        last_raw = raw
        try:
            json_text = _extract_json_from_text(raw)
            parsed = json.loads(json_text)
            return parsed, raw
        except Exception as e:
            # If we have retries left, ask the model to return only the JSON object
            if attempt <= max_retries:
                repair_prompt = (
                    SYSTEM_INSTRUCTIONS +
                    "\n\nThe LLM responded with invalid JSON. Below is the previous output:\n\n" + raw +
                    "\n\nPlease now output ONLY the JSON object (no surrounding text) following the previously given rules."
                )
                prompt = repair_prompt
                continue
            else:
                raise


# ----------------------------
# 3. CSV helpers (unchanged)
# ----------------------------

def ensure_results_csv():
    if not os.path.exists(RESULTS_CSV):
        with open(RESULTS_CSV, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["name", "number", "response"])


def append_result(name, number, response):
    with open(RESULTS_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([name, number, response])


def load_customers():
    customers = []
    if not os.path.exists(CUSTOMER_CSV):
        print(f"Input CSV '{CUSTOMER_CSV}' not found. Create it with header: name,number")
        return customers
    with open(CUSTOMER_CSV, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            name = row.get("name") or row.get("Name") or row.get("full_name")
            number = row.get("number") or row.get("Number") or row.get("phone") or row.get("mobile")
            if name and number:
                customers.append({"name": name.strip(), "number": number.strip()})
    return customers


# ----------------------------
# 4. Per-customer flow (unchanged)
# ----------------------------

def handle_customer(customer):
    name = customer["name"]
    number = customer["number"]
    print(f"\n📞 Calling {name} at {number} ...")
    greeting = (f"Hello {name}, this is BrightFuture Finance. We're calling to see if you are "
                "interested in any of our loan schemes (education loans, personal loans, vehicle loans). "
                "May I know if you're interested or do you have any questions about our loan options?")
    print("🤖 Assistant (greeting):", greeting)
    print("\n")

    # conversation_history will be a list of {role: ..., content: ...}
    conversation_history = []
    # system instructions are sent separately; keep conversation_history for the dialog turns
    conversation_history.append({"role": "assistant", "content": greeting})

    while True:
        try:
            user_input = input(f"🧑 {name}: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("(input interrupted) - moving to next customer.")
            append_result(name, number, "no")
            break

        if not user_input:
            print("(no input) - moving to next customer.")
            append_result(name, number, "no")
            break

        # Append user message to history
        conversation_history.append({"role": "user", "content": user_input})

        # Retrieve relevant PDF context for this query
        try:
            retrieved = retriever.get_relevant_documents(user_input)
        except Exception:
            retrieved = []

        # Call LLM and expect JSON
        try:
            parsed, raw = call_llm_with_json(conversation_history, retrieved, max_retries=1)
        except Exception as e:
            print("🤖 Assistant: Sorry, I'm having trouble accessing the loan information right now.")
            print("(debug) LLM/JSON error:", e)
            conversation_history.append({"role": "assistant", "content": "Sorry, I'm having trouble accessing the loan information right now."})
            # on critical LLM failure, move to next customer conservatively
            append_result(name, number, "no")
            break

        # Extract expected fields with safe defaults
        response_text = parsed.get("response") if isinstance(parsed.get("response"), str) else str(parsed.get("response", ""))
        end_convo = bool(parsed.get("endConversation")) if parsed.get("endConversation") is not None else False
        is_interested = parsed.get("isInterested") if (parsed.get("isInterested") in [True, False, None]) else None

        # Print assistant's response and append to history
        print("🤖 Assistant:", response_text)
        print("\n")
        conversation_history.append({"role": "assistant", "content": response_text})





        # Optionally show retrieved snippets for operator's transparency
        if retrieved:
            print("🔎 Retrieved docs:")
            for doc in retrieved:
                page = doc.metadata.get("page", "N/A")
                snippet = doc.page_content[:200].replace("\n", " ")
                
                print(f"- Page {page}: {snippet} ...")
            print("-" * 60)

        #If LLM instructs to end the convo, log and break



        if end_convo:
            if is_interested is True:
                append_result(name, number, "yes")
                print("(logged) Customer marked as interested.")
            elif is_interested is False:
                append_result(name, number, "no")
                print("(logged) Customer marked as not interested.")
            else:
                # ambiguous, default to no
                append_result(name, number, "no")
                print("(logged) Conversation ended without clear interest; marked as 'no'.")
            break

        # Otherwise continue the loop for the next user question


# ----------------------------
# 5. Main driver (unchanged)
# ----------------------------

def main():
    ensure_results_csv()
    customers = load_customers()
    if not customers:
        return
    print(f"Loaded {len(customers)} customers. Starting simulated calls...")
    for cust in customers:
        handle_customer(cust)
        print("\n\n")

    print("\nAll done. Results saved to", RESULTS_CSV)


if __name__ == "__main__":
    main()