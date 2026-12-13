
from typing import List, TypedDict, Literal
from pathlib import Path
import os
from pydantic import BaseModel, Field
import re

from langchain_community.document_loaders import PyPDFLoader
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_mistralai import MistralAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv

from langchain_community.tools.tavily_search import TavilySearchResults

load_dotenv()

# Models 
llm = ChatGroq(model="qwen/qwen3.8-27b", temperature=0, reasoning_format="hidden", max_tokens=900, max_retries=8)

struct_llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0, max_tokens=1500, max_retries=8, reasoning_effort="low")

embeddings = MistralAIEmbeddings(model="mistral-embed")

UPPER_THRESHOLD = 0.7  # above -> Correct
LOWER_THRESHOLD = 0.35  # below -> Incorrect

# VECTOR STORE CREATION
PDF_PATH = Path(os.getenv("PDF_PATH") or Path(__file__).resolve().parent / "documents" / "Intro_to_ML.pdf")
CHROMA_DIR = Path(__file__).resolve().parent / "chroma_db"

if CHROMA_DIR.exists():
    vs = Chroma(persist_directory=str(CHROMA_DIR), embedding_function=embeddings)
else:
    if not PDF_PATH.exists():
        raise FileNotFoundError(f"PDF not found at {PDF_PATH}. Put it in documents/ or set PDF_PATH.")
    docs = PyPDFLoader(str(PDF_PATH)).load()
    splits = RecursiveCharacterTextSplitter(chunk_size=950, chunk_overlap=180).split_documents(docs)
    vs = Chroma.from_documents(splits, embeddings, persist_directory=str(CHROMA_DIR))
retriever = vs.as_retriever(search_type= "similarity", search_kwargs={"k": 6})


# UTILITY FUNCTIONS AND CLASSES
class DocEvalScore(BaseModel):
    score: float
    reason: str

class KeptSentences(BaseModel):
    keep: List[int] = Field(default_factory=list, description="Indices of sentences that directly help answer the question.")

class WebQuery(BaseModel):
    query: str

def decompose_to_sentences(text):
    text = re.sub(r"\s+", " ", text).strip()
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in sentences if len(s.strip()) > 20]

tavily = TavilySearchResults(max_results=5)

# WORKFLOW STATE
class CRAGState(TypedDict):

    query: str

    docs: List[Document]
    good_docs: List[Document]

    verdict: str
    reason: str

    strips: List[str]
    kept_strips: List[str]
    refined_context: str

    web_query: str
    
    web_docs: List[Document]

    answer: str

# Node 1
def retrieve(state: CRAGState):

    return {"docs": retriever.invoke(state['query'])}

# Node 2
def evaluate_docs(state: CRAGState):

    doc_eval_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a strict retrieval evaluator for RAG.\n"
                "You will be given ONE retrieved chunk and a question.\n"
                "Return a relevance score in [0.0, 1.0].\n"
                "- 1.0: chunk alone is sufficient to answer fully/mostly\n"
                "- 0.0: chunk is irrelevant\n"
                "Be conservative with high scores.\n"
                "Also return a short reason.\n"
                "Output JSON only.",
            ),
            ("human", "Question: {question}\n\nChunk:\n{chunk}"),
        ]
    )

    eval_llm = struct_llm.with_structured_output(DocEvalScore, method="json_schema")
    eval_chain = doc_eval_prompt | eval_llm.with_retry(stop_after_attempt=3)

    scores : List[float] = []
    good : List[Document] = []
    # Score each chunk on its own, but all chunks concurrently
    inputs = [{"question": state["query"], "chunk": d.page_content} for d in state["docs"]]
    results = eval_chain.batch(inputs) if inputs else []

    for doc, result in zip(state["docs"], results):
        scores.append(result.score)

        if result.score > LOWER_THRESHOLD:
            good.append(doc)

    if any(s >= UPPER_THRESHOLD for s in scores):
        return {
            "good_docs": good,
            "verdict": "CORRECT",
            "reason": f"Atleast one doc has a score > {UPPER_THRESHOLD}."
        }

    # No chunk cleared the lower threshold so the local knowledge base cannot answer this
    elif len(good) == 0:
        return {
            "good_docs": [],
            "verdict": "INCORRECT",
            "reason": f"None of docs has a score > {LOWER_THRESHOLD}"
        }

    else:
        return {
            "good_docs": good,
            "verdict": "AMBIGUOUS",
            "reason": f"No chunk scored > {UPPER_THRESHOLD}, but not all were < {LOWER_THRESHOLD}."
        }

# Node 3
def refine(state: CRAGState):

    if state.get("verdict") == "CORRECT":
        docs_to_use = state["good_docs"]
    elif state.get("verdict") == "INCORRECT":
        docs_to_use = state['web_docs']
    else:
        docs_to_use = state["good_docs"] + state["web_docs"]

    context = "\n\n".join(d.page_content for d in docs_to_use).strip()

    strips = decompose_to_sentences(context)

    if not strips:
        return {"strips": [], "kept_strips": [], "refined_context": ""}

    filter_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a strict relevance filter.\n"
                "You get a question and a numbered list of sentences.\n"
                "Return the indices of ONLY the sentences that directly help answer the question.\n"
                "Output JSON only, with a single key: keep (list of integers).",
            ),
            ("human", "Question: {question}\n\nSentences:\n{sentences}"),
        ]
    )

    filter_llm = struct_llm.with_structured_output(KeptSentences, method="json_schema")
    filter_chain = filter_prompt | filter_llm.with_retry(stop_after_attempt=3)

    # One batched call instead of one LLM call per sentence 
    numbered = "\n".join(f"[{i}] {s}" for i, s in enumerate(strips))
    result = filter_chain.invoke({"question": state["query"], "sentences": numbered})
    keep_idx = sorted({i for i in result.keep if 0 <= i < len(strips)})
    kept_strips: List[str] = [strips[i] for i in keep_idx]

    refined_context = "\n".join(kept_strips).strip()

    return {
        "strips": strips,
        "kept_strips": kept_strips,
        "refined_context": refined_context,
    }

# Node 4 
def query_rewrite(state: CRAGState):

    rewrite_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Rewrite the user question into a web search query composed of keywords.\n"
                "Rules:\n"
                "- Keep it short (6–14 words).\n"
                "- If the question implies recency (e.g., recent/latest/last week/last month), add a constraint like (last 30 days).\n"
                "- Do NOT answer the question.\n"
                "- Return JSON with a single key: query",
            ),
            ("human", "Question: {question}"),
        ]
    )

    rewrite_llm = struct_llm.with_structured_output(WebQuery, method="json_schema")
    rewrite_chain = rewrite_prompt | rewrite_llm.with_retry(stop_after_attempt=3)

    out = rewrite_chain.invoke({"question": state['query']})

    return {"web_query": out.query}

# Node 5 
def web_search(state: CRAGState):

    query = state.get("web_query") or state["query"]
    results = tavily.invoke({"query": query})

    web_docs: List[Document] = []
    for r in results or []:
        title = r.get("title", "")
        url = r.get("url", "")
        content = r.get("content", "") or r.get("snippet", "")
        text = f"TITLE: {title}\nURL: {url}\nCONTENT:\n{content}"
        web_docs.append(Document(page_content=text, metadata={"url": url, "title": title}))

    return {"web_docs": web_docs}

# Node 6
def generation(state: CRAGState):

    answer_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a helpful ML tutor. Answer ONLY using the provided context.\n"
                "If the context is empty or insufficient, say: 'I don't know.'",
            ),
            ("human", "Question: {question}\n\nContext:\n{context}"),
        ]
    )

    out = (answer_prompt | llm).invoke({"question": state["query"], "context": state["refined_context"]})
    return {"answer": out.content}

# Node 7
def route_after_eval(state: CRAGState) -> str:
    if state["verdict"] == "CORRECT":
        return "refine"
    else:
        return "rewrite_query"

g = StateGraph(CRAGState)

g.add_node("retrieve", retrieve)
g.add_node("eval_each_doc", evaluate_docs)

g.add_node("rewrite_query", query_rewrite)
g.add_node("web_search", web_search)

g.add_node("refine", refine)
g.add_node("generate", generation)

g.add_edge(START, "retrieve")
g.add_edge("retrieve", "eval_each_doc")

g.add_conditional_edges(
    "eval_each_doc",
    route_after_eval,
    {
        "refine": "refine",
        "rewrite_query": "rewrite_query",
    },
)

g.add_edge("rewrite_query", "web_search")
g.add_edge("web_search", "refine")

g.add_edge("refine", "generate")
g.add_edge("generate", END)

app = g.compile()

initial_state = {
        "query": "Batch normalization vs layer normalization",
        "docs": [],
        "good_docs": [],
        "verdict": "",
        "reason": "",
        "strips": [],
        "kept_strips": [],
        "refined_context": "",
        "web_query": "",
        "web_docs": [],
        "answer": "",
    }

if __name__ == "__main__":
    res = app.invoke(initial_state)

    print("VERDICT:", res["verdict"])
    print("REASON:", res["reason"])
    print("WEB_QUERY:", res["web_query"])
    print("\nOUTPUT:\n", res["answer"])