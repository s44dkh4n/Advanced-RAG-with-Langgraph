from langchain_community.document_loaders import PyPDFLoader
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_mistralai import MistralAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from typing import List, TypedDict, Literal
from pathlib import Path
import os

from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv

load_dotenv()

# Models / hyper-parameters
llm = ChatGroq(model="qwen/qwen3.8-27b", temperature=0, reasoning_format="hidden", max_tokens=900, max_retries=8)

struct_llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0, max_tokens=1500, max_retries=8, reasoning_effort="low")

embeddings = MistralAIEmbeddings(model="mistral-embed")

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

# UTILITY CLASSES AND FUNCTIONS
class RetrieveDecision(BaseModel):
    should_retrieve: bool = Field(
        ...,
        description="True if external documents are needed to answer reliably, else False."
    )


class RelevanceDecision(BaseModel):
    is_relevant: bool = Field(
        ...,
        description="True ONLY if the document contains info that can directly answer the question."
    )


class IsSUPDecision(BaseModel):
    issup: Literal["fully_supported", "partially_supported", "no_support"]
    evidence: List[str] = Field(default_factory=list)


class IsUSEDecision(BaseModel):
    isuse: Literal["useful", "not_useful"]
    reason: str = Field(..., description="Short reason in 1 line.")


class RewriteDecision(BaseModel):
    retrieval_query: str = Field(
        ...,
        description="Rewritten query optimized for vector retrieval against the Introduction to Machine Learning textbook."
    )

# WORKFLOW STATE
class SelfRAGState(TypedDict):

    question: str

    retrieval_query: str
    rewrite_tries: int
    
    need_retrieval: bool
    docs: List[Document]
    relevant_docs: List[Document]
    context: str
    answer: str

    # Post-generation verification
    issup: Literal["fully_supported", "partially_supported", "no_support"]
    evidence: List[str]

    retries: int

    isuse: Literal["useful", "not_useful"]
    use_reason: str


decide_retrieval_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You decide whether retrieval is needed.\n"
            "The knowledge base is an 'Introduction to Machine Learning' textbook "
            "(algorithms, models, optimization, evaluation, theory).\n"
            "Return JSON with key: should_retrieve (boolean).\n\n"
            "Guidelines:\n"
            "- should_retrieve=True for any question about machine learning concepts, methods or theory "
            "that the textbook may cover.\n"
            "- should_retrieve=False only for greetings, small talk, or questions clearly unrelated to machine learning.\n"
            "- If unsure, choose True."
        ),
        ("human", "Question: {question}"),
    ]
)

should_retrieve_llm = struct_llm.with_structured_output(RetrieveDecision, method="json_schema").with_retry(stop_after_attempt=3)

def decide_retrieval(state: SelfRAGState):
    decision: RetrieveDecision = should_retrieve_llm.invoke(
        decide_retrieval_prompt.format_messages(question=state["question"])
    )
    return {"need_retrieval": decision.should_retrieve}


def route_after_decide(state: SelfRAGState) -> Literal["generate_direct", "retrieve"]:
    return "retrieve" if state["need_retrieval"] else "generate_direct"


direct_generation_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Answer using only your general knowledge.\n"
            "If it requires specific content from the course textbook, say:\n"
            "'I don't know based on my general knowledge.'"
        ),
        ("human", "{question}"),
    ]
)

def generate_direct(state: SelfRAGState):
    out = llm.invoke(direct_generation_prompt.format_messages(question=state["question"]))
    return {"answer": out.content}


def retrieve(state: SelfRAGState):
    q = state.get("retrieval_query") or state["question"]
    return {"docs": retriever.invoke(q)}


is_relevant_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are judging document relevance at a TOPIC level.\n"
            "Return JSON matching the schema.\n\n"
            "A document is relevant if it discusses the same entity or topic area as the question.\n"
            "It does NOT need to contain the exact answer.\n\n"
            "Examples:\n"
            "- A section on SVMs is relevant to questions about margins, kernels, or the primal/dual problem.\n"
            "- A section on regularization is relevant to questions about overfitting, ridge, or lasso.\n"
            "- A section on model evaluation is relevant to questions about cross-validation or bias-variance.\n\n"
            "Do NOT decide whether the document fully answers the question.\n"
            "That will be checked later by IsSUP.\n"
            "When unsure, return is_relevant=true."
        ),
        ("human", "Question:\n{question}\n\nDocument:\n{document}"),
    ]
)


relevance_llm = struct_llm.with_structured_output(RelevanceDecision, method="json_schema").with_retry(stop_after_attempt=3)

def is_relevant(state: SelfRAGState):
    docs = state.get("docs", [])
    prompts = [is_relevant_prompt.format_messages(question=state["question"], document=d.page_content) for d in docs]
    decisions = relevance_llm.batch(prompts) if prompts else []
    relevant_docs = [d for d, dec in zip(docs, decisions) if dec.is_relevant]
    return {"relevant_docs": relevant_docs}


def route_after_relevance(state: SelfRAGState) -> Literal["generate_from_context", "rewrite_question", "no_answer_found"]:
    if state.get("relevant_docs"):
        return "generate_from_context"
    # Nothing relevant: try a rewritten retrieval query before giving up
    if state.get("rewrite_tries", 0) < MAX_REWRITE_TRIES:
        return "rewrite_question"
    return "no_answer_found"


rag_generation_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a machine learning tutor.\n\n"
            "You will receive a CONTEXT block from an Introduction to Machine Learning textbook.\n"
            "Task:\n"
            "Answer the question using only the context.\n"
            "Don't mention that you were given a context in your answer."
        ),
        ("human", "Question:\n{question}\n\nContext:\n{context}"),
    ]
)

def generate_from_context(state: SelfRAGState):
    context = "\n\n---\n\n".join([d.page_content for d in state.get("relevant_docs", [])]).strip()
    if not context:
        return {"answer": "No answer found.", "context": ""}
    out = llm.invoke(
        rag_generation_prompt.format_messages(question=state["question"], context=context)
    )
    return {"answer": out.content, "context": context}


def no_answer_found(state: SelfRAGState):
    return {"answer": "No answer found.", "context": ""}


issup_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are verifying whether the ANSWER is supported by the CONTEXT.\n"
            "Return JSON with keys: issup, evidence.\n"
            "issup must be one of: fully_supported, partially_supported, no_support.\n\n"
            "How to decide issup:\n"
            "- fully_supported:\n"
            "  Every meaningful claim is explicitly supported by CONTEXT, and the ANSWER does NOT introduce\n"
            "  any qualitative/interpretive words that are not present in CONTEXT.\n"
            "  (Examples of disallowed words unless present in CONTEXT: always, never, best, robust, powerful,\n"
            "  state-of-the-art, guaranteed, etc.)\n\n"
            "- partially_supported:\n"
            "  The core facts are supported, BUT the ANSWER includes ANY abstraction, interpretation, or qualitative\n"
            "  phrasing not explicitly stated in CONTEXT (e.g., calling a method 'robust', saying it 'always works',\n"
            "  or inferring outcomes the CONTEXT does not state).\n\n"
            "- no_support:\n"
            "  The key claims are not supported by CONTEXT.\n\n"
            "Rules:\n"
            "- Be strict: if you see ANY unsupported qualitative/interpretive phrasing, choose partially_supported.\n"
            "- If the answer is mostly unrelated to the question or unsupported, choose no_support.\n"
            "- Evidence: include up to 3 short direct quotes from CONTEXT that support the supported parts.\n"
            "- Do not use outside knowledge."
        ),
        (
            "human",
            "Question:\n{question}\n\n"
            "Answer:\n{answer}\n\n"
            "Context:\n{context}\n"
        ),
    ]
)


issup_llm = struct_llm.with_structured_output(IsSUPDecision, method="json_schema").with_retry(stop_after_attempt=3)

def is_sup(state: SelfRAGState):
    decision: IsSUPDecision = issup_llm.invoke(
        issup_prompt.format_messages(
            question=state["question"],
            answer=state.get("answer", ""),
            context=state.get("context", ""),
        )
    )
    return {"issup": decision.issup, "evidence": decision.evidence}


MAX_RETRIES = 2  

def route_after_issup(state: SelfRAGState) -> Literal["accept_answer", "revise_answer", "no_answer_found"]:
    # fully supported -> move forward to IsUSE (via "accept_answer" label)
    if state.get("issup") == "fully_supported":
        return "accept_answer"

    if state.get("retries", 0) >= MAX_RETRIES:
        # never return an answer the context does not support
        return "no_answer_found" if state.get("issup") == "no_support" else "accept_answer"

    return "revise_answer"


def accept_answer(state: SelfRAGState):
    return {}    # keep answer as-is


revise_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a STRICT reviser.\n\n"
            "You must output based on the following format:\n\n"
            "FORMAT (quote-only answer):\n"
            "- <direct quote from the CONTEXT>\n"
            "- <direct quote from the CONTEXT>\n\n"
            "Rules:\n"
            "- Use ONLY the CONTEXT.\n"
            "- Do NOT add any new words besides bullet dashes and the quotes themselves.\n"
            "- Do NOT explain anything.\n"
            "- Do NOT say 'context', 'not mentioned', 'does not mention', 'not provided', etc.\n"
        ),
        (
            "human",
            "Question:\n{question}\n\n"
            "Current Answer:\n{answer}\n\n"
            "CONTEXT:\n{context}"
        ),
    ]
)


def revise_answer(state: SelfRAGState):

    out = llm.invoke(
        revise_prompt.format_messages(
            question=state["question"],
            answer=state.get("answer", ""),
            context=state.get("context", ""),
        )
    )
    return {
        "answer": out.content,
        "retries": state.get("retries", 0) + 1,  
    }


isuse_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are judging USEFULNESS of the ANSWER for the QUESTION.\n\n"
            "Goal:\n"
            "- Decide if the answer actually addresses what the user asked.\n\n"
            "Return JSON with keys: isuse, reason.\n"
            "isuse must be one of: useful, not_useful.\n\n"
            "Rules:\n"
            "- useful: The answer directly answers the question or provides the requested specific info.\n"
            "- not_useful: The answer is generic, off-topic, or only gives related background without answering.\n"
            "- Do NOT use outside knowledge.\n"
            "- Do NOT re-check grounding (IsSUP already did that). Only check: 'Did we answer the question?'\n"
            "- Keep reason to 1 short line."
        ),
        (
            "human",
            "Question:\n{question}\n\nAnswer:\n{answer}"
        ),
    ]
)

isuse_llm = struct_llm.with_structured_output(IsUSEDecision, method="json_schema").with_retry(stop_after_attempt=3)

def is_use(state: SelfRAGState):
    decision: IsUSEDecision = isuse_llm.invoke(
        isuse_prompt.format_messages(
            question=state["question"],
            answer=state.get("answer", ""),
        )
    )
    return {"isuse": decision.isuse, "use_reason": decision.reason}

MAX_REWRITE_TRIES = 3  

def route_after_isuse(state: SelfRAGState) -> Literal["END", "rewrite_question", "no_answer_found"]:
    if state.get("isuse") == "useful":
        return "END"

    if state.get("rewrite_tries", 0) >= MAX_REWRITE_TRIES:
        return "no_answer_found"

    return "rewrite_question"


rewrite_for_retrieval_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Rewrite the user's QUESTION into a query optimized for vector retrieval over an "
            "Introduction to Machine Learning textbook.\n\n"
            "Rules:\n"
            "- Keep it short (6–16 words).\n"
            "- Preserve key terms (e.g., algorithm or model names).\n"
            "- Add 2–5 high-signal keywords that likely appear in an ML textbook.\n"
            "- Remove filler words.\n"
            "- Do NOT answer the question.\n"
            "- Output JSON with key: retrieval_query\n\n"
            "Examples:\n"
            "Q: 'Why does my model do great on training data but bad on test data?'\n"
            "-> {{'retrieval_query': 'overfitting generalization training error test error model complexity'}}\n\n"
            "Q: 'How does SVM find the best boundary?'\n"
            "-> {{'retrieval_query': 'support vector machine maximum margin hyperplane primal optimization'}}"
        ),
        (
            "human",
            "QUESTION:\n{question}\n\n"
            "Previous retrieval query:\n{retrieval_query}\n\n"
            "Answer (if any):\n{answer}"
        ),
    ]
)


rewrite_llm = struct_llm.with_structured_output(RewriteDecision, method="json_schema").with_retry(stop_after_attempt=3)

def rewrite_question(state: SelfRAGState):
    decision: RewriteDecision = rewrite_llm.invoke(
        rewrite_for_retrieval_prompt.format_messages(
            question=state["question"],
            retrieval_query=state.get("retrieval_query", ""),
            answer=state.get("answer", ""),
        )
    )

    return {
        "retrieval_query": decision.retrieval_query,
        "rewrite_tries": state.get("rewrite_tries", 0) + 1,
        # Reset per-pass state so the next retrieval starts clean 
        "retries": 0,
        "docs": [],
        "relevant_docs": [],
        "context": "",
    }


g = StateGraph(SelfRAGState)

# --------------------
# Nodes
# --------------------
g.add_node("decide_retrieval", decide_retrieval)
g.add_node("generate_direct", generate_direct)
g.add_node("retrieve", retrieve)

g.add_node("is_relevant", is_relevant)
g.add_node("generate_from_context", generate_from_context)
g.add_node("no_answer_found", no_answer_found)

# IsSUP + revise loop
g.add_node("is_sup", is_sup)
g.add_node("revise_answer", revise_answer)

# IsUSE
g.add_node("is_use", is_use)

g.add_node("rewrite_question", rewrite_question)

# Edges
g.add_edge(START, "decide_retrieval")

g.add_conditional_edges(
    "decide_retrieval",
    route_after_decide,
    {"generate_direct": "generate_direct", "retrieve": "retrieve"},
)

g.add_edge("generate_direct", END)

# Retrieve -> relevance -> (generate | no_answer_found)
g.add_edge("retrieve", "is_relevant")

g.add_conditional_edges(
    "is_relevant",
    route_after_relevance,
    {
        "generate_from_context": "generate_from_context",
        "rewrite_question": "rewrite_question",
        "no_answer_found": "no_answer_found",
    },
)

g.add_edge("no_answer_found", END)

g.add_edge("generate_from_context", "is_sup")

g.add_conditional_edges(
    "is_sup",
    route_after_issup,
    {
        "accept_answer": "is_use",      
        "revise_answer": "revise_answer",
        "no_answer_found": "no_answer_found",
    },
)

g.add_edge("revise_answer", "is_sup")  


g.add_conditional_edges(
    "is_use",
    route_after_isuse,
    {
        "END": END,
        "rewrite_question": "rewrite_question",
        "no_answer_found": "no_answer_found",
    },
)

g.add_edge("rewrite_question", "retrieve")

app = g.compile()


if __name__ == "__main__":
    demo_questions = [
        "What is the relation between model complexity and dataset size?",
        "Explain the primal optimization problem in SVM.",  # not covered by this PDF
        "Hi, how are you today?",  # skip retrieval
    ]

    for q in demo_questions:
        res = app.invoke({"question": q, "retrieval_query": "", "rewrite_tries": 0, "retries": 0})
        print("=" * 70)
        print("QUESTION:", q)
        print("RETRIEVED:", res.get("need_retrieval"),
              "| IsSUP:", res.get("issup"),
              "| IsUSE:", res.get("isuse"),
              "| rewrites:", res.get("rewrite_tries", 0))
        print("\nANSWER:\n", res.get("answer"))
