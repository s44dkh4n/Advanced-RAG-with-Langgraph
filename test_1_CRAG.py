"""
Tests for 1_CRAG.py (Corrective RAG).

Two layers:
  1. Offline tests (default): every external dependency (Groq, Mistral, Chroma,
     PDF loader, Tavily) is faked, so tests are fast, free and deterministic.
     They cover utilities, each node, routing, the full graph, and latency of
     the pure-Python parts.
  2. Live tests (opt-in): real LLM / vector store / Tavily end-to-end checks.
     Run with:  RUN_LIVE=1 pytest -m live -s

Run offline:  pytest AgenticAI/7_Advanced_Rag/test_1_CRAG.py -v
"""
import importlib.util
import os
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

MODULE_PATH = Path(__file__).with_name("1_CRAG.py")  # name starts with a digit -> load by path


# --------------------------------------------------------------------------- #
# Loading the module without touching the network / disk / API keys
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def crag():
    fake_vs = MagicMock()
    fake_vs.as_retriever.return_value = MagicMock()
    with patch("langchain_groq.ChatGroq", MagicMock()), \
         patch("langchain_mistralai.MistralAIEmbeddings", MagicMock()), \
         patch("langchain_community.document_loaders.PyPDFLoader") as loader, \
         patch("langchain_chroma.Chroma") as chroma, \
         patch("langchain_community.tools.tavily_search.TavilySearchResults", MagicMock()), \
         patch("dotenv.load_dotenv", lambda *a, **k: None):
        loader.return_value.load.return_value = [Document(page_content="x " * 2000)]
        chroma.from_documents.return_value = fake_vs
        spec = importlib.util.spec_from_file_location("crag_under_test", MODULE_PATH)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    return mod


class FakeStructLLM:
    """Stands in for struct_llm; behaviour is configured per test."""

    def __init__(self, crag):
        self.crag = crag
        self.scores = []            # one score per evaluated chunk, in order
        self.keep = []              # indices returned by the sentence filter
        self.web_query = "web query"
        self.calls = {"eval": 0, "filter": 0, "rewrite": 0}

    def with_structured_output(self, schema, method=None):
        c = self.crag
        if schema is c.DocEvalScore:
            def f(_):
                s = self.scores[self.calls["eval"]]
                self.calls["eval"] += 1
                return c.DocEvalScore(score=s, reason="r")
        elif schema is c.KeptSentences:
            def f(_):
                self.calls["filter"] += 1
                return c.KeptSentences(keep=self.keep)
        else:
            def f(_):
                self.calls["rewrite"] += 1
                return c.WebQuery(query=self.web_query)
        return RunnableLambda(f)


@pytest.fixture
def env(crag, monkeypatch):
    """Patched module globals + helpers. Nodes look these up at call time."""
    fake = FakeStructLLM(crag)
    monkeypatch.setattr(crag, "struct_llm", fake)
    monkeypatch.setattr(
        crag, "llm",
        RunnableLambda(lambda pv: AIMessage(content=f"ANSWER<<{pv.to_string()}>>")),
    )
    retriever = MagicMock()
    monkeypatch.setattr(crag, "retriever", retriever)
    tav = MagicMock()
    tav.invoke.return_value = []
    monkeypatch.setattr(crag, "tavily", tav)
    return type("Env", (), {"fake": fake, "retriever": retriever, "tavily": tav, "crag": crag})


def chunks(n):
    return [Document(page_content=f"Chunk number {n_} talks about normalization in detail.") for n_ in range(n)]


def state(**over):
    base = {
        "query": "Batch normalization vs layer normalization",
        "docs": [], "good_docs": [], "verdict": "", "reason": "",
        "strips": [], "kept_strips": [], "refined_context": "",
        "web_query": "", "web_docs": [], "answer": "",
    }
    base.update(over)
    return base


# --------------------------------------------------------------------------- #
# decompose_to_sentences
# --------------------------------------------------------------------------- #
class TestDecompose:
    def test_splits_on_sentence_punctuation(self, crag):
        out = crag.decompose_to_sentences(
            "Gradient descent minimises the loss. It updates the weights iteratively! Is it fast enough in practice? Yes it is."
        )
        assert len(out) == 3  # "Yes it is." is <= 20 chars and dropped
        assert out[0] == "Gradient descent minimises the loss."

    def test_drops_short_fragments(self, crag):
        assert crag.decompose_to_sentences("Too short. Tiny.") == []

    def test_collapses_whitespace_and_newlines(self, crag):
        out = crag.decompose_to_sentences("Line one is long enough\n\n   to be kept.\tSecond sentence is also long enough.")
        assert out == ["Line one is long enough to be kept.", "Second sentence is also long enough."]

    @pytest.mark.parametrize("text", ["", "   ", "\n\n"])
    def test_empty_input(self, crag, text):
        assert crag.decompose_to_sentences(text) == []

    def test_no_terminal_punctuation_is_single_sentence(self, crag):
        s = "A sentence without any ending punctuation but long enough"
        assert crag.decompose_to_sentences(s) == [s]


# --------------------------------------------------------------------------- #
# retrieve
# --------------------------------------------------------------------------- #
def test_retrieve_returns_retriever_docs(env):
    docs = chunks(3)
    env.retriever.invoke.return_value = docs
    out = env.crag.retrieve(state())
    assert out == {"docs": docs}
    env.retriever.invoke.assert_called_once_with("Batch normalization vs layer normalization")


# --------------------------------------------------------------------------- #
# evaluate_docs  (threshold logic: >=0.7 CORRECT, all <=0.35 INCORRECT, else AMBIGUOUS)
# --------------------------------------------------------------------------- #
class TestEvaluateDocs:
    def run(self, env, scores):
        env.fake.scores = scores
        return env.crag.evaluate_docs(state(docs=chunks(len(scores))))

    def test_correct_when_any_score_high(self, env):
        out = self.run(env, [0.1, 0.9, 0.2])
        assert out["verdict"] == "CORRECT"
        assert len(out["good_docs"]) == 1  # only the 0.9 chunk clears 0.35

    def test_correct_at_exact_upper_threshold(self, env):
        assert self.run(env, [0.7, 0.0])["verdict"] == "CORRECT"

    def test_incorrect_when_all_low(self, env):
        out = self.run(env, [0.0, 0.1, 0.35])  # 0.35 is NOT > lower threshold
        assert out["verdict"] == "INCORRECT"
        assert out["good_docs"] == []

    def test_ambiguous_when_middle(self, env):
        out = self.run(env, [0.5, 0.4, 0.1])
        assert out["verdict"] == "AMBIGUOUS"
        assert len(out["good_docs"]) == 2

    def test_just_below_upper_is_ambiguous(self, env):
        assert self.run(env, [0.699])["verdict"] == "AMBIGUOUS"

    def test_each_chunk_scored_individually(self, env):
        self.run(env, [0.1] * 6)
        assert env.fake.calls["eval"] == 6

    def test_good_docs_preserve_order(self, env):
        env.fake.scores = [0.5, 0.1, 0.8]
        docs = chunks(3)
        out = env.crag.evaluate_docs(state(docs=docs))
        assert out["good_docs"] == [docs[0], docs[2]]

    def test_no_docs_retrieved_is_incorrect(self, env):
        out = env.crag.evaluate_docs(state(docs=[]))
        assert out["verdict"] == "INCORRECT"


# --------------------------------------------------------------------------- #
# refine
# --------------------------------------------------------------------------- #
class TestRefine:
    LOCAL = Document(page_content="Local chunk says batch norm normalises across the batch dimension.")
    WEB = Document(page_content="Web page says layer norm normalises across the feature dimension.")

    def test_correct_uses_only_good_docs(self, env):
        env.fake.keep = [0]
        out = env.crag.refine(state(verdict="CORRECT", good_docs=[self.LOCAL], web_docs=[self.WEB]))
        assert "batch dimension" in out["refined_context"]
        assert "feature dimension" not in " ".join(out["strips"])

    def test_incorrect_uses_only_web_docs(self, env):
        env.fake.keep = [0]
        out = env.crag.refine(state(verdict="INCORRECT", good_docs=[], web_docs=[self.WEB]))
        assert "feature dimension" in " ".join(out["strips"])
        assert "batch dimension" not in " ".join(out["strips"])

    def test_ambiguous_merges_local_and_web(self, env):
        env.fake.keep = [0, 1]
        out = env.crag.refine(state(verdict="AMBIGUOUS", good_docs=[self.LOCAL], web_docs=[self.WEB]))
        joined = " ".join(out["strips"])
        assert "batch dimension" in joined and "feature dimension" in joined
        assert len(out["kept_strips"]) == 2

    def test_empty_context_skips_llm(self, env):
        out = env.crag.refine(state(verdict="INCORRECT", web_docs=[]))
        assert out == {"strips": [], "kept_strips": [], "refined_context": ""}
        assert env.fake.calls["filter"] == 0

    def test_filter_called_once_batched(self, env):
        env.fake.keep = [0]
        many = [Document(page_content=f"This is a reasonably long sentence number {i}.") for i in range(10)]
        env.crag.refine(state(verdict="CORRECT", good_docs=many))
        assert env.fake.calls["filter"] == 1

    def test_out_of_range_negative_and_duplicate_indices_ignored(self, env):
        env.fake.keep = [99, -1, 0, 0]
        out = env.crag.refine(state(verdict="CORRECT", good_docs=[self.LOCAL]))
        assert out["kept_strips"] == [out["strips"][0]]

    def test_kept_sentences_returned_in_source_order(self, env):
        env.fake.keep = [1, 0]
        doc = Document(page_content="First sentence is long enough here. Second sentence is long enough too.")
        out = env.crag.refine(state(verdict="CORRECT", good_docs=[doc]))
        assert out["kept_strips"] == out["strips"]

    def test_llm_keeps_nothing_gives_empty_context(self, env):
        env.fake.keep = []
        out = env.crag.refine(state(verdict="CORRECT", good_docs=[self.LOCAL]))
        assert out["refined_context"] == ""


# --------------------------------------------------------------------------- #
# query_rewrite / web_search
# --------------------------------------------------------------------------- #
def test_query_rewrite_returns_web_query(env):
    env.fake.web_query = "batch vs layer normalization differences"
    assert env.crag.query_rewrite(state()) == {"web_query": "batch vs layer normalization differences"}


class TestWebSearch:
    def test_builds_documents_with_metadata(self, env):
        env.tavily.invoke.return_value = [
            {"title": "T1", "url": "http://a", "content": "alpha"},
            {"title": "T2", "url": "http://b", "snippet": "beta"},  # falls back to snippet
        ]
        out = env.crag.web_search(state(web_query="q"))
        d = out["web_docs"]
        assert len(d) == 2
        assert d[0].metadata == {"url": "http://a", "title": "T1"}
        assert "CONTENT:\nalpha" in d[0].page_content
        assert "CONTENT:\nbeta" in d[1].page_content

    def test_uses_rewritten_query_else_original(self, env):
        env.crag.web_search(state(web_query="rewritten"))
        env.tavily.invoke.assert_called_with({"query": "rewritten"})
        env.crag.web_search(state(web_query=""))
        env.tavily.invoke.assert_called_with({"query": "Batch normalization vs layer normalization"})

    @pytest.mark.parametrize("ret", [None, []])
    def test_no_results(self, env, ret):
        env.tavily.invoke.return_value = ret
        assert env.crag.web_search(state(web_query="q")) == {"web_docs": []}

    def test_missing_fields_do_not_crash(self, env):
        env.tavily.invoke.return_value = [{}]
        assert len(env.crag.web_search(state(web_query="q"))["web_docs"]) == 1


# --------------------------------------------------------------------------- #
# generation + routing
# --------------------------------------------------------------------------- #
def test_generation_passes_question_and_context(env):
    out = env.crag.generation(state(refined_context="CTX-123"))
    assert "CTX-123" in out["answer"]
    assert "Batch normalization vs layer normalization" in out["answer"]
    assert "I don't know" in out["answer"]  # instruction present in the system prompt


@pytest.mark.parametrize("verdict,expected", [
    ("CORRECT", "refine"), ("INCORRECT", "rewrite_query"), ("AMBIGUOUS", "rewrite_query"),
])
def test_routing(crag, verdict, expected):
    assert crag.route_after_eval({"verdict": verdict}) == expected


# --------------------------------------------------------------------------- #
# Full graph, offline (node functions read patched globals at call time)
# --------------------------------------------------------------------------- #
class TestGraph:
    def test_correct_path_skips_web(self, env):
        env.retriever.invoke.return_value = chunks(3)
        env.fake.scores = [0.9, 0.2, 0.1]
        env.fake.keep = [0]
        res = env.crag.app.invoke(state())
        assert res["verdict"] == "CORRECT"
        assert env.fake.calls["rewrite"] == 0
        env.tavily.invoke.assert_not_called()
        assert res["answer"]

    def test_incorrect_path_uses_web(self, env):
        env.retriever.invoke.return_value = chunks(3)
        env.fake.scores = [0.0, 0.1, 0.0]
        env.fake.keep = [0]
        env.tavily.invoke.return_value = [
            {"title": "T", "url": "u", "content": "Layer normalization normalises across features of one sample."}
        ]
        res = env.crag.app.invoke(state())
        assert res["verdict"] == "INCORRECT"
        assert res["web_query"] == "web query"
        assert len(res["web_docs"]) == 1
        assert "Layer normalization" in res["answer"]

    def test_ambiguous_path_combines_sources(self, env):
        env.retriever.invoke.return_value = chunks(2)
        env.fake.scores = [0.5, 0.1]
        env.fake.keep = [0]
        env.tavily.invoke.return_value = [{"title": "T", "url": "u", "content": "web content sentence that is long enough."}]
        res = env.crag.app.invoke(state())
        assert res["verdict"] == "AMBIGUOUS"
        assert len(res["good_docs"]) == 1 and len(res["web_docs"]) == 1

    def test_incorrect_and_no_web_results_yields_empty_context(self, env):
        env.retriever.invoke.return_value = chunks(2)
        env.fake.scores = [0.0, 0.0]
        res = env.crag.app.invoke(state())
        assert res["refined_context"] == ""
        assert "Context:\n" in res["answer"]  # generation still runs; real LLM should say "I don't know."


# --------------------------------------------------------------------------- #
# Performance (offline): orchestration overhead must stay negligible, and LLM
# call counts must not grow with the number of sentences.
# --------------------------------------------------------------------------- #
class TestPerformance:
    def test_decompose_large_text_is_fast(self, crag):
        text = "This is a moderately long sentence about machine learning. " * 20000  # ~1.2 MB
        t = time.perf_counter()
        out = crag.decompose_to_sentences(text)
        assert time.perf_counter() - t < 1.0
        assert len(out) == 20000

    def test_graph_overhead_under_100ms_with_fake_llms(self, env):
        env.retriever.invoke.return_value = chunks(6)
        env.fake.scores = [0.9] + [0.1] * 5
        env.fake.keep = [0]
        t = time.perf_counter()
        env.crag.app.invoke(state())
        assert time.perf_counter() - t < 0.1

    def test_llm_calls_bounded_on_correct_path(self, env):
        env.retriever.invoke.return_value = chunks(6)
        env.fake.scores = [0.9] + [0.1] * 5
        env.fake.keep = [0]
        env.crag.app.invoke(state())
        # 6 chunk evaluations + 1 batched sentence filter, nothing else
        assert env.fake.calls == {"eval": 6, "filter": 1, "rewrite": 0}


# --------------------------------------------------------------------------- #
# LIVE evaluation (real APIs, costs tokens). RUN_LIVE=1 pytest -m live -s
# --------------------------------------------------------------------------- #
LIVE_CASES = [
    # (question, allowed verdicts, keywords expected in answer (any))
    ("What is overfitting in machine learning?", {"CORRECT", "AMBIGUOUS"}, ["overfit", "training"]),
    ("Explain gradient descent", {"CORRECT", "AMBIGUOUS"}, ["gradient", "loss"]),
    ("Who won the most recent FIFA World Cup?", {"INCORRECT", "AMBIGUOUS"}, ["world cup"]),
]


@pytest.mark.live
@pytest.mark.skipif(not os.getenv("RUN_LIVE"), reason="set RUN_LIVE=1 to run live API tests")
@pytest.mark.parametrize("question,verdicts,keywords", LIVE_CASES)
def test_live_end_to_end(question, verdicts, keywords):
    spec = importlib.util.spec_from_file_location("crag_live", MODULE_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    t = time.perf_counter()
    res = mod.app.invoke(state(query=question))
    elapsed = time.perf_counter() - t
    print(f"\n[{question}] verdict={res['verdict']} latency={elapsed:.1f}s answer_len={len(res['answer'])}")

    assert res["verdict"] in verdicts
    assert res["answer"].strip()
    assert any(k in res["answer"].lower() for k in keywords)
    assert elapsed < 90
