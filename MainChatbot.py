from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel, Field, field_validator, model_validator
from langchain_community.tools.tavily_search import TavilySearchResults
from typing import TypedDict, List, Annotated, Literal, Any, Optional
import operator
from langgraph.types import Send
from google import genai
from google.genai import types
from pathlib import Path
from dotenv import load_dotenv
import time
import sys
import re
import os

load_dotenv()

google_api = os.getenv("GEMINI_API_KEY")

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.7,
    max_retries=8,
    max_tokens=2000,
)


SectionType = Literal[
    "intro", "core", "examples", "checklist", "common_mistakes", "conclusion"
]

SECTION_TYPE_ALIASES = {
    "introduction": "intro",
    "core_concept": "core",
    "core_concepts": "core",
    "architecture": "core",
    "implementation": "examples",
    "example": "examples",
    "mwe": "examples",
    "mistakes": "common_mistakes",
    "pitfalls": "common_mistakes",
    "summary": "conclusion",
}

class RouterDecision(BaseModel):
    require_search: bool
    search_mode: Literal["closed_book", "hybrid", "open_book"]
    search_queries : List[str]

class EvidenceItem(BaseModel):
    title: str
    url: str
    published_at: Optional[str]
    snippet: Optional[str]
    source: Optional[str]

class EvidencePack(BaseModel):
    evidence: List[EvidenceItem]


class Task(BaseModel):
    id: int = Field(default=1, description="Sequential task number starting at 1.")
    title: str
    goal: str = Field(
        ...,
        description="One sentence describing what the reader can do/understand after this section.",
    )
    bullets: List[str] = Field(
        ...,
        min_length=3,
        max_length=5,
        description="3-5 short, concrete, non-overlapping subpoints (max ~18 words each).",
    )
    target_words: int = Field(
        default=250,
        description="Target word count for this section (120-450).",
    )
    section_type: SectionType = Field(
        default="core",
        description="Use 'common_mistakes' once; allowed: intro, core, examples, checklist, common_mistakes, conclusion.",
    )

    tags: List[str]
    require_search: bool
    require_citations: bool
    require_code: bool

    @model_validator(mode="before")
    @classmethod
    def normalize_raw_task(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        # Map alternative word-count key name if emitted by the model
        if "target_words" not in data and "target_word_count" in data:
            data["target_words"] = data["target_word_count"]
        # Normalize non-literal section_type strings to allowed values
        raw_type = data.get("section_type")
        if isinstance(raw_type, str):
            cleaned_type = raw_type.strip().lower().replace(" ", "_")
            if cleaned_type in SECTION_TYPE_ALIASES:
                data["section_type"] = SECTION_TYPE_ALIASES[cleaned_type]
        return data

    @field_validator("bullets", mode="before")
    @classmethod
    def clean_bullets(cls, value: Any) -> Any:
        if not isinstance(value, list):
            return value
        # Drop blank or tiny punctuation fragments and cap at 5 bullets
        cleaned = [str(item).strip() for item in value if str(item).strip(" \t\n\r\"'-:")]
        return cleaned[:5]


class Plan(BaseModel):
    topic: str = Field(default="", description="Topic Name on which to write Blog.")
    audience: str = Field(default="Software Engineers", description="Who will read this Blog.")
    tone: str = Field(
        default="practical, technical, direct",
        description="Writing tone (e.g: practical, crisp etc)",
    )
    blog_type: Literal[
        "tutorial", "explainer", "news_roundup", "comparison", "system_design"
    ] = "explainer"
    constraints: List[str] = Field(default_factory=list)
    tasks: List[Task]

    @model_validator(mode="before")
    @classmethod
    def normalize_raw_plan(cls, data: Any) -> Any:
        # Handle models that return a bare list of task objects instead of {"tasks": [...]}
        if isinstance(data, list):
            data = {"tasks": data}
        if not isinstance(data, dict):
            return data
        # The prompt says "sections (tasks)", so models sometimes emit the task list under another key
        if "tasks" not in data:
            for alt in ("sections", "outline", "plan", "items"):
                if isinstance(data.get(alt), list):
                    data["tasks"] = data.pop(alt)
                    break
        if "blog_type" not in data and "blog_kind" in data:
            data["blog_type"] = data["blog_kind"]
        if data.get("blog_type") is None:
            data["blog_type"] = "explainer"
        if data.get("constraints") is None:
            data["constraints"] = []
        if data.get("audience") is None:
            data["audience"] = "Software Engineers"
        if data.get("tone") is None:
            data["tone"] = "practical, technical, direct"
        return data


def tavilysearch(query: str, max_results: int= 5):

    tavily = TavilySearchResults(max_results = max_results)
    results = tavily.invoke({"query": query})

    normalized : List[dict]= []
    for r in results or []:
        normalized.append(
            {
                "title":r.get('title') or '',
                "url":r.get('url') or '',
                "snippet":r.get('content') or r.get('snippet') or '',
                "published_at":r.get('published_at') or r.get('published_date'),
                "source":r.get('source') or ''
            }
        )
    return normalized


def gen_img_bytes(prompt: str):
    client = genai.Client(api_key=google_api)

    resp = client.models.generate_content(
        model="gemini-2.5-flash-image",
        contents=prompt,
        config=types.GenerateContentConfig(
            response_modalities=["IMAGE"],
            safety_settings=[
                types.SafetySetting(
                    category="HARM_CATEGORY_DANGEROUS_CONTENT",
                    threshold="BLOCK_ONLY_HIGH",
                )
            ],
        ),
    )

    # Depending on SDK version, parts may hang off resp.candidates[0].content.parts
    parts = getattr(resp, "parts", None)
    if not parts and getattr(resp, "candidates", None):
        try:
            parts = resp.candidates[0].content.parts
        except Exception:
            parts = None

    if not parts:
        raise RuntimeError("No image content returned (safety/quota/SDK change).")

    for part in parts:
        inline = getattr(part, "inline_data", None)
        if inline and getattr(inline, "data", None):
            return inline.data

    raise RuntimeError("No inline image bytes found in response.")


class ImageSpecs(BaseModel):
    insert_after: str = Field(
        default="",
        description="Exact '## ...' section heading from the blog; the image is placed right under it.",
    )
    pholder: str = Field(default="[[IMAGE_1]]", description="Placeholder like [[IMAGE_1]]")
    filename: str = Field(default="diagram_1.png", description="Image filename like diagram_1.png")
    alt: str = Field(default="Technical diagram", description="Alt text for the image")
    caption: str = Field(default="", description="Short caption")
    prompt: str = Field(default="", description="Prompt to send to image model")
    # Free-form strings: strict Literals here rejected the whole plan when the LLM wrote "1024x1024"
    size: str = "1024x1024"
    quality: str = "medium"


class GlobalImgPlan(BaseModel):
    # The LLM returns only image specs. Placeholders are inserted in Python, because asking the
    # model to echo the whole blog back inside JSON overflowed max_tokens and always failed.
    images: List[ImageSpecs] = Field(default_factory=list)


def slugify(topic: str) -> str:
    """Single source of truth for the output filename (used by every node that writes the blog)."""
    safe = re.sub(r'[<>:"/\\|?.*]', "", topic.lower()).strip()
    return re.sub(r"\s+", "_", safe) or "blog"


class BlogState(TypedDict):
    topic: str
    mode: str
    need_research: bool
    queries: list[str]
    evidence: List[EvidenceItem]
    plan: Plan
    sections: Annotated[List[tuple[int, str]], operator.add]
    merged_md: str  
    md_with_pholder: str
    image_specs: List[dict]
    final: str


def router_node(state: BlogState):
    topic = state["topic"]
    prompt = """You are a routing module for a technical blog planner.
    Decide whether web research is needed BEFORE planning.

    Return: require_search (bool), search_mode, search_queries (list of strings).

    Modes (search_mode):
    - closed_book (require_search=false):
    Evergreen topics where correctness does not depend on recent facts (concepts, fundamentals).
    - hybrid (require_search=true):
    Mostly evergreen but needs up-to-date examples/tools/models to be useful.
    - open_book (require_search=true):
    Mostly volatile: weekly roundups, "this week", "latest", rankings, pricing, policy/regulation.

    If require_search=false: return search_queries as an empty list.
    If require_search=true:
    - Output 3-10 high-signal queries.
    - Queries should be scoped and specific (avoid generic queries like just "AI" or "LLM").
    - If user asked for "last week/this week/latest", reflect that constraint IN THE QUERIES.
    """

    router_llm = llm.with_structured_output(RouterDecision)
    decision = router_llm.invoke(
        [
            SystemMessage(content= prompt),
            HumanMessage(content= f'Topic: {topic}')
        ]
    )
  
    return {
        "need_research": decision.require_search, 
        "mode": decision.search_mode,
        "queries": decision.search_queries
    }


def route_next(state: BlogState):
    if state["need_research"]:
        return "Research_Node"
    else:
        return "Orchestrator_Node"


def research_node(state: BlogState):
    prompt = """You are a research synthesizer for technical writing.

    Given raw web search results, produce a deduplicated list of EvidenceItem objects.

    Rules:
- Only include items with a non-empty url.
- Prefer relevant + authoritative sources (company blogs, docs, reputable outlets).
- If a published date is explicitly present in the result payload, keep it as YYYY-MM-DD.
- If missing or unclear, set published_at=null. Do NOT guess.
- Keep snippets short.
- Deduplicate by URL.
    """

    queries = state.get("queries") or []
    if not queries:
        return {"evidence": []}

    raw_results: List[dict] = []
    for q in queries:
        raw_results.extend(tavilysearch(q, max_results=4))

    if not raw_results:
        return {"evidence": []}

    extractor_llm = llm.with_structured_output(EvidencePack, method="json_schema")
    remove_dup: dict[str, EvidenceItem] = {}

    # Batch raw search results so each single request stays well under Groq's 7,000 ITPM limit
    batch_size = 4
    for i in range(0, len(raw_results), batch_size):
        batch = raw_results[i : i + batch_size]

        for attempt in range(4):
            try:
                pack = extractor_llm.invoke(
                    [
                        SystemMessage(content=prompt),
                        HumanMessage(content=f"Raw Results:\n{batch}"),
                    ]
                )
                for e in pack.evidence:
                    if e.url:
                        remove_dup[e.url] = e
                break
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(20 * (attempt + 1))

        # Pace subsequent batches to avoid exceeding per-minute token quotas
        if i + batch_size < len(raw_results):
            time.sleep(20)

    return {"evidence": list(remove_dup.values())}


def orchestrator_node(state: BlogState):
    planner_llm = ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0.4,
        max_retries=6,
        max_tokens=3000,
    )
    # json_mode is more resilient than strict json_schema for nested lists/literals on Groq
    orchest_llm = planner_llm.with_structured_output(Plan, method="json_mode")

    system_prompt = """You are a senior technical writer and developer advocate.
Your job is to produce a practical, actionable outline for a technical blog post as valid JSON matching the Plan schema.

Hard requirements:
- Create 5-8 sections (tasks) suitable for the topic and audience.
- Each task must include:
  1) id: sequential integer starting at 1
  2) title: clear section heading
  3) goal: one sentence describing what the reader can do or understand after this section
  4) bullets: 3-5 short, concrete, non-overlapping subpoints (max ~18 words each)
  5) target_words: integer between 150 and 450
  6) section_type: one of "intro", "core", "examples", "checklist", "common_mistakes", "conclusion" (use "common_mistakes" once)
  7) tags: list of short string tags
  8) require_search: boolean
  9) require_citations: boolean
  10) require_code: boolean

Quality bar:
- Assume the reader is a developer; use accurate terminology.
- Make bullets actionable (build, compare, measure, verify, debug).
- Include at least 2 of these across the plan: minimal code sketch / MWE (require_code=true), edge cases / failure modes, performance/cost considerations, security/privacy considerations, debugging/observability tips.

Grounding rules:
- Mode closed_book: keep the outline evergreen and independent of external evidence.
- Mode hybrid: use evidence for current examples/tools/models in bullets and set require_search=true / require_citations=true where fresh claims appear.
- Mode open_book: set blog_type="news_roundup" and focus on summarizing events and implications rather than tutorials. If evidence is empty or insufficient, note "insufficient sources" and keep claims bounded.

Return ONLY valid JSON matching the Plan schema, with the section list under the key "tasks"."""

    evidence_slice = [e.model_dump() for e in (state.get("evidence") or [])][:12]

    user_prompt = (
        f"Topic:\n{state['topic']}\n\n"
        f"Mode:\n{state.get('mode', 'closed_book')}\n\n"
        f"Evidence (only use for fresh claims; may be empty):\n{evidence_slice}\n"
    )

    task_plan = orchest_llm.invoke(
        [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]
    )

    if not task_plan.topic:
        task_plan.topic = state["topic"]

    for idx, t in enumerate(task_plan.tasks, start=1):
        t.id = idx

    return {"plan": task_plan}


def create_worker(state: BlogState):
    return [
        Send(
            "worker", 
            {
                "task": task.model_dump(), 
                "topic": state["topic"], 
                "mode": state['mode'],
                "plan": state["plan"].model_dump(),
                "evidence": [e.model_dump() for e in state.get('evidence', [])]
            }
        )
        for task in state["plan"].tasks
    ]


def worker(payload: dict):
    task = Task(**payload["task"])
    topic = payload["topic"]
    plan = Plan(**payload["plan"])
    mode = payload.get("mode", "closed_book")
    evidence = [EvidenceItem(**e) for e in payload.get("evidence", [])]

    evidence_text = "\n".join(
        f"- {e.title} | {e.url} | {e.published_at or 'date:unknown'}".strip()
        for e in evidence[:20]
    )

    bullet_text = "\n" + "\n".join(f"- {b}" for b in task.bullets)

    # Stagger workers by task id so parallel sections do not burst OTPM together
    stagger_seconds = max(0, (task.id - 1) * 12)
    if stagger_seconds:
        time.sleep(stagger_seconds)

    prompt = """You are a senior technical writer and developer advocate.
Write ONE section of a technical blog post in Markdown.

Hard constraints:
- Follow the provided Goal and cover ALL Bullets in order (do not skip or merge bullets).
- Stay close to Target words (±15%).
- Output ONLY the section content in Markdown (no blog title H1, no extra commentary).
- Start with a '## <Section Title>' heading.

Scope guard:
- If blog_kind == "news_roundup": do NOT turn this into a tutorial/how-to guide.
  Do NOT teach web scraping, RSS, automation, or "how to fetch news" unless bullets explicitly ask for it.
  Focus on summarizing events and implications.

Grounding policy:
- If mode == open_book:
  - Do NOT introduce any specific event/company/model/funding/policy claim unless it is supported by provided Evidence URL
  - For each event claim, attach a source as a Markdown link: ([Source](URL)).
  - Only use URLs provided in Evidence. If not supported, write: "Not found in provided sources."
- If requires_citations == true:
  - For outside-world claims, cite Evidence URLs the same way.
- Evergreen reasoning is OK without citations unless requires_citations is true.

Code:
- If requires_code == true, include at least one minimal, correct code snippet relevant to the bullets.

Style:
- Short paragraphs, bullets where helpful, code fences for code.
- Avoid fluff/marketing. Be precise and implementation-oriented.
"""

    for attempt in range(4):
        try:
            md_section = llm.invoke(
                [
                    SystemMessage(content=prompt),
                    HumanMessage(
                        content=(
                            f"Blog Title: {plan.topic}\n"
                            f"Audience: {plan.audience}\n"
                            f"Tone: {plan.tone}\n"
                            f"Blog Kind: {plan.blog_type}\n"
                            f"Constraints: {plan.constraints}\n"
                            f"Topic: {topic}\n"
                            f"Mode: {mode}\n\n"
                            f"Section Title: {task.title}\n"
                            f"Goal: {task.goal}\n"
                            f"Target Words: {task.target_words}\n"
                            f"Tags: {task.tags}\n"
                            f"Require_search: {task.require_search}\n"
                            f"Require_code: {task.require_code}\n"
                            f"Require_citations: {task.require_citations}\n"
                            f"Bullets:{bullet_text}\n\n"
                            f"Evidence (Only use these URL's when citing):\n{evidence_text}\n"
                            "Return only the full section content in markdown."
                        )
                    ),
                ]
            ).content.strip()
            return {"sections": [(task.id, md_section)]}
        except Exception:
            if attempt == 3:
                raise
            time.sleep(15 * (attempt + 1))


def merge_content(state: BlogState) -> dict:
    topic = state["plan"].topic
    sorted_sections = [md for _, md in sorted(state['sections'], key = lambda x: x[0])]
    combine_sections = "\n\n".join(sorted_sections).strip()
    merged_md = f"# {topic}\n\n{combine_sections}\n"

    # The file is written once, by gen_and_place_img, after images are placed
    return {"merged_md": merged_md}


def decide_images(state: BlogState):
    DECIDE_IMAGES_SYSTEM = """You are an expert technical editor.
Decide if technical diagrams or illustrations are needed for this blog post.
Return ONLY valid JSON matching the GlobalImgPlan schema (do NOT repeat the blog text):
{
  "images": [
    {
      "insert_after": "## Exact Section Heading From The Blog",
      "pholder": "[[IMAGE_1]]",
      "filename": "image_1.png",
      "alt": "Clear alt text",
      "caption": "Short caption",
      "prompt": "Detailed prompt for a clean technical diagram",
      "size": "1536x1024",
      "quality": "medium"
    }
  ]
}

Rules:
- At most 3 images total.
- Only include images that materially clarify architecture, data flow, or comparisons.
- insert_after must be copied exactly from one of the provided section headings.
- If no images are needed, return {"images": []}.
"""

    system_msg = SystemMessage(content=DECIDE_IMAGES_SYSTEM)
    merged_md = state["merged_md"]
    headings = [line.strip() for line in merged_md.splitlines() if line.startswith("## ")]

    user_msg = HumanMessage(
        content=(
            f"Blog Kind: {state['plan'].blog_type}\n"
            f"Topic: {state['topic']}\n\n"
            "Section headings (use one of these exactly for insert_after):\n"
            + "\n".join(headings)
            + f"\n\nBlog Markdown:\n{merged_md}"
        )
    )

    try:
        img_llm = llm.with_structured_output(GlobalImgPlan, method="json_mode")
        img_plan = img_llm.invoke([system_msg, user_msg])

        pholder_md = merged_md
        specs: List[dict] = []
        for img in img_plan.images[:3]:
            heading = img.insert_after.strip()
            if heading not in headings:
                print(f"decide_images: skipping image, heading not found: {heading!r}")
                continue

            idx = len(specs) + 1
            placeholder = f"[[IMAGE_{idx}]]"
            # Put the placeholder directly under its section heading (first occurrence only)
            pholder_md = pholder_md.replace(heading, f"{heading}\n\n{placeholder}\n", 1)

            spec_dict = img.model_dump()
            spec_dict["pholder"] = placeholder
            spec_dict["filename"] = Path(spec_dict.get("filename") or "").name or f"image_{idx}.png"
            specs.append(spec_dict)

        return {
            "md_with_pholder": pholder_md,
            "image_specs": specs,
        }
    except Exception as e:
        print(f"decide_images fallback triggered: {e}")
        return {
            "md_with_pholder": merged_md,
            "image_specs": [],
        }


def gen_and_place_img(state: BlogState):
    plan = state["plan"]
    assert plan is not None

    md = state.get("md_with_pholder") or state["merged_md"]
    img_specs = state.get("image_specs", []) or []

    md_outpath = Path.cwd() / f"{slugify(plan.topic or state['topic'])}.md"

    if not img_specs:
        md_outpath.write_text(md, encoding="utf-8")
        return {"final": md}

    img_dir = Path.cwd() / "images"
    img_dir.mkdir(exist_ok=True)

    for spec in img_specs:
        placeholder = spec["pholder"]
        clean_name = Path(spec["filename"]).name
        outpath = img_dir / clean_name

        if not outpath.exists():
            try:
                img_bytes = gen_img_bytes(spec["prompt"])
                outpath.write_bytes(img_bytes)
            except Exception as e:
                prompt_block = (
                    f"> **[Image generation Failed]** {spec.get('caption', '')}\n>\n"
                    f"> **Alt:** {spec.get('alt', '')}\n>\n"
                    f"> **Prompt:** {spec.get('prompt', '')}\n>\n"
                    f"> **Error:** {e}\n"
                )
                md = md.replace(placeholder, prompt_block)
                continue

        caption = spec.get("caption", "")
        img_md = f"![{spec['alt']}](images/{clean_name})\n*{caption}*" if caption else f"![{spec['alt']}](images/{clean_name})"
        md = md.replace(placeholder, img_md)

    md_outpath.write_text(md, encoding="utf-8")
    return {"final": md}



subgraph = StateGraph(BlogState)
subgraph.add_node("merge_content", merge_content)
subgraph.add_node("decide_images", decide_images)
subgraph.add_node("gen_and_place_img", gen_and_place_img)

subgraph.add_edge(START, "merge_content")
subgraph.add_edge("merge_content", "decide_images")
subgraph.add_edge("decide_images", "gen_and_place_img")
subgraph.add_edge("gen_and_place_img", END)

sub_wf = subgraph.compile()


graph = StateGraph(BlogState)
graph.add_node("router_node", router_node)
graph.add_node("research_node", research_node)
graph.add_node("orchestrator_node", orchestrator_node)
graph.add_node("worker", worker)
graph.add_node("reducer", sub_wf)


graph.add_edge(START, "router_node")
graph.add_conditional_edges("router_node", route_next,{"Research_Node": "research_node", "Orchestrator_Node": "orchestrator_node"})
graph.add_edge("research_node", "orchestrator_node")
graph.add_conditional_edges("orchestrator_node", create_worker, ["worker"])
graph.add_edge("worker", "reducer")
graph.add_edge("reducer", END)

checkpoint = InMemorySaver()
wf = graph.compile(checkpointer=checkpoint)


if __name__ == "__main__":
    # Usage: python MainChatbot.py "Your blog topic"
    topic = " ".join(sys.argv[1:]).strip() or "Understanding Self Attention in Transformer Architecture"

    config = {"configurable": {"thread_id": slugify(topic)}}
    response = wf.invoke({"topic": topic}, config)

    if "final" in response:
        print(response["final"])
        print(f"\nSaved to: {Path.cwd() / (slugify(response['plan'].topic or topic) + '.md')}")
    else:
        print("Workflow did not reach reducer. Completed sections:", len(response.get("sections", [])))