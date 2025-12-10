from typing import Any, Callable, Dict, Optional, List
from enum import Enum
import uuid
import inspect

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


# ---------------------------------------------------------
# Tool Registry
# ---------------------------------------------------------

NodeFn = Callable[[Dict[str, Any]], Optional[str]]  # returns optional next-node override
TOOL_REGISTRY: Dict[str, NodeFn] = {}


def tool(name: str) -> Callable[[NodeFn], NodeFn]:
    """Decorator to register a Python function as a tool."""
    def decorator(fn: NodeFn) -> NodeFn:
        TOOL_REGISTRY[name] = fn
        return fn
    return decorator


async def run_node(fn: NodeFn, state: Dict[str, Any]) -> Optional[str]:
    """Run a node function that may be sync or async."""
    if inspect.iscoroutinefunction(fn):
        return await fn(state)
    return fn(state)


# ---------------------------------------------------------
# Graph + Engine Core
# ---------------------------------------------------------

class Graph:
    """
    Minimal workflow / graph:
    - nodes: mapping node_name -> tool_name (key in TOOL_REGISTRY)
    - edges: mapping node_name -> next_node_name (or None to stop)
    - start_node: name of first node
    """

    def __init__(
        self,
        graph_id: str,
        nodes: Dict[str, str],
        edges: Dict[str, Optional[str]],
        start_node: str,
    ) -> None:
        self.id = graph_id
        self.nodes = nodes
        self.edges = edges
        self.start_node = start_node


class RunStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class RunRecord:
    def __init__(
        self,
        run_id: str,
        graph_id: str,
        initial_state: Dict[str, Any],
    ) -> None:
        self.id = run_id
        self.graph_id = graph_id
        self.status: RunStatus = RunStatus.PENDING
        self.current_state: Dict[str, Any] = dict(initial_state)
        self.log: List[Dict[str, Any]] = []
        self.error: Optional[str] = None


# In-memory stores (for assignment this is enough)
GRAPHS: Dict[str, Graph] = {}
RUNS: Dict[str, RunRecord] = {}


# ---------------------------------------------------------
# Pydantic Models (API Schemas)
# ---------------------------------------------------------

class GraphCreateRequest(BaseModel):
    """
    Example body:

    {
      "nodes": {
        "split": "split_text",
        "summarize": "summarize_chunks",
        "merge": "merge_summaries",
        "refine": "refine_summary"
      },
      "edges": {
        "split": "summarize",
        "summarize": "merge",
        "merge": "refine",
        "refine": null
      },
      "start_node": "split"
    }
    """
    nodes: Dict[str, str]
    edges: Dict[str, Optional[str]]
    start_node: str


class GraphCreateResponse(BaseModel):
    graph_id: str


class ExecutionStep(BaseModel):
    node: str
    tool: str
    state_snapshot: Dict[str, Any] = Field(
        ..., description="State after the node finishes."
    )


class GraphRunRequest(BaseModel):
    graph_id: str
    initial_state: Dict[str, Any] = Field(
        default_factory=dict,
        description="Initial shared state for the workflow.",
    )


class GraphRunResponse(BaseModel):
    run_id: str
    final_state: Dict[str, Any]
    log: List[ExecutionStep]


class RunStateResponse(BaseModel):
    run_id: str
    graph_id: str
    status: RunStatus
    current_state: Dict[str, Any]
    log: List[ExecutionStep]
    error: Optional[str] = None


# ---------------------------------------------------------
# Engine Logic
# ---------------------------------------------------------

async def execute_graph(run: RunRecord, graph: Graph) -> None:
    """Run the workflow end-to-end on the given RunRecord."""
    run.status = RunStatus.RUNNING
    state = run.current_state
    current_node = graph.start_node

    while current_node is not None:
        if current_node not in graph.nodes:
            run.status = RunStatus.FAILED
            run.error = f"Node '{current_node}' not defined in graph"
            return

        tool_name = graph.nodes[current_node]
        if tool_name not in TOOL_REGISTRY:
            run.status = RunStatus.FAILED
            run.error = f"Tool '{tool_name}' not registered"
            return

        node_fn = TOOL_REGISTRY[tool_name]

        try:
            # Node can modify state in place and optionally return next-node override
            next_override = await run_node(node_fn, state)
        except Exception as exc:  # noqa: BLE001
            run.status = RunStatus.FAILED
            run.error = f"Error in node '{current_node}': {exc}"
            return

        # Log after each node
        run.log.append(
            {
                "node": current_node,
                "tool": tool_name,
                "state_snapshot": dict(state),
            }
        )

        # Decide next node:
        # 1) if node returns a string, use it (branching / looping)
        # 2) otherwise, follow graph.edges
        if isinstance(next_override, str):
            current_node = next_override
        else:
            current_node = graph.edges.get(current_node)

    run.current_state = state
    if run.status != RunStatus.FAILED:
        run.status = RunStatus.COMPLETED


# ---------------------------------------------------------
# Example Tools for Option B: Summarization + Refinement
# ---------------------------------------------------------

@tool("split_text")
def split_text(state: Dict[str, Any]) -> Optional[str]:
    """
    Node 1: Split text into chunks.
    Expects:
      - state["text"]: str
      - state["chunk_size"]: int (optional, default 500 chars)
    Produces:
      - state["chunks"]: List[str]
    """
    text = state.get("text", "")
    chunk_size = int(state.get("chunk_size", 500))

    if not isinstance(text, str):
        raise ValueError("state['text'] must be a string")

    chunks = [
        text[i : i + chunk_size] for i in range(0, len(text), chunk_size) if text[i : i + chunk_size].strip()
    ]
    state["chunks"] = chunks
    return None  # follow default edge


def _simple_chunk_summary(chunk: str, max_chars: int = 200) -> str:
    """Very small rule-based summarizer for a chunk."""
    # Normalize whitespace
    chunk = " ".join(chunk.split())
    if len(chunk) <= max_chars:
        return chunk
    # Cut at last space before max_chars
    short = chunk[:max_chars]
    if " " in short:
        short = short.rsplit(" ", 1)[0]
    return short + " ..."


@tool("summarize_chunks")
def summarize_chunks(state: Dict[str, Any]) -> Optional[str]:
    """
    Node 2: Generate summaries for each chunk.
    Expects:
      - state["chunks"]: List[str]
    Produces:
      - state["summaries"]: List[str]
    """
    chunks = state.get("chunks", [])
    if not isinstance(chunks, list):
        raise ValueError("state['chunks'] must be a list of strings")

    summaries = [_simple_chunk_summary(c) for c in chunks]
    state["summaries"] = summaries
    return None


@tool("merge_summaries")
def merge_summaries(state: Dict[str, Any]) -> Optional[str]:
    """
    Node 3: Merge chunk summaries into a single coarse summary.
    Expects:
      - state["summaries"]: List[str]
    Produces:
      - state["merged_summary"]: str
      - state["final_summary"]: str  (initialized same as merged)
    """
    summaries = state.get("summaries", [])
    if not isinstance(summaries, list):
        raise ValueError("state['summaries'] must be a list of strings")

    merged = " ".join(summaries)
    merged = " ".join(merged.split())  # normalize spaces
    state["merged_summary"] = merged
    state["final_summary"] = merged
    return None


@tool("refine_summary")
def refine_summary(state: Dict[str, Any]) -> Optional[str]:
    """
    Node 4: Refine final summary.
    Expects:
      - state["final_summary"]: str
      - state["target_length"]: int  (maximum allowed length in characters)
    Logic:
      - Clean whitespace.
      - Gradually shrink the summary (by ~20%) if too long.
      - Loop (by returning 'refine_summary') until summary length <= target_length.
    """
    summary = state.get("final_summary", "")
    if not isinstance(summary, str):
        raise ValueError("state['final_summary'] must be a string")

    max_len = int(state.get("target_length", 500))
    # Normalize whitespace
    summary = " ".join(summary.split())

    if len(summary) <= max_len:
        state["final_summary"] = summary
        # Length under limit -> stop (no override, follow edge which is None)
        return None

    # Gradual shrink: take 80% of current length, cut at word boundary
    new_len = max(int(len(summary) * 0.8), max_len)
    trimmed = summary[:new_len]
    if " " in trimmed:
        trimmed = trimmed.rsplit(" ", 1)[0]

    state["final_summary"] = trimmed

    # If still too long, loop back to this same node
    if len(trimmed) > max_len:
        return "refine_summary"  # loop
    return None  # now under limit; follow edge (None) and end


# ---------------------------------------------------------
# FastAPI Application
# ---------------------------------------------------------

app = FastAPI(title="Minimal Agent Workflow Engine")


@app.post("/graph/create", response_model=GraphCreateResponse)
def create_graph(req: GraphCreateRequest) -> GraphCreateResponse:
    # Basic validation
    if req.start_node not in req.nodes:
        raise HTTPException(status_code=400, detail="start_node must be a key in 'nodes'")

    # Ensure all tools are registered
    for node_name, tool_name in req.nodes.items():
        if tool_name not in TOOL_REGISTRY:
            raise HTTPException(
                status_code=400,
                detail=f"Tool '{tool_name}' for node '{node_name}' is not registered",
            )

    graph_id = str(uuid.uuid4())
    GRAPHS[graph_id] = Graph(
        graph_id=graph_id,
        nodes=req.nodes,
        edges=req.edges,
        start_node=req.start_node,
    )
    return GraphCreateResponse(graph_id=graph_id)


@app.post("/graph/run", response_model=GraphRunResponse)
async def run_graph(req: GraphRunRequest) -> GraphRunResponse:
    graph = GRAPHS.get(req.graph_id)
    if graph is None:
        raise HTTPException(status_code=404, detail="Graph not found")

    run_id = str(uuid.uuid4())
    run = RunRecord(run_id=run_id, graph_id=req.graph_id, initial_state=req.initial_state)
    RUNS[run_id] = run

    await execute_graph(run, graph)

    if run.status == RunStatus.FAILED:
        raise HTTPException(status_code=500, detail=run.error or "Graph execution failed")

    steps = [
        ExecutionStep(
            node=step["node"],
            tool=step["tool"],
            state_snapshot=step["state_snapshot"],
        )
        for step in run.log
    ]
    return GraphRunResponse(
        run_id=run.id,
        final_state=run.current_state,
        log=steps,
    )


@app.get("/graph/state/{run_id}", response_model=RunStateResponse)
def get_run_state(run_id: str) -> RunStateResponse:
    run = RUNS.get(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Run not found")

    steps = [
        ExecutionStep(
            node=step["node"],
            tool=step["tool"],
            state_snapshot=step["state_snapshot"],
        )
        for step in run.log
    ]
    return RunStateResponse(
        run_id=run.id,
        graph_id=run.graph_id,
        status=run.status,
        current_state=run.current_state,
        log=steps,
        error=run.error,
    )


# ---------------------------------------------------------
# Helper: Predefined Option B Graph (for quick testing)
# ---------------------------------------------------------

def create_option_b_graph() -> str:
    """
    Optional helper to create the Summarization + Refinement graph in-memory
    without calling /graph/create manually.
    """
    graph_id = str(uuid.uuid4())
    nodes = {
        "split": "split_text",
        "summarize": "summarize_chunks",
        "merge": "merge_summaries",
        "refine": "refine_summary",
    }
    edges = {
        "split": "summarize",
        "summarize": "merge",
        "merge": "refine",
        "refine": None,  # stop when refine is done
    }
    GRAPHS[graph_id] = Graph(
        graph_id=graph_id,
        nodes=nodes,
        edges=edges,
        start_node="split",
    )
    return graph_id


@app.on_event("startup")
def on_startup() -> None:
    # You can auto-create the Option B workflow on startup for convenience.
    graph_id = create_option_b_graph()
    print(f"Option B (Summarization + Refinement) graph created with id={graph_id}")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
