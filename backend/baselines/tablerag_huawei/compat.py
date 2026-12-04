"""Adapter that lets the Huawei TableRAG code (github.com/yxh-y/TableRAG, commit f8d798f) run on our setup.

The repository states no licence, so its source is NOT vendored and no file of it is edited: point TABLERAG_HW_SRC
at the cloned folder; this module patches functions at run time. Every difference from the released code is listed
here so it can be reported in the thesis.

Bugs in the released code (it cannot answer a single sub-query without these):
 B1. main.py calls get_excel_rag_response_plain(tables, query, self.repo_id): the function takes two arguments and
     self.repo_id is never set (TypeError on the first sub-query). The replacement accepts and ignores the third.
 B2. main.py reads the schema from `get_excel_rag_response['nl2sql_prompt']` (the function, not the response) and its
     except branch unpacks one string into three names, so it raises as well. That name is bound to the last response.
 B3. sql_tool's retry loop never ends when the SQL service fails. A failed SQL step now returns the failure text the
     code's own except branch intended, and the method goes on with the text evidence.
Hardware (one GPU at most; the released code names cuda:1 and cuda:4):
 H1. both models go on the first GPU when there is one and on the CPU otherwise, in fp32; the two faiss GPU objects
     that are created but never used are stubbed (the index itself is already a CPU IndexFlatIP in the released
     code). TABLERAG_HW_REQUIRE_GPU=1 stops the run when no GPU is found.
 H2. Documents are embedded 16 chunks at a time instead of 512 (memory); same model, same vectors.
Model:
 M1. All LLM calls (agent, combine step, NL2SQL) use gpt-5.4-mini through the OpenAI client with reasoning effort
     "medium" (gpt-5.4-mini does not reason unless it is asked to). gpt-5 reasoning models reject temperature (the
     code sends 0.1 and 0.01), so none is sent. Every call goes into the usage ledger.
 M2. The NL2SQL step is called in-process instead of through the Flask service (which listens on 0.0.0.0 with the
     debugger on and has a 30 s model timeout). Prompt, SQL extraction and execution are the released functions.
 M3. The agent's calls carry a tool, and gpt-5.4 models refuse a tool together with a reasoning effort on the chat
     completions endpoint the code uses. These calls go to the Responses endpoint instead; the messages, the tool
     definition and the order of the turns are the same, and the model's own reasoning items are sent back with its
     tool calls, as that endpoint expects. The other two kinds of call stay on chat completions.
Our data:
 D1. excel_to_markdown takes the table name from the last "/" of the path; Windows paths are given with "/".
 D2. A filing can have fewer chunks than the 30 the code recalls; the recall size is capped at the chunk count.
 D3. Single-file: the retriever of a question holds only that question's filing.
 D4. A retrieved passage whose name has no table (a text-only page) makes the NL2SQL step fail (see B3).
Environment: Python 3.13, so torch / faiss are newer than requirements.txt (which pins torch 2.2.2): torch 2.15 on the
CPU laptop, torch 2.14.1 (CUDA 12.6) on the GTX 1080 machine. That machine runs Windows, where MySQL 8.0.24 (the
version of the Docker image) compares table names without case; ingestion lower-cases all table and column names.
"""
import importlib
import importlib.util
import json
import os
import sys
import threading
from types import SimpleNamespace

MODEL = os.environ.get("OPENAI_MODEL", "gpt-5.4-mini")
EFFORT = os.environ.get("TABLERAG_REASONING_EFFORT", "medium")
EMBED_BATCH = 16
SQL_FAILED = "ExcelRAG execute fails, key does not exists."
_local = threading.local()


def src_dir():
    src = os.environ.get("TABLERAG_HW_SRC", "")
    if not os.path.isdir(os.path.join(src, "online_inference")):
        raise FileNotFoundError("set TABLERAG_HW_SRC to the cloned yxh-y/TableRAG folder")
    return os.path.abspath(src)


def counters():
    """Per-question tallies, reset by the runner."""
    if not hasattr(_local, "tally"):
        reset_counters()
    return _local.tally


def reset_counters(question_id=None):
    """Start a question. Its id is added to the caller of every ledger line, so the ledger splits by question set."""
    _local.question = question_id
    _local.tally = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0, "sql_ok": 0, "sql_failed": 0, "sql": []}
    _local.last_sql = {"nl2sql_prompt": ""}


class ToolReply:
    """M3: a Responses reply with the fields of a chat completion message that main.py reads. `items` is what the model
    returned (reasoning and tool calls), to be sent back unchanged."""

    def __init__(self, response):
        items = [i.model_dump(exclude_none=True) if hasattr(i, "model_dump") else dict(i) for i in response.output]
        self.items = items
        self.content = "".join(c.get("text", "") for i in items if i["type"] == "message" for c in i["content"])
        self.tool_calls = [SimpleNamespace(id=i["call_id"], function=SimpleNamespace(name=i["name"], arguments=i["arguments"]))
                           for i in items if i["type"] == "function_call"] or None

    def model_dump(self, **ignored):
        calls = [{"id": c.id, "name": c.function.name, "arguments": c.function.arguments} for c in self.tool_calls or []]
        return {"role": "assistant", "content": self.content, "tool_calls": calls}


def responses_input(messages):
    """The chat messages main.py keeps, as Responses input items."""
    items = []
    for m in messages:
        if isinstance(m, ToolReply):
            items += m.items
        elif m["role"] == "tool":
            items.append({"type": "function_call_output", "call_id": m["tool_call_id"], "output": m["content"]})
        else:
            items.append({"role": m["role"], "content": m["content"]})
    return items


def _tool_call(client, messages, tools):
    response = client.responses.create(
        model=MODEL, input=responses_input(messages), tools=[{"type": "function", **t["function"]} for t in tools],
        reasoning={"effort": EFFORT}, include=["reasoning.encrypted_content"], store=False)
    u = getattr(response, "usage", None)
    usage = u and SimpleNamespace(prompt_tokens=u.input_tokens, completion_tokens=u.output_tokens, total_tokens=u.total_tokens,
                                  completion_tokens_details=getattr(u, "output_tokens_details", None))
    return ToolReply(response), usage


def chat(messages, tools=None, caller="tablerag_huawei", client=None):
    """M1/M3: one model call; returns the message object, as the released get_chat_result does."""
    from app.agent import usage_tracker
    if client is None:
        from openai import OpenAI
        client = OpenAI(max_retries=5, timeout=600)
    if tools:
        message, usage = _tool_call(client, messages, tools)
    else:
        response = client.chat.completions.create(model=MODEL, messages=messages, reasoning_effort=EFFORT)
        message, usage = response.choices[0].message, getattr(response, "usage", None)
    question = getattr(_local, "question", None)
    usage_tracker.record_usage(MODEL, f"{caller}:{question}" if question else caller, usage, len(json.dumps(messages, default=str)))
    tally = counters()
    tally["calls"] += 1
    tally["input_tokens"] += getattr(usage, "prompt_tokens", 0) or 0
    tally["output_tokens"] += getattr(usage, "completion_tokens", 0) or 0
    tally["reasoning_tokens"] += getattr(getattr(usage, "completion_tokens_details", None), "reasoning_tokens", 0) or 0
    return message


def sql_step(process, table_name_list, query):
    """B1/B3/M2: the released NL2SQL + execution function, with the intended fallback when it fails."""
    tally = counters()
    try:
        result = process(table_name_list, query)
        failed = str(result.get("sql_execution_result", "")).startswith("SQL execution failed")
    except Exception as e:                                   # no schema for the retrieved name, or no model reply
        result = {"sql_str": SQL_FAILED, "sql_execution_result": SQL_FAILED, "nl2sql_prompt": "", "error": repr(e)}
        failed = True
    tally["sql_failed" if failed else "sql_ok"] += 1
    tally["sql"].append({"tables": list(table_name_list), "query": query, "sql": result.get("sql_str"),
                         "result": str(result.get("sql_execution_result"))[:1000], "error": result.get("error")})
    _local.last_sql = result
    return result


class _LastSqlResponse:
    """B2: what main.py indexes as `get_excel_rag_response['nl2sql_prompt']`."""

    def __getitem__(self, key):
        return getattr(_local, "last_sql", {}).get(key, "")


def _load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_offline(db_config, schema_dir):
    """The ingestion and NL2SQL modules (offline_data_ingestion_and_query_interface/src), configured for our MySQL.

    Their folder and online_inference/ both have a `prompt` module, so each is imported while the other's is absent.
    common_utils reads ../config/database_config.json relative to the working directory, so a stand-in is installed."""
    off = os.path.join(src_dir(), "offline_data_ingestion_and_query_interface", "src")
    if off not in sys.path:
        sys.path.append(off)
    saved_prompt = sys.modules.pop("prompt", None)
    _load_file("prompt", os.path.join(off, "prompt.py"))
    helper_mod = importlib.import_module("sql_alchemy_helper")
    import types
    common = types.ModuleType("common_utils")
    common.sql_alchemy_helper = helper_mod.SQL_Alchemy_Helper(db_config)
    common.SCHEMA_DIR = schema_dir
    source = open(os.path.join(off, "common_utils.py"), encoding="utf-8").read()
    start = source.index("def transfer_name")                 # their function, without the module-level config load
    namespace = {"re": __import__("re"), "hashlib": __import__("hashlib")}
    exec(compile(source[start:], "common_utils.transfer_name", "exec"), namespace)
    common.transfer_name = namespace["transfer_name"]
    sys.modules["common_utils"] = common
    handle = importlib.import_module("handle_requests")
    service = importlib.import_module("service")
    ingest = importlib.import_module("data_persistent")

    def get_llm_response(system_prompt, user_prompt, model=None):
        messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
        return chat(messages, caller="tablerag_huawei_nl2sql").content

    handle.get_llm_response = service.get_llm_response = get_llm_response
    sys.modules.pop("prompt", None)
    if saved_prompt is not None:
        sys.modules["prompt"] = saved_prompt
    return service, ingest, common


def pick_device(torch):
    """H1: the first GPU, or the CPU when there is none (unless a GPU is required)."""
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    if os.environ.get("TABLERAG_HW_REQUIRE_GPU") == "1":
        raise RuntimeError("TABLERAG_HW_REQUIRE_GPU=1 but torch finds no GPU")
    return torch.device("cpu")


def load_online(service, models_dir, work_dir):
    """main.py, the retriever and the model wrappers, patched. `work_dir` receives the code's relative log files."""
    online = os.path.join(src_dir(), "online_inference")
    if online not in sys.path:
        sys.path.insert(0, online)
    os.makedirs(os.path.join(work_dir, "logs"), exist_ok=True)
    os.chdir(work_dir)
    import faiss
    if not hasattr(faiss, "StandardGpuResources"):            # H1
        faiss.StandardGpuResources = lambda *a, **k: None
        faiss.GpuClonerOptions = lambda *a, **k: None
    import numpy as np
    import torch
    from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer
    tool_utils = importlib.import_module("utils.tool_utils")
    cache = {}
    gpu_or_cpu = pick_device(torch)
    print(f"TableRAG models run on: {torch.cuda.get_device_name(0) if gpu_or_cpu.type == 'cuda' else 'CPU'}", flush=True)

    def embedder_init(self, model_path, device_id=1):         # H1; one copy of each model per process
        if model_path not in cache:
            cache[model_path] = (AutoTokenizer.from_pretrained(model_path, use_fast=True),
                                 AutoModel.from_pretrained(model_path).eval().to(gpu_or_cpu))
        self.model_path, self.device = model_path, gpu_or_cpu
        self.tokenizer, self.model = cache[model_path]

    def reranker_init(self, model_name_or_path=None, use_fp16=False, inference_mode="huggingface", cache_dir=None, device=4):
        if model_name_or_path not in cache:
            cache[model_name_or_path] = (AutoTokenizer.from_pretrained(model_name_or_path),
                                         AutoModelForSequenceClassification.from_pretrained(model_name_or_path).eval().to(gpu_or_cpu))
        self.interence_mode, self.device, self.num_gpus = inference_mode, gpu_or_cpu, 1
        self.tokenizer, self.model = cache[model_name_or_path]

    tool_utils.Embedder.__init__ = embedder_init
    tool_utils.Reranker.__init__ = reranker_init
    original_excel_to_markdown = tool_utils.excel_to_markdown

    def excel_to_markdown(path):                              # D1
        return original_excel_to_markdown(str(path).replace("\\", "/"))

    retriever = importlib.import_module("tools.retriever")
    retriever.excel_to_markdown = excel_to_markdown
    original_embed_doc = retriever.SemanticRetriever.embed_doc

    def embed_doc(self, chunks, batch_size=512, save_path=None):      # H2 (a query string keeps the released path)
        if isinstance(chunks, str):
            return original_embed_doc(self, chunks, batch_size, save_path)
        vectors = []
        for i in range(0, len(chunks), EMBED_BATCH):
            vectors.append(np.atleast_2d(self.embedding_model.encode(chunks[i:i + EMBED_BATCH])))
            if len(chunks) > 500 and i // EMBED_BATCH % 25 == 0:
                print(f"    embedded {i}/{len(chunks)}", flush=True)
        vectors = np.vstack(vectors)
        if save_path:
            self.save_embeddings(vectors, chunks, save_path)
        return vectors

    def recall(self, query, topn):                            # D2
        query_emb = self.embed_doc(query)
        with self.index_lock:
            _, ids = self.index_IP.search(query_emb, min(topn, self.index_IP.ntotal))
        return [self.chunk_index[i] for i in ids[0]], [self.chunk_file_index[i] for i in ids[0]]

    retriever.SemanticRetriever.embed_doc = embed_doc
    retriever.SemanticRetriever.recall = recall
    main = importlib.import_module("main")
    main.get_chat_result = lambda messages, tools=None, tool_choice=None, llm_config=None: chat(messages, tools=tools)   # M1
    main.get_excel_rag_response_plain = (lambda table_name_list, query, *ignored:                                      # B1
                                         sql_step(service.process_tablerag_request, table_name_list, query))
    main.get_excel_rag_response = _LastSqlResponse()          # B2
    main.config_mapping["openai"] = {"model": MODEL}
    return main, retriever
