"""Adapter that lets T-RAG (github.com/jiaruzouu/T-RAG, commit a156dc3, MIT; arXiv 2504.01346) run on our questions.

The third-party source is NOT vendored and no file of it is edited: point TRAG_SRC at the cloned folder. Its scripts are
command-line programs around the functions of the method; this module imports those functions and calls them in the order
of the scripts. Every difference from the released code is listed here so it can be reported in the thesis.

The method: the tables of a corpus are clustered three ways (structure, TF-IDF, meaning), the question picks the cluster
whose typical tables it is closest to in each of the three, the union of these clusters becomes a graph, personalized
PageRank keeps the best tables, and one prompt with those tables and the question asks the model for its reasoning and answer.
Settings are the released run scripts': clustering with Contriever, K = 3 clusters, 50 typical tables per cluster; graph
with E5-large-v2 on caption + headers, threshold 0.3, alpha 0.85, one round, top 50 tables. (The paper's K = 10 and k = 100
are for corpora of 5,000 to 34,000 tables; ours have about 50.)

Retrieval:
 R1. The released clustering script looks at each test question's gold table: when the predicted cluster holds it, only
     that cluster is kept, otherwise the predictions of all three features are united. A real question has no gold table,
     so the second path (the paper's equation 6) is used for every question.
 R2. The released data give every table an example query taken from the benchmark's own questions, and the clustering runs
     a second time over those. Our tables have none, so only the pass over the table schemas is made.
 R3. K and the number of kept tables are capped at the number of tables of the filing. A filing without tables (two 8-Ks)
     gives an empty table set; the question is asked all the same.
Model:
 M1. gpt-5.4-mini with reasoning effort "medium" instead of GPT-4o (gpt-5.4-mini does not reason unless it is asked to).
     gpt-5 reasoning models reject temperature (0.1) and top_p (0.95), and max_tokens = 2048 would also count the
     reasoning, so none of these is sent. Every call goes into the usage ledger.
 M2. The prompt is the released GPT prompt. Its two slots per data set (instruction, answer examples) have no entry for
     our questions; `INSTRUCTION` and `EXAMPLES` below fill them. The prompt allows the model's own knowledge when the
     tables do not hold the answer; this is the released wording and is kept.
 M3. The paper puts the scores between tables into the prompt; the released code does not, and nothing is added.
 M4. The answer is read with the released pattern <answer>...</answer>, also when it has several lines.
Environment:
 E1. vllm and anthropic are imported by call_llm.py but not needed here; they are stubbed. Both encoders are read from a
     local folder (TRAG_MODELS). Contriever encodes 16 texts at a time instead of all at once (memory), and
     a text it has already encoded is not encoded again (the script does so up to four times per table).
"""
import importlib.util
import os
import re
import sys
import types

MODEL = os.environ.get("OPENAI_MODEL", "gpt-5.4-mini")
EFFORT = os.environ.get("TRAG_REASONING_EFFORT", "medium")
N_CLUSTERS, TYPICAL, TOP_K, THRESHOLD, ALPHA = 3, 50, 50, 0.3, 0.85
BATCH = 16
TASK = "fin"
INSTRUCTION = ("Utilize the most relevant retrieved tables to answer the question. Work through the problem step by step, and "
               "then return the final answer in the unit, rounding and form the question asks for. If the question asks for a "
               "judgement or an explanation, the final answer includes the reason in one to three sentences. \n")
EXAMPLES = '''
- Example 1:
# Final Answer: <answer>12.5%</answer>
- Example 2:
# Final Answer: <answer>No. The ratio fell from 1.4 to 1.1 because short-term debt grew faster than cash.</answer>
'''


def src_dir():
    src = os.environ.get("TRAG_SRC", "")
    if not os.path.isdir(os.path.join(src, "src", "table2graph")):
        raise FileNotFoundError("set TRAG_SRC to the cloned jiaruzouu/T-RAG folder")
    return os.path.abspath(src)


def _load(name, *path):
    spec = importlib.util.spec_from_file_location(name, os.path.join(src_dir(), "src", *path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_retriever():
    """The released clustering and graph modules with both encoders; returns an object for `retrieve`."""
    import numpy as np
    import torch
    import transformers
    from sentence_transformers import SentenceTransformer
    models = os.environ["TRAG_MODELS"]
    local = {"facebook/contriever": os.path.join(models, "contriever")}
    saved = {}
    for cls in (transformers.AutoTokenizer, transformers.AutoModel):              # E1
        saved[cls] = original = cls.from_pretrained
        cls.from_pretrained = (lambda f: lambda name, *a, **k: f(local.get(name, name), *a, **k))(original)
    try:
        cluster = _load("trag_cluster", "table2graph", "cluster", "table_cluster_contriever.py")
    finally:
        for cls, original in saved.items():
            cls.from_pretrained = original
    encode_all, vectors = cluster.model.encode, {}

    def encode(texts):
        new = sorted(dict.fromkeys(t for t in texts if t not in vectors), key=len)
        for i in range(0, len(new), BATCH):
            vectors.update(zip(new[i:i + BATCH], encode_all(new[i:i + BATCH])))
        return np.stack([vectors[t] for t in texts])

    cluster.model.encode = encode
    graph = _load("trag_graph", "table2graph", "subgraph_retrieve", "subgraph_retrieve_sentencetransformer.py")
    encoder = SentenceTransformer(os.path.join(models, "e5-large-v2"), device=str(graph.device))
    return types.SimpleNamespace(cluster=cluster, graph=graph, encoder=encoder, torch=torch)


def index_filing(r, tables):
    """Everything that does not depend on the question: clusters, typical tables, table vectors."""
    sentences = [f"Caption: {t['caption']}; Headers: {t['table']['header']};" for t in tables]           # data_process.py
    _, _, members, typical = r.cluster.process_dataset(sentences, min(N_CLUSTERS, len(tables)), TYPICAL)
    texts = [f"Table Caption: {t['caption']}. Table Headers: {t['table']['header']}" for t in tables]    # --schema_only
    with r.torch.no_grad():
        vectors = {t["table_idx"]: {"table_embedding": r.encoder.encode(x, convert_to_tensor=True, device=r.graph.device)}
                   for t, x in zip(tables, texts)}
    return types.SimpleNamespace(members=members, typical=typical, vectors=vectors)


def rank(r, encodings, question):
    similarity, normed, ids = r.graph.build_similarity_matrix(encodings, similarity_threshold=THRESHOLD)
    start = r.graph.compute_personalization_vector(question, r.encoder, normed)
    scores = r.graph.run_pagerank_gpu(r.graph.build_transition_matrix(similarity), start, alpha=ALPHA, max_iter=50, tol=1e-6)
    return sorted(zip(ids, scores.cpu().tolist()), key=lambda x: x[1], reverse=True)


def retrieve(r, index, question, top_k=TOP_K):
    """(tables after clustering, [(table_idx, score), ...] best first)."""
    best = r.cluster.find_best_cluster(question, index.typical)
    kept = sorted({i for metric, c in best.items() for i in index.members[metric][c]})                   # R1
    with r.torch.no_grad():
        ranked = rank(r, {i: index.vectors[i] for i in kept}, question)[:top_k]
        return kept, rank(r, {i: index.vectors[i] for i, _ in ranked}, question)      # the script ranks the kept tables again


def load_prompt():
    """The released prompt builder with our task registered (M2)."""
    sys.modules.setdefault("vllm", types.SimpleNamespace(LLM=None, SamplingParams=None))                 # E1
    sys.modules.setdefault("anthropic", types.ModuleType("anthropic"))
    call = _load("trag_call_llm", "downstream_inference", "call_llm.py")
    instruction, examples = call.get_instruction, call.get_few_shot_prompt
    call.get_instruction = lambda task: INSTRUCTION if task == TASK else instruction(task)
    call.get_few_shot_prompt = lambda task: EXAMPLES if task == TASK else examples(task)
    return lambda question, tables: call.construct_prompt_gpt({"query": question, "retrieved_tables": tables}, TASK)


def read_answer(text):
    match = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL)                                        # M4
    return match.group(1).strip() if match else ""


def ask(client, prompt):
    from app.agent import usage_tracker
    response = client.chat.completions.create(model=MODEL, messages=[{"role": "user", "content": prompt.strip()}],
                                              reasoning_effort=EFFORT)
    usage = getattr(response, "usage", None)
    usage_tracker.record_usage(MODEL, "trag", usage, len(prompt))
    details = getattr(usage, "completion_tokens_details", None)
    return (response.choices[0].message.content or ""), {
        "input_tokens": getattr(usage, "prompt_tokens", 0) or 0, "output_tokens": getattr(usage, "completion_tokens", 0) or 0,
        "reasoning_tokens": getattr(details, "reasoning_tokens", 0) or 0}
