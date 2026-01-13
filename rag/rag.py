import torch
import torch.nn.functional as F
import faiss
from transformers import (
    AutoTokenizer,
    AutoModel,
    AutoModelForCausalLM
)
from torch import Tensor

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16

# =========================
# 1. Embedding 工具
# =========================

def last_token_pool(hidden_states: Tensor, attention_mask: Tensor) -> Tensor:
    left_padding = (attention_mask[:, -1].sum() == attention_mask.shape[0])
    if left_padding:
        return hidden_states[:, -1]
    seq_lens = attention_mask.sum(dim=1) - 1
    batch = hidden_states.size(0)
    return hidden_states[
        torch.arange(batch, device=hidden_states.device),
        seq_lens
    ]


class Qwen3Embedding:
    def __init__(self, model_name="Qwen/Qwen3-Embedding-8B"):
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, padding_side="left"
        )
        self.model = AutoModel.from_pretrained(
            model_name, torch_dtype=DTYPE, device_map="auto"
        ).eval()

        self.eod_id = self.tokenizer.convert_tokens_to_ids("<|endoftext|>")

    @torch.no_grad()
    def encode(self, texts, max_length=8192):
        batch = self.tokenizer(
            texts,
            truncation=True,
            padding=False,
            max_length=max_length - 2
        )

        for ids, mask in zip(batch["input_ids"], batch["attention_mask"]):
            ids.append(self.eod_id)
            mask.append(1)

        batch = self.tokenizer.pad(batch, return_tensors="pt").to(next(self.model.parameters()).device)

        outputs = self.model(**batch)

        attention_mask = batch["attention_mask"].to(
            outputs.last_hidden_state.device
        )

        emb = last_token_pool(
            outputs.last_hidden_state,
            attention_mask
        )

        emb = F.normalize(emb, p=2, dim=1)
        return emb


def build_query(task, query):
    return f"Instruct: {task}\nQuery: {query}"


# =========================
# 2. 向量库（FAISS）
# =========================

class VectorStore:
    def __init__(self, dim):
        self.index = faiss.IndexFlatIP(dim)
        self.texts = []

    def add(self, embeddings, texts):
        self.index.add(embeddings.float().cpu().numpy())
        self.texts.extend(texts)

    def search(self, query_emb, top_k=10):
        scores, idxs = self.index.search(query_emb.float().cpu().numpy(), top_k)
        return [(self.texts[i], scores[0][j]) for j, i in enumerate(idxs[0])]


# =========================
# 3. Reranker（官方 yes/no）
# =========================

class Qwen3Reranker:
    def __init__(self, model_name="Qwen/Qwen3-Reranker-8B"):
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, padding_side="left"
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=DTYPE, device_map="auto"
        ).eval()

        self.token_yes = self.tokenizer.convert_tokens_to_ids("yes")
        self.token_no = self.tokenizer.convert_tokens_to_ids("no")

        self.prefix = (
            "<|im_start|>system\n"
            "Judge whether the Document meets the requirements based on the Query "
            "and the Instruct provided. Note that the answer can only be \"yes\" or \"no\"."
            "<|im_end|>\n<|im_start|>user\n"
        )
        self.suffix = (
            "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )

        self.prefix_tokens = self.tokenizer.encode(
            self.prefix, add_special_tokens=False
        )
        self.suffix_tokens = self.tokenizer.encode(
            self.suffix, add_special_tokens=False
        )

    def _format(self, task, query, doc):
        return (
            f"<Instruct>: {task}\n"
            f"<Query>: {query}\n"
            f"<Document>: {doc}"
        )

    @torch.no_grad()
    def rerank(self, task, query, docs, max_length=8192):
        pairs = [self._format(task, query, d) for d in docs]

        inputs = self.tokenizer(
            pairs,
            truncation="longest_first",
            padding=False,
            max_length=max_length - len(self.prefix_tokens) - len(self.suffix_tokens),
            return_attention_mask=False,
        )

        for i, ids in enumerate(inputs["input_ids"]):
            inputs["input_ids"][i] = (
                self.prefix_tokens + ids + self.suffix_tokens
            )

        inputs = self.tokenizer.pad(
            inputs, return_tensors="pt", max_length=max_length
        ).to(next(self.model.parameters()).device)

        logits = self.model(**inputs).logits[:, -1, :]
        yes = logits[:, self.token_yes]
        no = logits[:, self.token_no]

        probs = torch.softmax(torch.stack([no, yes], dim=1), dim=1)
        return probs[:, 1].cpu().tolist()


# =========================
# 4. 推理模型（Qwen3-8B）
# =========================

class Qwen3LLM:
    def __init__(self, model_name="Qwen/Qwen3-8B"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=DTYPE, device_map="auto"
        )

    @torch.no_grad()
    def generate(self, messages, max_new_tokens=512):
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True # Switches between thinking and non-thinking modes. Default is True.
        )
        model_inputs = self.tokenizer([text], return_tensors="pt").to(next(self.model.parameters()).device)
        # conduct text completion
        generated_ids = self.model.generate(
            **model_inputs,
            max_new_tokens=32768
        )
        output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist() 

        # parsing thinking content
        try:
            # rindex finding 151668 (</think>)
            index = len(output_ids) - output_ids[::-1].index(151668)
        except ValueError:
            index = 0

        thinking_content = self.tokenizer.decode(output_ids[:index], skip_special_tokens=True).strip("\n")
        content = self.tokenizer.decode(output_ids[index:], skip_special_tokens=True).strip("\n")

        print("thinking content:", thinking_content)
        print("content:", content)

        return content


# =========================
# 5. Demo：完整 RAG 跑一次
# =========================

if __name__ == "__main__":
    # ---- 准备知识库 ----
    embedding_path = "/data02/models/Qwen3-Embedding-0.6B"
    reranker_path = "/data02/models/Qwen3-Reranker-0.6B"
    model_path = "/data00/models/Qwen3-8B"
    docs = [
        "北京是中国的首都。",
        "上海是中国的经济中心。",
        "引力是物体之间的相互吸引力。",
        "坤哥练习时长两年半"
    ]

    embedder = Qwen3Embedding(embedding_path)
    chunks = docs  # demo 简化，不切 chunk
    doc_embs = embedder.encode(chunks)

    store = VectorStore(dim=doc_embs.shape[1])
    store.add(doc_embs, chunks)

    # ---- 用户问题 ----
    task = "Given a question, retrieve relevant passages that answer the query"
    query = "蔡徐坤练习时长多久？"

    query_text = build_query(task, query)
    query_emb = embedder.encode([query_text])

    # ---- 向量召回 ----
    candidates = store.search(query_emb, top_k=5)
    cand_docs = [c[0] for c in candidates]

    # ---- rerank ----
    reranker = Qwen3Reranker(reranker_path)
    scores = reranker.rerank(task, query, cand_docs)

    ranked = sorted(
        zip(cand_docs, scores),
        key=lambda x: x[1],
        reverse=True
    )[:2]

    # ---- 构造 prompt ----
    context = "\n".join([f"- {d}" for d, _ in ranked])


    prompt = f"""
        你必须仅根据以下资料回答问题，如果资料中没有答案，请回答“不知道”。

        资料：
        {context}

        问题：{query}
        """
    messages = [
        {"role": "user", "content": prompt}
    ]
    
    # breakpoint()
    # ---- 推理 ----
    llm = Qwen3LLM(model_path)
    answer = llm.generate(messages)

    print("==== Answer ====")
    print(answer)
