#!/usr/bin/env python3
"""
RAG 引擎 — 混合检索 + 精排 + 索引持久化
================================
bge-m3 dense 向量检索 → Top20
jieba + BM25 sparse 关键词检索 → Top20
RRF 融合排序 → 合并去重
bge-reranker-v2-m3 精排 → Top5

索引持久化：构建后保存到磁盘，重启时秒级加载，无需全量重建。
"""

import os, glob, json, re, time, pickle, hashlib
import numpy as np
import faiss
import jieba
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder

CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".cache")


class RAGEngine:
    def __init__(self, datasets_dir, progress_callback=None):
        self.datasets_dir = datasets_dir
        self.progress_callback = progress_callback or (lambda msg: None)
        self.dense_model = None
        self.reranker = None
        self.dense_index = None
        self.bm25 = None
        self.bm25_tokenized = None
        self.all_chunks = []
        self.texts = []
        self.sources = []
        self.dim = 0
        self._initialized = False

    def _log(self, msg):
        self.progress_callback(msg)

    # ============================================================
    # 文件指纹 — 用于判断索引是否过期
    # ============================================================
    def _compute_file_manifest(self):
        """计算当前 datasets-lib 中所有文件的指纹（文件名+大小+修改时间）"""
        supported = (".txt", ".md", ".csv", ".markdown")
        files = sorted(glob.glob(os.path.join(self.datasets_dir, "*")))
        files = [f for f in files if f.lower().endswith(supported)]
        manifest = {}
        for fpath in files:
            fname = os.path.basename(fpath)
            stat = os.stat(fpath)
            manifest[fname] = f"{stat.st_size}_{int(stat.st_mtime)}"
        return manifest

    def _cache_valid(self):
        """检查磁盘上的缓存是否与当前文件匹配"""
        manifest_path = os.path.join(CACHE_DIR, "manifest.json")
        if not os.path.exists(manifest_path):
            return False
        try:
            with open(manifest_path, "r") as f:
                cached = json.load(f)
            return cached == self._compute_file_manifest()
        except Exception:
            return False

    # ============================================================
    # 索引持久化 — 保存/加载
    # ============================================================
    def _save_cache(self):
        """将索引数据保存到磁盘"""
        os.makedirs(CACHE_DIR, exist_ok=True)

        # 保存文件清单
        manifest_path = os.path.join(CACHE_DIR, "manifest.json")
        with open(manifest_path, "w") as f:
            json.dump(self._compute_file_manifest(), f, indent=2)

        # 保存 chunks 元数据
        chunks_path = os.path.join(CACHE_DIR, "chunks.pkl")
        with open(chunks_path, "wb") as f:
            pickle.dump({
                "all_chunks": self.all_chunks,
                "texts": self.texts,
                "sources": self.sources,
            }, f)

        # 保存 dense embeddings (numpy)
        emb_path = os.path.join(CACHE_DIR, "embeddings.npy")
        np.save(emb_path, np.array([], dtype=np.float32))  # placeholder

        # 从 FAISS 索引中提取 embeddings 并保存
        if self.dense_index and self.dense_index.ntotal > 0:
            vectors = faiss.rev_swig_ptr(
                self.dense_index.get_xb(), self.dense_index.ntotal * self.dim
            ).reshape(self.dense_index.ntotal, self.dim).copy()
            np.save(emb_path, vectors)

        # 保存 BM25 tokenized corpus
        bm25_path = os.path.join(CACHE_DIR, "bm25_tokenized.pkl")
        with open(bm25_path, "wb") as f:
            pickle.dump(self.bm25_tokenized, f)

        self._log(f"  💾 索引缓存已保存到 {CACHE_DIR}")

    def _load_cache(self):
        """从磁盘加载索引数据"""
        try:
            # 加载 chunks
            chunks_path = os.path.join(CACHE_DIR, "chunks.pkl")
            with open(chunks_path, "rb") as f:
                data = pickle.load(f)
                self.all_chunks = data["all_chunks"]
                self.texts = data["texts"]
                self.sources = data["sources"]

            # 加载 embeddings → 重建 FAISS
            emb_path = os.path.join(CACHE_DIR, "embeddings.npy")
            vectors = np.load(emb_path)
            self.dim = vectors.shape[1]
            self.dense_index = faiss.IndexFlatIP(self.dim)
            self.dense_index.add(vectors.astype(np.float32))

            # 加载 BM25 tokenized → 重建 BM25
            bm25_path = os.path.join(CACHE_DIR, "bm25_tokenized.pkl")
            with open(bm25_path, "rb") as f:
                self.bm25_tokenized = pickle.load(f)
                self.bm25 = BM25Okapi(self.bm25_tokenized)

            self._log(f"  ✅ 从缓存加载索引: {len(self.all_chunks)} 个段落")
            return True
        except Exception as e:
            self._log(f"  ⚠️ 缓存加载失败 ({e})，将全量重建")
            return False

    # ============================================================
    # 文本加载与切分
    # ============================================================
    def _load_and_chunk(self):
        """加载并切分文本"""
        self.all_chunks = []
        self.texts = []
        self.sources = []

        files = sorted(glob.glob(os.path.join(self.datasets_dir, "*")))
        supported = (".txt", ".md", ".csv", ".markdown")
        files = [f for f in files if f.lower().endswith(supported)]

        if not files:
            self._log("⚠️ datasets-lib 中没有可用的知识库文件")
            return

        for fpath in files:
            fname = os.path.basename(fpath)
            try:
                with open(fpath, "r", encoding="utf-8") as f:
                    text = f.read()
            except UnicodeDecodeError:
                with open(fpath, "r", encoding="gbk", errors="ignore") as f:
                    text = f.read()

            lines = text.split("\n")
            current_chunk = ""
            for line in lines:
                line = line.strip()
                if not line:
                    if current_chunk:
                        self.all_chunks.append({"source": fname, "text": current_chunk})
                        current_chunk = ""
                    continue
                if len(line) < 50 and ("条" in line or re.match(r'^[\d\.]+\s', line)):
                    if current_chunk:
                        self.all_chunks.append({"source": fname, "text": current_chunk})
                    current_chunk = f"{line}\n"
                else:
                    current_chunk += line + "\n"
            if current_chunk:
                self.all_chunks.append({"source": fname, "text": current_chunk})

        # 文件名前缀绑定
        self.texts = [f"[{c['source']}] {c['text']}" for c in self.all_chunks]
        self.sources = [c["source"] for c in self.all_chunks]
        self._log(f"  📄 加载 {len(files)} 个文件，切分为 {len(self.all_chunks)} 个段落")

    # ============================================================
    # 索引构建
    # ============================================================
    def _init_jieba(self):
        custom_words = [
            "检验批", "分部分项", "混凝土", "钢筋", "送检", "抽样",
            "主控项目", "一般项目", "强度等级", "抗拉强度", "屈服强度",
            "伸长率", "重量偏差", "弯曲性能", "砌体", "砂浆",
            "工程验收", "质量验收", "施工质量", "分项工程", "分部工程",
        ]
        for w in custom_words:
            jieba.add_word(w)

    def _build_dense_index(self):
        """构建 bge-m3 dense 向量索引"""
        if not self.texts:
            return

        if self.dense_model is None:
            self._log("  ⏳ 加载 bge-m3 模型...")
            self.dense_model = SentenceTransformer("BAAI/bge-m3", device="cuda")
            self.dim = self.dense_model.get_embedding_dimension()

        self._log(f"  ⏳ 编码 {len(self.texts)} 个段落 (bge-m3)...")
        dense_emb = self.dense_model.encode(
            self.texts, batch_size=64, show_progress_bar=False,
            normalize_embeddings=True
        )
        dense_emb = np.array(dense_emb, dtype=np.float32)
        self.dense_index = faiss.IndexFlatIP(self.dim)
        self.dense_index.add(dense_emb)
        self._log(f"  ✅ Dense 索引: {self.dense_index.ntotal} 个段落")

    def _build_bm25_index(self):
        """构建 BM25 索引"""
        if not self.texts:
            return

        self._init_jieba()
        self._log(f"  ⏳ 分词 + BM25 索引...")
        self.bm25_tokenized = [list(jieba.cut(t)) for t in self.texts]
        self.bm25 = BM25Okapi(self.bm25_tokenized)
        self._log(f"  ✅ BM25 索引构建完成")

    def _load_reranker(self):
        """加载精排模型"""
        if self.reranker is None:
            self._log("  ⏳ 加载 bge-reranker-v2-m3...")
            self.reranker = CrossEncoder("BAAI/bge-reranker-v2-m3", max_length=512)
            self._log(f"  ✅ Reranker 加载完成")

    # ============================================================
    # 对外接口
    # ============================================================
    def build_index(self):
        """
        构建或加载索引。
        - 如果磁盘缓存有效（文件未变化）→ 秒级加载
        - 如果缓存无效（首次启动/文件变动）→ 全量构建 + 保存
        """
        # reranker 和 dense_model 总是需要加载到 GPU（不能缓存到磁盘）
        self._load_reranker()
        self._init_jieba()
        if self.dense_model is None:
            self._log("  ⏳ 加载 bge-m3 模型...")
            self.dense_model = SentenceTransformer("BAAI/bge-m3", device="cuda")
            self.dim = self.dense_model.get_embedding_dimension()

        if self._cache_valid():
            self._log("📦 检测到有效缓存，跳过重建...")
            if self._load_cache():
                self._initialized = True
                self._log(f"🎉 索引加载完成！共 {len(self.all_chunks)} 个段落，来自 {len(set(self.sources))} 个文件")
                return

        # 缓存无效，全量构建
        self._log("🔧 构建知识库索引（全量）...")
        self._load_and_chunk()
        self._build_dense_index()
        self._build_bm25_index()
        self._initialized = True
        self._save_cache()
        self._log(f"🎉 索引构建完成！共 {len(self.all_chunks)} 个段落，来自 {len(set(self.sources))} 个文件")

    def rebuild_index(self):
        """
        强制全量重建索引（添加/删除文件后调用）。
        重建后自动保存缓存，下次启动时秒级加载。
        """
        self._log("🔧 文件变更，重建索引...")
        # 确保 models 已加载
        if self.dense_model is None:
            self._log("  ⏳ 加载 bge-m3 模型...")
            self.dense_model = SentenceTransformer("BAAI/bge-m3", device="cuda")
            self.dim = self.dense_model.get_embedding_dimension()
        self._load_and_chunk()
        self._build_dense_index()
        self._build_bm25_index()
        self._initialized = True
        self._save_cache()
        self._log(f"🎉 索引重建完成！共 {len(self.all_chunks)} 个段落，来自 {len(set(self.sources))} 个文件")

    def is_ready(self):
        return self._initialized and len(self.texts) > 0

    # ============================================================
    # 检索
    # ============================================================
    def hybrid_retrieve(self, query, top_k_dense=20, top_k_bm25=20):
        """混合检索: dense + BM25 + RRF 融合"""
        rrf_k = 60

        # Dense 检索
        q_dense = self.dense_model.encode([query], normalize_embeddings=True)
        q_dense = np.array(q_dense, dtype=np.float32)
        _, dense_indices = self.dense_index.search(q_dense, min(top_k_dense, len(self.texts)))

        # BM25 检索
        q_tokens = list(jieba.cut(query))
        bm25_scores = self.bm25.get_scores(q_tokens)
        bm25_indices = np.argsort(bm25_scores)[::-1][:min(top_k_bm25, len(self.texts))]

        # RRF 融合
        rrf_scores = {}
        for rank, idx in enumerate(dense_indices[0]):
            rrf_scores[int(idx)] = rrf_scores.get(int(idx), 0) + 1.0 / (rrf_k + rank + 1)
        for rank, idx in enumerate(bm25_indices):
            rrf_scores[int(idx)] = rrf_scores.get(int(idx), 0) + 1.0 / (rrf_k + rank + 1)

        sorted_ids = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)
        return sorted_ids[:max(top_k_dense, top_k_bm25)], rrf_scores

    def rerank(self, query, candidate_ids, top_k=5):
        """用 bge-reranker 精排"""
        pairs = [(query, self.texts[i]) for i in candidate_ids]
        scores = self.reranker.predict(pairs)
        if not isinstance(scores, (list, np.ndarray)):
            scores = [scores]

        ranked = sorted(zip(candidate_ids, scores), key=lambda x: x[1], reverse=True)
        return [(idx, float(score)) for idx, score in ranked[:top_k]]

    def search(self, query, top_k=5):
        """完整检索流程: 混合检索 → 精排 → 返回上下文"""
        if not self.is_ready():
            return [], 0.0

        t0 = time.time()

        # 混合检索
        candidate_ids, rrf_scores = self.hybrid_retrieve(query)

        # 精排
        reranked = self.rerank(query, candidate_ids, top_k=top_k)

        # 组装结果
        results = []
        for idx, score in reranked:
            chunk = self.all_chunks[idx]
            results.append({
                "source": chunk["source"],
                "text": chunk["text"],
                "score": score,
            })

        elapsed = time.time() - t0
        return results, elapsed
