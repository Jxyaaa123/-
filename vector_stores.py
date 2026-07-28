from langchain_chroma import Chroma
from langchain_classic.retrievers.contextual_compression import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import LLMChainFilter
from langchain_community.chat_models import ChatTongyi
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi
import config_data as config


def _get_doc_uid(doc: Document) -> str:
    """
    统一的文档唯一标识符生成器。
    优先级：metadata["id"] > .id 属性 > page_content hash（兜底）
    """
    uid = (
        doc.metadata.get("id")
        or getattr(doc, "id", None)
        or hash(doc.page_content.strip()[:100])
    )
    return str(uid)


# ==================== 向量存储服务 ====================
class VectorStoreService(object):
    def __init__(self, embedding):
        self.embedding = embedding
        self.vector_store = Chroma(
            collection_name=config.collection_name,
            embedding_function=self.embedding,
            persist_directory=config.persist_directory,
        )
        # 初始化BM25索引（从向量库加载所有文档构建）
        self._bm25 = None          # BM25Okapi 实例 (rank_bm25)
        self._bm25_docs = None     # 保存原始Document列表，用于按索引取回
        self._init_bm25()

    # ==================== BM25 索引管理 ====================

    def _init_bm25(self):
        """从Chroma向量库加载全部文档，用jieba分词后构建BM25索引"""
        try:
            result = self.vector_store.get()
            docs = []
            metadatas = result.get("metadatas", [])
            texts = result.get("documents", [])
            ids = result.get("ids", [])
            if not texts:
                return
            for i, text in enumerate(texts):
                meta = metadatas[i] if i < len(metadatas) else {}
                doc_id = ids[i] if i < len(ids) else str(i)
                # 确保 id 同时写入 metadata 和属性，保证 _get_doc_uid 两边一致
                meta["id"] = doc_id
                docs.append(Document(page_content=text, metadata=meta, id=doc_id))
            # 中文分词：对每个文档的正文做jieba分词
            try:
                import jieba
                tokenized = [list(jieba.cut(doc.page_content)) for doc in docs]
            except ImportError:
                # 没装jieba就按空格和标点切分（中文效果差但不会报错）
                import re
                tokenized = [re.findall(r"\w+", doc.page_content) for doc in docs]
            self._bm25 = BM25Okapi(tokenized)
            self._bm25_docs = docs

        except Exception as e:
            print(f"[警告] BM25索引初始化失败: {e}")
            self._bm25 = None
            self._bm25_docs = None

    def refresh_bm25(self):
        """数据变更后手动刷新BM25索引"""
        self._init_bm25()

    # ==================== 检索器 ====================

    def get_retriever(self):
        return self.vector_store.as_retriever(search_kwargs={"k": config.retrieval_top_k})

    def get_reranker_retriever(self):
        """两阶段检索：向量粗召回 + LLM精排过滤"""
        base_retriever = self.vector_store.as_retriever(
            search_kwargs={"k": config.reranker_top_k}
        )
        llm = ChatTongyi(model=config.reranker_model_name)
        compressor = LLMChainFilter.from_llm(llm)
        compression_retriever = ContextualCompressionRetriever(
            base_compressor=compressor,
            base_retriever=base_retriever
        )
        return compression_retriever

    # ==================== 混合检索（核心） ====================

    def hybrid_search(self, query: str, k: int = None) -> list:
        """
        混合检索：向量语义 + BM25关键词，加权倒数排名融合
        
        关键改进（v3）：
        - BM25 结果做分数阈值过滤，只保留强匹配（减少噪声）
        - 加权 RRF：向量权重 > BM25 权重（向量在中文语义场景更可靠）
        - BM25 仅作为补充信号，不主导排序
        
        参数：
            query: 用户查询
            k: 返回top-k结果（默认使用 config.hybrid_top_k）
        返回：
            list[Document]，已按融合分数排序
        """
        _k = k or config.hybrid_top_k
        fetch_k = max(_k * 3, 15)  # 多取候选，给融合留余地

        # 路A：向量检索（带距离分数）— 主力路径
        vec_results = self.vector_store.similarity_search_with_score(query, k=fetch_k)

        # 路B：BM25关键词检索 — 辅助路径（可能为空或全噪声）
        bm25_results = self._bm25_search(query, k=fetch_k)

        # 加权 RRF 融合
        fused = self._weighted_rrf_fusion(vec_results, bm25_results, k=_k)

        return fused

    def _bm25_search(self, query: str, k: int = None) -> list:
        """
        BM25检索，返回 [(Document, bm25_score), ...]
        
        改进：增加最小分数阈值过滤，只返回有意义的强匹配。
        对于中文短查询 + jieba 分词，大量文档会得到微弱的正分，
        这些噪声必须被过滤掉，否则会污染 RRF 融合结果。
        """
        _k = k or config.hybrid_top_k
        if not self._bm25 or not self._bm25_docs:
            return []

        # 查询分词（和建索引时保持一致的方式）
        try:
            import jieba
            tokenized_query = list(jieba.cut(query))
        except ImportError:
            import re
            tokenized_query = re.findall(r"\w+", query)

        scores = self._bm25.get_scores(tokenized_query)

        # 过滤：只保留正分结果
        positive_scores = [float(scores[idx]) for idx in range(len(scores)) if scores[idx] > 0]

        if not positive_scores:
            return []  # BM25 完全没有命中

        # ★ 核心改进：计算分数阈值，只保留 top 30% 的强匹配
        # 这能有效过滤掉 jieba 分词带来的大量弱噪声匹配
        positive_scores_sorted = sorted(positive_scores, reverse=True)
        threshold_idx = max(1, int(len(positive_scores_sorted) * 0.3))  # 至少保留1个
        min_score = positive_scores_sorted[threshold_idx - 1] if threshold_idx > 0 else 0

        # 取高于阈值的 top-k
        scored = [
            (idx, float(scores[idx]))
            for idx in range(len(scores))
            if scores[idx] >= min_score
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        results = [(self._bm25_docs[idx], score) for idx, score in scored[:_k]]
        return results

    @staticmethod
    def _weighted_rrf_fusion(vec_results: list, bm25_results: list, k: int = None,
                              vec_weight: float = 0.7, bm25_weight: float = 0.3) -> list:
        """
        加权倒数排名融合（Weighted Reciprocal Rank Fusion）
        
        相比标准 RRF 的关键改进：
        1. 向量和 BM25 使用不同权重（默认向量 0.7 / BM25 0.3）
           — 因为向量语义搜索在中文场景通常比 BM25 更可靠
        2. BM25 结果为空时不影响向量排序（优雅降级）
        3. 使用统一的 _get_doc_uid() 保证同文档 ID 一致
        
        公式：
            score(doc) = vec_w * 1/(k_c + vec_rank) + bm25_w * 1/(k_c + bm25_rank)
        """
        _k = k or config.hybrid_top_k
        _kc = config.rrf_k_constant
        scored_docs = {}

        # 处理向量检索结果（主力路径，高权重）
        for rank, (doc, _) in enumerate(vec_results, start=1):
            doc_uid = _get_doc_uid(doc)
            rrf_score = vec_weight * (1.0 / (_kc + rank))
            if doc_uid in scored_docs:
                scored_docs[doc_uid]["score"] += rrf_score
            else:
                scored_docs[doc_uid] = {"doc": doc, "score": rrf_score}

        # 处理 BM25 检索结果（辅助路径，低权重）
        for rank, (doc, _) in enumerate(bm25_results, start=1):
            doc_uid = _get_doc_uid(doc)
            rrf_score = bm25_weight * (1.0 / (_kc + rank))
            if doc_uid in scored_docs:
                scored_docs[doc_uid]["score"] += rrf_score
                scored_docs[doc_uid]["dual_hit"] = True
            else:
                scored_docs[doc_uid] = {"doc": doc, "score": rrf_score}

        # 按融合分数降序排列，返回 top-k
        sorted_items = sorted(scored_docs.values(), key=lambda x: x["score"], reverse=True)
        return [item["doc"] for item in sorted_items[:_k]]

    def hybrid_search_with_scores(self, query: str, k: int = None) -> tuple:
        """
        混合检索 + 返回评分信息（供 retrieve_adaptive 质量评估用）

        返回：(docs_list, avg_vector_distance, has_bm25_hits)
        """
        _k = k or config.hybrid_top_k
        fetch_k = max(_k * 3, 15)

        # 向量检索（带 distance 分数，用于质量评估）
        vec_results = self.vector_store.similarity_search_with_score(query, k=fetch_k)

        # BM25 检索
        bm25_results = self._bm25_search(query, k=fetch_k)

        # 加权 RRF 融合
        fused_docs = self._weighted_rrf_fusion(vec_results, bm25_results, k=_k)

        # 计算向量平均距离（给 retrieve_adaptive 的质量判断用）
        if vec_results:
            avg_distance = sum(score for _, score in vec_results) / len(vec_results)
        else:
            avg_distance = float('inf')

        # BM25 是否有命中（辅助判断）
        has_bm25_hits = len(bm25_results) > 0

        return fused_docs, avg_distance, has_bm25_hits


if __name__ == '__main__':
    retriever = VectorStoreService(DashScopeEmbeddings(model="text-embedding-v4")).get_reranker_retriever()
    res = retriever.invoke("我的体重180斤，尺码推荐")
    print(res)
