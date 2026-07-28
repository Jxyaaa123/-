from langchain_chroma import Chroma
from langchain_classic.retrievers.contextual_compression import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import LLMChainFilter
from langchain_community.chat_models import ChatTongyi
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_core.documents import Document
import config_data as config
import math


# ==================== 纯Python BM25实现（无第三方依赖） ====================

class PureBM25:
    """
    BM25Okapi 的纯Python实现。
    不依赖 rank_bm25 / numpy 等任何第三方包，
    只用标准库 math + collections 即可完成全部计算。
    """

    def __init__(self, corpus: list[list[str]], k1: float = 1.5, b: float = 0.75):
        """
        参数：
            corpus   : 分好词的文档列表，每个元素是一个文档的 token 列表
                    例如 [["向量", "库", "是", "什么"], ["怎么", "使用"]]
            k1       : 词频饱和参数（默认1.5）
            b        : 长度归一化参数（默认0.75）
        """
        self.k1 = k1
        self.b = b
        self.corpus = corpus
        self.doc_len = [len(doc) for doc in corpus]
        self.avgdl = sum(self.doc_len) / len(corpus) if corpus else 1

        # 构建 df (document frequency): {token: 出现在多少个文档中}
        self.df = {}
        for doc in corpus:
            unique_tokens = set(doc)
            for token in unique_tokens:
                self.df[token] = self.df.get(token, 0) + 1

        # idf 预计算: {token: idf值}
        self.idf = {}
        N = len(corpus)
        for token, freq in self.df.items():
            # 经典BM25 IDF公式: log((N - df + 0.5) / (df + 0.5) + 1)
            self.idf[token] = math.log((N - freq + 0.5) / (freq + 0.5) + 1)

    def get_scores(self, query_tokens: list[str]) -> list[float]:
        """
        对查询词列表，返回每篇文档的BM25分数。
        返回：长度为文档数的浮点数列表
        """
        scores = []
        for doc_idx, doc in enumerate(self.corpus):
            score = 0.0
            dl = self.doc_len[doc_idx]

            for token in query_tokens:
                if token not in self.idf:
                    continue

                # 该词在当前文档中的词频
                tf = doc.count(token)

                if tf == 0:
                    continue

                # BM25 核心公式
                idf_val = self.idf[token]
                tf_norm = (tf * (self.k1 + 1)) / (tf + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
                score += idf_val * tf_norm

            scores.append(score)

        return scores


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
        self._bm25 = None          # PureBM25 实例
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
                docs.append(Document(page_content=text, metadata=meta, id=doc_id))

            # 中文分词：对每个文档的正文做jieba分词
            try:
                import jieba
                tokenized = [list(jieba.cut(doc.page_content)) for doc in docs]
            except ImportError:
                # 没装jieba就按空格和标点切分（中文效果差但不会报错）
                import re
                tokenized = [re.findall(r"\w+", doc.page_content) for doc in docs]

            self._bm25 = PureBM25(tokenized)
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
            search_kwargs={"k": 10}
        )
        llm = ChatTongyi(model="qwen-plus")
        compressor = LLMChainFilter.from_llm(llm)
        compression_retriever = ContextualCompressionRetriever(
            base_compressor=compressor,
            base_retriever=base_retriever
        )
        return compression_retriever

    # ==================== 混合检索（核心新增） ====================

    def hybrid_search(self, query: str, k: int = 4, vector_weight: float = 0.6,
                      bm25_weight: float = 0.4) -> list:
        """
        混合检索：向量语义 + BM25关键词，RRF倒数排名融合
        参数：
            query: 用户查询
            k: 返回top-k结果
            vector_weight: 向量检索权重（用于最终加权，默认偏语义）
            bm25_weight: BM25检索权重（用于最终加权，默认偏关键词）
        返回：
            list[Document]，已按融合分数排序
        """
        # 路A：向量检索（带距离分数）
        vec_results = self.vector_store.similarity_search_with_score(query, k=k * 2)

        # 路B：BM25关键词检索
        bm25_results = self._bm25_search(query, k=k * 2)

        # RRF融合
        fused = self._rrf_fusion(vec_results, bm25_results, k=k)

        return fused

    def _bm25_search(self, query: str, k: int = 4) -> list:
        """BM25检索，返回 [(Document, bm25_score), ...]"""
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

        # 取top-k
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        results = []
        for idx in top_indices:
            if scores[idx] > 0:  # BM25分数>0才纳入
                results.append((self._bm25_docs[idx], float(scores[idx])))
        return results

    @staticmethod
    def _rrf_fusion(vec_results: list, bm25_results: list, k: int = 60,
                    k_constant: int = 60) -> list:
        """
        倒数排名融合（Reciprocal Rank Fusion）

        对同一文档在两路中的排名分别算 1/(k+rank)，求和后排序。
        不依赖分数量纲，只看排名位置。
        """
        scored_docs = {}

        # 处理向量检索结果
        for rank, (doc, _) in enumerate(vec_results, start=1):
            doc_id = doc.metadata.get("id") or getattr(doc, "id", str(id(doc)))
            rrf_score = 1.0 / (k_constant + rank)
            if doc_id in scored_docs:
                scored_docs[doc_id]["score"] += rrf_score
            else:
                scored_docs[doc_id] = {"doc": doc, "score": rrf_score}

        # 处理BM25检索结果
        for rank, (doc, _) in enumerate(bm25_results, start=1):
            doc_id = doc.metadata.get("id") or getattr(doc, "id", str(id(doc)))
            rrf_score = 1.0 / (k_constant + rank)
            if doc_id in scored_docs:
                scored_docs[doc_id]["score"] += rrf_score
            else:
                scored_docs[doc_id] = {"doc": doc, "score": rrf_score}

        # 按RRF分数降序排列，返回top-k
        sorted_items = sorted(scored_docs.values(), key=lambda x: x["score"], reverse=True)
        return [item["doc"] for item in sorted_items[:k]]

    def hybrid_search_with_scores(self, query: str, k: int = 4) -> tuple:
        """
        混合检索 + 返回融合后的评分信息（供retrieve_adaptive质量评估用）

        返回：(docs_list, avg_vector_distance, has_bm25_hits)
        """
        # 向量检索（带distance分数，用于质量评估）
        vec_results = self.vector_store.similarity_search_with_score(query, k=k)

        # BM25检索
        bm25_results = self._bm25_search(query, k=k)

        # RRF融合
        fused_docs = self._rrf_fusion(vec_results, bm25_results, k=k)

        # 计算向量平均距离（给retrieve_adaptive的质量判断用）
        if vec_results:
            avg_distance = sum(score for _, score in vec_results) / len(vec_results)
        else:
            avg_distance = float('inf')

        # BM25是否有命中（辅助判断）
        has_bm25_hits = len(bm25_results) > 0

        return fused_docs, avg_distance, has_bm25_hits


if __name__ == '__main__':
    retriever = VectorStoreService(DashScopeEmbeddings(model="text-embedding-v4")).get_reranker_retriever()
    res = retriever.invoke("我的体重180斤，尺码推荐")
    print(res)
