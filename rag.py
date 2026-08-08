import warnings
# 抑制所有 LangChain 弃用警告（待迁移至 LangGraph 后可移除）
warnings.filterwarnings("ignore", category=DeprecationWarning, module="langchain*")
import json
import os
from langchain_core.messages import BaseMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough, RunnableLambda, RunnableWithMessageHistory
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document
from langchain_community.chat_models import ChatTongyi
from langchain_community.embeddings import DashScopeEmbeddings
import config_data as config
from file_histroy_store import get_history
from vector_stores import VectorStoreService


query_rewrite_prompt = ChatPromptTemplate.from_messages([
    ("system", """你是一个查询改写助手。根据对话历史，将用户的最新问题改写成一个完整、独立的检索query。

规则：
1. 如果问题中有指代词（它、这个、那个等），根据对话历史还原指代对象
2. 如果问题本身已经完整清晰，不需要改写，直接返回原问题
3. 改写后的问题必须是一个完整的、可以独立检索的句子
4. 只返回改写后的问题，不要返回任何其他内容

对话历史：
{chat_history}
"""),
    ("human", "{question}")
])


def rewrite_query(question: str, chat_history: list, llm) -> str:
    # 兼容两种历史格式：BaseMessage 对象 / dict 字典
    history_text = ""
    for msg in chat_history:
        if isinstance(msg, BaseMessage):
            role = "用户" if msg.type in ("human", "user") else "助手"
            content = msg.content
        elif isinstance(msg, dict):
            role = "用户" if msg.get("role") in ("user", "human") else "助手"
            content = msg.get("content", "")
        else:
            continue
        history_text += f"{role}: {content}\n"

    rewrite_chain = query_rewrite_prompt | llm | StrOutputParser()
    rewritten = rewrite_chain.invoke({
        "question": question,
        "chat_history": history_text.strip() if history_text.strip() else "无历史记录"
    })
    return rewritten.strip()


# ==================== RAG 服务 ====================

class RagService(object):
    # 相似度分数阈值（已收敛至 config_data，此处仅做运行时引用）
    GOOD_THRESHOLD = config.retrieval_good_threshold   # 小于此值 -> 检索质量好，直接用
    BAD_THRESHOLD = config.retrieval_bad_threshold      # 大于此值 -> 检索质量差，改写重检

    def __init__(self):
        self.vector_service = VectorStoreService(
            embedding=DashScopeEmbeddings(model=config.embedding_model_name)
        )

        self.prompt_template = ChatPromptTemplate.from_messages([
            ("system", "以我提供的已知参考资料为主。简洁和专业的回答用户问题，参考资料：{context}"),
            ("system", "并且我提供用户的对话历史记录,如下："),
            MessagesPlaceholder("history"),
            ("user", "请回答用户提问{input}")
        ])

        self.chat_model = ChatTongyi(model=config.chat_model_name)

        # 相关性评估链：中间地带精判用
        self.grade_prompt = ChatPromptTemplate.from_messages([
            ("system", """你是一个相关性评估器。判断以下检索到的文档是否能有效回答用户的问题。

文档内容：
{context}

用户问题：{question}

判断标准：
- relevant: 文档包含与问题直接相关的信息
- irrelevant: 文档与问题无关或信息不足

只返回 relevant 或 irrelevant，不要其他内容。"""),
            ("human", "{question}")
        ])
        self.grade_chain = self.grade_prompt | self.chat_model | StrOutputParser()

        # 从线下评估策略文件中加载默认检索模式
        self.default_mode = self._load_retrieval_policy()

        self.chain = self._get_chain_with_reranker()

    def _load_retrieval_policy(self):
        """
        读取 retrieval_policy.json（由 eval_recall.py 线下评估生成），
        返回推荐的默认检索模式: vector / hybrid / reranker
        
        数据库无大变动时无需重复跑评估，策略文件会一直生效。
        只有在知识库有较大更新后才需要重新执行 python eval_recall.py
        来刷新策略。
        """
        policy_path = config.retrieval_policy_path
        if not os.path.exists(policy_path):
            print("[策略] 无策略文件，使用默认 hybrid 模式")
            return config.default_retrieval_mode

        try:
            with open(policy_path, "r", encoding="utf-8") as f:
                policy = json.load(f)

            mode = policy.get("best_mode", config.default_retrieval_mode)
            verdict = policy.get("verdict", "")
            suggestion = policy.get("threshold_suggestion", {})

            mode_cn = policy.get("best_mode_cn", mode)
            print(f"[策略] 线下评估结论: {verdict}")
            if suggestion.get("recommended_good"):
                print(
                    f"[策略] 阈值建议: "
                    f"GOOD {suggestion['current_good']}->{suggestion['recommended_good']}, "
                    f"BAD {suggestion['current_bad']}->{suggestion['recommended_bad']}"
                )
            print(f"[策略] 线上默认检索模式: {mode} ({mode_cn})")

            return mode
        except Exception as e:
            print(f"[策略] 策略文件读取失败: {e}，使用默认 hybrid")
            return config.default_retrieval_mode

    def _get_chain_with_reranker(self):
        reranker_retriever = self.vector_service.get_reranker_retriever()
        vector_service = self.vector_service  # 拿到完整服务实例（含BM25）
        chat_model = self.chat_model
        grade_chain = self.grade_chain
        default_mode = self.default_mode  # 闭包捕获当前策略模式

        def format_document(docs: list[Document]) -> str:
            if not docs:
                return "无相关参考资料"
            formatted_str = ""
            for doc in docs:
                formatted_str += (
                    f"文档片段：{doc.page_content}\n"
                    f"文档元数据：{doc.metadata}\n\n\n"
                )
            return formatted_str

        def retrieve_adaptive(value: dict) -> list:
            """
            混合检索 + 自适应质量评估（策略驱动版）

            改进点：
            - 根据 default_mode 选择优先检索路径：
              * vector   -> 优先纯向量，质量差时才升级到混合/reranker
              * hybrid   -> 优先混合检索（原逻辑）
              * reranker -> 直接走 reranker
            - 无论哪种模式，都保留三段式降级机制作为安全兜底：
              距离很好->直接用 | 距离很差->改写重排 | 中间地带->LLM精判
            """
            question = value.get("input", "")
            chat_history = value.get("history", [])

            # 根据策略选择主路径
            if default_mode == "reranker":
                # 策略说只有reranker能到85%，但仍然先做混合检索做质量参考，
                # 如果混合结果很好就直接用（省一次LLM调用），不好再走reranker
                fused_docs, avg_distance, has_bm25_hits = vector_service.hybrid_search_with_scores(
                    question, k=config.hybrid_top_k
                )

                if not fused_docs:
                    rewritten = rewrite_query(question, chat_history, chat_model)
                    return reranker_retriever.invoke(rewritten)

                # 即使策略是reranker，如果混合结果质量很高也直接用（优化延迟）
                if avg_distance < self.GOOD_THRESHOLD:
                    return fused_docs

                # 否则走reranker（可能带改写）
                if avg_distance > self.BAD_THRESHOLD:
                    rewritten = rewrite_query(question, chat_history, chat_model)
                    return reranker_retriever.invoke(rewritten)

                # 中间地带：LLM精判
                context = format_document(fused_docs)
                grade = grade_chain.invoke({
                    "context": context,
                    "question": question
                }).strip().lower()

                if "relevant" in grade:
                    return fused_docs
                else:
                    rewritten = rewrite_query(question, chat_history, chat_model)
                    return reranker_retriever.invoke(rewritten)

            elif default_mode == "vector":
                # 策略说向量就够了，优先向量，质量差时才升级
                vec_results = vector_service.vector_store.similarity_search_with_score(
                    question, k=config.hybrid_top_k
                )
                if not vec_results:
                    rewritten = rewrite_query(question, chat_history, chat_model)
                    return reranker_retriever.invoke(rewritten)

                # 计算平均距离
                distances = [d for _, d in vec_results]
                avg_distance = sum(distances) / len(distances)
                vec_docs = [doc for doc, _ in vec_results]

                # 向量质量好 -> 直接用（最快路径）
                if avg_distance < self.GOOD_THRESHOLD:
                    return vec_docs

                # 向量质量很差 -> 升级到混合检索试试
                if avg_distance > self.BAD_THRESHOLD:
                    fused_docs, hyb_dist, _ = vector_service.hybrid_search_with_scores(
                        question, k=config.hybrid_top_k
                    )
                    if fused_docs and hyb_dist < self.BAD_THRESHOLD:
                        return fused_docs
                    # 混合也不行 -> 改写+reranker
                    rewritten = rewrite_query(question, chat_history, chat_model)
                    return reranker_retriever.invoke(rewritten)

                # 中间地带：先用LLM精判向量结果
                context = format_document(vec_docs)
                grade = grade_chain.invoke({
                    "context": context,
                    "question": question
                }).strip().lower()

                if "relevant" in grade:
                    return vec_docs
                else:
                    # 向量结果被判不相关，升级到混合检索
                    fused_docs, hyb_dist, _ = vector_service.hybrid_search_with_scores(
                        question, k=config.hybrid_top_k
                    )
                    if fused_docs and hyb_dist <= avg_distance:
                        return fused_docs
                    # 混合也没改善 -> 改写+reranker
                    rewritten = rewrite_query(question, chat_history, chat_model)
                    return reranker_retriever.invoke(rewritten)

            else:
                # default_mode == "hybrid"（默认行为，与原逻辑一致）
                fused_docs, avg_distance, has_bm25_hits = vector_service.hybrid_search_with_scores(
                    question, k=config.hybrid_top_k
                )

                # 空结果 -> 改写重检
                if not fused_docs:
                    rewritten = rewrite_query(question, chat_history, chat_model)
                    return reranker_retriever.invoke(rewritten)

                # Step 2a: 向量平均距离很好 -> 直接用混合检索结果
                if avg_distance < self.GOOD_THRESHOLD:
                    return fused_docs

                # Step 2b: 向量平均距离很差 -> 改写 + reranker 重检
                if avg_distance > self.BAD_THRESHOLD:
                    rewritten = rewrite_query(question, chat_history, chat_model)
                    return reranker_retriever.invoke(rewritten)

                # Step 2c: 中间地带 -> LLM 精判一次
                context = format_document(fused_docs)
                grade = grade_chain.invoke({
                    "context": context,
                    "question": question
                }).strip().lower()

                if "relevant" in grade:
                    # LLM认为相关，直接用混合检索结果
                    return fused_docs
                else:
                    # LLM认为不相关，改写重检
                    rewritten = rewrite_query(question, chat_history, chat_model)
                    return reranker_retriever.invoke(rewritten)

        def format_for_prompt(value: dict) -> dict:
            return {
                "input": value["input"]["input"],
                "context": value["context"],
                "history": value["input"]["history"],
            }

        enhanced_chain = (
            {
                "input": RunnablePassthrough(),
                "context": RunnableLambda(retrieve_adaptive) | format_document
            }
            | RunnableLambda(format_for_prompt)
            | self.prompt_template
            | self.chat_model
            | StrOutputParser()
        )

        return RunnableWithMessageHistory(
            enhanced_chain,
            get_history,
            input_messages_key="input",
            history_messages_key="history"
        )


if __name__ == '__main__':
    session_config = {"configurable": {"session_id": "user_001"}}
    res = RagService().chain.invoke({"input": "我体重180斤，尺码推荐"}, session_config)
    print(res)
