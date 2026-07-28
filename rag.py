import warnings
# 抑制所有 LangChain 弃用警告（待迁移至 LangGraph 后可移除）
warnings.filterwarnings("ignore", category=DeprecationWarning, module="langchain*")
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
    GOOD_THRESHOLD = config.retrieval_good_threshold   # 小于此值 → 检索质量好，直接用
    BAD_THRESHOLD = config.retrieval_bad_threshold      # 大于此值 → 检索质量差，改写重检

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

        self.chain = self._get_chain_with_reranker()

    def _get_chain_with_reranker(self):
        reranker_retriever = self.vector_service.get_reranker_retriever()
        vector_service = self.vector_service  # 拿到完整服务实例（含BM25）
        chat_model = self.chat_model
        grade_chain = self.grade_chain

        def format_document(docs: list[Document]) -> str:
            if not docs:
                return "无相关参考资料"
            formatted_str = ""
            for doc in docs:
                formatted_str += f"文档片段：{doc.page_content}\n文档元数据：{doc.metadata}\n\n"
            return formatted_str

        def retrieve_adaptive(value: dict) -> list:
            """
            混合检索 + 自适应质量评估
            
            核心改进：
            - Step1 用向量+BM25双路召回，RRF融合排序（替代纯向量检索）
            - Step2 仍用向量距离做质量评估（因为BM25分数量纲不同）
            - 质量差时走改写+reranker精排
            """
            question = value.get("input", "")
            chat_history = value.get("history", [])

            # Step 1: 混合检索（向量语义 + BM25关键词，RRF融合）
            # hybrid_search_with_scores 返回 (docs, avg_vector_distance, has_bm25_hits)
            fused_docs, avg_distance, has_bm25_hits = vector_service.hybrid_search_with_scores(
                question, k=config.hybrid_top_k
            )

            # 空结果 → 改写重检
            if not fused_docs:
                rewritten = rewrite_query(question, chat_history, chat_model)
                return reranker_retriever.invoke(rewritten)

            # Step 2a: 向量平均距离很好 → 直接用混合检索结果
            if avg_distance < self.GOOD_THRESHOLD:
                return fused_docs

            # Step 2b: 向量平均距离很差 → 改写 + reranker 重检
            if avg_distance > self.BAD_THRESHOLD:
                rewritten = rewrite_query(question, chat_history, chat_model)
                return reranker_retriever.invoke(rewritten)

            # Step 2c: 中间地带 → LLM 精判一次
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
