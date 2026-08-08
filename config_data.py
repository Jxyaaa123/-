"""
RAG 项目全局配置中心
====================
所有模块共享的参数统一在此管理，避免硬编码分散在各文件中。
修改此处即可全局生效，无需逐文件查找替换。
"""
import os

# ==================== 项目路径 ====================

# 基于当前文件所在目录自动解析项目根路径（兼容开发和部署环境）
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")

# 文件去重 & 相似度控制
md5_path = os.path.join(BASE_DIR, "md5.text")
simhash_path = os.path.join(BASE_DIR, "simhash.text")
simhash_chunk_dir = os.path.join(BASE_DIR, "simhash_chunks")
kb_index_path = os.path.join(BASE_DIR, "kb_index.txt")

# Document-level simhash threshold
simhash_max_distance = 10
# Chunk-level near-duplicate controls
chunk_simhash_max_distance = 6
chunk_duplicate_ratio_threshold = 0.8

# ==================== 向量数据库 ====================

collection_name = "rag"
persist_directory = os.path.join(BASE_DIR, "chroma_db")

# ==================== 文本分块 ====================

chunk_size = 200
chunk_overlap = 50
separators=["\n\n\n", "\n\n", ".", "!", "?", "！", " ", ""]
max_split_char_number = 1000  # 文本分割阈值

# ==================== 模型配置 ====================

# Embedding 模型（用于向量化和检索）
embedding_model_name = "text-embedding-v4"

# 对话模型（用于 RAG 生成、查询改写、相关性评估）
chat_model_name = "qwen3-max"

# Reranker 模型（用于检索结果精排过滤，可不同于对话模型）
reranker_model_name = "qwen-plus"

# 通义千问 API 兼容接口地址（评估脚本使用）
dashscope_base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1"

# ==================== 检索参数 ====================

# 基础检索返回数量
retrieval_top_k = 5

# Reranker 粗召回数量（从向量库多取一些，再由 LLM 过滤）
reranker_top_k = 10

# 混合检索（向量+BM25）返回数量（应 >= eval_recall_top_k，否则评估时少返回）
hybrid_top_k = 5

# RRF 倒数排名融合常数（标准值 10~30，值越小排名区分度越高）
# k=60 时 top1(0.016) 和 top5(0.015) 几乎无差异 → 融合退化为随机平均
# k=20 时 top1(0.048) vs top5(0.033) → 有明显区分度 ✅
rrf_k_constant = 20

# ==================== 自适应检索质量阈值 ====================
# 用于 retrieve_adaptive 判断检索质量，决定是否触发查询改写/重排
# 阈值需根据实际 embedding 模型和数据集调优

# 向量平均距离 < 此值 → 认为质量好，直接使用混合检索结果
retrieval_good_threshold = 0.5

# 向量平均距离 > 此值 → 认为质量差，走改写+reranker 重检
retrieval_bad_threshold = 1.2

# ==================== 评估参数 ====================

# 召回率评估 Top-K
eval_recall_top_k = 5

# RAGAS 评估用 LLM 温度（必须为 0 保证确定性）
eval_temperature = 0

# ==================== 检索策略（由线下评估自动生成）====================
# eval_recall.py 跑完后会写入此文件，RagService 启动时读取
retrieval_policy_path = os.path.join(BASE_DIR, "retrieval_policy.json")

# 无策略文件时的回退默认值
default_retrieval_mode = "hybrid"   # 可选: vector / hybrid / reranker
