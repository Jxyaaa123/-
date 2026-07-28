import os

# 基于当前文件所在目录自动解析项目根路径（兼容开发和部署环境）
_BASE_DIR = os.path.dirname(os.path.abspath(__file__))

md5_path=os.path.join(_BASE_DIR, "md5.text")
simhash_path=os.path.join(_BASE_DIR, "simhash.text")
simhash_chunk_dir=os.path.join(_BASE_DIR, "simhash_chunks")
kb_index_path=os.path.join(_BASE_DIR, "kb_index.txt")

# Document-level simhash threshold
simhash_max_distance=10
# Chunk-level near-duplicate controls
chunk_simhash_max_distance=6
chunk_duplicate_ratio_threshold=0.8

collection_name="rag"
persist_directory=os.path.join(_BASE_DIR, "chroma_db")

chunk_size=200
chunk_overlap=50
separators=["\n\n","\n",".","!","?","。","！"," ",""]
max_split_char_number=1000#文本分割阈值

retrieval_top_k=5 #检索返回文本数量

embedding_model_name="text-embedding-v4"
chat_model_name="qwen3-max"
