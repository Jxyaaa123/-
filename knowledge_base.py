import os
import re
import hashlib
import config_data as config
from datetime import datetime
from langchain_chroma import Chroma
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from vector_stores import VectorStoreService

# ==================== 第一级：MD5 精确去重 ====================
def get_string_md5(input_str: str, encoding='utf-8') -> str:
    """把字符串转成 MD5 哈希值"""
    md5_obj = hashlib.md5()
    md5_obj.update(input_str.encode(encoding=encoding))
    return md5_obj.hexdigest()

def check_md5(md5_str: str) -> bool:
    """检查该 MD5 是否已存在（完全重复）"""
    if not os.path.exists(config.md5_path):
        open(config.md5_path, 'w', encoding='utf-8').close()
        return False
    for line in open(config.md5_path, 'r', encoding="utf-8"):
        if line.strip() == md5_str:
            return True
    return False

def save_md5(md5_str: str):
    """把 MD5 追加写入指纹文件"""
    with open(config.md5_path, 'a', encoding='utf-8') as f:
        f.write(md5_str + '\n')

# ==================== 第二级：SimHash 近重复去重 ====================
class SimHash:
    """局部敏感哈希：内容只做少量修改时，海明距离很小。"""
    def __init__(self, text: str, hashbits: int = 64):
        self.hashbits = hashbits
        self.value = self._compute(text)

    def _features(self, text: str):
        words = re.findall(r"\w+", text, re.UNICODE)
        features = []
        for w in words:
            if len(w) >= 3:
                for i in range(len(w) - 2):
                    features.append(w[i:i + 3])
            else:
                features.append(w)
        return features

    def _compute(self, text: str) -> int:
        features = self._features(text)
        if not features:
            return 0
        vec = [0] * self.hashbits
        for f in features:
            h = int(hashlib.md5(f.encode("utf-8")).hexdigest(), 16)
            for i in range(self.hashbits):
                if (h >> i) & 1:
                    vec[i] += 1
                else:
                    vec[i] -= 1
        result = 0
        for i in range(self.hashbits):
            if vec[i] > 0:
                result |= (1 << i)
        return result

    def hex(self) -> str:
        return f"{self.value:0{self.hashbits // 4}x}"

    def distance(self, other: "SimHash") -> int:
        return bin(self.value ^ other.value).count("1")


def check_simhash(simhash_hex: str) -> tuple:
    """返回 (是否近重复, 最小海明距离)"""
    if not os.path.exists(config.simhash_path):
        open(config.simhash_path, "w", encoding="utf-8").close()
        return False, -1
    current = SimHash.__new__(SimHash)
    current.hashbits = 64
    current.value = int(simhash_hex, 16)
    min_distance = current.hashbits
    duplicate = False
    for line in open(config.simhash_path, "r", encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        try:
            other = SimHash.__new__(SimHash)
            other.hashbits = 64
            other.value = int(line, 16)
            dist = current.distance(other)
            if dist < min_distance:
                min_distance = dist
            if dist <= config.simhash_max_distance:
                duplicate = True
                break
        except ValueError:
            continue
    return duplicate, min_distance


def save_simhash(simhash_hex: str):
    """把 SimHash 指纹追加写入文件"""
    with open(config.simhash_path, "a", encoding="utf-8") as f:
        f.write(simhash_hex + "\n")


# ==================== 索引管理（用于彻底删除时清理指纹） ====================

def _remove_value_from_file(filepath: str, value: str):
    """从文本文件中删除完全匹配 value 的行"""
    if not os.path.exists(filepath):
        return
    with open(filepath, "r", encoding="utf-8") as f:
        lines = [l for l in f if l.strip() != value]
    with open(filepath, "w", encoding="utf-8") as f:
        f.writelines(lines)


def _load_kb_index() -> dict:
    """返回 {source_name: (md5, simhash)}"""
    data = {}
    if not os.path.exists(config.kb_index_path):
        return data
    with open(config.kb_index_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("|")
            if len(parts) == 3:
                data[parts[0]] = (parts[1], parts[2])
    return data


def _save_kb_index(data: dict):
    with open(config.kb_index_path, "w", encoding="utf-8") as f:
        for source, (md5_val, simhash_val) in data.items():
            f.write(f"{source}|{md5_val}|{simhash_val}\n")


def _rebuild_fingerprints():
    """根据 kb_index.txt 重建 MD5 和 SimHash 指纹文件，彻底清理残留指纹"""
    index = _load_kb_index()
    md5_values = []
    simhash_values = []

    for source, (md5_val, simhash_val) in index.items():
        # 若原始文件仍存在，重新计算指纹以确保准确（兼容文件被修改过的情况）
        source_path = os.path.join(config.DATA_DIR, source)
        if os.path.exists(source_path):
            try:
                with open(source_path, "r", encoding="utf-8") as f:
                    content = f.read()
                md5_val = get_string_md5(content)
                simhash_val = SimHash(content).hex()
            except Exception:
                pass  # 读取失败时回退到索引中保存的值

        if md5_val:
            md5_values.append(md5_val)
        if simhash_val:
            simhash_values.append(simhash_val)

    # 去重并保持顺序
    md5_values = list(dict.fromkeys(md5_values))
    simhash_values = list(dict.fromkeys(simhash_values))

    with open(config.md5_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md5_values))
        if md5_values:
            f.write("\n")

    with open(config.simhash_path, "w", encoding="utf-8") as f:
        f.write("\n".join(simhash_values))
        if simhash_values:
            f.write("\n")


def _cleanup_simhash_chunks(source_name: str):
    """清理 simhash_chunks 目录下与 source_name 相关的遗留文件"""
    if not os.path.exists(config.simhash_chunk_dir):
        return
    candidates = [source_name, source_name + ".txt"]
    for fname in candidates:
        fpath = os.path.join(config.simhash_chunk_dir, fname)
        if os.path.exists(fpath):
            try:
                os.remove(fpath)
            except OSError:
                pass


# ==================== 知识库服务 ====================

class KnowledgeBaseService(object):
    def __init__(self):
        os.makedirs(config.persist_directory, exist_ok=True)
        self.chroma = Chroma(
            collection_name=config.collection_name,
            embedding_function=DashScopeEmbeddings(model="text-embedding-v4"),
            persist_directory=config.persist_directory,
        )
        self.spliter = RecursiveCharacterTextSplitter(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
            separators=config.separators,
            length_function=len,
        )
        # 初始化向量服务（含BM25索引）
        self.vector_service = VectorStoreService(
            embedding=DashScopeEmbeddings(model="text-embedding-v4")
        )

    def upload_by_str(self, data: str, filename: str) -> str:
        # 第一级：MD5 精确去重
        md5_hex = get_string_md5(data)
        if check_md5(md5_hex):
            return "[跳过]已经存在知识库中"

        # 第二级：SimHash 近重复检测
        simhash = SimHash(data)
        is_duplicate, min_dist = check_simhash(simhash.hex())
        if is_duplicate:
            return f"[跳过]与已有文档高度相似（文档级海明距离 {min_dist}）"

        # 分块
        if len(data) > config.max_split_char_number:
            knowledge_chunks = self.spliter.split_text(data)
        else:
            knowledge_chunks = [data]

        # 写入向量库
        metadata = {
            "source": filename,
            "create_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "operator": "xiaojiang",
        }
        self.chroma.add_texts(
            knowledge_chunks,
            metadatas=[metadata for _ in knowledge_chunks]
        )

        # 保存两层指纹 + 更新索引
        save_md5(md5_hex)
        save_simhash(simhash.hex())
        index = _load_kb_index()
        index[filename] = (md5_hex, simhash.hex())
        _save_kb_index(index)

        # 刷新BM25索引（新增文档后同步更新关键词检索能力）
        try:
            self.vector_service.refresh_bm25()
        except Exception as e:
            print(f"[警告] BM25索引刷新失败: {e}")

        return "[成功]内容已经载入向量库"

    def list_documents(self):
        """列出知识库中的所有文档（按 source 去重）"""
        try:
            result = self.chroma.get()
            ids = result.get("ids", [])
            metadatas = result.get("metadatas", [])
            if not ids:
                return []
            docs = {}
            for doc_id, meta in zip(ids, metadatas):
                if meta is None:
                    continue
                source = meta.get("source", "未知文件")
                if source not in docs:
                    docs[source] = {
                        "source": source,
                        "create_time": meta.get("create_time", "未知"),
                        "operator": meta.get("operator", "未知"),
                        "count": 0,
                        "ids": []
                    }
                docs[source]["count"] += 1
                docs[source]["ids"].append(doc_id)
            return list(docs.values())
        except Exception as e:
            return [{"error": str(e)}]

    def delete_document(self, source_name: str):
        """删除指定文件名的所有文档片段（仅删向量库）"""
        try:
            result = self.chroma.get()
            ids = result.get("ids", [])
            metadatas = result.get("metadatas", [])
            to_delete = []
            for doc_id, meta in zip(ids, metadatas):
                if meta and meta.get("source") == source_name:
                    to_delete.append(doc_id)
            if not to_delete:
                return False, f"未找到文件: {source_name}"
            self.chroma.delete(ids=to_delete)
            return True, f"已删除 {source_name}（共 {len(to_delete)} 个片段）"
        except Exception as e:
            return False, f"删除失败: {str(e)}"

    def delete_document_fully(self, source_name: str):
        """彻底删除：向量库 + MD5/SimHash/BM25 指纹全部清理"""
        # 1) 从向量库删除
        success, msg = self.delete_document(source_name)
        if not success:
            return False, msg

        # 2) 验证删除：重新初始化 Chroma 连接绕过缓存，确认已无残留
        try:
            fresh_chroma = Chroma(
                collection_name=config.collection_name,
                embedding_function=DashScopeEmbeddings(model=config.embedding_model_name),
                persist_directory=config.persist_directory,
            )
            result = fresh_chroma.get()
            ids = result.get("ids", [])
            metadatas = result.get("metadatas", [])
            remaining = [
                doc_id for doc_id, meta in zip(ids, metadatas)
                if meta and meta.get("source") == source_name
            ]
            if remaining:
                fresh_chroma.delete(ids=remaining)
            self.chroma = fresh_chroma  # 更新引用，避免后续操作读到缓存旧数据
        except Exception as e:
            print(f"[警告] 删除验证/刷新失败: {e}")

        # 3) 更新 KB 索引
        index = _load_kb_index()
        if source_name in index:
            del index[source_name]
        _save_kb_index(index)

        # 4) 重建指纹文件（清理所有残留指纹，确保与索引完全一致）
        _rebuild_fingerprints()

        # 5) 清理 simhash_chunks 遗留文件
        _cleanup_simhash_chunks(source_name)

        # 6) 刷新 BM25 索引
        try:
            self.vector_service.refresh_bm25()
        except Exception as e:
            print(f"[警告] BM25索引刷新失败: {e}")

        return True, f"已彻底删除 {source_name}（含指纹清理）"

    def get_stats(self):
        """获取知识库统计信息"""
        try:
            result = self.chroma.get()
            ids = result.get("ids", [])
            metadatas = result.get("metadatas", [])
            sources = set()
            for meta in metadatas:
                if meta:
                    sources.add(meta.get("source", "未知"))
            return {
                "total_chunks": len(ids),
                "total_files": len(sources)
            }
        except Exception:
            return {"total_chunks": 0, "total_files": 0}

if __name__ == '__main__':
    service = KnowledgeBaseService()
    r = service.upload_by_str("Jaychou", "testfile")
    print(r)
