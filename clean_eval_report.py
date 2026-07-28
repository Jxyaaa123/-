#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
一键清理：从向量库中彻底删除指定文件的所有文档（含指纹清理）
防止一键入库的时候错误把报告输入进去，污染知识库用来定点删除

用法: python clean_eval_report.py [目标文件名] [--force]
  目标文件名   = 默认 eval_report.txt，可自定义其他文件名
  --force     = 确认删除（不加参数为预览模式）
"""

import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
import config_data as config


def main():
    import argparse
    parser = argparse.ArgumentParser(description="彻底清理知识库中的指定文件（含MD5/SimHash指纹）")
    parser.add_argument("target", nargs="?", default="eval_report.txt", help="要清理的文件名（默认: eval_report.txt）")
    parser.add_argument("--force", action="store_true", help="确认执行彻底删除")
    args = parser.parse_args()

    TARGET_FILE = args.target

    print("\n" + "=" * 60)
    print(f"  彻底清理目标: {TARGET_FILE}")
    print("  （将同时清理：向量库 + MD5指纹 + SimHash指纹 + KB索引 + BM25索引）")
    print("=" * 60)

    # 使用 KnowledgeBaseService 的完整删除方法
    from knowledge_base import KnowledgeBaseService

    kb = KnowledgeBaseService()

    # 先预览：检查库里是否存在该文件
    existing = kb.list_documents()
    target_docs = [d for d in existing if d.get("source") == TARGET_FILE]

    if not target_docs:
        # 再尝试模糊匹配（文件名包含关系）
        target_docs = [d for d in existing if TARGET_FILE in d.get("source", "")]

    if not target_docs:
        print(f"\n  ✅ 库中没有找到 '{TARGET_FILE}'，无需清理！")
        return

    chunk_count = sum(d.get("count", 0) for d in target_docs)
    print(f"\n  找到 {len(target_docs)} 个匹配文档，共 {chunk_count} 个片段:")
    for doc in target_docs:
        print(f"     - {doc['source']} ({doc.get('count', 0)} 片段)")

    if not args.force:
        print(f"\n  🔍 预览模式 — 以上内容将被【彻底删除】（含指纹清理）")
        print(f"  💡 确认删除请运行:")
        print(f"     python {os.path.basename(__file__)} {TARGET_FILE} --force")
        return

    # 执行彻底删除（调用 delete_document_fully 方法）
    print(f"\n  🗑️  正在彻底删除（含指纹清理）...")
    for doc in target_docs:
        source_name = doc["source"]
        success, msg = kb.delete_document_fully(source_name)
        if success:
            print(f"  ✅ {msg}")
        else:
            print(f"  ⚠️  {msg}")

    # 最终验证
    stats = kb.get_stats()
    print(f"\n{'='*60}")
    print(f"  ✅ 彻底清理完成!")
    print(f"  📊 当前库状态: {stats.get('total_chunks', '?')} 个片段, {stats.get('total_files', '?')} 个文件")
    print(f"  💡 该文件现在可以重新入库，不会再被跳过！")
    print(f"{'='*60}\n")


if __name__ == '__main__':
    main()
