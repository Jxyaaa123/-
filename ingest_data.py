#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
一键入库脚本：将 data/ 下所有 txt 文件导入 ChromaDB

用法: python ingest_data.py
"""
import os
import sys
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
import config_data as config
DATA_DIR = config.DATA_DIR

from knowledge_base import KnowledgeBaseService


def main():
    print("\n" + "=" * 60)
    print("  一键入库: data/*.txt → ChromaDB")
    print("=" * 60)

    # 找到所有txt文件（排除测试集json）
    txt_files = sorted([
        f for f in os.listdir(DATA_DIR)
        if f.endswith(".txt") and not f.startswith("test_")
    ])

    if not txt_files:
        print(f"\n❌ {DATA_DIR} 下没有找到 txt 文件")
        return

    print(f"\n📂 找到 {len(txt_files)} 个文件待入库:\n")
    for f in txt_files:
        print(f"   - {f}")

    # 初始化知识库服务
    kb = KnowledgeBaseService()

    # 先看看库里现在有什么
    existing = kb.list_documents()
    existing_names = set()
    if existing and not (len(existing) == 1 and "error" in existing[0]):
        for doc in existing:
            name = doc.get("source", "")
            if name:
                existing_names.add(name)
        print(f"\n📦 库中已有 {len(existing_names)} 个文档:")
        for n in sorted(existing_names):
            print(f"   - {n}")
    else:
        print("\n📦 库中目前为空")

    # 逐个入库
    print(f"\n▶ 开始入库...\n")
    success_count = 0
    skip_count = 0
    fail_count = 0

    for filename in txt_files:
        filepath = os.path.join(DATA_DIR, filename)
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                content = f.read()

            if not content.strip():
                print(f"  ⚠️  {filename}: 空文件，跳过")
                skip_count += 1
                continue

            result = kb.upload_by_str(content, filename)

            if "成功" in result or "载入" in result:
                print(f"  ✅ {filename}: {result}")
                success_count += 1
            elif "跳过" in result:
                print(f"  ⏭️  {filename}: {result}")
                skip_count += 1
            else:
                print(f"  ❌ {filename}: {result}")
                fail_count += 1

        except Exception as e:
            print(f"  ❌ {filename}: 异常 - {e}")
            fail_count += 1

    # 最终统计
    stats = kb.get_stats()
    print(f"\n{'='*60}")
    print(f"  入库完成!")
    print(f"  ✅ 成功: {success_count}")
    print(f"  ⏭️  跳过: {skip_count}")
    print(f"  ❌ 失败: {fail_count}")
    print(f"\n  📊 库状态: {stats.get('total_chunks', '?')} 个片段, {stats.get('total_files', '?')} 个文件")
    print(f"{'='*60}\n")


if __name__ == '__main__':
    main()
