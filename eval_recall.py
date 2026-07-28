#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RAG召回准确率 自动评估脚本（适配你的 RagService + VectorStoreService）

用法: python eval_recall.py
输出: data/eval_report.txt
"""

import json
import os
import sys
import time
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
TEST_FILE = os.path.join(DATA_DIR, "test_questions.json")
REPORT_FILE = os.path.join(DATA_DIR, "eval_report.txt")
TOP_K = 5


def init_retriever():
    """
    初始化检索器 —— 直接用你的 VectorStoreService 做相似度搜索
    不需要 LLM / 不消耗 token，只测召回
    """
    sys.path.insert(0, BASE_DIR)

    import config_data as config
    from langchain_community.embeddings import DashScopeEmbeddings
    from vector_stores import VectorStoreService

    vs = VectorStoreService(
        embedding=DashScopeEmbeddings(model=config.embedding_model_name)
    )
    vector_store = vs.vector_store

    def retrieve(question: str) -> dict:
        """调用你的向量库 similarity_search，返回 source 文件名列表"""
        try:
            docs_with_scores = vector_store.similarity_search_with_score(question, k=TOP_K)
            sources = []
            for doc, score in docs_with_scores:
                meta = doc.metadata if hasattr(doc, 'metadata') else {}
                src = meta.get("source", "")
                if src:
                    # 只取文件名（去掉路径前缀）
                    name = os.path.basename(src) if ("/" in src or "\\" in src) else src
                    sources.append(name)
            return {"sources": list(dict.fromkeys(sources)), "count": len(sources)}
        except Exception as e:
            return {"sources": [], "count": 0, "error": str(e)}

    return retrieve


def load_test_set():
    with open(TEST_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def evaluate_one(q, retriever):
    start = time.time()
    result = retriever(q["question"])
    elapsed = time.time() - start

    actual = set(result.get("sources", []))
    expected = set(q.get("expected_sources", []))

    hit = bool(actual & expected)
    return {
        "hit": hit,
        "expected": sorted(expected),
        "actual": sorted(actual),
        "missed": sorted(expected - actual),
        "extra": sorted(actual - expected),
        "time": round(elapsed, 3),
        "retrieved_count": result.get("count", 0),
    }


def run_evaluation(test_data, retriever):
    questions = test_data["questions"]
    results = []
    total = len(questions)

    for i, q in enumerate(questions):
        cat = q.get("category", "?")
        qid = q.get("id", f"Q{i+1}")
        print(f"  [{i+1}/{total}] {qid} ({cat}): {q['question'][:45]}...", end=" ", flush=True)

        res = evaluate_one(q, retriever)
        res.update({"id": qid, "question": q["question"], "category": cat})
        results.append(res)

        status = "✅" if res["hit"] else "❌"
        print(f"{status} ({res['time']}s, 召回{res['retrieved_count']}条)")

    return results


def generate_report(results):
    lines = [("=" * 70)]
    lines.append("  RAG 召回准确率评估报告")
    lines.append(f"  时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"  Top-K: {TOP_K}")
    lines.append("=" * 70)

    total = len(results)
    hits = sum(1 for r in results if r["hit"])
    acc = hits / total * 100 if total else 0
    avg_t = sum(r["time"] for r in results) / total if total else 0

    lines += [
        "",
        "【总体结果】",
        f"  总题数:   {total}",
        f"  命中:     {hits}",
        f"  未命中:   {total - hits}",
        f"  准确率:   {acc:.1f}%",
        f"  平均耗时: {avg_t:.3f}s/题",
        "",
        "=" * 70,
        "【分类统计】",
        f"  {'类别':<14} {'总数':>5} {'命中':>5} {'准确率':>9}",
        f"  {'-'*14} {'-'*5} {'-'*5} {'-'*9}",
    ]

    cat_stats = {}
    for r in results:
        c = r["category"]
        cat_stats.setdefault(c, {"total": 0, "hit": 0})
        cat_stats[c]["total"] += 1
        if r["hit"]:
            cat_stats[c]["hit"] += 1

    labels = {"positive": "正向(服装)", "negative": "负向(干扰)", "boundary": "边界(混淆)"}
    for cat in ["positive", "negative", "boundary"]:
        if cat in cat_stats:
            s = cat_stats[cat]
            p = s["hit"] / s["total"] * 100
            lines.append(f"  {labels.get(cat,cat):<14} {s['total']:>5} {s['hit']:>5} {p:>8.1f}%")

    lines += [""]

    # 失败详情
    failures = [r for r in results if not r["hit"]]
    if failures:
        lines += ["=" * 70, f"【未命中详情】({len(failures)} 题)", ""]
        for r in failures:
            lines += [
                f"  ❌ {r['id']} [{r['category']}]",
                f"     问题:     {r['question']}",
                f"     期望来源: {r['expected']}",
                f"     实际召回: {r['actual'] if r['actual'] else '(空)'}",
            ]
            if r["missed"]:
                lines.append(f"     缺失:     {r['missed']}")
            if r["extra"]:
                lines.append(f"     多余:     {r['extra']}")
            lines.append("")

    # 全部明细
    lines += ["=" * 70, "【全部明细】", ""]
    for r in results:
        s = "✅" if r["hit"] else "❌"
        act = ",".join(r["actual"]) if r["actual"] else "(空)"
        lines.append(f"  {s} {r['id']:<8} [{r['category']:<10}] {r['question'][:48]}")
        lines.append(f"       → {act}")

    lines += ["", "=" * 70, "  报告结束", "=" * 70]

    report = "\n".join(lines)
    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        f.write(report)
    return report


def main():
    print("\n" + "=" * 60)
    print("  RAG 召回准确率 自动评估")
    print("=" * 60)

    if not os.path.exists(TEST_FILE):
        print(f"\n❌ 找不到测试集: {TEST_FILE}\n   先运行: python generate_test_set.py")
        return

    test_data = load_test_set()
    print(f"\n📂 测试集: {test_data['meta']['total_questions']} 题")

    print("\n🔍 初始化向量检索...")
    try:
        retriever = init_retriever()
        print("   ✅ 就绪 (similarity_search, 不消耗LLM token)")
    except Exception as e:
        print(f"\n❌ 初始化失败: {e}")
        print("   确认此脚本和 rag.py 同级目录，且 config_data.py 配置正确")
        return

    print(f"\n▶ 开始评估 (top_k={TOP_K}):\n")
    results = run_evaluation(test_data, retriever)
    report = generate_report(results)

    total = len(results)
    hits = sum(1 for r in results if r["hit"])
    acc = hits / total * 100

    print(f"\n{'='*60}")
    print(f"  ✅ 完成! 准确率: {acc:.1f}% ({hits}/{total})")
    print(f"  📄 报告: {REPORT_FILE}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
