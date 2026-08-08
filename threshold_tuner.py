#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
阈值调优助手：扫描不同的 GOOD/BAD 阈值组合，
找出在线下测试集上能达到最高召回率的配置。
同时对比当前配置与最优配置，明确告诉你是否需要调参。

用法: python threshold_tuner.py
输出: 终端报告 + data/threshold_tuning_report.txt

原理：
  retrieve_adaptive 的核心判断依据是向量平均距离 vs GOOD/BAD 阈值。
  本脚本在测试集上模拟不同阈值组合下的表现，找出最优配置。
  不需要重新训练模型，纯粹是超参搜索。

注意：本脚本依赖 eval_recall.py 的检索基础设施，
      运行前请确保向量库已构建完成且 test_questions.json 存在。
"""

import json
import os
import sys
import time
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_recall import (
    init_retriever, load_test_set, evaluate_one, _calc_acc, _cat_acc,
    config as eval_config,
)

REPORT_FILE = os.path.join(eval_config.BASE_DIR, "data", "threshold_tuning_report.txt")

# 搜索空间定义
GOOD_RANGE = (0.30, 0.72, 0.03)   # (起始, 结束(不含), 步长)
BAD_RANGE = (0.80, 1.55, 0.05)    # (起始, 结束(不含), 步长)
TOP_N = 5                          # 返回 Top-N 最优配置


def simulate_with_thresholds(test_data, good_threshold, bad_threshold):
    """
    用指定阈值模拟 retrieve_adaptive 的行为，计算召回率。

    模拟逻辑（与 rag.py 中 retrieve_adaptive 一致）：
    1. 先执行混合检索获取 docs + avg_distance
    2. avg_distance < good_threshold -> 直接用混合结果（算命中/未命中）
    3. avg_distance > bad_threshold -> 走 reranker 路径
    4. 中间地带 -> 算作"用混合结果但质量不确定"

    注意：这里无法真正调用 LLM 做精判（太慢且不稳定），
    所以中间地带统一按混合结果计分。这会让评估偏乐观，
    但用于相对比较不同阈值是合理的。
    """
    from langchain_community.embeddings import DashScopeEmbeddings
    from vector_stores import VectorStoreService

    vs = VectorStoreService(
        embedding=DashScopeEmbeddings(model=eval_config.embedding_model_name)
    )
    retriever_rr = vs.get_reranker_retriever()

    questions = test_data["questions"]
    results = []

    for q in questions:
        question = q["question"]

        try:
            # Step 1: 混合检索
            fused_docs, avg_distance, has_bm25_hits = vs.hybrid_search_with_scores(
                question, k=eval_config.hybrid_top_k
            )

            if not fused_docs:
                # 空结果 -> 走 reranker
                docs = retriever_rr.invoke(question)
            elif avg_distance < good_threshold:
                # 质量好 -> 直接用混合结果
                docs = fused_docs
            elif avg_distance > bad_threshold:
                # 质量差 -> 走 reranker
                docs = retriever_rr.invoke(question)
            else:
                # 中间地带 -> 用混合结果（无法模拟LLM精判）
                docs = fused_docs

            # 统计 sources
            sources = []
            for doc in docs:
                meta = doc.metadata if hasattr(doc, 'metadata') else {}
                src = meta.get("source", "")
                if src:
                    name = os.path.basename(src) if ("/" in src or "\\" in src) else src
                    sources.append(name)
            sources = list(dict.fromkeys(sources))

        except Exception as e:
            sources = []

        actual = set(sources)
        expected = set(q.get("expected_sources", []))

        if not expected:
            kb_files = set(test_data.get("knowledge_base_files", []))
            hit = not bool(actual & kb_files) if kb_files else not actual
        else:
            hit = bool(actual & expected)

        results.append({"hit": hit})

    return results


def grid_search(test_data, verbose=False):
    """
    遍历 (good, bad) 阈值空间，计算每对配置的召回率。
    返回按召回率降序排列的结果列表。
    """
    good_start, good_end, good_step = GOOD_RANGE
    bad_start, bad_end, bad_step = BAD_RANGE

    results = []
    iteration = 0

    total_comb_est = int((good_end - good_start) / good_step) * int((bad_end - bad_start) / bad_step)

    print(f"[网格搜索] GOOD范围[{good_start}, {good_end})步长{good_step}, "
          f"BAD范围[{bad_start}, {bad_end})步长{bad_step}")
    print(f"[网格搜索] 预计约{total_comb_est}组组合，正在扫描...\n")

    good_val = good_start
    while good_val < good_end:
        bad_val = bad_start
        while bad_val < bad_end:
            if good_val >= bad_val:
                bad_val += bad_step
                continue

            iteration += 1
            if verbose or iteration % 20 == 0 or iteration == 1:
                print(f"  [{iteration}] GOOD={good_val:.2f} BAD={bad_val:.2f} ...", end=" ", flush=True)

            t0 = time.time()
            sim_results = simulate_with_thresholds(test_data, good_val, bad_val)
            elapsed = time.time() - t0

            hits = sum(1 for r in sim_results if r["hit"])
            acc = hits / len(sim_results) * 100

            results.append({
                "good": round(good_val, 2),
                "bad": round(bad_val, 2),
                "hits": hits,
                "total": len(sim_results),
                "accuracy": round(acc, 2),
                "time": round(elapsed, 2),
            })

            if verbose or iteration % 20 == 0 or iteration == 1:
                print(f"{acc:.1f}% ({elapsed:.1f}s)")

            bad_val += bad_step
        good_val += good_step

    results.sort(key=lambda x: x["accuracy"], reverse=True)
    print(f"\n[网格搜索] 完成，共扫描 {iteration} 组有效配置")
    return results[:TOP_N]


def generate_tuning_report(top_configs, current_good, current_bad):
    """
    生成调优建议报告：
    - 当前配置 vs 最优配置对比
    - 如果当前配置召回率 < 最优配置-3%，提示应该调参
    - 给出具体调整建议
    """
    best = top_configs[0]
    current_acc = None

    # 在 top_configs 里找当前配置的得分
    for cfg in top_configs:
        if abs(cfg["good"] - current_good) < 0.001 and abs(cfg["bad"] - current_bad) < 0.001:
            current_acc = cfg["accuracy"]
            break

    # 如果当前配置不在 top-N 中，单独跑一次
    if current_acc is None:
        print(f"\n[单独评估] 当前配置 GOOD={current_good} BAD={current_bad}")
        test_data = load_test_set()
        cur_results = simulate_with_thresholds(test_data, current_good, current_bad)
        h = sum(1 for r in cur_results if r["hit"])
        current_acc = round(h / len(cur_results) * 100, 2)

    gap = best["accuracy"] - current_acc

    lines = []
    lines.append("=" * 70)
    lines.append("  阈值调优报告")
    lines.append(f"  时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("=" * 70)

    lines += [
        "",
        "【当前配置】",
        f"  GOOD = {current_good}, BAD = {current_bad}",
        f"  召回率 = {current_acc:.1f}%",
        "",
        f"【最优配置 (Top {TOP_N})】",
        f"  {'排名':>4} {'GOOD':>6} {'BAD':>6} {'召回率':>8} {'命中':>6} {'耗时':>6}",
        f"  {'-'*4} {'-'*5} {'-'*5} {'-'*7} {'-'*5} {'-'*5}",
    ]

    for i, cfg in enumerate(top_configs):
        mark = " <<< 当前最优" if i == 0 else ""
        lines.append(
            f"  {i+1:>4} {cfg['good']:>6.2f} {cfg['bad']:>6.2f} "
            f"{cfg['accuracy']:>7.1f}% {cfg['hits']:>5} {cfg['time']:>5.1f}s{mark}"
        )

    lines += ["", "=" * 70, "【调优结论】", ""]

    if gap > 3:
        lines += [
            f"[建议调整] 当前召回率 {current_acc:.1f}% vs 最优 {best['accuracy']:.1f}%，差距 {gap:.1f}%。",
            "",
            f"推荐操作：",
            f"  config_data.py 中修改以下两行：",
            f"    retrieval_good_threshold = {best['good']}   # 原 {current_good}",
            f"    retrieval_bad_threshold = {best['bad']}     # 原 {current_bad}",
            "",
            f"预期效果：召回率提升约 +{gap:.1f}%。",
            f"修改后请重新运行 python eval_recall.py 验证。",
        ]
    elif gap > 0:
        lines += [
            f"[可微调] 当前召回率 {current_acc:.1f}% vs 最优 {best['accuracy']:.1f}%，差距仅 {gap:.1f}%。",
            "",
            f"当前配置已经接近最优。如果追求极致可以调整为：",
            f"  GOOD={best['good']}, BAD={best['bad']} (预期+{gap:.1f}%)",
            f"但不调整也可以接受，影响很小。",
        ]
    else:
        lines += [
            f"[无需调整] 当前配置已达到或接近最优水平。",
            f"  召回率: {current_acc:.1f}% (最优: {best['accuracy']:.1f}%)",
            f"  无需修改阈值参数。",
        ]

    # 分类别详情
    lines += ["", "=" * 70, "【分类别表现（最优配置 vs 当前配置）】", ""]
    test_data = load_test_set()
    best_results = simulate_with_thresholds(test_data, best["good"], best["bad"])
    cur_results = simulate_with_thresholds(test_data, current_good, current_bad)

    labels = {"positive": "正向(服装)", "negative": "负向(干扰)", "boundary": "边界(混淆)"}
    lines.append(f"  {'类别':<14} {'最优':>8} {'当前':>8} {'差距':>8}")
    lines.append(f"  {'-'*14} {'-'*7} {'-'*7} {'-'*7}")

    questions = test_data["questions"]
    for cat in ["positive", "negative", "boundary"]:
        label = labels.get(cat, cat)
        cat_idx = [i for i, q in enumerate(questions) if q.get("category") == cat]

        if cat_idx:
            b_acc = sum(best_results[i]["hit"] for i in cat_idx) / len(cat_idx) * 100
            c_acc = sum(cur_results[i]["hit"] for i in cat_idx) / len(cat_idx) * 100
            lines.append(f"  {label:<14} {b_acc:>7.1f}% {c_acc:>7.1f}% {b_acc-c_acc:>+7.1f}%")

    lines += ["", "=" * 70, "  报告结束", "=" * 70]

    report = "\n".join(lines)
    os.makedirs(os.path.dirname(REPORT_FILE), exist_ok=True)
    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        f.write(report)

    return report


def main():
    print("\n" + "=" * 60)
    print("  阈值调优助手")
    print("  扫描 GOOD/BAD 阈值空间，寻找最优配置")
    print("=" * 60)

    test_file = os.path.join(eval_config.DATA_DIR, "test_questions.json")
    if not os.path.exists(test_file):
        print(f"\n[ERROR] 找不到测试集: {test_file}\n  先运行: python generate_test_set.py")
        return

    test_data = load_test_set()
    current_good = eval_config.retrieval_good_threshold
    current_bad = eval_config.retrieval_bad_threshold

    print(f"\n[当前配置] GOOD={current_good}, BAD={current_bad}")
    print(f"[测试集] {len(test_data['questions'])} 题\n")

    # 执行网格搜索
    top_configs = grid_search(test_data, verbose=False)

    # 生成报告
    report = generate_tuning_report(top_configs, current_good, current_bad)
    print(f"\n\n{report}")
    print(f"\n[报告已保存] {REPORT_FILE}")


if __name__ == "__main__":
    main()
