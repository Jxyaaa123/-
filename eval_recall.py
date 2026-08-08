#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RAG召回准确率 自动评估脚本（适配你的 RagService + VectorStoreService）
用法: python eval_recall.py
输出: data/eval_report.txt + retrieval_policy.json（供线上RagService读取）
"""
import json
import os
import sys
import time
from datetime import datetime
from langchain_community.embeddings import DashScopeEmbeddings
from vector_stores import VectorStoreService
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config_data as config
BASE_DIR = config.BASE_DIR
DATA_DIR = config.DATA_DIR
TEST_FILE = os.path.join(DATA_DIR, "test_questions.json")
REPORT_FILE = os.path.join(BASE_DIR, "report", "eval_report.txt")
TOP_K = config.eval_recall_top_k


def init_retriever(use_hybrid=False, use_reranker=False, score_threshold=None):
    """
    初始化检索器

    Args:
        use_hybrid:    True=使用混合检索(向量+BM25+RRF)
        use_reranker:  True=使用 LLM 重排精过滤（覆盖 use_hybrid）
        score_threshold: 向量距离阈值，最佳匹配距离超过此值则拒绝返回（视为无关查询）
                         默认 = config.retrieval_bad_threshold
    """
    if score_threshold is None:
        score_threshold = config.retrieval_bad_threshold

    sys.path.insert(0, BASE_DIR)
    vs = VectorStoreService(
        embedding=DashScopeEmbeddings(model=config.embedding_model_name)
    )
    # 懒初始化 reranker（需要 LLM，比较重）
    _reranker = None

    def _get_reranker():
        nonlocal _reranker
        if _reranker is None:
            _reranker = vs.get_reranker_retriever()
        return _reranker

    def retrieve(question: str) -> dict:
        """调用检索接口，返回 source 文件名列表"""
        try:
            if use_reranker:
                docs = _get_reranker().invoke(question)
            else:
                # 先获取向量相似度分数，判断查询是否与知识库相关
                vec_results = vs.vector_store.similarity_search_with_score(question, k=TOP_K)
                if not vec_results:
                    return {"sources": [], "count": 0}

                # 核心：最佳匹配距离超过阈值 -> 查询与知识库无关，拒绝返回
                best_distance = vec_results[0][1]
                if best_distance > score_threshold:
                    return {"sources": [], "count": 0}

                if use_hybrid:
                    # 混合检索（向量+BM25+RRF融合）
                    docs = vs.hybrid_search(question, k=TOP_K)
                else:
                    # 纯向量检索
                    docs = [doc for doc, _ in vec_results]

            sources = []
            for doc in docs:
                meta = doc.metadata if hasattr(doc, 'metadata') else {}
                src = meta.get("source", "")
                if src:
                    name = os.path.basename(src) if ("/" in src or "\\" in src) else src
                    sources.append(name)

            return {"sources": list(dict.fromkeys(sources)), "count": len(sources)}
        except Exception as e:
            return {"sources": [], "count": 0, "error": str(e)}

    return retrieve


def load_test_set():
    with open(TEST_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


_KB_FILES = None


def _get_kb_files(test_data):
    """获取测试集中定义的知识库文件列表（全局缓存）"""
    global _KB_FILES
    if _KB_FILES is None:
        _KB_FILES = set(test_data.get("knowledge_base_files", []))
    return _KB_FILES


def evaluate_one(q, retriever, test_data=None):
    start = time.time()
    result = retriever(q["question"])
    elapsed = time.time() - start

    actual = set(result.get("sources", []))
    expected = set(q.get("expected_sources", []))

    if not expected:
        # 负向题：检索器已通过距离阈值过滤，不应命中知识库文件
        # 双重检查：确认 actual 没有包含知识库文件
        kb_files = _get_kb_files(test_data) if test_data else set()
        hit = not bool(actual & kb_files) if kb_files else not actual
    else:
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

        res = evaluate_one(q, retriever, test_data=test_data)
        res.update({"id": qid, "question": q["question"], "category": cat})
        results.append(res)

        status = "[OK]" if res["hit"] else "[FAIL]"
        print(f"{status} ({res['time']}s, 召回{res['retrieved_count']}条)")

    return results


def generate_report(results, mode_label=""):
    lines = [("=" * 70)]
    lines.append(f"  RAG 召回准确率评估报告 {mode_label}")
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
                f"  [FAIL] {r['id']} [{r['category']}]",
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
    lines += ["=" * 70, "【全部明细]", ""]
    for r in results:
        s = "[OK]" if r["hit"] else "[FAIL]"
        act = ",".join(r["actual"]) if r["actual"] else "(空)"
        lines.append(f"  {s} {r['id']:<8} [{r['category']:<10}] {r['question'][:48]}")
        lines.append(f"       -> {act}")

    lines += ["", "=" * 70, "  报告结束", "=" * 70]

    report = "\n".join(lines)
    os.makedirs(os.path.dirname(REPORT_FILE), exist_ok=True)
    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        f.write(report)
    return report


def _calc_acc(results):
    """从评估结果计算命中数和准确率"""
    hits = sum(1 for r in results if r["hit"])
    return hits, hits / len(results) * 100


def _cat_acc(results, cat: str):
    """计算某个分类的准确率"""
    items = [r for r in results if r["category"] == cat]
    if not items:
        return 0.0
    return sum(1 for r in items if r["hit"]) / len(items) * 100


# ==================== 策略文件写入（供线上 RagService 读取）===================

MODE_MAP = {"向量": "vector", "混合": "hybrid", "Reranker": "reranker"}
MODE_MAP_REVERSE = {v: k for k, v in MODE_MAP.items()}


def _generate_threshold_suggestion(acc_dict, best_mode_key):
    """
    根据各模式召回率，给出 GOOD/BAD 阈值调整建议。

    核心逻辑：
    - 如果向量模式本身就能到85%，说明数据质量好、查询匹配度高，
      可以适当放宽GOOD阈值（让更多请求直接走快速路径），减少不必要的reranker调用。
    - 如果只有混合或reranker才到85%，说明向量单独不够可靠，
      需要收紧GOOD阈值（让系统更早走混合/reranker），避免用低质量向量结果回答用户。
    - 具体调整幅度基于当前值偏移 +/- 0.05 ~ 0.1，不会剧烈变动。
    """
    vec_acc = acc_dict.get("向量", 0)
    hyb_acc = acc_dict.get("混合", 0)
    rr_acc = acc_dict.get("Reranker", 0)

    current_good = config.retrieval_good_threshold   # 默认 0.5
    current_bad = config.retrieval_bad_threshold       # 默认 1.2

    rec_good = current_good
    rec_bad = current_bad
    reason_parts = []

    if vec_acc >= 85:
        # 向量本身就够强，可以放宽GOOD让更多请求走快速路径
        rec_good = min(round(current_good + 0.08, 2), 0.70)
        reason_parts.append(
            f"向量召回率{vec_acc:.1f}%>=85%，"
            f"可放宽GOOD至{rec_good}减少reranker调用"
        )
    elif hyb_acc >= 85:
        # 混合够但向量不够，说明需要更积极地走混合而非纯向量
        rec_good = max(round(current_good - 0.05, 2), 0.30)
        rec_bad = max(round(current_bad - 0.05, 2), 0.9)
        reason_parts.append(
            f"向量{vec_acc:.1f}%<85%但混合{hyb_acc:.1f}%>=85%，"
            f"收紧阈值促进入混合分支"
        )
    elif rr_acc and rr_acc >= 85:
        # 只有reranker够，应该更积极地触发重排
        rec_good = max(round(current_good - 0.08, 2), 0.25)
        rec_bad = max(round(current_bad - 0.10, 2), 0.8)
        reason_parts.append(
            f"仅Reranker{rr_acc:.1f}%>=85%，"
            f"需大幅收紧阈值尽早触发reranker"
        )
    else:
        # 都没到85%，给保守建议
        rec_good = max(round(current_good - 0.03, 2), 0.35)
        rec_bad = max(round(current_bad - 0.03, 2), 1.0)
        reason_parts.append("所有模式均未达85%，保守微调阈值")

    reason = "；".join(reason_parts)

    return {
        "current_good": current_good,
        "current_bad": current_bad,
        "recommended_good": rec_good,
        "recommended_bad": rec_bad,
        "reason": reason,
    }


def _build_verdict(best_mode_key, best_acc, suggestion):
    """生成人类可读的策略结论"""
    mode_cn = best_mode_key
    mode_en = MODE_MAP.get(best_mode_key, best_mode_key)

    if best_acc >= 85:
        verdict = (
            f"[OK] {mode_cn}检索达到{best_acc:.1f}%，"
            f"线上默认用{mode_en}模式。"
            f"建议GOOD={suggestion['recommended_good']} "
            f"BAD={suggestion['recommended_bad']}"
        )
    else:
        verdict = (
            f"[WARN] 所有模式均未达85%，最强为{mode_cn}({best_acc:.1f}%)。"
            f"线上将使用{mode_en}作为默认模式并保留降级机制。"
            f"建议检查测试集合理性或考虑扩充知识库。"
        )
    return verdict


def _write_policy_file(modes_ran, acc_dict, test_data):
    """
    将线下评估结论写入 retrieval_policy.json，供 rag.py 线上加载。

    此函数在每次 eval_recall.py main() 执行完毕后调用，
    是离线评估与在线推理之间的唯一桥梁。
    数据库无大变动时无需重复跑评估，策略文件会一直生效。
    """
    # 确定最佳模式：第一个达到85%的，否则取最后一个（最强的）
    best_mode_key = None
    for mode in modes_ran:
        if acc_dict[mode] >= 85:
            best_mode_key = mode
            break
    if best_mode_key is None:
        best_mode_key = modes_ran[-1] if modes_ran else "混合"

    best_acc = acc_dict.get(best_mode_key, 0)
    suggestion = _generate_threshold_suggestion(acc_dict, best_mode_key)
    verdict = _build_verdict(best_mode_key, best_acc, suggestion)

    policy = {
        "eval_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "best_mode": MODE_MAP.get(best_mode_key, best_mode_key),
        "best_mode_cn": best_mode_key,
        "recall_rates": {k: round(v, 1) for k, v in acc_dict.items() if v is not None},
        "threshold_suggestion": suggestion,
        "total_questions": len(test_data.get("questions", [])),
        "verdict": verdict,
    }

    policy_dir = os.path.dirname(config.retrieval_policy_path)
    if policy_dir:
        os.makedirs(policy_dir, exist_ok=True)
    with open(config.retrieval_policy_path, "w", encoding="utf-8") as f:
        json.dump(policy, f, ensure_ascii=False, indent=2)

    print(f"\n[策略已写入] {config.retrieval_policy_path}")
    print(f"  推荐模式: {best_mode_key} ({best_acc:.1f}%)")
    print(f"  结论: {verdict}")
    print(
        f"  阈值建议: GOOD {suggestion['current_good']} -> {suggestion['recommended_good']}, "
        f"BAD {suggestion['current_bad']} -> {suggestion['recommended_bad']}"
    )


def _build_comparison_report(results_vec, results_hyb, results_rr, test_data):
    """生成三模式合并报告文本（含对比总结）"""
    t = len(results_vec)
    h_v, a_v = _calc_acc(results_vec)
    h_h, a_h = _calc_acc(results_hyb)
    h_r, a_r = _calc_acc(results_rr)

    lines = ["=" * 70]
    lines.append("  RAG 召回准确率评估报告（三模式完整对比）")
    lines.append(f"  时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"  Top-K: {TOP_K} | 总题数: {t}")
    lines.append("=" * 70)

    # 三模式总体
    labels_mode = {"纯向量检索": a_v, "混合检索": a_h, "Reranker精排": a_r}
    for name, acc in labels_mode.items():
        lines += ["", f"  {name}: {acc:.1f}%"]

    # 对比表
    lines += ["", "", "【三模式对比总结】", ""]
    lines.append(f"  {'模式':<18} {'命中':>5} {'准确率':>9} {'vs 基线':>10}")
    lines.append(f"  {'-'*18} {'-'*5} {'-'*9} {'-'*10}")
    lines.append(f"  {'纯向量检索':<18} {h_v:>5} {a_v:>8.1f}% {'--':>10}")
    lines.append(f"  {'混合检索':<18} {h_h:>5} {a_h:>8.1f}% {a_h - a_v:>+8.1f}%")
    lines.append(f"  {'Reranker精排':<18} {h_r:>5} {a_r:>8.1f}% {a_r - a_v:>+8.1f}%")

    # 分类别对比
    lines += ["", f"  {'分类别对比':^48}", f"  {'-'*48}"]
    for cat in ["positive", "negative", "boundary"]:
        label = {"positive": "正向(服装)", "negative": "负向(干扰)", "boundary": "边界(混淆)"}[cat]
        cv = _cat_acc(results_vec, cat)
        ch = _cat_acc(results_hyb, cat)
        cr = _cat_acc(results_rr, cat)
        lines.append(f"  {label:<12} 向量:{cv:>5.1f}% -> 混合:{ch:>5.1f}% -> Reranker:{cr:>5.1f}%")

    # 未命中汇总（跨模式）
    all_fail = {}
    for r in results_vec:
        if not r["hit"]:
            all_fail.setdefault(r["id"], {})["向量"] = "[FAIL]"
    for r in results_hyb:
        if not r["hit"]:
            all_fail.setdefault(r["id"], {})["混合"] = "[FAIL]"
    for r in results_rr:
        if not r["hit"]:
            all_fail.setdefault(r["id"], {})["Reranker"] = "[FAIL]"

    if all_fail:
        lines += ["", "", f"【跨模式未命中汇总】（{len(all_fail)} 题至少有一种模式未命中）", ""]
        for q in test_data.get("questions", []):
            qid = q["id"]
            if qid not in all_fail:
                continue
            fail_modes = all_fail[qid]
            marks = {
                "向量": "[FAIL]" if fail_modes.get("向量") else "[OK]",
                "混合": "[FAIL]" if fail_modes.get("混合") else "[OK]",
                "Reranker": "[FAIL]" if fail_modes.get("Reranker") else "[OK]",
            }
            expected = q.get("expected_sources", [])
            lines.append(f"  {qid} [{q['category']}] {q['question'][:40]}")
            lines.append(f"      期望来源: {expected if expected else '(空)'}")
            lines.append(f"      向量:{marks['向量']} 混合:{marks['混合']} Reranker:{marks['Reranker']}")
            lines.append("")

    lines += ["", "=" * 70, "  报告结束", "=" * 70]
    return "\n".join(lines)


def _write_final_report(test_data, results_vec, results_hyb, results_rr, modes_ran):
    """写入最终对比报告 + 策略文件"""
    all_results = {"向量": results_vec, "混合": results_hyb, "Reranker": results_rr}
    accs = {m: _calc_acc(all_results[m])[1] for m in modes_ran}
    cascade_mode = modes_ran[-1]
    cascade_acc = accs[cascade_mode]

    lines = ["=" * 70]
    lines.append("  RAG 召回准确率评估报告（级联对比）")
    lines.append(f"  时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"  Top-K: {TOP_K} | 总题数: {len(results_vec)}")
    lines.append("=" * 70)
    lines += ["", "【各模式准确率】", ""]
    for m in modes_ran:
        h, a = _calc_acc(all_results[m])
        lines.append(f"  {m:<10} {a:>6.1f}% ({h}/{len(results_vec)})")

    # 分类别对比
    lines += ["", "【分类别对比】",
              f"  {'类别':<12} {'  '.join(f'{m:>8}' for m in modes_ran)}",
              f"  {'-'*12} {'  '.join('-'*8 for _ in modes_ran)}"]
    for cat in ["positive", "negative", "boundary"]:
        label = {"positive": "正向(服装)", "negative": "负向(干扰)", "boundary": "边界(混淆)"}[cat]
        vals = [f"{_cat_acc(all_results[m], cat):>7.1f}%" for m in modes_ran]
        lines.append(f"  {label:<12} {'  '.join(vals)}")

    # 级联结果
    lines += ["", "【级联策略说明】",
              f"  模式链路: {' -> '.join(modes_ran)}",
              f"  最终采用: {cascade_mode}（准确率 {cascade_acc:.1f}%）",
              f"  规则: 前一模式 < 85% 时自动升级到下一模式"]

    # 最终模式未命中明细
    failures = [r for r in all_results[cascade_mode] if not r["hit"]]
    if failures:
        lines += ["", f"【{cascade_mode}模式未命中明细】({len(failures)} 题)", ""]
        for r in failures:
            exp = r["expected"] if r["expected"] else "(空)"
            act = r["actual"] if r["actual"] else "(空)"
            lines += [
                f"  [FAIL] {r['id']} [{r['category']}] {r['question'][:40]}",
                f"      期望: {exp} | 实际: {act}",
                "",
            ]

    lines += ["", "=" * 70, "  报告结束", "=" * 70]
    report = "\n".join(lines)
    os.makedirs(os.path.dirname(REPORT_FILE), exist_ok=True)
    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"\n[最终报告] {REPORT_FILE}")

    # ========== 写入策略文件（核心新增） ==========
    _write_policy_file(modes_ran, accs, test_data)


def main():
    print("\n" + "=" * 60)
    print("  RAG 召回准确率 自动评估（级联对比）")
    print("=" * 60)

    if not os.path.exists(TEST_FILE):
        print(f"\n[ERROR] 找不到测试集: {TEST_FILE}\n  先运行: python generate_test_set.py")
        return

    test_data = load_test_set()
    test_questions = test_data["questions"]
    total_q = len(test_questions)
    print(f"\n[测试集] {total_q} 题")
    print(
        "  说明：负向题（25题）期望召回为空，向量/混合检索固定返回 top-{TOP_K} 条\n"
        "       导致负向题必然判FAIL且拉低总准确率，只有 Reranker 能通过 LLM 过滤掉无关文档\n"
        "       因此采用级联策略：向量->混合->Reranker，只在精度不足时升级\n"
    )

    # 预计算结果缓存，避免 reranker 跑完才出报告
    results_vec, results_hyb, results_rr = None, None, None
    modes_ran = []

    # ========== 第一轮：纯向量检索（基线） ==========
    print("=" * 60)
    print("[模式1] 纯向量检索 (similarity_search) ...")
    try:
        retriever_vec = init_retriever(use_hybrid=False)
    except Exception as e:
        print(f"\n[ERROR] 初始化失败: {e}")
        return

    results_vec = run_evaluation(test_data, retriever_vec)
    modes_ran.append("向量")
    h_v, a_v = _calc_acc(results_vec)
    generate_report(results_vec, "[纯向量]")

    print(f"\n  -> 纯向量准确率: {a_v:.1f}%")
    if a_v >= 85:
        print(f"\n  [OK] 纯向量已达到 85% 阈值，跳过混合检索 & Reranker！\n")
        results_hyb = results_rr = []
        _write_final_report(test_data, results_vec, [], [], modes_ran)
        return

    # ========== 第二轮：混合检索（向量+BM25+RRF） ==========
    print("\n" + "=" * 60)
    print(f"[模式2] 混合检索 (向量+BM25+RRF, k={config.rrf_k_constant}) ...")
    retriever_hyb = init_retriever(use_hybrid=True)
    results_hyb = run_evaluation(test_data, retriever_hyb)
    modes_ran.append("混合")
    h_h, a_h = _calc_acc(results_hyb)
    generate_report(results_hyb, "[混合检索]")

    print(f"\n  -> 混合检索准确率: {a_h:.1f}%")
    if a_h >= 85:
        print(f"\n  [OK] 混合检索已达到 85% 阈值，跳过 Reranker！\n")
        results_rr = []
        _write_final_report(test_data, results_vec, results_hyb, [], modes_ran)
        return

    # ========== 第三轮：带 Reranker（LLM 精排过滤） ==========
    print("\n" + "=" * 60)
    print(f"[模式3] 带 Reranker (粗召回{config.reranker_top_k}->LLM精排) ...")
    retriever_rr = init_retriever(use_reranker=True)
    results_rr = run_evaluation(test_data, retriever_rr)
    modes_ran.append("Reranker")
    h_r, a_r = _calc_acc(results_rr)
    generate_report(results_rr, "[Reranker]")

    print(f"\n  -> Reranker 准确率: {a_r:.1f}%")
    print(
        f"\n  向量 ({a_v:.1f}%) 和混合 ({a_h:.1f}%) 均未达 85%，"
        f"最终以 Reranker 结果为准\n"
    )

    # ========== 写入最终报告 + 策略文件 ==========
    _write_final_report(test_data, results_vec, results_hyb, results_rr, modes_ran)


if __name__ == '__main__':
    main()
