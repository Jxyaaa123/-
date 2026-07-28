"""
RAGAS评估模块 - 对RAG系统进行自动化评估

面试要点：
- RAGAS通过四个指标量化评估RAG系统效果
- context_precision: 检索到的内容有多少真正相关（越高越好）
- context_recall: 标准答案的信息是否都被检索到了（越高越好）
- faithfulness: 生成的答案是否忠于检索内容，有没有编造（越高越好）
- answer_relevancy: 生成的答案和问题有多相关（越高越好）
- 通过评估闭环实现数据驱动的迭代优化，而不是凭感觉调参数

使用方式：
    python eval_ragas.py
"""

from datasets import Dataset
import os
import sys

# 确保能导入项目模块
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def prepare_test_cases():
    """
    准备测试数据集
    
    重要：test_cases需要根据你的知识库实际内容来定制！
    ground_truth需要是你知识库中确实存在的正确答案。
    
    建议：准备5-10条测试问答对，覆盖知识库的不同主题。
    """
    test_cases = [
        # ====== 根据教务通知知识库实际内容定制的测试用例 ======
        # 每条ground_truth均可在教务通知汇总.txt中找到依据
        {
            "question": "2024-2025学年第二学期选课时间是什么时候？",
            "ground_truth": "预选阶段为2025年2月24日至28日，正选阶段为3月3日至7日，补退选阶段为3月10日至14日。"
        },
        {
            "question": "本科生每学期选课学分上限是多少？",
            "ground_truth": "本科生每学期选修学分上限为30学分，下限为12学分（毕业班学生除外）。"
        },
        {
            "question": "国家奖学金金额是多少？评选比例是多少？",
            "ground_truth": "国家奖学金金额为20000元/人，评选比例约为全日制本科生的2‰。"
        },
        {
            "question": "图书馆考试周期间几点闭馆？",
            "ground_truth": "考试周期间（第16-18周）延长至23:00闭馆。"
        },
        {
            "question": "硕士复试分数线是多少？总成绩怎么计算？",
            "ground_truth": "学术学位硕士总分不低于320分；总成绩 = 初试成绩÷5×60% + 复试成绩×40%。"
        },
        {
            "question": "校园网高级套餐多少钱？有什么限制？",
            "ground_truth": "高级套餐50元/月，不限流量，限速100Mbps。"
        },
        {
            "question": "宿舍门禁时间是什么？",
            "ground_truth": "周日 至周四 23:30门禁，周五周六 00:30门禁。"
        },
        {
            "question": "论文查重重复率要求是多少？超了怎么办？",
            "ground_truth": "重复率要求不超过30%，超过30%的论文需修改后重新检测。"
        },
    ]
    return test_cases


def run_evaluation(use_reranker=False, use_rewrite=False):
    """
    运行RAGAS评估
    
    Args:
        use_reranker: 是否使用带Reranker的增强版检索
        use_rewrite: 是否启用Query改写
    
    Returns:
        RAGAS评估结果DataFrame
    """
    from ragas import evaluate
    from ragas.metrics import (
        context_precision,
        context_recall,
        faithfulness,
        answer_relevancy,
    )
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings
    
    # 导入RAG服务
    from rag import RagService
    
    # 配置通义千问作为评估用的LLM（RAGAS内部需要LLM来打分）
    # 注意：这里用的是OpenAI兼容接口，通义千问支持该接口
    eval_llm = ChatOpenAI(
        model="qwen-plus",
        openai_api_key=os.getenv("DASHSCOPE_API_KEY", ""),
        openai_api_base="https://dashscope.aliyuncs.com/compatible-mode/v1",
        temperature=0  # 评估任务必须是确定性的
    )
    
    eval_embeddings = OpenAIEmbeddings(
        model="text-embedding-v4",
        openai_api_key=os.getenv("DASHSCOPE_API_KEY", ""),
        openai_api_base="https://dashscope.aliyuncs.com/compatible-mode/v1"
    )
    
    # 初始化RAG服务
    rag_service = RagService()
    
    # 根据配置选择使用的链路
    if use_reranker or use_rewrite:
        rag_chain = rag_service.get_enhanced_chain()
        retriever = rag_service.vector_service.get_reranker_retriever()
    else:
        rag_chain = rag_service.chain
        retriever = rag_service.vector_service.get_retriever()
    
    # 准备测试数据
    test_cases = prepare_test_cases()
    results = []
    
    print(f"{'='*60}")
    print(f"开始RAGAS评估")
    print(f"配置: Reranker={'开启' if use_reranker else '关闭'}, Query改写={'开启' if use_rewrite else '关闭'}")
    print(f"测试用例数: {len(test_cases)}")
    print(f"{'='*60}\n")
    
    for i, case in enumerate(test_cases, 1):
        question = case["question"]
        ground_truth = case["ground_truth"]
        
        print(f"[{i}/{len(test_cases)}] 问题: {question}")
        
        # 用retriever拿到检索到的文档
        try:
            retrieved_docs = retriever.invoke(question)
            contexts = [doc.page_content for doc in retrieved_docs]
        except Exception as e:
            print(f"  ⚠️ 检索失败: {e}")
            contexts = [""]
        
        # 用rag_chain拿到生成的答案
        try:
            session_config = {"configurable": {"session_id": f"eval_{i}"}}
            answer = rag_chain.invoke({"input": question}, session_config)
        except Exception as e:
            print(f"  ⚠️ 生成失败: {e}")
            answer = ""
        
        results.append({
            "question": question,
            "answer": answer,
            "contexts": contexts,
            "ground_truth": ground_truth
        })
        print(f"  ✓ 完成\n")
    
    # 转成RAGAS需要的Dataset格式
    eval_dataset = Dataset.from_list(results)
    
    # 运行评估
    print("正在运行RAGAS评估（这可能需要几分钟）...")
    scores = evaluate(
        eval_dataset,
        metrics=[
            context_precision,
            context_recall,
            faithfulness,
            answer_relevancy,
        ],
        llm=eval_llm,
        embeddings=eval_embeddings
    )
    
    return scores


def main():
    """主函数：运行完整评估并输出报告"""
    import pandas as pd
    
    # 检查API Key是否设置
    if not os.getenv("DASHSCOPE_API_KEY"):
        print("⚠️ 错误：未设置 DASHSCOPE_API_KEY 环境变量")
        print("请先设置: export DASHSCOPE_API_KEY='your-api-key'")
        print("或在Windows中: set DASHSCOPE_API_KEY=your-api-key")
        return
    
    print("\n" + "="*60)
    print("       RAG系统自动化评估报告 (RAGAS)")
    print("="*60 + "\n")
    
    # ========== 第一轮：评估基础版 ==========
    print(">>> 第一轮：评估基础版RAG（无Reranker、无Query改写）\n")
    baseline_scores = run_evaluation(use_reranker=False, use_rewrite=False)
    
    print("\n" + "-"*60)
    print("📊 基础版评估结果:")
    print("-"*60)
    baseline_df = baseline_scores.to_pandas()
    print(baseline_df.to_string(index=False))
    
    # 计算平均值
    print("\n📈 各指标平均分:")
    for col in ['context_precision', 'context_recall', 'faithfulness', 'answer_relevancy']:
        if col in baseline_df.columns:
            avg = baseline_df[col].mean()
            bar = "█" * int(avg * 20) + "░" * (20 - int(avg * 20))
            print(f"  {col:25s}: {avg:.3f} [{bar}]")
    
    # ========== 第二轮：评估增强版（可选）==========
    print("\n\n>>> 第二轮：评估增强版RAG（Reranker + Query改写）\n")
    try:
        enhanced_scores = run_evaluation(use_reranker=True, use_rewrite=True)
        
        print("\n" + "-"*60)
        print("📊 增强版评估结果:")
        print("-"*60)
        enhanced_df = enhanced_scores.to_pandas()
        print(enhanced_df.to_string(index=False))
        
        # 对比分析
        print("\n\n" + "="*60)
        print("🔍 对比分析：基础版 vs 增强版")
        print("="*60)
        print(f"\n{'指标':<25s} {'基础版':>8s} {'增强版':>8s} {'变化':>8s}")
        print("-"*55)
        for col in ['context_precision', 'context_recall', 'faithfulness', 'answer_relevancy']:
            if col in baseline_df.columns and col in enhanced_df.columns:
                base_avg = baseline_df[col].mean()
                enh_avg = enhanced_df[col].mean()
                diff = enh_avg - base_avg
                arrow = "↑" if diff > 0 else ("↓" if diff < 0 else "→")
                print(f"{col:<25s} {base_avg:>8.3f} {enh_avg:>8.3f} {diff:+.3f}{arrow}")
        
    except Exception as e:
        print(f"⚠️ 增强版评估跳过（可能缺少依赖包）: {e}")
        print("提示：运行增强版评估需要安装 sentence-transformers 和 torch")
        print("      pip install sentence-transformers torch")
    
    print("\n" + "="*60)
    print("✅ 评估完成！")
    print("="*60)
    print("\n💡 优化建议：")
    print("   1. 如果faithfulness偏低 → 优化prompt约束或提高检索质量")
    print("   2. 如果context_recall偏低 → 调整chunk_size或增加检索数量k")
    print("   3. 如果answer_relevancy偏低 → 改进生成prompt的指令明确度")
    print("   4. 如果context_precision偏低 → 启用Reranker精排过滤噪声")


if __name__ == "__main__":
    main()
