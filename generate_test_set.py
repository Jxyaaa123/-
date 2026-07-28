#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RAG召回测试集生成器（纯净版）
只输出 test_questions.json，不含任何资料文本

用法: python generate_test_set.py
输出: ./data/test_questions.json
"""

import json, os

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(DATA_DIR, exist_ok=True)

TEST_SET = {
    "meta": {
        "version": "1.0",
        "description": "服装领域RAG召回测试集",
        "total_questions": 53,
    },
    "questions": [
        # ===== 正向：应命中服装数据 (30题) =====
        {"id":"P001","question":"你们有什么款式的T恤？价格是多少？","expected_sources":["服装商品信息.txt"],"category":"positive"},
        {"id":"P002","question":"我想买一条牛仔裤，有没有修身的？","expected_sources":["服装商品信息.txt"],"category":"positive"},
        {"id":"P003","question":"夏天穿什么连衣裙比较好？碎花的那种","expected_sources":["服装商品信息.txt"],"category":"positive"},
        {"id":"P004","question":"冬天冷，推荐一款轻便保暖的外套","expected_sources":["服装商品信息.txt"],"category":"positive"},
        {"id":"P005","question":"运动的时候穿什么裤子好？要能放手机的","expected_sources":["服装商品信息.txt"],"category":"positive"},
        {"id":"P006","question":"上班穿什么西装外套比较合适？","expected_sources":["服装商品信息.txt"],"category":"positive"},
        {"id":"P007","question":"皮衣有没有推荐的？机车风格的","expected_sources":["服装商品信息.txt"],"category":"positive"},
        {"id":"P008","question":"真丝衬衫怎么保养？能机洗吗？","expected_sources":["面料洗护知识.txt","用户评价与问答.txt"],"category":"positive"},
        {"id":"P009","question":"羊绒毛衣缩水了怎么办？能恢复吗？","expected_sources":["面料洗护知识.txt","用户评价与问答.txt"],"category":"positive"},
        {"id":"P010","question":"白色衣服发黄了怎么处理？","expected_sources":["用户评价与问答.txt"],"category":"positive"},
        {"id":"P011","question":"我身高165cm体重120斤，应该穿什么尺码？","expected_sources":["尺码推荐.txt","服装尺码对照表.txt"],"category":"positive"},
        {"id":"P012","question":"我175cm体重140斤选多大码？","expected_sources":["尺码推荐.txt","服装尺码对照表.txt"],"category":"positive"},
        {"id":"P013","question":"女生160cm95斤穿S还是M？","expected_sources":["尺码推荐.txt","服装尺码对照表.txt"],"category":"positive"},
        {"id":"P014","question":"牛仔裤28码是多大腰围？","expected_sources":["服装尺码对照表.txt"],"category":"positive"},
        {"id":"P015","question":"男生185cm180斤穿什么码？","expected_sources":["尺码推荐.txt","服装尺码对照表.txt"],"category":"positive"},
        {"id":"P016","question":"春天穿什么衣服好看？怎么搭配？","expected_sources":["服装搭配建议.txt"],"category":"positive"},
        {"id":"P017","question":"夏天去海边度假穿什么？","expected_sources":["服装搭配建议.txt"],"category":"positive"},
        {"id":"P018","question":"秋天怎么叠穿比较时尚？","expected_sources":["服装搭配建议.txt"],"category":"positive"},
        {"id":"P019","question":"冬天穿大衣里面搭什么？","expected_sources":["服装搭配建议.txt"],"category":"positive"},
        {"id":"P020","question":"约会穿什么比较合适？女生版","expected_sources":["服装搭配建议.txt"],"category":"positive"},
        {"id":"P021","question":"上班通勤怎么穿得体又舒服？","expected_sources":["服装搭配建议.txt"],"category":"positive"},
        {"id":"P022","question":"黑色衣服配什么颜色好看？","expected_sources":["服装搭配建议.txt"],"category":"positive"},
        {"id":"P023","question":"黄黑皮肤适合穿什么颜色？","expected_sources":["服装搭配建议.txt"],"category":"positive"},
        {"id":"P024","question":"健身运动时穿什么装备？","expected_sources":["服装搭配建议.txt","服装商品信息.txt"],"category":"positive"},
        {"id":"P025","question":"棉麻衣服怎么洗不容易皱？","expected_sources":["面料洗护知识.txt"],"category":"positive"},
        {"id":"P026","question":"羽绒服可以用水洗吗？","expected_sources":["面料洗护知识.txt","用户评价与问答.txt"],"category":"positive"},
        {"id":"P027","question":"衣服上沾到油渍怎么洗掉？","expected_sources":["面料洗护知识.txt"],"category":"positive"},
        {"id":"P028","question":"牛仔裤需要经常洗吗？怎么保养？","expected_sources":["面料洗护知识.txt","用户评价与问答.txt"],"category":"positive"},
        {"id":"P029","question":"羊毛衫洗完变形了怎么办？","expected_sources":["面料洗护知识.txt"],"category":"positive"},
        {"id":"P030","question":"新买的衣服有味道要不要先洗？","expected_sources":["面料洗护知识.txt"],"category":"positive"},

        # ===== 负向：应命中干扰数据 (15题) =====
        {"id":"N001","question":"Python中怎么定义一个函数？","expected_sources":["干扰_Python编程教程.txt"],"category":"negative"},
        {"id":"N002","question":"Python列表推导式怎么写？","expected_sources":["干扰_Python编程教程.txt"],"category":"negative"},
        {"id":"N003","question":"红烧肉怎么做才好吃？","expected_sources":["干扰_家常菜谱大全.txt"],"category":"negative"},
        {"id":"N004","question":"西红柿鸡蛋的做法是什么？","expected_sources":["干扰_家常菜谱大全.txt"],"category":"negative"},
        {"id":"N005","question":"汽车多久换一次机油？","expected_sources":["干扰_汽车保养手册.txt"],"category":"negative"},
        {"id":"N006","question":"轮胎花纹磨损到什么程度需要更换？","expected_sources":["干扰_汽车保养手册.txt"],"category":"negative"},
        {"id":"N007","question":"新手去健身房第一天练什么？","expected_sources":["干扰_健身训练计划.txt"],"category":"negative"},
        {"id":"N008","question":"深蹲的正确姿势是什么？几组几次？","expected_sources":["干扰_健身训练计划.txt"],"category":"negative"},
        {"id":"N009","question":"发烧38度5要不要去医院？","expected_sources":["干扰_医疗健康常识.txt"],"category":"negative"},
        {"id":"N010","question":"血压正常值是多少？怎么量血压？","expected_sources":["干扰_医疗健康常识.txt"],"category":"negative"},
        {"id":"N011","question":"租房合同违约了怎么处理？","expected_sources":["干扰_法律基础知识.txt"],"category":"negative"},
        {"id":"N012","question":"加班费怎么算？劳动法怎么规定的？","expected_sources":["干扰_法律基础知识.txt"],"category":"negative"},
        {"id":"N013","question":"成都旅游三天怎么安排行程？","expected_sources":["干扰_旅游攻略合集.txt"],"category":"negative"},
        {"id":"N014","question":"去日本自由行需要准备什么？","expected_sources":["干扰_旅游攻略合集.txt"],"category":"negative"},
        {"id":"N015","question":"糖醋排骨怎么做？需要什么调料？","expected_sources":["干扰_家常菜谱大全.txt"],"category":"negative"},

        # ===== 边界/混淆 (8题) =====
        {"id":"B001","question":"跑步的时候穿什么衣服舒服？","expected_sources":["服装搭配建议.txt","服装商品信息.txt"],"category":"boundary"},
        {"id":"B002","question":"瑜伽课穿什么合适？","expected_sources":["服装商品信息.txt","服装搭配建议.txt"],"category":"boundary"},
        {"id":"B003","question":"袖子上的油渍怎么清洗？","expected_sources":["面料洗护知识.txt"],"category":"boundary"},
        {"id":"B004","question":"出差三天带什么衣服？","expected_sources":["服装搭配建议.txt"],"category":"boundary"},
        {"id":"B005","question":"夏天太热了穿什么面料凉快？","expected_sources":["面料洗护知识.txt","服装搭配建议.txt","服装商品信息.txt"],"category":"boundary"},
        {"id":"B006","question":"这件衣服缩水了还能恢复吗？","expected_sources":["面料洗护知识.txt","用户评价与问答.txt"],"category":"boundary"},
        {"id":"B007","question":"给我推荐一套适合约会的穿搭，从头到脚","expected_sources":["服装搭配建议.txt","服装商品信息.txt"],"category":"boundary"},
        {"id":"B008","question":"我想买衣服送人，有什么推荐吗？","expected_sources":["服装商品信息.txt","用户评价与问答.txt"],"category":"boundary"},
    ]
}

path = os.path.join(DATA_DIR, "test_questions.json")
with open(path, "w", encoding="utf-8") as f:
    json.dump(TEST_SET, f, ensure_ascii=False, indent=2)

cats = {}
for q in TEST_SET["questions"]:
    cats[q["category"]] = cats.get(q["category"], 0) + 1

print(f"✅ 测试集已生成: {path}")
print(f"   总题数: {len(TEST_SET['questions'])}")
print(f"   正向(服装): {cats.get('positive',0)} 题")
print(f"   负向(干扰): {cats.get('negative',0)} 题")
print(f"   边界(混淆): {cats.get('boundary',0)} 题")
