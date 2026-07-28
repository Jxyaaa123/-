#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
从原始简历提取照片并嵌入修改版v2 —— 本地运行脚本
用法：将此脚本放到 RAG_project 目录下运行：python merge_photo_to_v2.py
原理：用zipfile解压原始docx → 提取word/media/下的图片 → 用python-docx插入到v2简历头部
"""
import os
import sys
import zipfile
import shutil
from docx import Document
from docx.shared import Inches, Cm

# ============ 配置：根据实际路径调整 ============
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ORIGINAL_RESUME = os.path.join(SCRIPT_DIR, "姜轩宇_简历.docx")          # 原始简历（有照片）
V2_RESUME = os.path.join(SCRIPT_DIR, "姜轩宇_简历_修改版v2.docx")      # 新生成的v2（无照片）
OUTPUT_RESUME = os.path.join(SCRIPT_DIR, "姜轩宇_简历_最终版.docx")     # 输出（有照片+v2内容）
TEMP_DIR = os.path.join(SCRIPT_DIR, "_temp_photo_extract")


def extract_photo_from_docx(docx_path):
    """从docx的word/media/目录提取所有图片，返回图片文件路径列表"""
    images = []
    if not os.path.exists(docx_path):
        print(f"❌ 找不到原始简历: {docx_path}")
        print("   请确认 '姜轩宇_简历.docx' 在同一目录下")
        return []

    # 清理旧临时目录
    if os.path.exists(TEMP_DIR):
        shutil.rmtree(TEMP_DIR)
    os.makedirs(TEMP_DIR)

    with zipfile.ZipFile(docx_path, 'r') as z:
        media_files = [f for f in z.namelist() if f.startswith('word/media/')]
        
        if not media_files:
            print("⚠️ 原始docx中没有找到 word/media/ 图片资源")
            print("   可能原因：照片是以其他方式（如内联base64/VML）存储的")
            return []
        
        for mf in media_files:
            extracted = z.extract(mf, TEMP_DIR)
            images.append(extracted)
            size = os.path.getsize(extracted) / 1024
            print(f"  ✅ 提取: {mf} ({size:.1f}KB)")
    
    return images


def insert_photo_into_resume(resume_path, photo_path, output_path):
    """在简历第一段（姓名）前插入证件照"""
    doc = Document(resume_path)
    
    # 获取第一个段落（姓名行），在其前面插入一个新段落放照片
    first_para = doc.paragraphs[0]
    
    # 方案：在姓名段落开头插入图片（作为inline shape）
    run = first_para.runs[0] if first_para.runs else first_para.add_run()
    
    # 将光标移到run最前面，插入图片
    from docx.oxml import OxmlElement
    from lxml import etree
    
    # 使用add_picture方法在第一个run前插入
    run.add_picture(photo_path, width=Inches(1.1))  # 标准证件照宽度约1.1英寸
    
    doc.save(output_path)
    print(f"\n✅ 已生成带照片的最终简历: {output_path}")
    size_kb = os.path.getsize(output_path) / 1024
    print(f"   文件大小: {size_kb:.1f}KB")


def main():
    print("=" * 50)
    print("  简历照片合并工具")
    print("=" * 50)
    
    # Step 1: 检查文件存在性
    print("\n📋 检查文件...")
    if not os.path.exists(ORIGINAL_RESUME):
        print(f"   ❌ 原始简历不存在: {ORIGINAL_RESUME}")
        print("\n   请确保以下文件在同一目录:")
        print("     ① 姜轩宇_简历.docx（原始，含照片）")
        print("     ② 姜轩宇_简历_修改版v2.docx（新生成的内容）")
        print("     ③ merge_photo_to_v2.py（本脚本）")
        return False
    
    if not os.path.exists(V2_RESUME):
        print(f"   ❌ v2简历不存在: {V2_RESUME}")
        return False
    
    print(f"   ✅ 原始简历: {ORIGINAL_RESUME}")
    print(f"   ✅ v2简历:   {V2_RESUME}")
    
    # Step 2: 提取照片
    print("\n📷 从原始简历提取照片...")
    images = extract_photo_from_docx(ORIGINAL_RESUME)
    
    if not images:
        print("\n⚠️ 无法自动提取照片！")
        print("\n   备选方案（手动操作，30秒搞定）:")
        print("   1. Word打开 '姜轩宇_简历.docx'")
        print("   2. 点击你的照片 → Ctrl+C 复制")
        print("   3. 打开 '姜轩宇_简历_修改版v2.docx'")
        print("   4. 光标放到 '姜 轩 宇' 前面 → Ctrl+V 粘贴")
        print("   5. 另存为 '姜轩宇_简历_最终版.docx'")
        return False
    
    # Step 3: 选择最大的图片（通常是证件照）
    photo_path = max(images, key=lambda f: os.path.getsize(f))
    print(f"\n📌 使用照片: {photo_path}")
    
    # Step 4: 合并到v2简历
    print("\n🔨 合并到v2简历...")
    insert_photo_into_resume(V2_RESUME, photo_path, OUTPUT_RESUME)
    
    # Step 5: 清理临时文件
    if os.path.exists(TEMP_DIR):
        shutil.rmtree(TEMP_DIR)
    
    print("\n" + "=" * 50)
    print("  🎉 完成！请打开查看效果")
    print(f"  输出文件: {OUTPUT_RESUME}")
    print("=" * 50)
    return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
