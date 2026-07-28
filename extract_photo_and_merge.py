#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
从原始简历docx提取照片并嵌入修改版v2
用法：python extract_photo_and_merge.py
"""
import os
import zipfile
import shutil
from docx import Document
from docx.oxml.ns import qn

ORIGINAL_DOCX = r"D:\python\vscode\.vscode\ai model\RAG_project\姜轩宇_简历.docx"
MODIFIED_V2 = r"D:\python\vscode\.vscode\ai model\RAG_project\姜轩宇_简历_修改版v2.docx"
OUTPUT_DOCX = r"D:\python\vscode\.vscode\ai model\RAG_project\姜轩宇_简历_最终版.docx"

def extract_image_from_docx(docx_path, extract_to_dir):
    """从docx中提取所有media图片"""
    if not os.path.exists(docx_path):
        print(f"❌ 找不到文件: {docx_path}")
        return []
    
    images = []
    with zipfile.ZipFile(docx_path, 'r') as z:
        # 提取所有media文件
        media_files = [f for f in z.namelist() if f.startswith('word/media/')]
        if media_files:
            os.makedirs(extract_to_dir, exist_ok=True)
            for mf in media_files:
                z.extract(mf, extract_to_dir)
                full_path = os.path.join(extract_to_dir, mf.replace('/', os.sep))
                images.append(full_path)
                print(f"  ✅ 提取图片: {mf}")
        else:
            print("  ⚠️ 未找到media图片")
    return images

def add_image_to_resume_header(docx_path, image_path, output_path):
    """将图片添加到简历头部（姓名前）"""
    doc = Document(docx_path)
    
    # 在第一个段落前插入图片
    # 创建一个新的段落包含图片
    first_para = doc.paragraphs[0] if doc.paragraphs else None
    
    # 添加图片到文档开头
    run = first_para.runs[0] if first_para and first_para.runs else doc.add_paragraph().add_run()
    run.add_picture(image_path, width=Inches(1.2))  # 调整图片大小
    
    doc.save(output_path)
    print(f"  ✅ 已保存到: {output_path}")

if __name__ == "__main__":
    print("=== 从原始简历提取照片 ===")
    temp_dir = r"D:\python\vscode\.vscode\ai model\RAG_project\_temp_images"
    images = extract_image_from_docx(ORIGINAL_DOCX, temp_dir)
    
    if images:
        print(f"\n共提取 {len(images)} 张图片")
        print("\n=== 请将第一张图片手动插入到 v2 简历的姓名左侧 ===")
        print(f"原始图片位置：{images[0]}")
        print(f"v2 简历位置：{MODIFIED_V2}")
    else:
        print("\n⚠️ 原始docx中没有找到嵌入的图片")
        print("可能原因：")
        print("  1. 原始docx使用的是Base64内联图片而非media嵌入")
        print("  2. 图片以其他形式存储")
        print("\n建议：直接在Word中打开两个文件，复制粘贴照片即可")
