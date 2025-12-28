#!/usr/bin/env python3
"""
将 annotations.jsonl 转换为指定格式
"""
import json

def convert_annotation(entry):
    """转换单个标注条目"""
    # 根据 vote_type 确定 path1 和 path2
    vote_type = entry.get("vote_type", "")
    
    if vote_type == "leftvote":
        # left 是首选
        path1 = entry["left_image"]
        path2 = entry["right_image"]
        model1 = entry["left_model"]
        model2 = entry["right_model"]
        model1_dim1_score = int(entry["left_instruction_following_score"])
        model1_dim2_score = int(entry["left_quality_aesthetic_score"])
        model1_overall_score = int(entry["left_overall_score"])
        model2_dim1_score = int(entry["right_instruction_following_score"])
        model2_dim2_score = int(entry["right_quality_aesthetic_score"])
        model2_overall_score = int(entry["right_overall_score"])
        tie_case = False
    elif vote_type == "rightvote":
        # right 是首选
        path1 = entry["right_image"]
        path2 = entry["left_image"]
        model1 = entry["right_model"]
        model2 = entry["left_model"]
        model1_dim1_score = int(entry["right_instruction_following_score"])
        model1_dim2_score = int(entry["right_quality_aesthetic_score"])
        model1_overall_score = int(entry["right_overall_score"])
        model2_dim1_score = int(entry["left_instruction_following_score"])
        model2_dim2_score = int(entry["left_quality_aesthetic_score"])
        model2_overall_score = int(entry["left_overall_score"])
        tie_case = False
    else:  # tie
        # tie 情况下，path1 是 left，path2 是 right
        path1 = entry["left_image"]
        path2 = entry["right_image"]
        model1 = entry["left_model"]
        model2 = entry["right_model"]
        model1_dim1_score = int(entry["left_instruction_following_score"])
        model1_dim2_score = int(entry["left_quality_aesthetic_score"])
        model1_overall_score = int(entry["left_overall_score"])
        model2_dim1_score = int(entry["right_instruction_following_score"])
        model2_dim2_score = int(entry["right_quality_aesthetic_score"])
        model2_overall_score = int(entry["right_overall_score"])
        tie_case = True
    
    return {
        "prompt": entry["instruction"],
        "choice_dist": None,
        "confidence": None,
        "path_src": entry["source_image"],
        "path1": path1,
        "path2": path2,
        "model1": model1,
        "model2": model2,
        "model1_dim1_score": model1_dim1_score,
        "model1_dim2_score": model1_dim2_score,
        "model1_overall_score": model1_overall_score,
        "model2_dim1_score": model2_dim1_score,
        "model2_dim2_score": model2_dim2_score,
        "model2_overall_score": model2_overall_score,
        "tie_case": tie_case
    }

def main():
    input_file = "./annotations.jsonl"
    output_file = "./annotations_tiger.json"
    
    converted_data = []
    
    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
                converted_entry = convert_annotation(entry)
                converted_data.append(converted_entry)
            except json.JSONDecodeError as e:
                print(f"解析 JSON 错误: {e}")
                continue
    
    # 保存为 JSON 文件
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(converted_data, f, indent=2, ensure_ascii=False)
    
    print(f"转换完成！共转换 {len(converted_data)} 条数据")
    print(f"输出文件: {output_file}")
    
    # 显示前3条示例
    print("\n前3条示例:")
    for i, item in enumerate(converted_data[:3], 1):
        print(f"\n示例 {i}:")
        print(json.dumps(item, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()

