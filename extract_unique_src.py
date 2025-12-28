#!/usr/bin/env python3
"""
从 annotations_converted.json 中提取唯一的 path_src 和 prompt
"""
import json

def main():
    input_file = "./annotations_tiger.json"
    output_file = "./source_and_prompt.json"
    
    # 读取原始数据
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # 使用字典来去重，key 是 path_src，value 是 prompt
    # 这样每个 path_src 只会保留第一次出现的 prompt
    unique_data = {}
    
    for entry in data:
        path_src = entry.get("path_src")
        prompt = entry.get("prompt")
        
        if path_src and prompt:
            # 如果 path_src 还没有出现过，则添加
            if path_src not in unique_data:
                unique_data[path_src] = prompt
    
    # 转换为列表格式，每个元素包含 path_src 和 prompt
    result = [
        {
            "path_src": path_src,
            "prompt": prompt
        }
        for path_src, prompt in unique_data.items()
    ]
    
    # 保存结果
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    
    print(f"提取完成！")
    print(f"原始数据条数: {len(data)}")
    print(f"去重后条数: {len(result)}")
    print(f"输出文件: {output_file}")
    
    # 显示前5条示例
    print("\n前5条示例:")
    for i, item in enumerate(result[:5], 1):
        print(f"\n示例 {i}:")
        print(json.dumps(item, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()

