# Generate Bbox for EditReward Dataset

## Download EditReward-Data
```bash
huggingface-cli download --repo-type dataset TIGER-Lab/EditReward-Data --local-dir /your-local-dataset-path
```

## Get images and annotation.jsonl
```bash
cd EditReward-bbox
python parquet_to_json_images.py --parquet_dir /path/to/EditReward-Data/data --out_root /path/to/EditReward-Data/images
```
## Process Dataset
```bash
python convert_annotations.py
python extract_unique_src.py
```
## Generate Visual Description
```bash
python generate_visual_desc.py
```
需要修改IMAGE_BASE_DIR路径为path/to/EditReward-Data/images。

会生成visual_desc.json

## Generate bboc
```bash
python generate_bbox.py
```
需要修改IMAGE_BASE_DIR路径为path/to/EditReward-Data/images。

会生成editreward_bbox.json

## File Structure
```
EditReward-bbox/
├── 
├── annotations.jsonl  #原数据集的jsonl
├── annotations_tiger.json  #符合原paper的json
├── source_and_prompt.json  #只有source image和prompt的json
└── README.md

EditReward-Data/
├── data/
│   └── *.parquet
└── images/
    ├── key1/
    │   ├── source.png
    │   └── ...
    └── ...
```

## Generate visual description
