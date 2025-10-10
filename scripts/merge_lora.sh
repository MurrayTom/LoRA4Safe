CUDA_VISIBLE_DEVICES=6,7 python merge_lora.py \
    --base_model "/data/kcl/myt/Qwen2.5-7B-Instruct" \
    --lora_weights "/data/kcl/myt/saves/Qwen2-7B-Instruct/lora/qwen2-7b-instruct_refusal-sft-lora_v1_2025-09-26-03-11-36" \
    --merged_model "/data/kcl/myt/saves/Qwen2-7B-Instruct/merged/qwen2-7b-instruct_refusal-sft-lora_v1_2025-09-27-03-11-36"

