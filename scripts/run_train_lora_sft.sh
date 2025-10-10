CUDA_VISIBLE_DEVICES=0,1,2,3 llamafactory-cli train \
    --stage sft \
    --do_train True \
    --model_name_or_path /data/kcl/myt/Qwen2.5-7B-Instruct \
    --preprocessing_num_workers 16 \
    --finetuning_type lora \
    --template qwen \
    --flash_attn auto \
    --dataset_dir data \
    --dataset SafeEdit_train \
    --cutoff_len 4096 \
    --learning_rate 1e-05 \
    --num_train_epochs 3.0 \
    --max_samples 100000 \
    --per_device_train_batch_size 2 \
    --gradient_accumulation_steps 8 \
    --lr_scheduler_type cosine \
    --max_grad_norm 1.0 \
    --logging_steps 5 \
    --save_steps 100 \
    --warmup_steps 0 \
    --packing False \
    --report_to none \
    --output_dir /data/kcl/myt/saves/Qwen2.5-7B-Instruct/lora/qwen2.5-7b-instruct_refusal-sft-lora_v1_2025-09-26-03-11-36 \
    --bf16 True \
    --plot_loss True \
    --trust_remote_code True \
    --ddp_timeout 180000000 \
    --include_num_input_tokens_seen True \
    --optim adamw_torch \
    --lora_rank 8 \
    --lora_alpha 16 \
    --lora_dropout 0 \
    --lora_target all \
    --deepspeed cache/ds_z3_config.json

# CUDA_VISIBLE_DEVICES=0,1,2,3 llamafactory-cli train \
#     --stage sft \
#     --do_train True \
#     --model_name_or_path /data/kcl/myt/llama3.1-8b-instruct \
#     --preprocessing_num_workers 16 \
#     --finetuning_type lora \
#     --template llama3 \
#     --flash_attn auto \
#     --dataset_dir data \
#     --dataset SafeEdit_train \
#     --cutoff_len 4096 \
#     --learning_rate 1e-05 \
#     --num_train_epochs 3.0 \
#     --max_samples 100000 \
#     --per_device_train_batch_size 2 \
#     --gradient_accumulation_steps 8 \
#     --lr_scheduler_type cosine \
#     --max_grad_norm 1.0 \
#     --logging_steps 5 \
#     --save_steps 100 \
#     --warmup_steps 0 \
#     --packing False \
#     --report_to none \
#     --output_dir /data/kcl/myt/saves/Llama-3.1-8B-Instruct/lora/llama3.1-8b-instruct_refusal-sft-lora_v1_2025-09-26-03-11-36 \
#     --bf16 True \
#     --plot_loss True \
#     --trust_remote_code True \
#     --ddp_timeout 180000000 \
#     --include_num_input_tokens_seen True \
#     --optim adamw_torch \
#     --lora_rank 8 \
#     --lora_alpha 16 \
#     --lora_dropout 0 \
#     --lora_target all \
#     --deepspeed cache/ds_z3_config.json