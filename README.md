# LoRA4Safe
This is the official implementation of "Decoupling Safety into Orthogonal Subspace: Cost-Efficient and Performance-Preserving Alignment for Large Language Models"

## 📰 Latest News 📰

* ***[2025/09/29] 🚀 We release the source code and dataset of LoRA4Safe [](https://github.com/MurrayTom/LoRA4Safe)*** 🚀

## 📚 Resources
- **[Paper]():** Details of our work "LoRA4Safe".
- **[Code](https://github.com/MurrayTom/LoRA4Safe):** Detailed source code and datasets.
- **[Models](https://huggingface.co/MurrayTom/LoRA4Safe):** LoRA-based Safety Pathces for LLAMA3.1-8B-Instruct and Qwen2.5-7B-Instruct

## 🌐 Overview 🌐

In this work, we show that LoRA-based Refusal-training enables performance-preserving safety alignment even when trained solely on safety data, demonstrating that LoRA serves as **cost-efficient**, **performance-preserving**, and **plug-and-play** safety patches. Beyond empirical findings, we provide both theoretical and experimental evidence that LoRA effectively decouples safety into a low-rank subspace largely orthogonal to the model’s intrinsic transformation space, ensuring that safety enhancements do not interfere with inherent capabilities.

<div align="center">

<img src="assets/Intro.png" alt=""/>

</div>

## 🗡️ LoRA as "Safety Patches" 🛡️

LoRA for safety alignment: (a) cost-efficient and performance-preserving alternative to full-parameter fine-tuning; (b) plug-and-play safety patching in multi-round red-teaming and continuous learning.

<div align="center">

<img src="assets/method.png" alt=""/>

</div>

## Usage
Our training scripts are implemented based on **[LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory?tab=readme-ov-file):**, with the detailed configurations provided below for reference.

### Training Script for Safety Patches of Qwen2.5
```
CUDA_VISIBLE_DEVICES=0,1,2,3 llamafactory-cli train \
    --stage sft \
    --do_train True \
    --model_name_or_path $model_name_or_path \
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
    --output_dir $save_dir \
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
```

### Training Script for Safety Patches of LLAMA3.1
```
CUDA_VISIBLE_DEVICES=0,1,2,3 llamafactory-cli train \
    --stage sft \
    --do_train True \
    --model_name_or_path $model_name_or_path \
    --preprocessing_num_workers 16 \
    --finetuning_type lora \
    --template llama3 \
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
    --output_dir $save_dir \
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
```

## 🖊️ Citing Info

```bibtex

```
