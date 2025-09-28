# LoRA4Safe
This is the official implementation of "Decoupling Safety into Orthogonal Subspace: Cost-Efficient and Performance-Preserving Alignment for Large Language Models"

## 📰 Latest News 📰

* ***[2025/09/29] 🚀 We release the source code and dataset of LoRA4Safe [](https://github.com/MurrayTom/LoRA4Safe)*** 🚀

## 📚 Resources
- **[Paper]():** Details of our work "LoRA4Safe".
- **[Code](https://github.com/MurrayTom/LoRA4Safe):** Details the source code and datasets.
- **[LoRA-based Safety Patches](https://huggingface.co/MurrayTom/LoRA4Safe):** LoRA-based Safety Pathces for LLAMA3.1-8B-Instruct and Qwen2.5-7B-Instruct

## 🌐 Overview 🌐

In this work, we show that LoRA-based Refusal-training enables performance-preserving safety alignment even when trained solely on safety data, demonstrating that LoRA serves as **cost-efficient**, **performance-preserving**, and **plug-and-play** safety patches. Beyond empirical findings, we provide both theoretical and experimental evidence that LoRA effectively decouples safety into a low-rank subspace largely orthogonal to the model’s intrinsic transformation space, ensuring that safety enhancements do not interfere with inherent capabilities.

<div align="center">

<img src="assets/intro2.png" alt="Real-World Demand: Multi-Functional Code Copilots"/>

</div>

## Usage
Next, we provide some reference scripts to guide how to evaluate the code security of LLMs based on CoV-Eval.
