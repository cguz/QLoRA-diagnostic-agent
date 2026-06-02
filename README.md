# QLoRA diagnostic agent

Transform a general-purpose small LLM into a specialized diagnostic agent using QLoRA — without a massive GPU cluster.

A lightweight LLM (~2B parameters) is often too general to reliably act as a domain agent out-of-the-box.  
Raw hardware machine telemetry diagnostics like `CPU_TEMP=92°C, RAM=98%, ERR=0x4F` means nothing to a base model.  
We need to teach it.

![QLoRA vs Full Fine-Tuning comparison](./img/qlora_vs_fullft.png)

## Memory Footprint

```
Base model (4-bit NF4)    ~1.3 GB  ← frozen
LoRA adapter (r=16)       ~  8 MB  ← trained
Optimizer (8-bit AdamW)   ~ 16 MB
─────────────────────────────────
Total:                    ~4–6 GB  free Colab T4
```

## Quick Start

1. Open `qlora_diagnostic_agent.ipynb` in Google Colab (Runtime → T4 GPU)
2. Accept the Gemma model license on [Hugging Face Hub](https://huggingface.co/google/gemma-2-2b-it)
3. Add your HF token: `from huggingface_hub import login; login()`
4. Run all cells top-to-bottom

## Swap the Base Model

Change `MODEL_ID` in Step 2 to any ~2B model that requires no license:
- `"microsoft/phi-2"`
- `"Qwen/Qwen2-1.5B-Instruct"`
- `"TinyLlama/TinyLlama-1.1B-Chat-v1.0"`
