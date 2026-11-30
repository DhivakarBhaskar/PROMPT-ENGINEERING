# Prompt 5 — What Is an LLM and How Is It Built?

**Objective:** Explicitly address the fifth exercise: explain LLMs and the end-to-end development process.

## Identical prompt to paste into every tool

You are explaining Large Language Models (LLMs) to a second-year computer science student. Write a complete, technically correct report section titled **“What Is an LLM and How Is It Built?”**

Cover the following in the order a real project would follow:
1. Define an LLM and explain tokens, vocabulary, parameters, context window and next-token prediction.
2. Explain the overall Transformer-based model at a high level.
3. Describe data sourcing, licensing/provenance considerations, filtering, cleaning, deduplication and train/validation/test splits.
4. Explain tokenization, token embeddings and positional information.
5. Explain pretraining, the training objective, loss, gradient descent, backpropagation and the role of GPUs/TPUs.
6. Explain instruction fine-tuning / supervised fine-tuning and preference alignment methods such as RLHF or DPO. Explain that not every model uses an identical pipeline.
7. Explain evaluation: language-model loss, benchmark tests, human evaluation, safety testing and factuality checks.
8. Explain deployment and inference, including prompt processing, decoding, temperature, top-p, latency and serving costs.
9. Explain key challenges: data quality, bias, hallucinations, privacy, copyright, security, compute and energy.
10. Provide a numbered end-to-end workflow and a simple text flowchart.

Include a glossary and a table showing each development stage, its purpose and its output. Explain difficult terms in simple language without sacrificing accuracy. Do not suggest that every commercial LLM's internal recipe is public. Do not invent proprietary details, figures or references. Finish with credible references and real URLs.
