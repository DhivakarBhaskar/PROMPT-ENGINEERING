# Prompt 2 — Generative AI Architectures

**Objective:** Compare how well each tool explains the architectures behind Generative AI, especially Transformers.

## Identical prompt to paste into every tool

Act as a machine-learning instructor. Write a technically accurate, student-friendly report section explaining **Generative AI architectures**, with particular focus on the Transformer architecture.

Cover:
1. Explain the basic working principles of GANs, VAEs, diffusion models, autoregressive models and Transformers.
2. Compare these model families by training idea, generation process, strengths, limitations and common applications.
3. Explain the Transformer workflow step by step: tokenization, token embeddings, positional information, self-attention, multi-head attention, feed-forward layers, residual connections, normalization and output generation.
4. Explain Query (Q), Key (K) and Value (V), and interpret the scaled dot-product attention equation:
   Attention(Q,K,V) = softmax(QK^T / sqrt(d_k))V
5. Explain encoder-only, decoder-only and encoder-decoder Transformer designs, with examples of tasks each is suited for.
6. Explain why Transformers can process training sequences in parallel but autoregressive text generation is generally token-by-token.
7. Include a simple text-based architecture flow diagram and one worked example.

Use a comparison table and define technical terms. Correctly distinguish architecture facts from details that model developers have not publicly disclosed. Do not guess parameter counts or hidden architecture details. Cite credible original papers or official documentation using real URLs.
