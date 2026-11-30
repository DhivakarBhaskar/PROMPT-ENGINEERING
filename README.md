# LABORATORY EXPERIMENT REPORT

## Aim: Comprehensive Report on the Fundamentals of Generative AI and Large Language Models (LLMs)

---

## Experiment

Develop a comprehensive report for the following exercises:

1. Explain the foundational concepts of Generative AI.
2. Focusing on Generative AI architectures. (like transformers).
3. Generative AI applications.
4. Generative AI impact of scaling in LLMs.
5. Explain what Large Language Models (LLMs) are and how they are built.

---

## Algorithm

### Step 1: Define Scope and Objectives

- **1.1** Identify the goal of the report: Provide a comprehensive educational, research, and technical overview of Generative AI and Large Language Models.
- **1.2** Set the target audience level: Designed for computer science students, AI practitioners, and technical professionals.
- **1.3** Draft a list of core topics to cover: Foundational AI/ML paradigms, generative model families (GANs, VAEs, Diffusion), Transformer and LLM architectures (GPT, BERT), training pipelines, applications, scaling laws, ethics, and future trends.

### Step 2: Create Report Skeleton/Structure

- **2.1** Title Page
- **2.2** Abstract or Executive Summary
- **2.3** Table of Contents
- **2.4** Introduction
- **2.5** Main Body Sections:
  - Introduction to AI and Machine Learning
  - What is Generative AI?
  - Types of Generative AI Models (e.g., GANs, VAEs, Diffusion Models)
  - Introduction to Large Language Models (LLMs)
  - Architecture of LLMs (e.g., Transformer, GPT, BERT)
  - Training Process and Data Requirements
  - Use Cases and Applications (Chatbots, Content Generation, etc.)
  - Limitations and Ethical Considerations
  - Future Trends
- **2.6** Conclusion
- **2.7** References

### Step 3: Research and Data Collection

- **3.1** Gather recent academic papers, blog posts, and official docs (e.g., OpenAI, Google AI).
- **3.2** Extract definitions, explanations, diagrams, and examples.
- **3.3** Cite all sources properly.

### Step 4: Content Development

- **4.1** Write each section in clear, simple language.
- **4.2** Include diagrams, figures, and charts where needed.
- **4.3** Highlight important terms and definitions.
- **4.4** Use examples and real-world analogies for better understanding.

### Step 5: Visual and Technical Enhancement

- **5.1** Add tables, comparison charts (e.g., GPT-3 vs GPT-4).
- **5.2** Use tools like Canva, PowerPoint, or LaTeX for formatting.
- **5.3** Add code snippets or pseudocode for LLM working (optional).

### Step 6: Review and Edit

- **6.1** Proofread for grammar, spelling, and clarity.
- **6.2** Ensure logical flow and consistency.
- **6.3** Validate technical accuracy.
- **6.4** Peer-review or use tools like Grammarly or ChatGPT for suggestions.

### Step 7: Finalize and Export

- **7.1** Format the report professionally.
- **7.2** Export as PDF or desired format.
- **7.3** Prepare a brief presentation if required (optional).

---

## 2.1 Title Page

| Field | Details |
|---|---|
| **Title** | Comprehensive Report on the Fundamentals of Generative AI and Large Language Models (LLMs) |
| **Document Type** | Technical Laboratory & Research Report |
| **Target Audience** | Students & Professionals |

---

## 2.2 Abstract / Executive Summary

Generative Artificial Intelligence (GenAI) refers to models that learn patterns from data and use them to generate new content, including text, code, images, audio, and other outputs. Many modern Large Language Models (LLMs) use Transformer architectures and are pretrained on large text and code datasets. They can support tasks such as summarization, translation, coding, and some forms of reasoning, although performance varies and outputs require evaluation. Empirical scaling-law studies have found power-law relationships between model loss and factors such as parameter count, training data, and compute under particular experimental conditions; these trends do not guarantee specific capabilities.

---

## 2.3 Table of Contents

1. [Title Page](#21-title-page)
2. [Abstract / Executive Summary](#22-abstract--executive-summary)
3. [Table of Contents](#23-table-of-contents)
4. [Introduction](#24-introduction)
5. [Main Body Sections](#25-main-body-sections)
   - [Introduction to AI and Machine Learning](#introduction-to-ai-and-machine-learning)
   - [What is Generative AI?](#what-is-generative-ai)
   - [Types of Generative AI Models](#types-of-generative-ai-models-eg-gans-vaes-diffusion-models)
   - [Introduction to Large Language Models (LLMs)](#introduction-to-large-language-models-llms)
   - [Architecture of LLMs (Transformer, GPT, BERT)](#architecture-of-llms-eg-transformer-gpt-bert)
   - [Training Process and Data Requirements](#training-process-and-data-requirements)
   - [Impact of Scaling in LLMs](#impact-of-scaling-in-large-language-models-neural-scaling-laws)
   - [Use Cases and Applications](#use-cases-and-applications-chatbots-content-generation-etc)
   - [Limitations and Ethical Considerations](#limitations-and-ethical-considerations)
   - [Future Trends](#future-trends)
6. [Conclusion](#26-conclusion)
7. [References](#27-references)

---

## 2.4 Introduction

Artificial intelligence includes systems that perform tasks such as pattern recognition, prediction, language processing, and content generation. Generative AI models learn statistical structure from training data and use it to create new outputs. This report examines the foundations, major model families, Transformer and LLM architectures, common training stages, applications, scaling research, and limitations of contemporary Generative AI.

---

## 2.5 Main Body Sections

This report also includes a dedicated section on how LLMs are built, covering data preparation, tokenization, pretraining, fine-tuning, evaluation and deployment.

### Introduction to AI and Machine Learning

Artificial Intelligence (AI) encompasses computational systems capable of performing tasks requiring human cognition. Within AI, Machine Learning (ML) extracts statistical patterns from historical data without explicit rule programming. Deep Learning (DL) scales ML using multi-layer artificial neural networks that learn hierarchical representations from raw inputs such as text, images, and audio.

![AI, Machine Learning and Deep Learning relationship](assets/ai-ml-dl.svg)


---

### What is Generative AI?

Generative AI sits at the frontier of deep learning. Whereas **discriminative models** estimate the conditional probability $P(Y \mid X)$ to map inputs to discrete labels (like an art critic distinguishing authentic paintings from forgeries), **generative models** learn the underlying joint or marginal data distribution $P(X, Y)$ or $P(X)$ to synthesize brand-new instances $\tilde{x} \sim P(X)$ (like an artist painting an original composition in a matching style).

**Figure 1: Discriminative vs. Generative AI — A Technical Comparison**

![Discriminative vs. Generative AI: A Technical Comparison](https://github.com/user-attachments/assets/5abd05d4-30d8-473a-9bf8-699afc88e254)

> **Figure 1:** Discriminative AI — Class boundary prediction via P(y|x) compared against Generative AI — latent space sampling from learned distributions P(x) or P(x|y).

**Generative AI workflow**

![Generative AI workflow from prompt to output](assets/generative-ai-workflow.svg)


---

### Types of Generative AI Models (e.g., GANs, VAEs, Diffusion Models)

| Model Family | Core Mechanism | Key Strengths | Limitations & Domains |
|:---|:---|:---|:---|
| **Variational Autoencoders (VAEs)** [3] | Encodes input into a continuous Gaussian latent distribution (μ, σ) and reconstructs via a decoder maximizing the ELBO. | Smooth, structured latent space; fast single-pass sampling; strong mathematical grounding. | Outputs can appear slightly blurry due to pixel-wise reconstruction loss. Used in compression and anomaly detection. |
| **Generative Adversarial Networks (GANs)** [2] | Two-player minimax game between a **Generator** synthesizing samples and a **Discriminator** detecting fakes. | Sharp, high-resolution photorealistic outputs and fast single-step inference. | Training instability, vanishing gradients, and *mode collapse*. Used in image synthesis and super-resolution. |
| **Diffusion Models** [4] | Gradually corrupts data with Gaussian noise (forward process) and trains a network to iteratively denoise it (reverse process). | State-of-the-art visual fidelity, high sample diversity, and precise text conditioning. | Slow iterative sampling (20–1,000 denoising steps unless distilled). Used in text-to-image, video, and audio. |
| **Autoregressive Transformers** [1] | Factorizes sequence probability as a product of next-token conditionals: $P(x_t \mid x_{<t})$. | Unmatched sequence coherence, predictable scaling laws, and unified multimodal tokenization. | Sequential token-by-token decoding latency and quadratic attention memory. Powers modern LLMs. |

![Comparison of GAN, VAE, diffusion and Transformer model families](assets/model-families.svg)


---

### Introduction to Large Language Models (LLMs)

**Large Language Models (LLMs)** are neural networks trained on large text and/or code datasets to model sequences of tokens. Many widely used LLMs contain billions of parameters, although model sizes and training details vary and are not always disclosed. Autoregressive LLMs generate text by predicting a next token from the preceding context. This training can produce fluent language and useful capabilities, but does not ensure factual accuracy or reliable reasoning.

---

### Architecture of LLMs (e.g., Transformer, GPT, BERT)

Introduced by Vaswani et al. (2017) [1], the **Transformer** replaced sequential recurrence (RNNs and LSTMs) with parallelizable self-attention layers. Input text is segmented into subword tokens, projected into dense embeddings, and summed with **Positional Encodings**. Inside each layer, **Scaled Dot-Product Self-Attention** computes contextual weights across tokens using **Query (Q)**, **Key (K)**, and **Value (V)** matrices:

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

> **Library Analogy:** Self-attention operates like searching a reference library — your **Query (Q)** is the topic on your research card, the **Keys (K)** are the index labels on every book spine, and the **Values (V)** are the passages retrieved from matching books.

**Figure 2: Transformer Neural Architecture**

> Insert a verified Transformer architecture diagram here. The previous image reference duplicated Figure 1 and has therefore been removed.

![Simplified Transformer architecture](assets/transformer-architecture.svg)

> **Figure 2:** Simplified high-level language-model flow from input tokens through embeddings, self-attention and feed-forward processing to output scores. This is an explanatory overview, not a complete layer-by-layer Transformer schematic.

#### Architectural Variants

| Architectural Variant | Attention Masking | Pretraining Objective | Representative Models & Use Cases |
|:---|:---|:---|:---|
| **Encoder-Only** | Bidirectional: Attends to both left and right context simultaneously. | Masked Language Modeling (predicting hidden tokens in context). | BERT [5], RoBERTa. Best for classification, embeddings, and entity extraction. |
| **Decoder-Only** | Causal / Masked: Attends strictly to past tokens (t' ≤ t). | Causal Language Modeling (autoregressive next-token prediction). | GPT-3/4 [6], Llama, Gemini, Claude. Best for generation, chat, and reasoning. |
| **Encoder-Decoder** | Bidirectional in Encoder; Causal cross-attention in Decoder. | Span corruption and sequence-to-sequence denoising. | T5, BART. Best for machine translation and structured summarization. |

---

### Training Process and Data Requirements

Many modern LLMs are developed through a multi-stage pipeline. The amount and type of training data, compute infrastructure, and exact training stages vary by model:

1. **Self-Supervised Pretraining:** Models ingest web crawls, books, academic articles, and code repositories to predict the next token, acquiring broad linguistic and factual representations.
2. **Supervised Fine-Tuning (SFT):** Models are fine-tuned on curated instruction-response pairs to follow user prompts reliably.
3. **Preference Alignment (RLHF / DPO):** Reinforcement Learning from Human Feedback (RLHF) [10] or Direct Preference Optimization (DPO) aligns responses with human helpfulness, honesty, and safety preferences.

![Typical LLM training and development pipeline](assets/llm-training-pipeline.svg)

#### Autoregressive Decoding Pseudocode

```python
def generate_text(model, tokenizer, prompt, max_new_tokens, temperature):
    token_ids = tokenizer.encode(prompt)
    for step in range(max_new_tokens):
        logits = model.forward(token_ids)[-1]           # Extract final-step logits
        scaled_logits = logits / max(temperature, 1e-5)
        probs = softmax(scaled_logits)                   # Normalize into probabilities
        next_token = sample_multinomial(probs)
        token_ids.append(next_token)
        if next_token == tokenizer.eos_token_id:
            break
    return tokenizer.decode(token_ids)
```

---

### Impact of Scaling in Large Language Models (Neural Scaling Laws)

Empirical research by Kaplan et al. (2020) [7] and Hoffmann et al. (2022) [8] established that LLM cross-entropy test loss $L$ decreases predictably as a power-law function of non-embedding parameters ($N$), training dataset tokens ($D$), and training compute FLOPs ($C \approx 6ND$):

$$L(N, D) \propto C^{-\alpha}$$

Under the **Chinchilla compute-optimal training** analysis, model size and training-token count should be balanced for a fixed compute budget; the often-quoted approximate token-to-parameter ratio is a result for that study's setting, not a universal rule. Scaling can improve measured performance, but does not guarantee specific capabilities. Claims about emergent abilities and reasoning remain an active research topic and should be interpreted carefully.

**Figure 3: Neural Scaling Laws for Large Language Models**

![Neural Scaling Laws](https://github.com/user-attachments/assets/6ad34d51-22bf-492e-932f-8fec131b0148)

> **Figure 3:** Neural Scaling Laws showing power-law test loss reduction across compute budgets (FLOPs), Chinchilla compute-optimal scaling, and emergent reasoning abilities.

![Factors involved in LLM scaling](assets/scaling-factors.svg)

#### GPT-3 vs. GPT-4 vs. Frontier LLMs Comparison

| Capability Dimension | GPT-3 (2020) [6] | GPT-4 (2023) | Frontier LLMs (2025–2026) |
|:---|:---|:---|:---|
| **Architecture** | Dense decoder-only Transformer | Not fully disclosed; avoid assuming one design | Varies by provider and model; often not fully disclosed |
| **Parameter Scale** | 175 billion parameters (published) | Not publicly confirmed in full | Varies; many providers do not disclose exact counts |
| **Context Window** | 2,048 tokens for the original GPT-3 models | Varies by model/version | Varies by model/version |
| **Modalities** | Text | Depends on model/version | Depends on model/version |

---

### Use Cases and Applications (Chatbots, Content Generation, etc.)

![Examples of Generative AI applications](assets/genai-applications.svg)


- **Conversational Chatbots & Enterprise RAG:** Retrieval-Augmented Generation (RAG) grounds LLM answers in verified organizational documents for customer support, legal review, and research synthesis.
- **Content Generation & Creative Media:** Automated technical writing, multilingual localization, marketing copywriting, and diffusion-based visual/audio production.
- **Software Engineering & Scientific Discovery:** Code completion, automated unit-test generation, vulnerability triage, and de novo molecular drug design.

---

### Limitations and Ethical Considerations

- **Hallucinations & Factuality Gaps:** Models optimize token plausibility rather than grounded truth and may fabricate citations or facts unless paired with retrieval verification.
- **Algorithmic Bias & Security:** Training corpora can encode societal biases, and deployed models remain vulnerable to adversarial prompt injection attacks.
- **Intellectual Property & Energy Footprint:** Large-scale pretraining raises copyright attribution questions and requires substantial data-center energy and water resources.

---

### Future Trends

Key emerging directions include:

- **Test-Time Compute Scaling** — allowing models to deliberate and verify steps before answering.
- **Autonomous Agentic Workflows** — capable of tool execution and multi-step task completion.
- **Small Language Models (SLMs)** — quantized to run locally on edge devices without cloud dependency.

---

## 2.6 Conclusion

Generative AI and Large Language Models use learned statistical patterns to generate content and assist with a wide range of tasks. Transformer architectures and large-scale training have contributed to major improvements in language modeling. However, scaling does not guarantee correctness or dependable reasoning. Responsible development and deployment require evaluation, data governance, and safeguards against hallucinations, bias, privacy risks, and security threats.

---

## 2.7 References

1. Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). *Attention Is All You Need*. Advances in Neural Information Processing Systems (NeurIPS), 30.
2. Goodfellow, I., Pouget-Abadie, J., Mirza, M., Xu, B., Warde-Farley, D., Ozair, S., Courville, A., & Bengio, Y. (2014). *Generative Adversarial Nets*. Advances in Neural Information Processing Systems (NeurIPS), 27.
3. Kingma, D. P., & Welling, M. (2013). *Auto-Encoding Variational Bayes*. International Conference on Learning Representations (ICLR).
4. Ho, J., Jain, A., & Abbeel, P. (2020). *Denoising Diffusion Probabilistic Models*. Advances in Neural Information Processing Systems (NeurIPS), 33, 6840–6851.
5. Devlin, J., Chang, M. W., Lee, K., & Toutanova, K. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*. Proceedings of NAACL-HLT.
6. Brown, T., Mann, B., Ryder, N., Subbiah, M., Kaplan, J. D., et al. (2020). *Language Models are Few-Shot Learners*. Advances in Neural Information Processing Systems (NeurIPS), 33, 1877–1901.
7. Kaplan, J., McCandlish, S., Henighan, T., Brown, T. B., Chess, B., et al. (2020). *Scaling Laws for Neural Language Models*. arXiv:2001.08361.
8. Hoffmann, J., Borgeaud, S., Mensch, A., Buchatskaya, E., Cai, T., et al. (2022). *Training Compute-Optimal Large Language Models*. Advances in Neural Information Processing Systems (NeurIPS), 35.
9. Wei, J., Tay, Y., Bommasani, R., Raffel, C., Zoph, B., et al. (2022). *Emergent Abilities of Large Language Models*. Transactions on Machine Learning Research (TMLR).
10. Ouyang, L., Wu, J., Jiang, X., Almeida, D., Wainwright, C., et al. (2022). *Training Language Models to Follow Instructions with Human Feedback*. Advances in Neural Information Processing Systems (NeurIPS), 35.

---

## 2.8 What Is an LLM and How Is It Built?

A Large Language Model (LLM) is a neural network trained to model sequences of tokens. Many modern LLMs use a Transformer architecture and are trained initially with a next-token prediction objective. A typical development workflow includes:

1. **Data preparation:** collect permitted and relevant text/code data; filter, clean and deduplicate it, while considering privacy, licensing and provenance.
2. **Tokenization:** convert text into token IDs that the model can process.
3. **Model setup:** map tokens to embeddings and process them through neural network layers.
4. **Pretraining:** train the model to predict tokens, adjusting parameters through backpropagation and optimization.
5. **Instruction tuning:** fine-tune on examples so the model follows instructions more effectively.
6. **Preference alignment:** optionally use approaches such as RLHF or DPO to shape responses according to preference data.
7. **Evaluation and safety testing:** test quality, factuality, robustness, bias and safety.
8. **Deployment and inference:** serve the model so it can process prompts and generate responses.

Not every LLM uses the same pipeline, and commercial model details may be undisclosed. This section describes a common high-level workflow, not the proprietary recipe of any specific provider.

---

## 2.9 Experimental Prompt Set and Cross-Model Comparison

The repository now includes five reusable prompts in the [`prompts/`](prompts/) folder:

1. [Prompt 1 — Fundamentals of Generative AI](prompts/prompt-01-foundations.md)
2. [Prompt 2 — Generative AI Architectures](prompts/prompt-02-architectures.md)
3. [Prompt 3 — Generative AI Applications](prompts/prompt-03-applications.md)
4. [Prompt 4 — Impact of Scaling in LLMs](prompts/prompt-04-scaling-llms.md)
5. [Prompt 5 — What Is an LLM and How Is It Built?](prompts/prompt-05-how-llms-are-built.md)

### Experimental procedure

Use the exact same prompt text for each selected AI tool. The assignment requires at least two tools; the comparison templates include ChatGPT, Gemini, Claude and Perplexity so that more tools can be tested if available. Record the exact model/version, date, settings, whether web search was enabled and response time. Verify important claims against reliable sources before scoring.

Evaluate each response on:

- Accuracy
- Creativity
- Hallucination / factual reliability
- Reasoning
- Speed
- Engineering usefulness

The [comparison guide](comparison/README.md), [evaluation rubric](comparison/evaluation-rubric.md) and [results template](comparison/results-template.md) provide the procedure and blank tables. Scores and observations must be entered only after the actual tests are completed. No model is pre-ranked in this report.

### Research accuracy note

Provider-specific architecture, parameter counts and context limits can change and may not be fully disclosed. Do not infer undisclosed details. Scaling laws describe empirical trends under particular training conditions; they do not guarantee that every larger model will be better on every task or that a particular capability will automatically emerge.

---

## Steps 3–7 Execution Summary

| Step | Action | Details |
|:---|:---|:---|
| **Step 3** | Research & Data Collection | The report lists foundational research papers and references. Each citation should be checked against the original publication before final academic submission. |
| **Step 4** | Content Development | Drafted explanations, examples, mathematical notation, and report sections covering the five requested topics. |
| **Step 5** | Visual & Technical Enhancement | Added comparative tables (Generative Model Families, Encoder vs. Decoder Variants, GPT-3 vs. GPT-4/Frontier) and autoregressive decoding pseudocode. |
| **Step 6** | Review & Edit | A preliminary consistency pass has been made. Independent technical review, citation verification, and proofreading should be completed before submission. |
| **Step 7** | Finalize & Export | Markdown report source is maintained in this repository. A PDF export is provided separately only after the PDF file has been generated and verified. |

---

## Output

The primary report is maintained as Markdown in this repository. A PDF copy should be treated as available only when a generated PDF file is attached or committed. The cross-model comparison remains pending until at least two AI tools have been tested with the identical prompts. The illustrative sample data in `comparison/illustrative-sample-results.md` is simulated and must not be presented as measured results.

**Output Example:** The report source includes explanatory tables, formulas, pseudocode, and a scaling-law figure. Figure 1 is shown in the Generative AI section above; the duplicated image reference has been removed.

**Worked LLM Generation Example:**
Given the input prompt `"Explain attention in one sentence:"`, the tokenizer encodes the text into subword IDs, self-attention weighs contextual relationships across tokens, and autoregressive decoding samples the output:

> *"Attention allows a model to dynamically focus on the most relevant words in a sequence when predicting the next word."*

---

## Result

The comprehensive Markdown report on the **Fundamentals of Generative AI and Large Language Models (LLMs)** has been prepared with the requested subject areas, figures, technical explanations, and references. The five standardized prompts and comparison resources are also prepared. However, the cross-model experiment is not yet complete: no actual multi-provider outputs, measured response times, or experimental screenshots are included. Sample scores are explicitly illustrative only.

---

*Report compiled from primary literature: NeurIPS · ICLR · NAACL · arXiv · TMLR*


---

## Experimental Completion Status

The five standardized prompts and model-comparison templates have been added to this repository. The cross-model experiment itself is **pending** until identical prompts are submitted to at least two AI tools and the resulting answers are evaluated. The comparison scores, response times, screenshots and final observations must reflect those actual runs.

**Note on report export:** This repository contains the Markdown report source. Do not claim a PDF is included unless the PDF file is present and verified.
