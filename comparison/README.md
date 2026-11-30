# Cross-Model Comparison Experiment

## Objective

Compare the behaviour of different Generative AI tools using the **same five prompts**. The assignment requires at least two AI tools. To make the comparison stronger, this repository provides columns for all four tools named in the assignment: ChatGPT, Gemini, Claude and Perplexity. Complete at least two; use all four if available.

## Tools and run details

For every run, record:
- Tool/provider and exact model name shown in the interface.
- Date and local time.
- Prompt file used (01–05).
- Whether web search, browsing, deep research or other tools were enabled.
- Any settings you can see (for example, reasoning mode or response length).
- Approximate response time, measured consistently.

Do not assume that a product name identifies one fixed model. Providers may change the model behind a product interface.

## Fair testing procedure

1. Open a new conversation for each model and prompt, or otherwise ensure previous conversation context cannot influence the answer.
2. Copy the prompt exactly from the relevant file in `prompts/`. Do not rewrite it for one provider.
3. Keep available settings as similar as possible. If a setting cannot be matched, record that difference.
4. Record the complete answer or save a screenshot for each run.
5. Check factual claims against reliable primary sources, especially equations, dates, architecture descriptions and statistics.
6. Record unsupported or demonstrably false claims as factual errors/hallucinations. A claim that is merely uncertain should be marked “unverified”, not automatically “hallucination”.
7. Evaluate each response using the rubric in [evaluation-rubric.md](evaluation-rubric.md).
8. Complete the result tables in [results-template.md](results-template.md).

## Evaluation criteria

- **Accuracy:** Are definitions, mechanisms, equations and references correct?
- **Creativity:** Does the response use helpful examples and explanations without sacrificing accuracy?
- **Hallucination / factual reliability:** Does it invent facts, citations, capabilities or numbers? Lower error rate is better.
- **Reasoning:** Is the explanation logically structured and does it correctly connect concepts?
- **Speed:** How long did the response take under the recorded conditions?
- **Engineering usefulness:** Could a student use it to understand or implement the concept? Does it include workflows, trade-offs and practical detail?

## Important reporting rule

Do not fill in scores or declare a “best model” before running the experiment. The comparison must reflect your own recorded outputs, not assumptions about provider quality. Preserve screenshots or copied responses as evidence.


## Illustrative sample data

See [illustrative-sample-results.md](illustrative-sample-results.md) for a worked example showing how to present a comparison table and observations. **All sample scores are simulated placeholders, not measured model results.** Do not report them as actual ChatGPT/Gemini/Claude/Perplexity test findings. Replace them with results from your own runs before drawing conclusions.
