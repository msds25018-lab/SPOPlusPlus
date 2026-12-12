# SPO++: Reproducing and Extending Self-Supervised Prompt Optimization

This project reproduces **Self-Supervised Prompt Optimization (SPO)** by [Xiang et al. (2025)](https://arxiv.org/abs/2502.06855) on the BBH-Navigate benchmark, and proposes **SPO++**, which adds three improvements to the original algorithm.

SPO improves a prompt without any ground-truth labels. An optimizer LLM rewrites the prompt, an executor LLM answers a few questions with the old and new prompts, and an evaluator LLM compares the two sets of answers side by side. The new prompt is kept only if its answers are judged better.

Course project, Deep Learning, MS Data Science, Information Technology University (ITU), Lahore. Author: Muhammad Umar Niazi.

## Method

**SPO baseline (Algorithm 1 of the paper).** Each iteration runs an Optimize, Execute, Evaluate loop on the same 3 questions, sampled once at the start. The prompt templates are copied verbatim from the paper's appendix.

**SPO++ adds three improvements**, each controlled by its own flag. With all three off, the code is exactly the baseline.

| Improvement | What it does | Why |
|---|---|---|
| Ensemble Evaluator | 3 evaluator calls with the answer order alternated; majority vote decides | Reduces the position bias of LLM judges, which tend to prefer the first answer |
| Curriculum Sampling | Resamples the 3 questions every iteration, weighted by each question's error rate (alpha = 2.0) | Stops the optimizer over-fitting the prompt to one fixed set of questions |
| Meta-Prompt Memory | After each iteration, a short lesson is extracted and the 6 most recent lessons are added to the optimizer's prompt | Stops the optimizer from repeating changes that already failed |

## Setup

| Setting | Value |
|---|---|
| Benchmark | BBH-Navigate (BIG-Bench Hard): spatial navigation questions with Yes/No answers |
| Data split | 250 examples, seed 42: 50-question pool for optimization, 200 held-out test questions |
| Optimizer model | GPT-4o (temperature 0.7) |
| Executor model | GPT-4o-mini (temperature 0.0) |
| Evaluator model | GPT-4o-mini (temperature 0.3) |
| Questions per iteration | 3 |
| Starting prompt | The paper's chain-of-thought prompt for BBH-Navigate |

GPT-4o replaces the paper's Claude-3.5-Sonnet optimizer. This matches the paper's own published SPO* configuration, so the results can be compared with it.

Test-set labels are used only to measure accuracy. All optimization decisions come from LLM comparisons, never from labels.

## Results

Full results, figures and discussion are in `Project_Report.pdf`. These are single runs on a 60-question test subset, so small differences should be treated with caution.

| Run | SPO (baseline) | SPO++ |
|---|---|---|
| 10 iterations, final test accuracy | 98.3% | 96.7% |
| 20 iterations | Peaks at 100% (iteration 6), drops to 93.3% (iteration 14), ends at 95.0% | Stays at or above 95% throughout, ends at 95.0% |

- At 10 iterations both methods are near the ceiling of this task, and the baseline is in line with the paper's published SPO* result (96.3%).
- Over 20 iterations, the baseline over-fits to its fixed 3 questions. Curriculum sampling keeps SPO++ more stable.
- SPO++ costs slightly more: 570 vs 510 GPT-4o-mini calls and 20 vs 10 GPT-4o calls at 10 iterations, a few cents per run.

The outputs saved inside `Project_Code.ipynb` come from other runs with different settings, such as 5 iterations or the full 200-question test set, so they do not exactly match the tables above.

## Files

```
Project_Code.ipynb              Full implementation: SPO baseline, SPO++ improvements, experiments, plots
Project_Report.pdf              Technical report with all results and figures
DL Project Presentation.pdf     Presentation slides
```

## How to run

The notebook is designed for Google Colab and needs only an OpenAI API key.

**1. Install the package**

```
pip install openai
```

**2. Add the data.** Download `navigate.json` from the `bbh` folder of the official [BIG-Bench-Hard repository](https://github.com/suzgunmirac/BIG-Bench-Hard) and place it next to the notebook.

**3. Open `Project_Code.ipynb`** and enter your OpenAI API key when asked.

**4. Set the run options** in the configuration cell:

```
N_ITERATIONS = 10          # 10 is the paper default; 20 for the longer run
TEST_SUBSET_SIZE = 200     # 200 = full test set; use a smaller number for a cheaper run
EVAL_EVERY = 2             # how often to score the best prompt on the test set

BASELINE_CONFIG = SPOConfig(ensemble_size=1, curriculum=False, memory=False)
SPOPP_CONFIG    = SPOConfig(ensemble_size=3, curriculum=True,  memory=True)
```

**5. Run all cells.** The notebook runs both methods on the same data and prints a comparison table and accuracy curves. An optional ablation cell (`RUN_ABLATION = True`) tests each improvement on its own, at about 5 times the cost.

## Reference

J. Xiang et al., "Self-Supervised Prompt Optimization," arXiv:2502.06855, 2025.
