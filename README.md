# RL's Razor at Small Scale

A reproduction of [RL's Razor: Why Online Reinforcement Learning Forgets Less](https://arxiv.org/abs/2509.04259) (Shenfeld, Pari and Agrawal, 2025) with **Qwen2.5-0.5B-Instruct** on a single 24 GB GPU.

The paper finds that fine-tuning with on-policy RL forgets less prior knowledge than supervised fine-tuning (SFT) at the same new-task accuracy. It explains this with *RL's Razor*: forgetting is governed by the forward KL divergence from the base model on the new task, and on-policy RL is biased towards KL-minimal solutions. This repository fine-tunes the 0.5B model on GSM8K and on the paper's SciKnowEval Chemistry L3 task, measures forgetting on the paper's six prior-task benchmarks, and reruns the paper's ParityMNIST experiments.

**Report:** [`report/RLs_Razor_reproduction.pdf`](report/RLs_Razor_reproduction.pdf) (LaTeX source in [`report/main.tex`](report/main.tex); an HTML version is in [`report/index.html`](report/index.html)).

## Main result

**RL forgets less than SFT at matched accuracy, on both tasks.** The paper's main claim reproduces at 0.5B.

- **GSM8K:** 12 of 13 matched GRPO/SFT pairs favour GRPO significantly and none favour SFT. At 48–56% accuracy, GRPO keeps 1.3–3.1 more points of prior-task score.
- **Chemistry:** GRPO forgets 4.2 points less than SFT on average (95% CI [+3.3, +5.1]). A second training seed, judged against criteria written down before its results existed, confirms it (+6.5 [+5.2, +7.7], counting each checkpoint once).
- **The cause is on-policy data.** 1-0 REINFORCE, which has no negative examples, forgets as little as GRPO, and SFT on an RL model's own outputs inherits its low forgetting.

The paper's KL explanation transfers only in part. On-task forward KL tracks forgetting within each method but not across methods: pooled R² is 0.61 on chemistry and 0.04 on GSM8K, against 0.71 in the paper. Off-task measures, such as representation similarity to the base model, predict forgetting far better (R² 0.94–0.96).

## Scorecard

Of ten claims tested, five reproduce strongly, four partially, and one could not be tested.

| Paper claim | This reproduction | Verdict |
|---|---|---|
| Fig. 2: RL forgets less than SFT at matched accuracy | GSM8K 12 of 13 pairs favour GRPO; chemistry 7 of 9 (seed 1) and 3 of 3 (seed 2); none favour SFT | Strong |
| Fig. 4: on-policy 1-0 REINFORCE forgets like GRPO | Forgets less than SFT on GSM8K (+1.6 [+0.6, +2.4]) and chemistry (+3.6 [+2.5, +4.6]) | Strong |
| Fig. 9: SFT on an RL policy's outputs inherits its low forgetting | LLM: within noise after one epoch. MNIST: all 28 students match their teachers | Strong |
| Fig. 7: RL keeps representations closer to base (CKNNA) | Same direction on both tasks; chemistry gaps up to 0.26 (paper: 0.38) | Strong |
| Sec. 6: updates are dense and full rank | 98–99.7% of parameters change; about 99% of full rank | Strong |
| Fig. 11: on-task forward KL predicts LLM forgetting | R² 0.61 on chemistry (both seeds), 0.04 on GSM8K (paper: 0.71) | Partial |
| Table 1: forward KL is the best predictor on MNIST | A KL measure is best on all four seeds; forward KL on two | Partial |
| Fig. 3 left: RL beats SFT on ParityMNIST | RL with a KL penalty throughout; plain RL up to about 92% accuracy | Partial |
| Fig. 3 middle: one forgetting–KL curve for all methods | R² 0.89–0.93 on four seeds (paper: 0.96) | Partial |
| Fig. 4: offline SimPO behaves like SFT | The paper's exact SimPO loss never improves either task, so there is no matched comparison | Untestable |

Section 5 of the report explains each partial and untestable result: what was found, why it differs from the paper, and what would settle it.

## Three follow-up questions

**1. Does SFT on the model's own correct answers forget like SFT or like RL?**
It keeps prior skills like RL but does not learn: GSM8K falls 3–4 points. The on-policy version, 1-0 REINFORCE, which resamples from the current model as it trains, gains +2.3 points of GSM8K with no forgetting.

**2. Which method holds up better when labels or rewards are noisy?**
On forgetting, both: noise never made either method forget more, on either of two seeds. On learning, GRPO is fragile to flipped rewards. With 40% of rewards flipped, GSM8K falls 15.6 and 9.7 points below the clean run, ending below the untrained model on both seeds. A first-seed sign that wrong gold answers hurt GRPO did not replicate.

**3. How much general data must be mixed into SFT before it forgets as little as RL?**
No amount tried (up to 2:1) reliably closes the gap. Whose answers the general data contains matters more than how much of it there is. A 1:1 mix of the model's own answers reaches RL's level after one epoch but not after two. A 1:1 mix of another model's answers (UltraChat's originals) roughly doubles forgetting (−2.9 points, against −1.3 to −1.6 with no mix). Comparing at equal training steps gives the same answer.

## Setup

- **Model:** Qwen2.5-0.5B-Instruct, full-parameter fine-tuning. The paper uses the 3B model.
- **New tasks:** GSM8K (49.0% before training) and SciKnowEval Chemistry L3 four-option questions (22.2% before training).
- **Forgetting:** mean score on HellaSwag, WinoGrande, TruthfulQA, MMLU, HumanEval and IFEval, compared with the untrained model.
- **Methods:** Dr. GRPO (TRL, no KL penalty, 8 samples per prompt), SFT on Qwen2.5-7B-Instruct's correct answers, 1-0 REINFORCE, SimPO, SFT on an RL policy's outputs, plus the noise and data-mixing variants for the three questions.
- **Comparisons:** each SFT checkpoint is matched to the GRPO checkpoint closest in new-task accuracy under a fixed rule, with paired item-level bootstrap intervals.
- **Hardware:** one Quadro RTX 6000 (24 GB, no bf16), so weights are kept in fp32 with fp16 autocast. MNIST runs on CPU.

Appendix A of the report lists every deviation from the paper.

## Repository layout

```
report/
  RLs_Razor_reproduction.pdf   the report
  main.tex                     its LaTeX source (pdflatex main.tex, run twice)
  index.html                   HTML version of the report
  figs/                        figures used by both
code/
  README.md                    pipeline, software versions, and the command behind each figure and table
  *.py, *.sh                   data building, training, evaluation, analysis and experiment queues
  results/                     per-checkpoint summaries, matched pairs, and the second seed's
                               pre-registered criteria and verdicts
```

## Reproducing

See [`code/README.md`](code/README.md) for the full pipeline, the order the experiment queues ran in, and the command that regenerates each figure and table. Checkpoints and raw generations are not included (tens of GB); the scripts write them to `runs*/` and `results*/`.

The main software versions were Python 3.10, PyTorch 2.13, Transformers 5.17, TRL 1.14, vLLM 0.31 and lm-evaluation-harness.

## Limitations

- **Scale:** 0.5B parameters against the paper's 3B. Whether the KL law (Fig. 11) holds at 3B is still open; testing it needs a bf16 GPU.
- **Second chemistry seed:** its GRPO run learned faster than every SFT run, so only two independent matched comparisons formed.
- **Chemistry was added after the GSM8K results came in weak** on two of the paper's mechanistic claims. It is the paper's own task, and its analysis was fixed in advance.

## Citation

The original paper:

```bibtex
@article{shenfeld2025rlrazor,
  title   = {RL's Razor: Why Online Reinforcement Learning Forgets Less},
  author  = {Shenfeld, Idan and Pari, Jyothish and Agrawal, Pulkit},
  journal = {arXiv preprint arXiv:2509.04259},
  year    = {2025}
}
```

Reproduction by Matthew Park, December 2026.
