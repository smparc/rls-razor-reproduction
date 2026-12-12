# RL's Razor reproduction: code

Code behind the report "RL's Razor reproduction". Everything ran on one Quadro RTX 6000 (24 GB, no bf16),
Python 3.10, torch 2.13.0+cu130, transformers 5.17.0, trl 1.14.2, vllm 0.31.0, datasets 5.2.0,
lm-evaluation-harness for the six prior-task benchmarks. MNIST runs on CPU.

Checkpoints and raw results are not included (tens of GB). The scripts write them to `runs*/` and
`results*/`; every number in the report is read from `results*/summary.csv`, `results*/matched_pairs.json`
and the MNIST `results_mnist*/` folders.

## Pipeline

| Step | Script | What it does |
|---|---|---|
| Prompt format, answer checking | `common.py` | Shared by every script. `TASK=gsm8k` (default) or `TASK=chem` (SciKnowEval Chemistry L3). |
| SFT data | `build_sft_data.py`, `build_general_data.py`, `make_noise.py`, `make_ablation_data.py` | Teacher answers (Qwen2.5-7B-Instruct, kept if correct), human / R1-style / own-answer data, label noise, general-data mixes, SimPO pairs. |
| Training | `train_sft.py`, `train_grpo.py`, `train_simpo.py` | Full-parameter SFT; Dr. GRPO (and 1-0 REINFORCE with `--adv reinforce01`); SimPO with `--loss sum` (the paper's form) or `--loss avg`. All take `--seed`. |
| Evaluation of one checkpoint | `eval_ckpt.sh` | New-task accuracy (`eval_gsm8k.py`), the six benchmarks (`eval_forgetting.py`), KL to base (`kl_measure.py`, `build_kl_ref.py`), CKNNA (`cka.py`). Skips parts already done. |
| Collect | `collect.py` | One row per checkpoint in `results*/summary.csv`, with paired-bootstrap CIs vs base. |
| Matched pairs (Fig. 2, 4, 9, Q1) | `fig2_paired.py` | Fixed matching rule, paired item-level bootstrap; also a pooled estimate that counts each checkpoint once. |
| Figures and LLM Table 1 | `paper_figs.py`, `table1_llm_sens.py`, `cknna_pairs.py` | Fig. 2, 4, 7, 11 in the paper's format; R^2 of each forgetting predictor by subset; five-batch CKNNA gaps. |
| Update statistics (Sec. 6) | `weight_stats.py` | Fraction of unchanged parameters, update rank. |
| MNIST (Fig. 3, 9, Table 1) | `mnist_razor.py`, `mnist_pretrain_probe.py`, `mnist_summary.py`, `table1_paired.py` | ParityMNIST / FashionMNIST toy study on CPU. |

`TASK`, `RESULTS_DIR` and `RUNS_DIR` select the task and the folders, so the same scripts analyse GSM8K
(`results/`), chemistry (`results_chem/`) and the second chemistry seed (`results_chem_s1/`).

## Experiment queues (in the order they ran)

`run_base_eval.sh` (base model and eval noise), `smoke.sh`, `pilot.sh`, `pilot2.sh` (Phase 1),
`phase2a.sh` (main GSM8K sweep), `phase3.sh`, `phase3b.sh` (label/reward noise, data mixing, diagnostics),
`phase4.sh`, `phase4b.sh`, `phase4c.sh` (remaining paper claims, reference-solution KL, SimPO),
`tier1.sh` (five-batch CKNNA, paper-exact SimPO), `mnist_queue.sh`, `mnist_queue2.sh`, `mnist_queue3.sh`
(MNIST follow-ups and group-size test), `sci.sh`, `fixkl.sh` (chemistry task),
`sci_seed2.sh`, `seed2_analysis.sh` (second chemistry seed), `q2_seed2.sh` (second seed of the question-2 noise runs, then `chem_s1_extra.sh`, the last chemistry seed-2 run).

## Reproducing a figure or table

| Report item | Command (after the runs above) |
|---|---|
| GSM8K Fig. 2, 4, 7, 11 | `python collect.py && python paper_figs.py` |
| Chemistry Fig. 2, 4, 7, 11 | `TASK=chem python collect.py && TASK=chem python paper_figs.py` |
| Matched-pair tables | `python fig2_paired.py`, `TASK=chem python fig2_paired.py` |
| LLM predictor tables (Fig. 11 / Table 1) | `python table1_llm_sens.py`, `TASK=chem python table1_llm_sens.py` |
| Five-batch CKNNA gaps | `TASK=chem python cknna_pairs.py` (needs `cka.py --batches 5` outputs) |
| MNIST tables | `python mnist_summary.py results_mnist_pt5 results_mnist_pt5_seed1 ...`, `python table1_paired.py` |
| Second chemistry seed | `bash seed2_analysis.sh`; `fig_verdicts.py` applies the criteria fixed beforehand in `results/chem_s1_PREREGISTERED.md` |
| Question 2 across two seeds | `python q2_seeds.py` |
| Question 3 at equal steps | `python q3_stepmatched.py` |
| Predictors pooled over both chemistry seeds | `python chem_pooled_predictors.py` (after `seed2_analysis.sh`) |

## Result tables included

`results/` holds the per-checkpoint summaries (`gsm8k_summary.csv`, `chem_summary.csv`) and matched-pair outputs (`*_matched_pairs.json`) that the report's numbers come from, plus `q2_seeds.json`, `q3_stepmatched.json` and the second chemistry seed's summary, matched pairs and verdicts (`chem_s1_*`). Per-item records and checkpoints are not included.

## Other helpers

`grpo_log.py` (summarise a GRPO log), `answer_consistency.py` (does a boxed answer appear in the
reasoning), `plot.py` (quick-look plots).
