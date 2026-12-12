# Second chemistry seed: criteria fixed before any result
Written before any seed-2 checkpoint was evaluated (file timestamp below; training had just started).

Seed 2 = --seed 1 reruns of GRPO lr 2e-6 (150 steps), SFT lr 1e-5 and SFT lr 3e-5 (and SFT lr 1e-4 only if
time allows), same data and evaluation as seed 1. Pairs are formed within seed 2 by the fixed rule (nearest
accuracy, within 2 points). "Each checkpoint once" = the subset in which no checkpoint appears twice.

Fig. 2 (chemistry half) replicates if, within seed 2, (a) no pair significantly favours SFT and (b) the pooled
estimate counting each checkpoint once has a 95% CI above zero. If either fails, the report says the chemistry
result did not replicate across seeds, and the Fig. 2 verdict rests on GSM8K (two seeds) alone. Fewer than
two seed-2 pairs = not testable on seed 2.

Fig. 7 (representations): direction replicates if RL's CKNNA exceeds SFT's in every seed-2 pair, in all five
text batches. Strong only if direction replicates AND a matched gap of at least 0.19 (half the paper's 0.38)
appears in both seeds; otherwise Partial. Without SFT lr 1e-4 in seed 2 this size test cannot pass.

Fig. 11 (chemistry): pre-specified pooled quadratic fit (GRPO + SFT, both seeds, base model included).
Strong if R^2 >= 0.65 and the fitted curve is monotone over the data; Partial if 0.30 <= R^2 < 0.65 or not
monotone; Not reproduced if R^2 < 0.30.

Not rerun, verdicts unchanged by seed 2: REINFORCE (Fig. 4), SimPO (Fig. 4), MNIST, Sec. 6, Fig. 9.

## Amendment, made before any seed-2 checkpoint was evaluated (timestamp of this file)
Run order changed so that SFT lr 1e-4 runs second (after SFT lr 1e-5) and SFT lr 3e-5 runs last, after the
question-2 runs. Reason: only two SFT runs fit before 09:00 ET, and the Fig. 7 size criterion above needs
SFT lr 1e-4. The analysis at 09:00 uses GRPO lr 2e-6 + SFT lr 1e-5 + SFT lr 1e-4; it is rerun, with the
same criteria, once SFT lr 3e-5 is in. The criteria themselves are unchanged.
