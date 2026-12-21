**What the April test says (19 unseen clients, 8 of them new to the panel, 31,745 pages; per-client base rate 0.47):**

- **As a classifier, the model holds up a month later:** AUC **0.81**, against 0.70 for the rule and 0.50 for random. That is the same as March (0.81 in Week 5), so the signal did not fade with time.
- **As a top-10 queue, the model's edge is gone:** per-client precision@10 is **0.66** for the model vs **0.65** for the rule. In Week 5 it was 0.68 vs 0.51. The rule gained in April, so the Week 5 gap was partly one month's luck.
- **On value, the rule wins and model × stake wins most:** the rule's top 10 covers **45%** of missed clicks, the plain model only **35%** (it picks small zero-click pages, as Week 5 showed), and **model × clicks at stake covers 48%**, with precision@10 0.67.
- **Verdict:** under the honest split, the useful product is **model × clicks at stake**: probability it stays stuck × clicks to win back. It is at least as precise as the rule and covers slightly more value. The plain probability ranking should not be the editor queue.

*Limits:* one later month, 19 clients, and per-client numbers average over clients with very different sizes. The 0.66 vs 0.65 difference is noise-sized; treat these as directional.
