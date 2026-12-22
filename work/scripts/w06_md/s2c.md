**What the April test says (19 clients the model never trained on; 14 have more than 10 pages):**

- **Separating stuck pages from recovering ones: the model holds up.** AUC is **0.81**, against 0.70 for the rule, about the same as in March.
- **Top-10 precision: level.** On clients with more than 10 pages the model gets 0.68 and the rule 0.67 (gap +0.01, 95% interval −0.07 to +0.11). The Week 5 lead (0.68 vs 0.51) did not repeat, even on the same 11 clients: in April the rule gets 0.74 there and the model 0.71. I can't say why from two months.
- **Value: the plain model is worse than the rule.** Its top 10 holds 12% of a client's missed clicks on average, the rule's 25% (gap −0.13, interval −0.20 to −0.06; worse on 12 of 14 clients). It picks small zero-click pages, as Week 5 showed.
- **Model × clicks at stake: level with the rule, not better.** 29% against 25% looks like a win, but the interval (−0.01 to +0.11) includes zero, and without the one client that helps it most the gap is +0.003. It does fix the plain model's value problem (+0.17, interval +0.09 to +0.26).
- **The queues are small.** Pooled over all clients, the top 10s hold only about 6% of missed clicks (rule 5.9%, model × stake 6.4%, plain model 0.4%).

**Verdict:** I found no measured reason to replace the rule for the editor's queue. By my Week 2 bar (rule + 5 points of precision@10), neither model version passes in April, so **the rule ships**: it is as good and easier to explain. Don't rank an editor's queue by the plain probability.

*Limits:* one later month. 98% of test pages come from the 11 clients I had already looked at in Week 5, and 76% of test pages were also in the March slice. I compared several rankings on April, so any new choice between them needs a fresh month. The intervals cover differences between clients, not between months.
