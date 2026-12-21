**Audit verdicts:**

| Check | Result | Verdict |
|---|---|---|
| Timeline | last feature day Mar 15 / Apr 15 < first label day Mar 16 / Apr 16 | ✅ clean |
| Forbidden columns + grain | none present, one row per page | ✅ clean |
| Poison test | 0.805 → **1.000** with late CTR added | ✅ harness catches leaks |
| Train-without | biggest drop: impressions, −0.05; any other feature −0.005 or less | ✅ no single feature carries it |
| Band medians from train folds only | 0.805 → 0.805 | ✅ no measurable leak |
| Late-impressions filter | drops **6.6%** of pages; they are small (median 148 vs 659 impressions) and mostly zero-click (74% vs 33%) | ⚠️ **disclosed limitation** |

**About the one warning:** the filter is a choice, not a leak in the features. A page needs enough late impressions for "stuck" to be measurable at all. But it means the model is evaluated only on pages that *stayed visible* in the second half of the month. The pages it drops look exactly like the model's favourite picks (small, zero clicks), so in live use, some top-ranked pages would simply fade from search. I'll state this in the capstone limitations.

**Something the ablation taught me:** dropping `ctr_early`, `pos_early` or `ctr_vs_band_early` alone costs nothing, because the other two carry the same information (CTR vs band is CTR divided by a band median, and the band comes from position). They are redundant, not useless; permutation importance in Week 5 spread credit across them.
