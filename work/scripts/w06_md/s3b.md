**Audit verdicts:**

| Check | Result | Verdict |
|---|---|---|
| Timeline | last feature day Mar 15 / Apr 15 < first label day Mar 16 / Apr 16 | ✅ clean |
| Forbidden columns + grain | none present, one row per page | ✅ clean |
| Poison test | 0.805 → **1.000** with late CTR added | ✅ harness catches leaks |
| Train-without | biggest drop: impressions, −0.05; any other feature −0.005 or less | ✅ no near-perfect feature |
| Train-without both CTR columns | 0.805 → **0.714** | ✅ CTR is the strongest signal, as my lane expects |
| Band medians from train folds only | 0.805 → 0.805 | ✅ no measurable leak |
| Late-impressions filter | drops **6.6%** of pages; they are small (median 148 vs 659 impressions) and mostly zero-click (74% vs 33%) | ⚠️ **disclosed limitation** |

**About the one warning:** the filter isn't a leak in the features, but it changes what my scores mean. A page needs enough late impressions to be graded at all, so I only grade pages that *stayed visible*. When I rank April without the filter, **58% of the plain model's top-10 picks** fall below 100 late impressions, against 16% for the rule and 16% for model × stake. So the plain model's precision@10 leaves out more than half of what it would really show an editor. This goes in the capstone limitations.

**What the ablation taught me:** dropping either CTR column alone costs nothing, because the other one covers for it. Dropping both costs 0.09, more than dropping impressions (0.05). So CTR is the strongest signal, and the one-at-a-time test hides that. Impressions and CTR alone reach 0.798; position and position shift add almost nothing.
