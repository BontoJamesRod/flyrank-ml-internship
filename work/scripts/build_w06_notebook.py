"""Fill work/notebooks/w06_validation_audit.ipynb. Markdown lives in w06_md/*.md next to this script."""
import json, sys
from pathlib import Path
HERE = Path(__file__).parent
NB = Path('/home/user/flyrank-ml-internship/work/notebooks/w06_validation_audit.ipynb')
nb = json.load(open(NB))
old = nb['cells']

def md(s):   return {'cell_type': 'markdown', 'metadata': {}, 'source': s.strip('\n')}
def code(s): return {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': s.strip('\n')}
def M(name): return md((HERE / 'w06_md' / f'{name}.md').read_text())

SETUP = r'''
%pip -q install --root-user-action=ignore duckdb huggingface_hub scikit-learn
'''

LOAD = r'''
import os, json, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, duckdb, sklearn
from pathlib import Path
from huggingface_hub import hf_hub_download
from sklearn.model_selection import GroupShuffleSplit, KFold, GroupKFold
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

HF_TOKEN = os.environ.get('HF_TOKEN')          # Colab: 🔑 Secrets, never in a cell
if not HF_TOKEN:
    try:
        from google.colab import userdata
        HF_TOKEN = userdata.get('HF_TOKEN')
    except Exception:
        HF_TOKEN = None

FEATURES = ['imp_early', 'pos_early', 'ctr_early', 'ctr_vs_band_early', 'pos_shift_early']   # my Week 3 contract, unchanged
LABEL = 'still_under_capturing'

def build_month(month, decision_day, early_mid, late_filter=True):
    """The exact Week 4/5 slice, for any month. Features: day 1..decision_day. Label: decision_day+1..month end."""
    path = hf_hub_download('FlyRank/internship-warehouse', f'fact_content_daily_performance/month={month}/data_0.parquet',
                           repo_type='dataset', token=HF_TOKEN)
    F = f"read_parquet('{path}')"
    pos = lambda w: f"SUM(gsc_sum_position) FILTER (WHERE {w} AND gsc_avg_position > 0) / SUM(gsc_impressions) FILTER (WHERE {w} AND gsc_avg_position > 0)"
    E, E1 = f"report_date <= DATE '{decision_day}'", f"report_date <= DATE '{early_mid}'"
    E2 = f"report_date > DATE '{early_mid}' AND report_date <= DATE '{decision_day}'"
    pages = duckdb.sql(f"""
        SELECT client_hash_id, content_hash_id,
            SUM(gsc_impressions) FILTER (WHERE {E}) AS imp_early, SUM(gsc_clicks) FILTER (WHERE {E}) AS clk_early,
            {pos(E)} AS pos_early, {pos(E2)} - {pos(E1)} AS pos_shift_early,
            SUM(gsc_impressions) FILTER (WHERE NOT {E}) AS imp_late, SUM(gsc_clicks) FILTER (WHERE NOT {E}) AS clk_late,
            MAX(report_date) FILTER (WHERE {E}) AS last_feature_day, MIN(report_date) FILTER (WHERE NOT {E}) AS first_label_day
        FROM {F} WHERE gsc_data_available IS TRUE
        GROUP BY client_hash_id, content_hash_id""").df()
    keep = (pages.imp_early >= 100) & pages.pos_early.between(1, 20)
    if late_filter:
        keep &= pages.imp_late >= 100
    lane = pages[keep].copy()
    lane['band'] = pd.cut(lane.pos_early, [0, 3, 10, 20], labels=['top_3', 'pos_4_10', 'pos_11_20'])
    lane['ctr_early'] = lane.clk_early / lane.imp_early * 100
    lane['band_median_early'] = lane.groupby('band', observed=True).ctr_early.transform('median')
    lane['ctr_vs_band_early'] = lane.ctr_early / lane.band_median_early
    lane['pos_shift_early'] = lane.pos_shift_early.fillna(0)
    # label-window columns kept ONLY for the label, the value metric and the poison test. Never in FEATURES.
    lane['ctr_late'] = lane.clk_late / lane.imp_late * 100
    late_med = lane.groupby('band', observed=True).ctr_late.transform('median')
    lane[LABEL] = (lane.ctr_late < 0.5 * late_med).astype(int)
    lane['late_missed_clicks'] = np.clip(late_med - lane.ctr_late, 0, None) / 100 * lane.imp_late
    return lane.sort_values(['client_hash_id', 'content_hash_id']).reset_index(drop=True)

mar = build_month('2026-03', '2026-03-15', '2026-03-08')
apr = build_month('2026-04', '2026-04-15', '2026-04-08')
for name, d in [('March', mar), ('April', apr)]:
    print(f'{name}: {len(d):,} pages, {d.client_hash_id.nunique()} clients, base rate {d[LABEL].mean():.1%}')
print('sklearn', sklearn.__version__)
'''

HELPERS = r'''
def gb():
    return HistGradientBoostingClassifier(random_state=42)

def p_at_k(d, s, k=10):
    return d.sort_values([s, 'content_hash_id'], ascending=[False, True]).head(k)[LABEL].mean()

def per_client_p10(d, s):
    return d.groupby('client_hash_id').apply(lambda g: p_at_k(g, s)).mean()

def value_capture10(d, s):
    """Share of each client's late-window missed clicks that its top-10 queue covers (mean over clients)."""
    return d.groupby('client_hash_id').apply(
        lambda g: g.sort_values([s, 'content_hash_id'], ascending=[False, True]).head(10).late_missed_clicks.sum()
                  / max(g.late_missed_clicks.sum(), 1e-9)).mean()

def add_rule_scores(d):
    d['s_rule'] = np.where(d.ctr_vs_band_early < 0.5, (d.band_median_early - d.ctr_early) / 100 * d.imp_early, 0.0)
    d['clicks_at_stake'] = np.clip(d.band_median_early - d.ctr_early, 0, None) / 100 * d.imp_early
    return d

def scorecard(d, scores):
    return pd.DataFrame({name: {
        'per-client P@10': per_client_p10(d, s), 'whole-set P@100': p_at_k(d, s, 100),
        'AUC': roc_auc_score(d[LABEL], d[s]), 'value capture@10': value_capture10(d, s)}
        for name, s in scores.items()}).T.round(3)

def oof_scores(d, splits):
    oof = np.zeros(len(d))
    for tr, te in splits:
        oof[te] = gb().fit(d.iloc[tr][FEATURES], d.iloc[tr][LABEL]).predict_proba(d.iloc[te][FEATURES])[:, 1]
    return oof

# BEFORE vs AFTER on March: identical model, only the split changes (5-fold, out-of-fold, every page scored once)
mar['oof_random']  = oof_scores(mar, KFold(5, shuffle=True, random_state=42).split(mar))
mar['oof_grouped'] = oof_scores(mar, GroupKFold(5).split(mar, groups=mar.client_hash_id))
before_after = pd.DataFrame({
    'random 5-fold (pages from one client on both sides)': {'AUC': roc_auc_score(mar[LABEL], mar.oof_random), 'per-client P@10': per_client_p10(mar, 'oof_random')},
    'GroupKFold by client (every client unseen when scored)': {'AUC': roc_auc_score(mar[LABEL], mar.oof_grouped), 'per-client P@10': per_client_p10(mar, 'oof_grouped')},
}).T.round(3)
print(f'March, {mar.client_hash_id.nunique()} clients, base rate {mar[LABEL].mean():.3f} | per-client base rate {mar.groupby("client_hash_id")[LABEL].mean().mean():.3f}')
display(before_after)
'''

TIME = r'''
# AFTER, strictest version: grouped AND time-aware.
# Train: March, only the 25 Week-5 train clients. Test: April (a month the model never saw), only clients it never trained on.
tr_idx, _ = next(GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=42).split(mar, groups=mar.client_hash_id))
train_clients = set(mar.iloc[tr_idx].client_hash_id)
model = gb().fit(mar.iloc[tr_idx][FEATURES], mar.iloc[tr_idx][LABEL])

sealed = add_rule_scores(apr[~apr.client_hash_id.isin(train_clients)].copy())
assert not set(sealed.client_hash_id) & train_clients, 'a training client leaked into the April test'
assert sealed.last_feature_day.max() < sealed.first_label_day.min(), 'feature window overlaps label window'
sealed['s_gb'] = model.predict_proba(sealed[FEATURES])[:, 1]
sealed['s_gb_x_stake'] = sealed.s_gb * sealed.clicks_at_stake
sealed['s_random'] = np.random.default_rng(42).random(len(sealed))
new_to_panel = sealed.client_hash_id.isin(set(apr.client_hash_id) - set(mar.client_hash_id))
print(f'April test: {sealed.client_hash_id.nunique()} unseen clients ({new_to_panel.groupby(sealed.client_hash_id).any().sum()} new to the panel in April), '
      f'{len(sealed):,} pages, base rate {sealed[LABEL].mean():.3f}, per-client base rate {sealed.groupby("client_hash_id")[LABEL].mean().mean():.3f}')
time_table = scorecard(sealed, {'Random ranking': 's_random', 'Week-4 rule (missed clicks)': 's_rule',
                                'Gradient Boosting': 's_gb', 'Gradient Boosting x clicks at stake': 's_gb_x_stake'})
display(time_table)

w5 = json.load(open((Path.cwd().parent / 'outputs' if Path.cwd().name == 'notebooks' else Path('work/outputs')) / 'model_vs_baseline.json'))['table']
print('Week 5 reference (March, 11 held-out clients): per-client P@10  rule', w5['Week-4 baseline rule (missed clicks)']['per-client P@10 (11 test clients, mean)'],
      '| GB', w5['Gradient Boosting (5 features)']['per-client P@10 (11 test clients, mean)'],
      '| GB x stake', w5['Gradient Boosting x clicks at stake']['per-client P@10 (11 test clients, mean)'])
'''

LEAK = r'''
audit = {}
# 1. Timeline: every feature is from the early window, every label input from the late window
for d, name in [(mar, 'March'), (apr, 'April')]:
    assert d.last_feature_day.max() < d.first_label_day.min()
    print(f'{name}: last feature day {d.last_feature_day.max().date()} < first label day {d.first_label_day.min().date()}  OK')
banned = {'client_hash_id', 'content_hash_id', 'imp_late', 'clk_late', 'ctr_late', 'late_missed_clicks', LABEL}
assert not banned & set(FEATURES) and all(f.endswith('_early') for f in FEATURES), 'a non-early column is in FEATURES'
print('FEATURES contains no IDs, no late-window column, no product flag/score: OK')
assert not mar.duplicated(['client_hash_id', 'content_hash_id']).any(), 'grain broken'
print('grain probe (one row per client x content): OK')

# Shared grouped folds for every check below, so differences come from the features only
folds = list(GroupKFold(5).split(mar, groups=mar.client_hash_id))
def grouped_auc(feats, d=mar):
    oof = np.zeros(len(d))
    for tr, te in folds:
        oof[te] = gb().fit(d.iloc[tr][feats], d.iloc[tr][LABEL]).predict_proba(d.iloc[te][feats])[:, 1]
    return roc_auc_score(d[LABEL], oof)
honest = grouped_auc(FEATURES)

# 2. Poison test: does the harness catch a leak? Add the late-window CTR (it IS the label's input)
poisoned = grouped_auc(FEATURES + ['ctr_late'])
print(f'\nPoison test: honest AUC {honest:.3f} -> with ctr_late {poisoned:.3f}  (a jump toward 1.0 = the harness can see leaks)')

# 3. Train-without each feature: a leak would show as one feature carrying everything
abl = pd.Series({f'without {f}': grouped_auc([x for x in FEATURES if x != f]) for f in FEATURES}).round(3)
display((abl - honest).round(3).sort_values().to_frame('AUC change vs all 5'))

# 4. Transductive check: band medians were computed on ALL March pages (test clients included).
#    Recompute them from training-fold pages only and re-score.
oof = np.zeros(len(mar))
for tr, te in folds:
    t, s = mar.iloc[tr].copy(), mar.iloc[te].copy()
    med = t.groupby('band', observed=True).ctr_early.median()
    for x in (t, s):
        x['ctr_vs_band_early'] = x.ctr_early / x.band.map(med).astype(float)
    oof[te] = gb().fit(t[FEATURES], t[LABEL]).predict_proba(s[FEATURES])[:, 1]
fold_only = roc_auc_score(mar[LABEL], oof)
print(f'\nBand medians from all pages {honest:.3f} vs from training folds only {fold_only:.3f}')

# 5. Population check: the slice keeps pages with >=100 LATE impressions -> selection uses the outcome window
mar_all = build_month('2026-03', '2026-03-15', '2026-03-08', late_filter=False)
dropped = mar_all.imp_late.fillna(0) < 100
print(f'\nPopulation: {dropped.sum():,} of {len(mar_all):,} pages ({dropped.mean():.1%}) are dropped by the late-impressions filter.')
print(f'Dropped pages: median early impressions {mar_all[dropped].imp_early.median():.0f} vs kept {mar_all[~dropped].imp_early.median():.0f}; '
      f'zero early clicks {(mar_all[dropped].clk_early == 0).mean():.0%} vs {(mar_all[~dropped].clk_early == 0).mean():.0%}')

audit = {'grouped_auc_all5': round(honest, 4), 'poison_auc_with_ctr_late': round(poisoned, 4),
         'ablation_auc': abl.to_dict(), 'band_median_from_train_folds_auc': round(fold_only, 4),
         'late_filter_dropped_share': round(float(dropped.mean()), 4)}
'''

SAVE = r'''
out = Path.cwd().parent / 'outputs' if Path.cwd().name == 'notebooks' else Path('work/outputs')
out.mkdir(parents=True, exist_ok=True)
receipt = {
    'model': 'HistGradientBoostingClassifier(random_state=42), 5 features from Week 3 contract', 'sklearn': sklearn.__version__,
    'march_before_after_oof': before_after.to_dict(orient='index'),
    'sealed_april': {'train': 'March, 25 Week-5 train clients (GroupShuffleSplit test_size=0.3, random_state=42)',
                     'test': 'April, clients never trained on', 'test_clients': int(sealed.client_hash_id.nunique()),
                     'test_pages': int(len(sealed)), 'base_rate': round(float(sealed[LABEL].mean()), 4),
                     'table': time_table.to_dict(orient='index')},
    'leakage_audit': audit,
}
json.dump(receipt, open(out / 'validation_audit.json', 'w'), indent=2)
print('saved work/outputs/validation_audit.json')
'''

CLAIM = r'''
# The numbers my rewritten claim leans on, pulled from this run (no hand-typed figures)
r = time_table
print(f"April, unseen clients: GB per-client P@10 {r.loc['Gradient Boosting', 'per-client P@10']:.2f} vs rule {r.loc['Week-4 rule (missed clicks)', 'per-client P@10']:.2f} "
      f"vs random {r.loc['Random ranking', 'per-client P@10']:.2f}")
print(f"Value capture@10: GB {r.loc['Gradient Boosting', 'value capture@10']:.2f} | rule {r.loc['Week-4 rule (missed clicks)', 'value capture@10']:.2f} "
      f"| GB x stake {r.loc['Gradient Boosting x clicks at stake', 'value capture@10']:.2f}")
'''

cells = [old[0],
         M('s1'), code("# Section 1 is a reading task, so its 'check' is the paper's own numbers.\n"
                       "up, down = 74_187, 45_272          # Finding #1 cohort sizes (paper p.6), the growth model's two classes\n"
                       "base = up / (up + down)\n"
                       "print(f'Paper growth model: majority-class base rate = {base:.1%}; reported holdout accuracy 71% -> about {71 - base*100:.0f} points above always guessing \"up\"')"),
         M('s2'), code(SETUP), code(LOAD), code(HELPERS), M('s2b'), code(TIME), M('s2c'),
         M('s3'), code(LEAK), M('s3b'),
         M('s4'), code(CLAIM), code(SAVE),
         {**old[-1], 'source': ''.join(old[-1]['source']).replace('- [ ]', '- [x]')}]
nb['cells'] = cells
json.dump(nb, open(NB, 'w'), indent=1)
print('cells:', len(cells))
