"""Build the public paper page, docs/index.html, from work/scripts/paper_template.html.

Every result on the page is a [[placeholder]] filled from the committed receipts in work/outputs/, so the paper
cannot drift from the notebooks. Run from anywhere:   python work/scripts/build_paper.py
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
AUTHOR = "BontoJamesRod"      # the name shown on the paper


def load(name: str) -> dict:
    return json.loads((ROOT / "work" / "outputs" / name).read_text())


def bars(rows: list[tuple[str, float, str, bool]], label: str) -> str:
    """Horizontal bars as plain HTML: real text, readable on a phone, no script."""
    top = max(v for _, v, _, _ in rows)
    items = "".join(
        f'<li><span class="name">{n}</span><span class="track"><span class="bar{" main" if hot else ""}" style="width:{v / top * 100:.1f}%"></span></span>'
        f'<span class="val">{t}</span></li>' for n, v, t, hot in rows)
    return f'<ul class="bars" aria-label="{label}">{items}</ul>'


def main() -> None:
    res, val = load("capstone_results.json"), load("validation_audit.json")
    june, may = res["june"], res["by_month"]["2026-05"]
    every, unseen, gaps = june["tables"]["all clients"], june["tables"]["unseen clients"], june["gaps"]
    rule, play = every["Week 4 rule"], every["Playbook"]
    april = val["april_later_month"]["table"]
    codes, errors = res["june_queue_by_code"], res["june_errors_by_code"]
    P, V = "precision, all picks", "value@10, pooled share"
    pct = lambda v, d=0: f"{v * 100:.{d}f}%"
    sign = lambda v: f"{v:+.2f}".replace("-", "−")
    span = lambda g: f"{sign(g['low'])} to {sign(g['high'])}"
    unseen_names = [("Random pages", "Random pages"), ("Model probability alone", "Model, probability only"), ("Model x clicks at stake", "Model × clicks at stake"),
                    ("Week 4 rule", "Simple rule"), ("Playbook", "Rule + evidence check")]
    values = {
        "author": AUTHOR,
        "pages": f"{june['pages_scored']:,}", "clients": int(rule["clients"]), "base": pct(june["base_rate_pooled"]),
        "rule_n": int(rule["pages to review"]), "play_n": int(play["pages to review"]), "fewer": pct(june["fewer_reviews"]), "kept": pct(june["value_kept"]),
        "play_p": pct(play[P]), "rule_p": pct(rule[P]), "rule_v": pct(rule[V], 1), "play_v": pct(play[V], 1), "top10_v": pct(play[V]),
        "lift": f"{gaps['playbook precision minus base rate']['mean'] * 100:.0f}",
        "lift_ci": f"{gaps['playbook precision minus base rate']['low'] * 100:.0f} to {gaps['playbook precision minus base rate']['high'] * 100:.0f}",
        "unseen": int(unseen["Week 4 rule"]["clients"]), "train_clients": june["training_clients"],
        "mv": sign(gaps["model x stake minus rule, value@10"]["mean"]), "mv_ci": span(gaps["model x stake minus rule, value@10"]),
        "mp": sign(gaps["model x stake minus rule, precision"]["mean"]), "mp_ci": span(gaps["model x stake minus rule, precision"]),
        "pg": sign(gaps["playbook minus rule, precision"]["mean"]), "pg_ci": span(gaps["playbook minus rule, precision"]),
        "may_pg": sign(may["precision gap per client"]), "may_pg_ci": f"{sign(may['gap low'])} to {sign(may['gap high'])}",
        "may_fewer": pct(1 - may["reviews: playbook"] / may["reviews: rule"]), "may_kept": pct(may["value kept"]),
        "auc_m": f"{april['Gradient Boosting']['AUC']:.2f}", "auc_r": f"{april['Week-4 rule (missed clicks)']['AUC']:.2f}",
        "leak_ok": f"{val['leakage_audit']['grouped_auc_all5']:.3f}", "leak_bad": f"{val['leakage_audit']['poison_auc_with_ctr_late']:.3f}",
        "share_r": pct(rule["value@10, mean client share"]), "share_p": pct(play["value@10, mean client share"]), "no_list": int(rule["clients"] - play["clients"]),
        "one_week": pct(errors["LOW_CTR_ONE_WEEK"]["still_under"]), "near_zero": pct(errors["NEAR_ZERO_CLICKS"]["still_under"]),
        "chart_precision": bars([(n, unseen[k][P], pct(unseen[k][P]), k == "Playbook") for k, n in unseen_names], "Share of picks still under-capturing"),
        "chart_reviews": bars([("Simple rule", rule["pages to review"], f"{rule['pages to review']:.0f} pages", False),
                               ("Rule + evidence check", play["pages to review"], f"{play['pages to review']:.0f} pages", True)], "Pages to review"),
        "table_unseen": "".join(f"<tr><th scope='row'>{n}</th><td>{unseen[k]['pages to review']:.0f}</td><td>{pct(unseen[k][P])}</td><td>{pct(unseen[k][V], 1)}</td>"
                                f"<td>{pct(unseen[k]['share not gradable'])}</td></tr>" for k, n in unseen_names),
        **{f"n_{k.lower()}": v["pages"] for k, v in codes.items()},
    }
    html = (HERE / "paper_template.html").read_text()
    used = set(re.findall(r"\[\[(\w+)\]\]", html))
    assert used <= set(values), f"template asks for unknown values: {sorted(used - set(values))}"
    html = re.sub(r"\[\[(\w+)\]\]", lambda m: str(values[m[1]]), html)
    (ROOT / "docs" / "index.html").write_text(html)
    print(f"wrote docs/index.html ({len(html):,} characters, {len(used)} values from receipts)")


if __name__ == "__main__":
    main()
