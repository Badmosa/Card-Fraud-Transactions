"""Draw every image in image/ (tables) and charts/ from the CSVs the other scripts save in output/results/."""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import RESULTS, ROOT

IMAGE, CHARTS = ROOT / "image", ROOT / "charts"
BLUE, ORANGE = "#257de0", "#f47230"                     # colour-blind-safe pair
INK, MUTED, GRID = "#191919", "#666666", "#e5e7eb"
HEAD, STRIPE, RED_ROW, GREEN_ROW = "#1f2937", "#f6f8fa", "#fde8e8", "#e6f4ea"
NIGHT = {"22", "23", "0", "1", "2", "3"}

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 11, "text.color": INK,
    "axes.edgecolor": GRID, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
})


def load(name):
    path = RESULTS / f"{name}.csv"
    if not path.exists():
        raise SystemExit(f"{path} is missing: run the other scripts first (see README.md)")
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def num(value, digits=0):
    return "-" if value in ("", None) else f"{float(value):,.{digits}f}"


# ---------- Tables ----------
def table(name, title, header, rows, highlight=None, colour=RED_ROW):
    """highlight: function(row) -> True for rows to tint."""
    rows = [[str(v) for v in row] for row in rows]
    chars = [max(len(r[i]) for r in [header, *rows]) + 4 for i in range(len(header))]
    width, row_h = max(sum(chars) * 0.088, len(title) * 0.115), 0.34
    height = row_h * (len(rows) + 1)
    fig = plt.figure(figsize=(width + 0.2, height + 0.55))
    ax = fig.add_axes([0.1 / (width + 0.2), 0.1 / (height + 0.55), width / (width + 0.2), height / (height + 0.55)])
    ax.axis("off")
    tab = ax.table(cellText=rows, colLabels=header, cellLoc="center",
                   colWidths=[c / sum(chars) for c in chars], bbox=[0, 0, 1, 1])
    tab.auto_set_font_size(False)
    tab.set_fontsize(10.5)
    for (r, _), cell in tab.get_celld().items():
        cell.set_edgecolor("#d0d7de")
        if r == 0:
            cell.set_facecolor(HEAD)
            cell.set_text_props(color="white", weight="bold")
        elif highlight and highlight(rows[r - 1]):
            cell.set_facecolor(colour)
        else:
            cell.set_facecolor("white" if r % 2 else STRIPE)
    fig.text(0.1 / (width + 0.2), 1 - 0.3 / (height + 0.55), title, fontsize=13.5, weight="bold")
    fig.savefig(IMAGE / f"{name}.png", dpi=150, facecolor="white")
    plt.close(fig)


def tables():
    splits, o = {r["split"]: r for r in load("main_splits")}, load("main_overview")[0]
    train, test = splits["train"], splits["test"]
    table("main_dataset_overview", "Dataset at a glance (fraudTrain.csv + fraudTest.csv)", ["Metric", "Value"], [
        ("Total transactions", num(int(train["rows"]) + int(test["rows"]))),
        ("Train rows", num(train["rows"])), ("Test rows", num(test["rows"])),
        ("Fraud in train", f"{num(train['fraud_rows'])} ({train['fraud_pct']}%)"),
        ("Fraud in test", f"{num(test['fraud_rows'])} ({test['fraud_pct']}%)"),
        ("Distinct cards", num(o["cards"])), ("Distinct merchants", num(o["merchants"])),
        ("Date range", f"{o['first_txn'][:10]} to {o['last_txn'][:10]}"),
    ])
    table("clean_rule_check", "Cleaning rule check: rows failing each rule", ["Rule", "Rows failing"],
          [(r["rule"], num(r["rows_failing"])) for r in load("clean_rules")])
    table("clean_rows_by_split", "Clean transactions by split",
          ["Split", "Rows", "Fraud rows", "Fraud rate (%)", "First transaction", "Last transaction"],
          [(r["split"], num(r["rows"]), num(r["fraud_rows"]), r["fraud_pct"], r["first_txn"], r["last_txn"])
           for r in load("clean_splits")])
    names = {"min": "Minimum", "25%": "25th percentile", "50%": "Median", "75%": "75th percentile", "max": "Maximum"}
    table("clean_new_features", "Summary of the new features",
          ["Statistic", "Amount ($)", "Age (years)", "Customer-to-merchant distance (km)"],
          [(names[r["summary"]], num(r["amt"], 2), num(r["age"]), num(r["distance_km"], 2))
           for r in load("clean_features")])

    def rate_table(name, source, key, title, first, highlight):
        table(name, title, [first, "Transactions", "Fraud transactions", "Fraud rate (%)"],
              [(r[key], num(r["txns"]), num(r["fraud_txns"]), num(r["fraud_pct"], 2)) for r in load(source)], highlight)

    rate_table("profile_by_category", "profile_category", "category", "Fraud rate by category (train)", "Category",
               lambda r: float(r[3]) >= 1)
    rate_table("profile_by_hour", "profile_hour", "txn_hour", "Fraud rate by hour of day (train)", "Hour",
               lambda r: r[0] in NIGHT)
    rate_table("profile_by_amount_band", "profile_amount", "amt_band", "Fraud rate by amount band, in dollars (train)",
               "Amount band ($)", lambda r: float(r[3]) >= 1)

    normal, fraud = load("profile_medians")
    labels = [("txns", "Transactions in group", 0), ("amt", "Amount ($)", 2),
              ("secs_since_prev", "Seconds since previous transaction", 0),
              ("txn_count_1h", "Transactions in the prior hour", 0),
              ("txn_count_24h", "Transactions in the prior 24 hours", 0),
              ("amt_sum_24h", "Spend in the prior 24 hours ($)", 2),
              ("amt_ratio", "Amount / card's average amount", 2), ("amt_zscore", "Amount z-score vs card history", 2),
              ("speed_kmh", "Speed between merchants (km/h)", 2),
              ("distance_km", "Customer-to-merchant distance (km)", 2), ("age", "Cardholder age", 0)]
    strong = {"Amount ($)", "Spend in the prior 24 hours ($)", "Amount / card's average amount",
              "Amount z-score vs card history", "Speed between merchants (km/h)"}
    table("profile_feature_medians", "Median of each feature (train, from each card's 10th transaction on)",
          ["Feature", "Normal (is_fraud = 0)", "Fraud (is_fraud = 1)"],
          [(label, num(normal[c], d), num(fraud[c], d)) for c, label, d in labels], lambda r: r[0] in strong)

    for split in ("train", "test"):
        s = splits[split]
        rows = load(f"rules_{split}")
        best = max(rows, key=lambda r: float(r["f1"]))["rule"]
        table(f"rules_{split}", f"Fraud rules on {split}: {num(s['rows'])} transactions, {num(s['fraud_rows'])} fraud",
              ["Rule", "Flagged", "Fraud caught", "Precision", "Recall", "F1", "Fraud value caught", "Alert rate"],
              [(r["rule"], num(r["flagged"]), num(r["caught"]), r["precision_pct"] + "%", r["recall_pct"] + "%", r["f1"],
                r["fraud_value_caught_pct"] + "%", r["alert_rate_pct"] + "%") for r in rows],
              lambda r: r[0] == best, GREEN_ROW)

    table("cards_by_fraud_share", "Cards grouped by the share of their transactions that are fraud",
          ["Share that is fraud", "Cards", "Transactions", "Fraud transactions", "Median transactions per card"],
          [(r["bucket"], num(r["cards"]), num(r["txns"]), num(r["fraud_txns"]), num(r["median_txns_per_card"]))
           for r in load("cards_by_fraud_share")], lambda r: r[0].startswith("5"))
    b = load("burst_cards")[0]
    table("burst_cards_summary", f"The {b['cards']} cards where every transaction is fraud", ["Metric", "Value"], [
        ("Cards", b["cards"]), ("Transactions", f"{num(b['txns'])} (all fraud)"),
        ("Transactions per card (min / median / max)", f"{b['min_txns']} / {b['median_txns']} / {b['max_txns']}"),
        ("Active days per card", f"{b['min_active_days']} to {b['max_active_days']}"),
        ("Earliest transaction", b["earliest_txn"]), ("Latest transaction", b["latest_txn"]),
        ("Share of all fraud on these cards", b["share_of_all_fraud_pct"] + "%"),
    ])
    table("short_lived_vs_regular", "Short-lived cards (2 active days or fewer) vs regular cards",
          ["Group", "Cards", "Transactions", "Fraud transactions", "Cards with only fraud", "Active days per card"],
          [(r["group"], num(r["cards"]), num(r["txns"]), num(r["fraud_txns"]), r["fraud_only_cards"],
            f"{r['min_active_days']} to {r['max_active_days']}") for r in load("short_lived_vs_regular")],
          lambda r: r[0] == "short-lived")

    table("silhouette_scores", "Silhouette score by number of segments (regular cards)",
          ["Segments (k)", "Silhouette", "Silhouette (squared distance)", "Cost", "Starts near the best", "Chosen"],
          [(r["k"], r["silhouette"], r["silhouette_squared_distance"], num(r["cost"]),
            f"{r['starts_within_1pct_of_best']} of {r['starts']}", r["chosen"]) for r in load("silhouette")],
          lambda r: r[5] == "yes", GREEN_ROW)
    about = {r["segment"]: r["description"] for r in load("segment_descriptions")}
    profiles = load("segment_profiles")
    cards = sum(int(r["cards"]) for r in profiles)
    table("segment_profiles", f"Segment profiles ({cards} regular cards, k-means with {len(profiles)} segments)",
          ["Segment", "Most distinctive for", "Cards", "Txns / month", "Avg ticket ($)", "Spend / month ($)", "Online (%)",
           "Night (%)", "Weekend (%)", "Big ticket (%)", "Avg age", "Avg city pop.", "Fraud (%)"],
          [(r["segment"], about[r["segment"]], r["cards"], r["txns_per_month"], num(r["avg_ticket"], 2),
            num(r["spend_per_month"]), r["online_pct"], r["night_pct"], r["weekend_pct"], num(r["big_ticket_pct"], 2),
            num(r["avg_age"]), num(r["avg_city_pop"]), num(r["fraud_pct"], 2)) for r in profiles])

    table("activity_cohorts", "Regular cards by month of first transaction",
          ["First transaction month", "Cards", "Still active in Dec 2020 (%)"],
          [(r["first_month"], r["cards"], r["active_in_dec_2020_pct"]) for r in load("activity_cohorts")])
    for name, source, title in (
        ("activity_active_cards", "activity_active", "Active cards per month by group"),
        ("activity_spend_per_card", "activity_spend", "Average spend per active card per month ($); a dash means no active cards"),
    ):
        rows = load(source)
        groups = [c for c in rows[0] if c != "txn_month"]
        empty = "0" if source == "activity_active" else ""
        table(name, title, ["Month"] + [g.capitalize() for g in groups],
              [[r["txn_month"]] + [num(r[g] or empty) for g in groups] for r in rows],
              (lambda r: r[0].endswith("-12")) if source == "activity_spend" else None)
    table("activity_fraud_by_month", "Fraud by month, and the share that comes from burst cards",
          ["Month", "Transactions", "Fraud transactions", "Fraud rate (%)", "Fraud on burst cards", "Burst-card share (%)"],
          [(r["txn_month"], num(r["txns"]), num(r["fraud_txns"]), num(r["fraud_pct"], 2), r["burst_card_fraud"],
            r["burst_share_pct"]) for r in load("activity_fraud")])


# ---------- Charts ----------
def heading(fig, title, subtitle):
    h = fig.get_figheight()
    fig.text(0.02, 1 - 0.32 / h, title, fontsize=15, weight="bold")
    fig.text(0.02, 1 - 0.45 / h, subtitle, fontsize=10.5, color=MUTED, va="top")


def finish(fig, name):
    fig.savefig(CHARTS / f"{name}.png", dpi=150, facecolor="white")
    plt.close(fig)


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, linewidth=0.8)
    ax.tick_params(length=0)


def chart_hour():
    rows = load("profile_hour")
    rates = [float(r["fraud_pct"]) for r in rows]
    train = next(r for r in load("main_splits") if r["split"] == "train")
    overall = float(train["fraud_pct"])
    day = [v for r, v in zip(rows, rates) if r["txn_hour"] not in NIGHT]
    fig, ax = plt.subplots(figsize=(8.5, 5))
    fig.subplots_adjust(left=0.09, right=0.98, top=0.82, bottom=0.12)
    bars = ax.bar(range(len(rows)), rates, width=0.6,
                  color=[ORANGE if r["txn_hour"] in NIGHT else BLUE for r in rows])
    peak = max(range(len(rates)), key=rates.__getitem__)
    ax.bar_label(bars, [f"{v:.2f}%" if i == peak else "" for i, v in enumerate(rates)], padding=3)
    ax.axhline(overall, color=MUTED, linewidth=1.5, dashes=(4, 3))
    ax.text(12, overall + 0.05, f"overall fraud rate {overall:.2f}%", color=MUTED, ha="center")
    ax.set_xticks(range(len(rows)), [r["txn_hour"] for r in rows])
    ax.set_xlabel("Hour of day (0 = midnight)")
    ax.set_ylabel("Fraud rate (% of transactions)")
    grid(ax)
    heading(fig, "Fraud is concentrated between 10 pm and 4 am",
            f"Fraud rate by hour, train data. Orange = night hours. Other hours stay between {min(day):.2f}% and {max(day):.2f}%")
    finish(fig, "chart_fraud_by_hour")


def chart_amount():
    rows = load("profile_amount")
    rates = [float(r["fraud_pct"]) for r in rows]
    fig, ax = plt.subplots(figsize=(8.5, 5))
    fig.subplots_adjust(left=0.09, right=0.98, top=0.82, bottom=0.12)
    bars = ax.bar(range(len(rows)), rates, width=0.45, color=[ORANGE if v >= 1 else BLUE for v in rates])
    ax.bar_label(bars, [f"{v:.2f}%" for v in rates], padding=3)
    ax.set_xticks(range(len(rows)), [r["amt_band"].split(") ")[1] for r in rows])
    ax.set_xlabel("Transaction amount ($)")
    ax.set_ylabel("Fraud rate (% of transactions)")
    grid(ax)
    high = [r for r in rows if r["amt_band"][0] in "67"]
    share = sum(int(r["fraud_txns"]) for r in high) / sum(int(r["txns"]) for r in high)
    heading(fig, "Fraud jumps from $250 up",
            f"Fraud rate by transaction amount, train data. {share:.0%} of transactions of $500 or more are fraud")
    finish(fig, "chart_fraud_by_amount")


def chart_monthly():
    rows = load("activity_fraud")
    burst = [int(r["burst_card_fraud"]) for r in rows]
    total = [int(r["fraud_txns"]) for r in rows]
    volume = [int(r["txns"]) for r in rows]
    rates = [float(r["fraud_pct"]) for r in rows]
    x = range(len(rows))
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(9.4, 7), sharex=True, height_ratios=[3, 2])
    fig.subplots_adjust(left=0.09, right=0.98, top=0.85, bottom=0.06, hspace=0.12)
    top.bar(x, [t - b for t, b in zip(total, burst)], width=0.6, color=BLUE, label="Regular cards")
    top.bar(x, burst, width=0.6, bottom=[t - b for t, b in zip(total, burst)], color=ORANGE,
            edgecolor="white", linewidth=1, label="Burst cards (active 2 days or fewer)")
    top.set_ylabel("Fraud transactions")
    top.set_ylim(0, max(total) * 1.2)
    top.legend(frameon=False, ncols=2, loc="upper left")
    grid(top)
    bottom.plot(x, rates, color=BLUE, linewidth=2, marker="o", markersize=7, markeredgecolor="white")
    bottom.annotate(f"{rates[-1]:.2f}%", (len(rows) - 1, rates[-1]), xytext=(0, -16), textcoords="offset points", ha="center")
    bottom.set_ylim(0, max(rates) * 1.15)
    bottom.set_ylabel("Fraud rate (%)")
    bottom.set_xticks(x[::3], [r["txn_month"] for r in rows][::3])
    grid(bottom)
    heading(fig, "Fraud counts do not follow sales volume",
            f"Monthly fraud ranges from {min(total)} to {max(total)} transactions; total volume from {min(volume):,} to "
            f"{max(volume):,}.\nThe fraud rate is lowest in December 2020, when volume was about double a normal month")
    finish(fig, "chart_monthly_fraud")


def chart_rules():
    rows = load("rules_test")
    best = max(rows, key=lambda r: float(r["f1"]))
    s = next(r for r in load("main_splits") if r["split"] == "test")
    fig, ax = plt.subplots(figsize=(10.5, 6.6))
    fig.subplots_adjust(left=0.27, right=0.88, top=0.79, bottom=0.07)
    for i, r in enumerate(rows):
        for offset, key, colour in ((-0.19, "recall_pct", BLUE), (0.19, "precision_pct", ORANGE)):
            value = float(r[key])
            ax.barh(i + offset, value, height=0.34, color=colour)
            ax.text(value + 1, i + offset, f"{value:.1f}%", va="center", fontsize=9.5)
        ax.text(1.1, i, f"{float(r['alert_rate_pct']):.1f}%", transform=ax.get_yaxis_transform(), ha="right", va="center", color=MUTED)
    ax.text(1.1, -0.75, "Share of all\ntransactions flagged", transform=ax.get_yaxis_transform(), ha="right", va="bottom",
            color=MUTED, fontsize=9.5)
    ax.set_yticks(range(len(rows)), [r["rule"] for r in rows])
    ax.get_yticklabels()[rows.index(best)].set_fontweight("bold")
    ax.set_ylim(len(rows) - 0.5, -0.6)
    ax.set_xlim(0, 100)
    grid(ax, "x")
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=ORANGE)],
               labels=["Recall: share of fraud caught", "Precision: share of alerts that are fraud"],
               frameon=False, ncols=2, loc="upper left", bbox_to_anchor=(0.26, 0.885))
    heading(fig, "High amount at night gives the best balance of precision and recall",
            f"Test data ({num(s['rows'])} transactions, {num(s['fraud_rows'])} fraud). Best F1 in bold: flags "
            f"{best['alert_rate_pct']}% of transactions, catches {float(best['recall_pct']):.0f}% of fraud and "
            f"{float(best['fraud_value_caught_pct']):.0f}% of its value")
    finish(fig, "chart_rule_performance")


def chart_segments():
    rows = load("segment_profiles")
    about = {r["segment"]: r["description"] for r in load("segment_descriptions")}
    score = next(r for r in load("silhouette") if r["chosen"] == "yes")["silhouette"]
    panels = [("spend_per_month", "Spend per month ($)"), ("txns_per_month", "Transactions per month"),
              ("avg_age", "Average age (years)"), ("avg_city_pop", "Average town population")]
    fig, axes = plt.subplots(1, 4, figsize=(13, 0.62 * len(rows) + 1.9), sharey=True)
    fig.subplots_adjust(left=0.23, right=0.98, top=1 - 1.25 / fig.get_figheight(), bottom=0.04, wspace=0.12)
    for ax, (key, title) in zip(axes, panels):
        values = [float(r[key]) for r in rows]
        ax.barh(range(len(rows)), values, height=0.45, color=BLUE)
        for i, v in enumerate(values):
            ax.text(v + max(values) * 0.02, i, f"{v:,.0f}", va="center", fontsize=10)
        ax.set_xlim(0, max(values) * 1.28)
        ax.set_title(title, loc="left", fontsize=11, weight="bold")
        ax.set_xticks([])
        ax.tick_params(length=0)
        ax.spines["bottom"].set_visible(False)
    axes[0].set_yticks(range(len(rows)), [f"{r['segment']}: {about[r['segment']]}\n({r['cards']} cards)" for r in rows])
    axes[0].invert_yaxis()
    heading(fig, f"{len(rows)} loose customer groups, not sharply separate segments",
            f"{sum(int(r['cards']) for r in rows)} regular cards, k-means with {len(rows)} segments, silhouette {score} (weak to "
            "moderate separation). Labels name the two features furthest from the average card")
    finish(fig, "chart_segments")


if __name__ == "__main__":
    IMAGE.mkdir(exist_ok=True)
    CHARTS.mkdir(exist_ok=True)
    tables()
    for draw in (chart_hour, chart_amount, chart_monthly, chart_rules, chart_segments):
        draw()
    print(f"Saved {len(list(IMAGE.glob('*.png')))} tables in {IMAGE} and {len(list(CHARTS.glob('*.png')))} charts in {CHARTS}")
