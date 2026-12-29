"""Recomputes the numbers of the revision from the stored verdicts: Tables 2 and 3 of the paper and Supplementary Tables 10, 11, 14 to 19, 21, 22 and 25.

Needs only Python and NumPy. Run from any folder:  python compute_tables.py > tables.md
Intervals are 95% intervals from a bootstrap that resamples prompts, P values come from two sided sign flip tests by prompt with the adjustment of Holm.
Both use random draws, so the last digit can differ slightly from the printed tables. No clinician ratings are needed here (Supplementary Table 24)."""
import csv, gzip, itertools, json, os, sys
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
rng = np.random.default_rng(2026)
B = 10000


def read(path):
    path = os.path.join(ROOT, path)
    with (gzip.open if path.endswith(".gz") else open)(path, "rt", encoding="utf-8") as h:
        return [json.loads(line) for line in h]


def verdicts(folder, model):
    return {r["sample_idx"]: r for r in read(f"verdicts/{folder}/{model}.jsonl.gz")}


def passed(rows):
    return np.array([rows[i]["pass"] for i in sorted(rows)], float)


def points(rows):
    return np.array([rows[i]["share_of_points"] for i in sorted(rows)], float)


def net(rows):  # share of positive points after the negative points are subtracted
    return np.array([(r["positive"] - r["negative"]) / r["max_positive"] if r["max_positive"] else 0 for _, r in sorted(rows.items())], float)


ROWS = read("test_set/rows_500.jsonl")
prompt, cluster = np.unique([r["prompt_id"] for r in ROWS], return_inverse=True)
first = {}
for r in ROWS:
    first.setdefault(r["prompt_id"], r["sample_idx"])
ONE = np.array(sorted(first.values()))  # one row for each of the 174 prompts
K = len(prompt)
W = rng.multinomial(K, [1 / K] * K, B)
WEIGHTS = {}
SIGN = rng.choice([-1.0, 1.0], (B, K))


def interval(d, rows=None):
    """mean and interval of a value per row, resampling prompts with all of their rows"""
    c = cluster if rows is None else cluster[rows]
    b = (W @ np.bincount(c, d, K)) / (W @ np.bincount(c, None, K))
    return (d.mean(), *np.percentile(b, [2.5, 97.5]))


def interval_one(d):
    """the same for one value per prompt"""
    n = len(d)
    if n not in WEIGHTS:
        WEIGHTS[n] = rng.multinomial(n, [1 / n] * n, B).astype(np.float32) / n
    return (d.mean(), *np.percentile(WEIGHTS[n] @ d.astype(np.float32), [2.5, 97.5]))


def sign_flip(d):
    t = np.bincount(cluster, d, K)
    return (np.sum(np.abs(SIGN @ t) >= abs(t.sum()) - 1e-9) + 1) / (B + 1)


def holm(p):
    out, top = [0] * len(p), 0
    for rank, i in enumerate(np.argsort(p)):
        top = max(top, min(1, (len(p) - rank) * p[i]))
        out[i] = top
    return out


ci = lambda x: f"{x[0]:.3f} [{x[1]:.3f}, {x[2]:.3f}]"
f1 = lambda p: 2 * p / (1 + p)


def table(title, head, rows):
    print(f"\n## {title}\n\n| " + " | ".join(head) + " |\n|" + "---|" * len(head))
    for r in rows:
        print("| " + " | ".join(str(x) if isinstance(x, (str, int)) else f"{x:.3f}" for x in r) + " |")


print("# Tables recomputed from the stored verdicts\n\nTest set:", len(ROWS), "rows from", K, "prompts")

# ---------------------------------------------------------------- main scoring round and the round of December 2026
MAIN = {n[:-9]: verdicts("main_round/gpt_oss_120b", n[:-9]) for n in sorted(os.listdir(os.path.join(ROOT, "verdicts/main_round/gpt_oss_120b")))}
DEC = {n[:-9]: verdicts("rows_500/gpt_oss_120b", n[:-9]) for n in sorted(os.listdir(os.path.join(ROOT, "verdicts/rows_500/gpt_oss_120b")))}
m, s = {k: passed(v) for k, v in MAIN.items()}, {k: passed(v) for k, v in DEC.items()}
later = ["grpo_rar_implicit", "grpo_rar_explicit", "sft"]
T2 = [(k, m[k]) for k in m if k not in ("qwen3-14b", "qwen3-30b")] + [(k + " (December round)", s[k]) for k in later]
rows = []
for k, v in sorted(T2, key=lambda x: -x[1].mean()):
    a = interval(v)
    rows.append([k, a[0], f"[{a[1]:.3f}, {a[2]:.3f}]", f1(a[0]), f"[{f1(a[1]):.3f}, {f1(a[2]):.3f}]"])
table("Table 2. Accuracy and F1, 500 rows", ["Model", "Accuracy", "95% CI", "F1", "95% CI"], rows)
rows = []
for k, v, b in [("grpo_complexity", m["grpo_complexity"], m["base"]), ("grpo_hybrid", m["grpo_hybrid"], m["base"])] + [(k, s[k], s["base"]) for k in later]:
    p, q = v.mean(), b.mean()
    rows.append([k, f"{p-q:+.3f}", f"{100*(p-q)/q:+.1f}%", f"{f1(p)-f1(q):+.3f}", f"{100*(f1(p)-f1(q))/f1(q):+.1f}%"])
table("Table 3. Gain over the base model of the same round", ["Model", "Accuracy", "relative", "F1", "relative"], rows)


def tests(title, v, pairs):
    p = [sign_flip(v[a] - v[b]) for a, b in pairs]
    table(title, ["Model A", "Model B", "A minus B", "P", "P (Holm)"], [[a, b, ci(interval(v[a] - v[b])), f"{x:.4f}", f"{y:.4f}"] for (a, b), x, y in zip(pairs, p, holm(p))])


H, C, RI, RE = "grpo_hybrid", "grpo_complexity", "grpo_rar_implicit", "grpo_rar_explicit"
tests("Supplementary Table 10. Our models, December round", s, [(a, "base") for a in (H, C, RI, RE, "sft")] + [(a, "sft") for a in (H, C, RI, RE)] + [(H, RI), (H, RE), (C, RI), (C, RE), (H, C)])
tests("Supplementary Table 11. Main round, all 27 comparisons", m, [(C, H)] + [(a, b) for a in (H, C) for b in m if b not in (H, C)])
d = m[C] - m["gpt-oss-120b"]
print(f"\nOne sided 95% bound of Complexity minus GPT-OSS-120B: {np.percentile((W @ np.bincount(cluster, d, K)) / (W @ np.bincount(cluster)), 5):.3f}")
table("Supplementary Table 14. All of our models in one round", ["Model", "Pass rate", "Gain over base", "Share of points"], [[k, ci(interval(v)), "" if k == "base" else ci(interval(v - s["base"])), points(DEC[k]).mean()] for k, v in s.items()])
print("\nSFT with minus without traces:", ci(interval(s["sft"] - s["sft_without_traces"])))


def harmful(rows, items):
    x = [y == "yes" for i, r in rows.items() for p, y in zip(items[i]["points"], r["verdicts"]) if p < 0]
    return sum(x), len(x)


table("Negative criteria met, December round", ["Model", "Share"], [[k, np.divide(*harmful(v, ROWS))] for k, v in DEC.items()])

# ---------------------------------------------------------------- 408 prompts
NEW = read("test_set/rows_234.jsonl")
E = {n[:-9]: verdicts("rows_234/gpt_oss_120b", n[:-9]) for n in sorted(os.listdir(os.path.join(ROOT, "verdicts/rows_234/gpt_oss_120b")))}
by_prompt = lambda v: np.bincount(cluster, v) / np.bincount(cluster)
all408 = {k: [np.r_[by_prompt(f(DEC[k])), f(E[k])] for f in (passed, points, net)] for k in E if k in DEC}
table("Supplementary Table 15. All 408 heart prompts", ["Model", "Pass rate", "Gain over base", "Share of points", "After negative points"], [[k, v[0].mean(), "" if k == "base" else ci(interval_one(v[0] - all408["base"][0])), v[1].mean(), v[2].mean()] for k, v in all408.items()])
A = "grpo_hybrid_again"
print("\nHybrid (again) minus RaR-Implicit, share of points:", ci(interval_one(all408[A][1] - all408[RI][1])), "| after negative points:", ci(interval_one(all408[A][2] - all408[RI][2])))
one = lambda folder, k: np.array([x["pass"] for _, x in sorted(verdicts(folder, k).items())], float)
prompt_order = np.argsort([cluster[i] for i in ONE])  # one row per prompt, in the order of the 174 prompts
rows = []
for k, ref in (("grpo_complexity_alpha1", "grpo_complexity_again"), ("grpo_complexity_alpha2", "grpo_complexity_again"), ("grpo_complexity_lambda0", "grpo_complexity_again"), ("grpo_hybrid_without_bonus", "grpo_hybrid_again")):
    v = np.r_[one("one_row_per_prompt/gpt_oss_120b", k)[prompt_order], passed(E[k])]
    rows.append([k, v.mean(), ref, ci(interval_one(v - all408[ref][0])), ci(interval_one(v - all408["base"][0]))])
table("Supplementary Table 16. Reward settings, 408 prompts", ["Model", "Pass rate", "Reference", "Minus reference", "Minus base"], rows)

# ---------------------------------------------------------------- training logs
log = lambda p: list(csv.DictReader(gzip.open(os.path.join(ROOT, "training_logs", p), "rt")))
num = lambda r, k: np.array([float(x[k]) for x in r])
rows = []
for kind in ("hybrid", "complexity"):
    r = log(f"rewards/{kind}.csv.gz")
    pos = num(r, "positive_scored") / np.maximum(num(r, "max_positive_score"), 1)
    mx = num(r, "max_negative_score")
    neg = np.where(mx > 0, num(r, "negative_scored") / np.maximum(mx, 1), 0)
    allmet = np.array([x["all_positives_met"] == "True" and x["no_negatives_met"] == "True" for x in r])
    nc = num(r, "num_criteria")
    hyb = lambda pen=4.5, bonus=5: np.maximum(0, 15 * pos - pen * neg) + bonus * allmet
    com = lambda a=1.2, b=0.2, l=0.5: np.clip(20 * np.maximum(0, pos - l * neg) ** a * (1 + b * np.log1p(nc) / np.log(26)), 0, 25)
    f, V = (hyb, [{}, dict(bonus=0), dict(bonus=10), dict(pen=0), dict(pen=7.5), dict(pen=15)]) if kind == "hybrid" else (com, [{}, dict(a=1), dict(a=2), dict(b=0), dict(l=0), dict(l=0.25), dict(l=1)])
    assert np.abs(f() - num(r, "grpo_reward")).max() < 1e-4
    adv = lambda g: (g - g.mean(1, keepdims=True)) / (g.std(1, ddof=1, keepdims=True) + 1e-4)
    g0 = f().reshape(-1, 6).round(9)
    for v in V:
        g = f(**v).reshape(-1, 6).round(9)
        ok = (np.ptp(g0, axis=1) > 0) | (np.ptp(g, axis=1) > 0)
        pairs = np.mean([g[:, i] == g[:, j] for i, j in itertools.combinations(range(6), 2)])
        rows.append([kind, str(v or "published"), f"{g.mean():.2f}", f"{g.std():.2f}", np.mean(g == 0), pairs, np.mean(np.ptp(g, axis=1) == 0), np.corrcoef(adv(g0)[ok].ravel(), adv(g)[ok].ravel())[0, 1]])
    print(f"\n{kind}: answers that met all criteria {allmet.mean():.4f}")
for kind in ("rar_explicit", "rar_implicit"):
    g = num(log(f"rewards/{kind}_last_part.csv.gz"), "grpo_reward").reshape(-1, 6).round(6)
    print(f"\n{kind}: {len(g)} stored groups, equal pairs {np.mean([g[:, i] == g[:, j] for i, j in itertools.combinations(range(6), 2)]):.3f}")
table("Supplementary Table 17. Same 12,000 training answers, other reward settings", ["Reward", "Setting", "Mean", "SD", "Zero", "Equal pairs", "Groups without signal", "Correlation of advantages"], rows)
rows = []
for k in ("grpo_hybrid_again:hybrid_fresh", "grpo_hybrid_without_bonus:hybrid_bonus0", "grpo_complexity_again:complexity_fresh", "grpo_complexity_alpha1:complexity_alpha1", "grpo_complexity_alpha2:complexity_alpha2", "grpo_complexity_lambda0:complexity_lambda0", "grpo_rar_explicit:rar_explicit", "grpo_rar_implicit:rar_implicit"):
    name, f = k.split(":")
    r = log(f"steps/{f}.csv.gz")
    kl, gn, rew = num(r, "kl"), num(r, "grad_norm"), num(r, "reward")
    rows.append([name, len(r), f"{rew[:300].mean():.2f}", f"{rew[-300:].mean():.2f}", num(r, "frac_reward_zero_std").mean(), f"{np.median(kl):.4f}", int((kl > 10).sum()), f"{np.median(gn):.2f}"])
table("Supplementary Table 18. Training stability", ["Run", "Steps", "Reward, first 300", "Reward, last 300", "Groups without signal", "Median KL", "Steps with KL over 10", "Median gradient norm"], rows)

# ---------------------------------------------------------------- judges
rows = [["GPT-OSS-120B, 500 rows"] + [s[k].mean() for k in ("base", "sft", H, C)]]
q = {k: passed(verdicts("rows_500/qwen3.8_27b", k)) for k in ("base", H, C)}
rows.append(["Qwen3.8-27B, 500 rows", q["base"], "", q[H], q[C]])
rows[-1][1:] = [x if isinstance(x, str) else x.mean() for x in rows[-1][1:]]
own = {k: passed(verdicts("rows_500/gpt_oss_120b_own_server", k)) for k in ("sft", C)}
rows.append(["GPT-OSS-120B on our own server, 500 rows", "", own["sft"].mean(), "", own[C].mean()])
gp = {k: np.r_[s[k][ONE], passed(E[k])] for k in ("base", "sft", H, C)}
rows.append(["GPT-OSS-120B, 408 prompts"] + [gp[k].mean() for k in gp])
gain = [["Qwen3.8-27B", ci(interval(q[H] - q["base"])), ci(interval(q[C] - q["base"])), "", ""], ["GPT-OSS-120B on our own server", "", "", "", ci(interval(own[C] - own["sft"]))]]
for j in ("muse_glimmer_1.5_low_effort", "muse_glimmer_1.5_high_effort"):
    g = {k: np.r_[one(f"one_row_per_prompt/{j}", k), one(f"rows_234/{j}", k)] for k in gp}
    rows.append([j + ", 408 prompts"] + [g[k].mean() for k in gp])
    gain.append([j] + [ci(interval_one(g[a] - g[b])) for a, b in ((H, "base"), (C, "base"), (H, "sft"), (C, "sft"))])
table("Supplementary Table 19. Pass rates with different judges", ["Judge", "Base", "SFT", "Hybrid", "Complexity"], rows)
table("Differences with the other judges", ["Judge", "Hybrid minus base", "Complexity minus base", "Hybrid minus SFT", "Complexity minus SFT"], gain)
same = lambda a, b: np.mean([x == y for i in a for x, y in zip(a[i]["verdicts"], b[i]["verdicts"])])
print(f"\nSame verdict on a criterion, Complexity answers: hosted and own server {same(DEC[C], verdicts('rows_500/gpt_oss_120b_own_server', C)):.3f}, two hosted rounds {same(DEC[C], MAIN[C]):.3f}, GPT-OSS-120B and Qwen3.8-27B {same(DEC[C], verdicts('rows_500/qwen3.8_27b', C)):.3f}")
P = read("physician_agreement/verdicts.jsonl")


def agree(cells):
    a, b, c, d = np.array(cells, float).sum(0)
    n = a + b + c + d
    po, pe = (a + d) / n, ((a + b) * (a + c) + (c + d) * (b + d)) / n**2
    return po, (po - pe) / (1 - pe)


cell = lambda x, y: np.array([x and y, x and not y, (not x) and y, (not x) and (not y)], float)
rows = []
for j in ("gpt_oss_120b", "muse_glimmer_1.5_low_effort", "muse_glimmer_1.5_high_effort"):
    u = [r for r in P if r[j] in ("yes", "no")]
    rows.append([j, len(u), *agree([np.mean([cell(r[j] == "yes", l) for l in r["physician_labels"]], 0) for r in u])])
rows.append(["two physicians", len(P), *agree([np.mean([cell(a, b) for a, b in itertools.permutations(r["physician_labels"], 2)], 0) for r in P])])
table("Agreement with the physicians of HealthBench", ["Judge", "Rows", "Agreement", "Kappa"], rows)

G = {(r["model"], r["sample_idx"]): r["grade"] for r in read("data_checks/rar_implicit_grades_of_test_answers.jsonl") if r["grading"] == 1}
six = ["base", H, C, "sft", RI, RE]


def reward(r, kind):
    a = r["positive"] / max(r["max_positive"], 1)
    b = r["negative"] / r["max_negative"] if r["max_negative"] else 0
    return max(0, 15 * a - 4.5 * b) + 5 * (a >= 1 and b == 0) if kind == "hybrid" else max(0, a - 0.5 * b) ** 1.2


for name, v in (("Hybrid", [[reward(DEC[k][i], "hybrid") for k in six] for i in ONE]), ("Complexity", [[reward(DEC[k][i], "complexity") for k in six] for i in ONE]), ("RaR-Implicit", [[G[k, i] for k in six] for i in ONE])):
    v = np.array(v, float).round(9)
    print(f"\nSame {len(ONE) * 6:,} test answers, pairs with the same {name} reward: {np.mean([v[:, i] == v[:, j] for i, j in itertools.combinations(range(6), 2)]):.3f}")

# ---------------------------------------------------------------- exam questions, longer limit, sensitivity
Q = read("multiple_choice/questions.jsonl")
chosen = {k: {a["id"]: a["chosen"] for a in read(f"multiple_choice/answers/{k}.jsonl.gz")} for k in ("base", "sft", RE, RI, C, H)}
right = {k: np.array([v[x["id"]] == x["correct"] for x in Q], float) for k, v in chosen.items()}
exam = np.array([x["set"] for x in Q])
table(f"Supplementary Table 21. Multiple choice questions ({len(Q)})", ["Model", "MedMCQA", "MedQA", "Both", "Minus base"], [[k, v[exam == "medmcqa"].mean(), v[exam == "medqa"].mean(), ci(interval_one(v)), "" if k == "base" else ci(interval_one(v - right["base"]))] for k, v in right.items()])
order = ["base", "sft", H, C, RI, "gpt-oss-120b"]
short = {k: (m if k == "gpt-oss-120b" else s)[k][ONE] for k in order}
long = {k: one("limit_3072/gpt_oss_120b", k) for k in order}
table("Supplementary Table 22. Longer output limit, 174 prompts", ["Model", "1,024 tokens", "3,072 tokens", "Minus base at 3,072", "Minus SFT at 3,072"], [[k, short[k].mean(), long[k].mean(), "" if k == "base" else ci(interval_one(long[k] - long["base"])), "" if k in ("base", "sft") else ci(interval_one(long[k] - long["sft"]))] for k in order])
print("\nGPT-OSS-120B minus Hybrid at 3,072:", ci(interval_one(long["gpt-oss-120b"] - long[H])), "| minus Complexity:", ci(interval_one(long["gpt-oss-120b"] - long[C])))
n = {k: (net(MAIN[k]) > 0.5).astype(float) for k in ("base", H, C)}
empty = np.array([not a["response"].strip() for a in read("answers/main_round/base.jsonl.gz")])
j = np.where(~empty)[0]
rows = [["main rule", m["base"].mean(), m[H].mean(), m[C].mean(), ci(interval(m[H] - m["base"])), ci(interval(m[C] - m["base"]))]]
rows.append(["negative points subtracted", *[n[k].mean() for k in n], ci(interval(n[H] - n["base"])), ci(interval(n[C] - n["base"]))])
rows.append([f"rows answered by the base model ({len(j)})", *[m[k][j].mean() for k in n], ci(interval((m[H] - m["base"])[j], j)), ci(interval((m[C] - m["base"])[j], j))])
table("Supplementary Table 25. Other scoring rules, main round", ["Rule", "Base", "Hybrid", "Complexity", "Hybrid minus base", "Complexity minus base"], rows)
