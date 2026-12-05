"""Plain-text / markdown / SVG reporting."""
import json
import os

NAMES = {"adaptive": "adaptive", "as_only": "AS-only", "fixed": "fixed-spread"}


def table(rows, cmp, scenarios, agent_names):
    L = ["| scenario | agent | PnL mean | PnL worst ep | win % | Sharpe | max DD | max inv | markout/lot | quoting % |",
         "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for sc in scenarios:
        for a in agent_names:
            r = rows[(sc.name, a)]
            L.append("| %s | %s | %.0f | %.0f | %.0f | %.1f | %.0f | %d | %+.2f | %.0f |" % (
                sc.name, NAMES[a], r["pnl_mean"], r["pnl_worst"], 100 * r["win_rate"], r["sharpe"],
                r["max_dd_mean"], r["max_inv"], r["markout"], 100 * r["quote_frac"]))
    L += ["", "Paired PnL difference, adaptive minus baseline (mean over seeds, 95% bootstrap CI):", "",
          "| scenario | vs | mean diff | 95% CI |", "|---|---|---:|---|"]
    for sc in scenarios:
        for a in agent_names:
            c = cmp.get((sc.name, a))
            if c:
                L.append("| %s | %s | %+.0f | [%+.0f, %+.0f] |" % (sc.name, NAMES[a], c["mean_diff"], c["ci_lo"], c["ci_hi"]))
    return "\n".join(L)


def equity_svg(grid, scenario_name, agent_names, n_ticks, path):
    colors = {"adaptive": "#0b7285", "as_only": "#e8590c", "fixed": "#868e96"}
    series = {}
    for a in agent_names:
        curves = [r["curve"] for r in grid[(scenario_name, a)]]
        series[a] = [sum(c[i] for c in curves) / len(curves) for i in range(len(curves[0]))]
    lo = min(min(s) for s in series.values()); hi = max(max(s) for s in series.values())
    lo, hi = min(lo, 0), max(hi, 1)
    W, H, P = 640, 300, 44
    def xy(i, v, n):
        return P + (W - 2 * P) * i / max(1, n - 1), H - P - (H - 2 * P) * (v - lo) / (hi - lo)
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" font-family="sans-serif" font-size="12">' % (W, H),
           '<rect width="100%" height="100%" fill="white"/>',
           '<text x="%d" y="22" font-weight="bold">Mean equity, scenario "%s" (%d ticks, held-out seeds)</text>' % (P, scenario_name, n_ticks)]
    y0 = xy(0, 0, 2)[1]
    out.append('<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" stroke="#ccc"/>' % (P, y0, W - P, y0))
    for k, a in enumerate(agent_names):
        s = series[a]
        pts = " ".join("%.1f,%.1f" % xy(i, v, len(s)) for i, v in enumerate(s))
        out.append('<polyline fill="none" stroke="%s" stroke-width="2" points="%s"/>' % (colors[a], pts))
        out.append('<text x="%d" y="%d" fill="%s">%s</text>' % (P + 10, 44 + 16 * k, colors[a], NAMES[a]))
    out.append('<text x="%d" y="%d" fill="#555">ticks &#8594;</text>' % (W - P - 50, H - 12))
    out.append("</svg>")
    with open(path, "w") as f:
        f.write("\n".join(out))


def write_all(outdir, grid, rows, cmp, scenarios, agent_names, meta, lat, dig, n_ticks):
    os.makedirs(outdir, exist_ok=True)
    md = ["# Market-making benchmark (held-out scenarios and seeds)", "",
          "Environment: %s" % meta, "", table(rows, cmp, scenarios, agent_names), "",
          "Quote latency (adaptive): p50 %.1f us, p99 %.1f us over %d decisions; simulator %.0f ticks/s." % (
              lat["p50_us"], lat["p99_us"], lat["decisions"], lat["sim_ticks_per_s"]),
          "", "Result digest (SHA-256): `%s`" % dig, ""]
    with open(os.path.join(outdir, "report.md"), "w") as f:
        f.write("\n".join(md))
    pick = "stress_fast" if any(s.name == "stress_fast" for s in scenarios) else scenarios[-1].name
    equity_svg(grid, pick, agent_names, n_ticks, os.path.join(outdir, "equity_%s.svg" % pick))
    js = {"meta": meta, "latency": lat, "digest": dig,
          "rows": {"%s|%s" % k: v for k, v in rows.items()},
          "paired": {"%s|%s" % k: v for k, v in cmp.items()}}
    with open(os.path.join(outdir, "metrics.json"), "w") as f:
        json.dump(js, f, indent=1)
