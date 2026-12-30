#!/usr/bin/env python3
"""Parse DuckDB JSON profiling output (1.5.x or 2.0.x schema) and print operator breakdown.

Usage:
    profile_breakdown.py <single.json>
    profile_breakdown.py <baseline.json> <robust.json>
    profile_breakdown.py <baseline.json> <largest_root.json> <join_order.json>
    profile_breakdown.py --labels a,b,c <a.json> <b.json> <c.json>
"""
import json
import sys

CATEGORIES = ["SEQ_SCAN", "HASH_JOIN", "FILTER", "Other"]


def normalize_node(n):
    if "operator_cardinality" in n or "operator_name" in n:
        # 1.5.x schema
        name = n.get("operator_name") or n.get("operator_type", "?")
        timing, card, scanned = n.get("operator_timing", 0), n.get("operator_cardinality", 0), n.get("operator_rows_scanned", 0)
    else:
        # 2.0.x schema
        name = n.get("name") or n.get("type", "?")
        timing, card, scanned = n.get("timing", 0), n.get("intermediate_rows", 0), n.get("rows_scanned", 0)
    return {
        "name": name.strip(),
        "timing_ms": timing * 1000,
        "cardinality": card,
        "rows_scanned": scanned,
        "extra": n.get("extra_info", {}),
        "children": [normalize_node(c) for c in n.get("children", [])],
    }


def normalize(data):
    """Return {latency_ms, cpu_ms, blocked_ms, root} for either profile schema."""
    if "operator" in data:
        q, s = data.get("query", {}), data.get("system", {})
        root = data["operator"][0]
        # 2.0 adds an explicit RESULT_COLLECTOR root that 1.5 omits
        while root.get("type") == "RESULT_COLLECTOR" and len(root.get("children", [])) == 1:
            root = root["children"][0]
        return {
            "latency_ms": q.get("total_time", 0) * 1000,
            "cpu_ms": q.get("cpu_time", 0) * 1000,
            "blocked_ms": s.get("blocked_thread_time", 0) * 1000,
            "root": normalize_node(root),
        }
    root = data["children"][0] if data.get("children") else data
    return {
        "latency_ms": data.get("latency", 0) * 1000,
        "cpu_ms": data.get("cpu_time", 0) * 1000,
        "blocked_ms": data.get("blocked_thread_time", 0) * 1000,
        "root": normalize_node(root),
    }


def is_scan(node):
    return "SCAN" in node["name"]


def is_join(node):
    return "JOIN" in node["name"] or node["name"] == "CROSS_PRODUCT"


def short_table(node):
    return node["extra"].get("Table", node["name"]).split(".")[-1].strip('"')


def flatten_operators(node, depth=0):
    ops = [dict(node, depth=depth)]
    for child in node["children"]:
        ops.extend(flatten_operators(child, depth + 1))
    return ops


def tables_under(node):
    if is_scan(node):
        return [short_table(node)]
    return [t for c in node["children"] for t in tables_under(c)]


def join_list(root):
    """Joins keyed by the sorted base tables beneath them, so joins line up across side-swapped plans."""
    joins = []

    def walk(n):
        if is_join(n):
            kids = n["children"]
            joins.append({
                "key": tuple(sorted(tables_under(n))),
                "out": n["cardinality"],
                "probe_in": kids[0]["cardinality"] if kids else 0,
                "build_in": sum(k["cardinality"] for k in kids[1:]),
            })
        for c in n["children"]:
            walk(c)

    walk(root)
    return joins


def categorize(ops):
    cats = dict.fromkeys(CATEGORIES, 0.0)
    for o in ops:
        if is_scan(o):
            cats["SEQ_SCAN"] += o["timing_ms"]
        elif "HASH_JOIN" in o["name"]:
            cats["HASH_JOIN"] += o["timing_ms"]
        elif "CREATE_FILTER" in o["name"] or "PROBE_FILTER" in o["name"]:
            cats["FILTER"] += o["timing_ms"]
        else:
            cats["Other"] += o["timing_ms"]
    return cats


def query_metrics(norm):
    ops = flatten_operators(norm["root"])
    scans = [o for o in ops if is_scan(o)]
    joins = join_list(norm["root"])
    m = {
        "latency_ms": norm["latency_ms"],
        "cpu_ms": norm["cpu_ms"],
        "n_joins": len(joins),
        "join_out": sum(j["out"] for j in joins),
        "join_in": sum(j["probe_in"] + j["build_in"] for j in joins),
        "probe_in": sum(j["probe_in"] for j in joins),
        "build_in": sum(j["build_in"] for j in joins),
        "rows_scanned": sum(o["rows_scanned"] for o in scans),
        "scan_rows_out": sum(o["cardinality"] for o in scans),
        "all_ops_out": sum(o["cardinality"] for o in ops),
    }
    m.update({f"cpu_{k.lower()}_ms": v for k, v in categorize(ops).items()})
    return m


def keyed(items, key_fn):
    """Map items to (key, ordinal) so duplicate keys (e.g. self-joins) are preserved."""
    counts, m = {}, {}
    for it in items:
        k = key_fn(it)
        idx = counts.get(k, 0)
        counts[k] = idx + 1
        m[(k, idx)] = it
    return m


def print_profile(label, norm):
    latency, cpu, blocked = norm["latency_ms"], norm["cpu_ms"], norm["blocked_ms"]
    ops = flatten_operators(norm["root"])

    print(f"\n{'='*70}")
    print(f" {label}")
    print(f"{'='*70}")
    print(f"  Wall (latency):         {latency:8.2f} ms")
    print(f"  CPU time (all threads): {cpu:8.2f} ms")
    print(f"  Blocked thread time:    {blocked:8.2f} ms")
    print(f"  CPU / Wall ratio:       {cpu/latency:8.2f}x" if latency > 0 else "")
    print()

    print(f"  {'Operator':<35s} {'CPU(ms)':>10s} {'Rows':>12s} {'Scanned':>12s}")
    print(f"  {'-'*35} {'-'*10} {'-'*12} {'-'*12}")
    for o in ops:
        name = "  " * o["depth"] + o["name"]
        print(f"  {name:<35s} {o['timing_ms']:10.2f} {o['cardinality']:12,} {o['rows_scanned']:12,}")
    print()

    print(f"  --- SEQ_SCAN detail ---")
    for o in ops:
        if not is_scan(o):
            continue
        table = o["extra"].get("Table", "?")
        filters = o["extra"].get("Filters", "")
        print(f"  {table:20s}  cpu={o['timing_ms']:8.2f}ms  rows_out={o['cardinality']:>10,}  scanned={o['rows_scanned']:>12,}")
        print(f"    projections: {o['extra'].get('Projections', '?')}")
        if filters:
            print(f"    filters: {filters}")


def print_comparison_n(labels, norms):
    for label, norm in zip(labels, norms):
        print_profile(label, norm)

    metrics = [query_metrics(n) for n in norms]
    W = 14
    deltas = labels[1:]
    delta_hdr = ["Delta"] if len(labels) == 2 else [f"d {l}"[:W] for l in deltas]

    def row(name, vals, fmt):
        cells = [format(v, fmt) for v in vals]
        cells += [format(v - vals[0], "+" + fmt) for v in vals[1:]]
        print(f"  {name:<20s} " + " ".join(f"{c:>{W}s}" for c in cells))

    print(f"\n{'='*70}")
    print(f" COMPARISON")
    print(f"{'='*70}")
    print(f"  {'':20s} " + " ".join(f"{h[:W]:>{W}s}" for h in labels + delta_hdr))
    print(f"  {'-'*20} " + " ".join("-" * W for _ in labels + delta_hdr))
    row("Wall time (ms)", [m["latency_ms"] for m in metrics], ".1f")
    row("Total CPU (ms)", [m["cpu_ms"] for m in metrics], ".1f")
    for cat in CATEGORIES:
        row("  " + cat, [m[f"cpu_{cat.lower()}_ms"] for m in metrics], ".1f")
    row("Rows emitted", [m["scan_rows_out"] for m in metrics], ",")
    row("Rows scanned", [m["rows_scanned"] for m in metrics], ",")
    row("Join output rows", [m["join_out"] for m in metrics], ",")
    row("Join input rows", [m["join_in"] for m in metrics], ",")
    row("  probe side", [m["probe_in"] for m in metrics], ",")
    row("  build side", [m["build_in"] for m in metrics], ",")

    # per-table scan comparison
    scan_maps = [keyed([o for o in flatten_operators(n["root"]) if is_scan(o)], lambda o: o["extra"].get("Table", "?"))
                 for n in norms]
    all_keys = sorted(set().union(*scan_maps))
    multi = {k[0] for k in all_keys if k[1] > 0}
    abbr = [l[:6] for l in labels]
    print(f"\n  --- Per-table scan comparison ---")
    hdr = [f"{a} cpu" for a in abbr] + [f"{a} rows" for a in abbr] + [f"{a} scan" for a in abbr]
    print(f"  {'Table':<28s} " + " ".join(f"{h:>12s}" for h in hdr))
    print(f"  {'-'*28} " + " ".join("-" * 12 for _ in hdr))
    for k in all_keys:
        label = f"{k[0]}#{k[1]+1}" if k[0] in multi else k[0]
        got = [m.get(k) for m in scan_maps]
        cells = [f"{(o['timing_ms'] if o else 0):.2f}" for o in got]
        cells += [f"{(o['cardinality'] if o else 0):,}" for o in got]
        cells += [f"{(o['rows_scanned'] if o else 0):,}" for o in got]
        print(f"  {label:<28s} " + " ".join(f"{c:>12s}" for c in cells))

    # per-join comparison, bottom-up by number of tables joined
    join_maps = [keyed(join_list(n["root"]), lambda j: j["key"]) for n in norms]
    all_jkeys = sorted(set().union(*join_maps), key=lambda k: (len(k[0]), k))
    print(f"\n  --- Per-join comparison (matched by tables joined; '-' = join not in that plan) ---")
    hdr = [f"{a} out" for a in abbr] + [f"{a} in" for a in abbr]
    print("  " + " ".join(f"{h:>12s}" for h in hdr) + "  Tables joined")
    print("  " + " ".join("-" * 12 for _ in hdr) + "  " + "-" * 13)
    for k in all_jkeys:
        got = [m.get(k) for m in join_maps]
        cells = [f"{j['out']:,}" if j else "-" for j in got]
        cells += [f"{j['probe_in'] + j['build_in']:,}" if j else "-" for j in got]
        print("  " + " ".join(f"{c:>12s}" for c in cells) + f"  {len(k[0])}: " + ",".join(k[0]))
    print()


def main():
    args = sys.argv[1:]
    labels = None
    if len(args) >= 2 and args[0] == "--labels":
        labels = args[1].split(",")
        args = args[2:]
    if not args:
        print(__doc__.strip())
        sys.exit(1)
    norms = []
    for path in args:
        with open(path) as f:
            norms.append(normalize(json.load(f)))
    if len(norms) == 1 and labels is None:
        print_profile(args[0], norms[0])
        return
    if labels is None:
        labels = {2: ["BASELINE", "Robust"], 3: ["BASELINE", "LR", "JO"]}.get(len(norms)) or [f"P{i}" for i in range(len(norms))]
    if len(labels) != len(norms):
        print(f"Error: {len(labels)} labels for {len(norms)} profiles")
        sys.exit(1)
    print_comparison_n(labels, norms)


if __name__ == "__main__":
    main()
