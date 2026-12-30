"""Source ranking, parameter-range rotation and joint recommendation budget."""
from collections import defaultdict, deque
import json

from .matching import coarse_priority, match, project_config
from .outer_range import match_outer_range
from .store import descriptor_from_dict, fingerprint


def recommend(target, records, request):
    # Prefer usable exact-domain history regardless of a wider source's score.
    # A rejected target candidate still follows the ordinary native fallback;
    # range matching is only attempted when exact recommendation is empty.
    proposals, stats = _recommend(target, records, request, match)
    if request.max_outer_ratio is None:
        return proposals, stats
    if proposals:
        return proposals, {**stats, "match_scope": "exact"}
    matcher = lambda source, target, policy: match_outer_range(source, target, policy, request.max_outer_ratio)
    wider, wider_stats = _recommend(target, records, request, matcher)
    return wider, {**wider_stats, "match_scope": "outer_range" if wider else None,
                   "max_outer_ratio": request.max_outer_ratio, "exact_query": stats}


def _recommend(target, records, request, matcher):
    own_id = fingerprint(target)
    grouped = defaultdict(list)
    for record in records:
        other_operator = (request.operator_name is not None and record.get("operator_name") is not None
                          and record["operator_name"] != request.operator_name)
        if record["description_id"] == own_id and not other_operator:
            continue
        if request.source_scope == "other_operators" and not other_operator:
            continue
        grouped[record["description_id"]].append(record)
    sources = []
    for description_id, history in grouped.items():
        desc = descriptor_from_dict(history[-1]["description"])
        if desc.environment != target.environment:
            continue
        sources.append((coarse_priority(desc, target), description_id, desc, history))
    sources.sort(key=lambda v: (v[0], v[1]))
    eligible, rejected = [], defaultdict(int)
    for priority, description_id, desc, history in sources[:request.search_limit]:
        result = matcher(desc, target, request.policy)
        if not result.matched:
            rejected[result.reason] += 1
            continue
        # One source per description. Retained results from separate searches
        # stay independent; alternate them rather than repeatedly filtering a
        # previously reduced list or counting the same kernel as many sources.
        queue, seen = [], set()
        history.sort(key=lambda r: r["created_ns"], reverse=True)
        for rank in range(max(len(h["configs"]) for h in history)):
            for h in history:
                if rank >= len(h["configs"]):
                    continue
                cfg = h["configs"][rank]
                bindings = project_config(cfg["kwargs"], result)
                if bindings is None:
                    continue
                key = json.dumps(bindings, sort_keys=True)
                if key not in seen:
                    seen.add(key)
                    queue.append({"bindings": bindings, "record": h["id"],
                                  "source_config": cfg["kwargs"], "parameter_map": list(result.parameter_map)})
        if queue:
            eligible.append({"id": description_id, "kernel": desc.kernel_ref, "score": result.score,
                             "scores": result.scores, "parameters": tuple(sorted(t for _, t in result.parameter_map)),
                             "operators": sorted({r["operator_name"] for r in history if r.get("operator_name")}),
                             "queue": queue})
    # Score first. Equal-score parameter ranges use hash groups and round robin.
    selected = []
    for score in sorted({e["score"] for e in eligible}, reverse=True):
        groups = defaultdict(deque)
        for source in sorted((e for e in eligible if e["score"] == score), key=lambda e: e["id"]):
            groups[source["parameters"]].append(source)
        while any(groups.values()) and len(selected) < request.sources:
            for key in sorted(groups):
                if groups[key]:
                    selected.append(groups[key].popleft())
                    if len(selected) == request.sources:
                        break
    proposals, seen = [], set()
    for rank in range(max((len(s["queue"]) for s in selected), default=0)):
        for source in selected:
            if rank >= len(source["queue"]):
                continue
            item = source["queue"][rank]
            key = json.dumps(item["bindings"], sort_keys=True)
            if key not in seen:
                seen.add(key)
                proposals.append({**item, "source": source["id"]})
                if len(proposals) == request.recommendations:
                    break
        if len(proposals) == request.recommendations:
            break
    return proposals, {"queried": min(len(sources), request.search_limit), "eligible": len(eligible),
                       "rejections": dict(rejected),
                       "sources": [{k: v for k, v in s.items() if k != "queue"} for s in selected]}
