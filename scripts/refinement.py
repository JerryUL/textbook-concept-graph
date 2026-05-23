import json
import math
import re
from collections import defaultdict
from difflib import SequenceMatcher

LEVEL_ORDER = {"具体": 0, "中间": 1, "抽象": 2}
STRICT_CROSS_LEVEL_RELATIONS = {"is-a", "instance-of", "part-of", "property-of"}
STRICT_SAME_LEVEL_RELATIONS = {"equivalent-to", "disjoint-with"}
PREFERRED_SAME_LEVEL_RELATIONS = {"relation-to"}

NOISE_PATTERNS = [
    re.compile(r"^[A-Za-z]$"),
    re.compile(r"^[A-Z]{2,3}$"),
    re.compile(r"^[△▲][A-Z]{3}$"),
    re.compile(r"^图\d+"),
    re.compile(r"^例\d+"),
    re.compile(r"^\d+(\.\d+)?$"),
]

PROVENANCE_PREFIX_PATTERNS = [
    re.compile(r"^(在|根据|依据)教材中[，,:： ]*"),
    re.compile(r"^教材中[，,:： ]*"),
    re.compile(r"^(由此|因此|所以)[，,:： ]*"),
]

PROVENANCE_REPLACEMENTS = [
    ("可写成", "写成"),
    ("可以写成", "写成"),
    ("可表示为", "表示为"),
    ("可以表示为", "表示为"),
    ("写作", "写成"),
    ("写为", "写成"),
    ("表明", "说明"),
    ("体现了", "说明"),
    ("体现出", "说明"),
    ("体现", "说明"),
    ("属于", "是"),
    ("归入", "是"),
    ("归为", "是"),
    ("归到", "是"),
    ("的一类", ""),
    ("的一种", ""),
    ("的一个例子", "的例子"),
]

PROVENANCE_FUNCTION_WORDS = {
    "的",
    "地",
    "得",
    "了",
    "着",
    "过",
    "都",
    "就",
    "也",
    "还",
    "又",
    "很",
    "较",
    "更",
    "所",
    "之",
}

PROVENANCE_AND_MARKERS = {"和", "与", "及"}
PROVENANCE_OR_MARKERS = {"或"}


def _normalize_text_list(value):
    if value is None:
        return []
    values = value if isinstance(value, list) else [value]
    normalized = []
    seen = set()
    for item in values:
        if item is None:
            continue
        text = str(item).strip()
        if not text or text in seen:
            continue
        seen.add(text)
        normalized.append(text)
    return normalized


def _merge_text_values(left, right):
    merged = []
    seen = set()
    for item in _normalize_text_list(left) + _normalize_text_list(right):
        if item in seen:
            continue
        seen.add(item)
        merged.append(item)
    return merged


def _normalize_provenance_display_text(text):
    normalized = str(text).strip()
    normalized = re.sub(r"\s+", " ", normalized)
    normalized = normalized.replace("：", ":").replace("，", ",")
    normalized = normalized.replace("。", "").replace("；", ";")
    return normalized.strip(" ,;:，。：；")


def _canonicalize_provenance_text(text):
    canonical = _normalize_provenance_display_text(text)
    if not canonical:
        return ""
    for pattern in PROVENANCE_PREFIX_PATTERNS:
        canonical = pattern.sub("", canonical)
    canonical = canonical.replace(" ", "")
    canonical = canonical.replace('"', "").replace("'", "")
    canonical = canonical.replace("“", "").replace("”", "")
    canonical = canonical.replace("（", "(").replace("）", ")")
    canonical = canonical.replace("，", ",").replace("：", ":")
    for old, new in PROVENANCE_REPLACEMENTS:
        canonical = canonical.replace(old, new)
    canonical = re.sub(r"[,.，。;；:：、!！?？]", "", canonical)
    canonical = re.sub(r"(是)+", "是", canonical)
    return canonical.strip()


def _common_prefix_length(left, right):
    limit = min(len(left), len(right))
    index = 0
    while index < limit and left[index] == right[index]:
        index += 1
    return index


def _strip_provenance_function_words(text):
    stripped = re.sub(
        r"[,.，。;；:：、!！?？\"'“”()\[\]{}（）<>《》\-_/\s]",
        "",
        str(text),
    )
    for word in PROVENANCE_FUNCTION_WORDS:
        stripped = stripped.replace(word, "")
    return stripped


def _contains_any_marker(text, markers):
    return any(marker in str(text) for marker in markers)


def _has_conflicting_connectives(left, right):
    left_has_and = _contains_any_marker(left, PROVENANCE_AND_MARKERS)
    right_has_and = _contains_any_marker(right, PROVENANCE_AND_MARKERS)
    left_has_or = _contains_any_marker(left, PROVENANCE_OR_MARKERS)
    right_has_or = _contains_any_marker(right, PROVENANCE_OR_MARKERS)
    return (left_has_and and right_has_or) or (left_has_or and right_has_and)


def _should_merge_provenance_texts(left, right):
    if not left or not right:
        return False
    if _has_conflicting_connectives(left, right):
        return False
    left_comp = _strip_provenance_function_words(left)
    right_comp = _strip_provenance_function_words(right)
    if not left_comp or not right_comp:
        return False
    if left_comp == right_comp:
        return True
    if left_comp in right_comp or right_comp in left_comp:
        return True
    similarity = SequenceMatcher(None, left_comp, right_comp).ratio()
    if similarity >= 0.8:
        return True
    shorter_length = min(len(left_comp), len(right_comp))
    if shorter_length == 0:
        return False
    prefix_ratio = _common_prefix_length(left_comp, right_comp) / shorter_length
    return prefix_ratio >= 0.6


def _dedupe_provenance_values(values):
    deduped = []
    for item in _normalize_text_list(values):
        display_text = _normalize_provenance_display_text(item)
        canonical = _canonicalize_provenance_text(display_text)
        key = canonical or display_text
        if not key:
            continue
        merged = False
        for index, existing in enumerate(deduped):
            existing_display = existing["display"]
            existing_key = existing["key"]
            if not _should_merge_provenance_texts(existing_key, key):
                continue
            if len(display_text) > len(existing_display):
                deduped[index] = {"display": display_text, "key": key}
            merged = True
            break
        if not merged:
            deduped.append({"display": display_text, "key": key})
    return [item["display"] for item in deduped]


def _collect_field_values(container, key):
    if not isinstance(container, dict):
        return []
    return _dedupe_provenance_values(
        _merge_text_values(container.get(key, ""), container.get(f"{key}_all", []))
    )


def normalize_level(level):
    text = str(level).strip()
    return text if text in LEVEL_ORDER else None


def merge_provenance(base_triple, new_triple):
    merged = dict(base_triple)
    reference_files = _merge_text_values(
        _merge_text_values(
            base_triple.get("reference_file", ""),
            base_triple.get("reference_files", []),
        ),
        _merge_text_values(
            new_triple.get("reference_file", ""),
            new_triple.get("reference_files", []),
        ),
    )
    merged["reference_file"] = reference_files[0] if reference_files else ""
    merged["reference_files"] = reference_files

    merged_interpretation = {}
    for key in ("concept1", "relation", "concept2"):
        values = _dedupe_provenance_values(
            _merge_text_values(
                _collect_field_values(base_triple.get("interpretation", {}), key),
                _collect_field_values(new_triple.get("interpretation", {}), key),
            )
        )
        merged_interpretation[key] = values[0] if values else ""
        merged_interpretation[f"{key}_all"] = values
    merged["interpretation"] = merged_interpretation

    merged_reference = {}
    for key in ("concept1", "relation", "concept2"):
        values = _dedupe_provenance_values(
            _merge_text_values(
                _collect_field_values(base_triple.get("reference", {}), key),
                _collect_field_values(new_triple.get("reference", {}), key),
            )
        )
        merged_reference[key] = values[0] if values else ""
        merged_reference[f"{key}_all"] = values
    merged["reference"] = merged_reference

    for level_key in ("concept1_level", "concept2_level"):
        merged_level = normalize_level(merged.get(level_key, ""))
        new_level = normalize_level(new_triple.get(level_key, ""))
        if merged_level is None and new_level is not None:
            merged[level_key] = new_level

    return merged


def remove_exact_duplicates(triples):
    unique_triples = []
    triple_index = {}
    for triple in triples:
        key = (
            triple.get("concept1", "").strip(),
            triple.get("concept2", "").strip(),
            triple.get("relation", "").strip(),
        )
        if key not in triple_index:
            triple_index[key] = len(unique_triples)
            unique_triples.append(triple)
        else:
            idx = triple_index[key]
            unique_triples[idx] = merge_provenance(unique_triples[idx], triple)
    removed = len(triples) - len(unique_triples)
    print(f"  合并完全重复: {removed} 个 ({len(triples)} → {len(unique_triples)})")
    return unique_triples


def compute_frequency_map(triples):
    freq = defaultdict(int)
    for triple in triples:
        freq[triple.get("concept1", "").strip()] += 1
        freq[triple.get("concept2", "").strip()] += 1
    return freq


def has_any_text(value):
    return bool(_normalize_text_list(value))


def get_provenance_values(container, key):
    return _collect_field_values(container, key)


def is_valid_level_triple(triple):
    return (
        normalize_level(triple.get("concept1_level", "")) is not None
        and normalize_level(triple.get("concept2_level", "")) is not None
    )


def score_evid(triple):
    ref_files = _merge_text_values(
        triple.get("reference_file", ""),
        triple.get("reference_files", []),
    )
    ref = triple.get("reference", {})
    interp = triple.get("interpretation", {})
    source_page_available = has_any_text(ref_files)

    evidence_count = 0
    for key in ("concept1", "relation", "concept2"):
        if source_page_available:
            evidence_count += 1
        if has_any_text(get_provenance_values(interp, key)):
            evidence_count += 1
        if has_any_text(get_provenance_values(ref, key)):
            evidence_count += 1
    return evidence_count / 9.0


def score_abs(triple):
    relation = triple.get("relation", "").strip()
    level1 = normalize_level(triple.get("concept1_level", ""))
    level2 = normalize_level(triple.get("concept2_level", ""))
    if level1 is None or level2 is None:
        return 0.0
    level_distance = abs(LEVEL_ORDER[level1] - LEVEL_ORDER[level2])
    if relation in STRICT_CROSS_LEVEL_RELATIONS:
        if level_distance == 1:
            return 1.0
        if level_distance >= 2:
            return 0.8
        return 0.6
    if relation in STRICT_SAME_LEVEL_RELATIONS:
        return 1.0 if level_distance == 0 else 0.6
    if relation in PREFERRED_SAME_LEVEL_RELATIONS:
        return 1.0 if level_distance == 0 else 0.8
    if level_distance == 0:
        return 1.0
    return 0.8


def score_reuse(triple, freq_map, max_freq):
    if max_freq == 0:
        return 0.0
    denominator = math.log1p(max_freq)
    if denominator <= 0:
        return 0.0
    c1 = triple.get("concept1", "").strip()
    c2 = triple.get("concept2", "").strip()
    g1 = math.log1p(freq_map.get(c1, 0)) / denominator
    g2 = math.log1p(freq_map.get(c2, 0)) / denominator
    if g1 + g2 <= 0:
        return 0.0
    return (2.0 * g1 * g2) / (g1 + g2)


def is_noise_triple(triple):
    for concept_key in ("concept1", "concept2"):
        concept = triple.get(concept_key, "").strip()
        for pattern in NOISE_PATTERNS:
            if pattern.match(concept):
                return True
    return False


def compute_local_quality(triple, freq_map, max_freq):
    raw_score = (
        score_evid(triple)
        * score_abs(triple)
        * score_reuse(triple, freq_map, max_freq)
    )
    return raw_score ** (1.0 / 3.0)


def merge_triple_group(triples):
    merged = dict(triples[0])
    for triple in triples[1:]:
        merged = merge_provenance(merged, triple)
    return merged


def aggregate_relation_groups(triples, threshold):
    pair_relation_groups = defaultdict(lambda: defaultdict(list))
    for triple in triples:
        pair_key = (
            triple.get("concept1", "").strip(),
            triple.get("concept2", "").strip(),
        )
        relation = triple.get("relation", "").strip()
        pair_relation_groups[pair_key][relation].append(triple)

    result = []
    removed_by_conflict = 0
    removed_by_threshold = 0

    for relation_groups in pair_relation_groups.values():
        best_relation = None
        best_group = None
        best_score = -1.0
        for relation, group in relation_groups.items():
            aggregate_score = sum(item["_score"] for item in group)
            if aggregate_score > best_score:
                best_score = aggregate_score
                best_relation = relation
                best_group = group
        if best_group is None:
            continue
        if best_score < threshold:
            removed_by_threshold += sum(len(group) for group in relation_groups.values())
            continue
        removed_by_conflict += sum(
            len(group) for relation, group in relation_groups.items() if relation != best_relation
        )
        merged = merge_triple_group(best_group)
        merged["_aggregate_score"] = best_score
        result.append(merged)

    return result, removed_by_conflict, removed_by_threshold


def refine_triples(triples, threshold):
    triples = remove_exact_duplicates(triples)

    valid_level_triples = [triple for triple in triples if is_valid_level_triple(triple)]
    removed_invalid_levels = len(triples) - len(valid_level_triples)
    print(f"  无效层级过滤: 移除 {removed_invalid_levels} 个")

    denoised_triples = [triple for triple in valid_level_triples if not is_noise_triple(triple)]
    removed_noise = len(valid_level_triples) - len(denoised_triples)
    print(f"  噪声概念过滤: 移除 {removed_noise} 个")

    if not denoised_triples:
        print("  最终三元组数: 0")
        return []

    freq_map = compute_frequency_map(denoised_triples)
    max_freq = max(freq_map.values()) if freq_map else 0

    scored_triples = []
    for triple in denoised_triples:
        scored_triple = dict(triple)
        scored_triple["_score"] = compute_local_quality(scored_triple, freq_map, max_freq)
        scored_triples.append(scored_triple)

    result, removed_by_conflict, removed_by_threshold = aggregate_relation_groups(
        scored_triples,
        threshold,
    )

    for triple in result:
        triple.pop("_score", None)
        triple.pop("_aggregate_score", None)

    print(f"  聚合阈值过滤 (δ={threshold}): 移除 {removed_by_threshold} 个")
    print(f"  关系冲突消解: 移除 {removed_by_conflict} 个")
    print(f"  最终三元组数: {len(result)}")
    return result


async def refine_graph(input_file, output_file, threshold):
    print(f"开始图精炼，输入文件：{input_file}")
    with open(input_file, "r", encoding="utf-8") as file:
        triples = json.load(file)
    original_count = len(triples)
    result = refine_triples(triples, threshold=threshold)
    print(f"图精炼完成: {original_count} → {len(result)}")
    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=4)
    print(f"结果已保存到: {output_file}")
