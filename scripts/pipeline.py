"""
From textbook images to the final concept graph pipeline.
"""

import asyncio
import base64
import json
import os
import re
from typing import Optional

from alignment import align_concepts
from refinement import refine_graph
from openai_api import get_model_res
from prompts import get_concept_chain_prompt, get_relation_extraction_prompt


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
DEFAULT_ALIGNMENT_THRESHOLD = 0.95
DEFAULT_REFINEMENT_THRESHOLD = 0.55


def encode_image_to_base64(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode()


def output_slug_from_pic_dir(pic_dir):
    base = os.path.basename(os.path.normpath(pic_dir))
    if not base:
        base = "dataset"
    match = re.match(r"(?i)^math(\d+)$", base)
    if match:
        return f"math{match.group(1)}"
    slug = re.sub(r"[^a-zA-Z0-9_.-]+", "_", base).strip("_.")
    return slug.lower() if slug else "dataset"


def list_image_files(pic_dir):
    return sorted(
        os.path.join(pic_dir, file_name)
        for file_name in os.listdir(pic_dir)
        if file_name.lower().endswith((".jpg", ".jpeg", ".png"))
    )


def file_signature(file_path):
    stat = os.stat(file_path)
    return {"mtime": stat.st_mtime, "size": stat.st_size}


def image_signatures(files):
    return {file_path: file_signature(file_path) for file_path in files}


def load_json_list(file_path):
    if not os.path.exists(file_path):
        return []
    with open(file_path, "r", encoding="utf-8") as file:
        data = json.load(file)
    return data if isinstance(data, list) else []


def load_json_dict(file_path):
    if not os.path.exists(file_path):
        return {}
    with open(file_path, "r", encoding="utf-8") as file:
        data = json.load(file)
    return data if isinstance(data, dict) else {}


def save_json(file_path, data):
    os.makedirs(os.path.dirname(file_path) or ".", exist_ok=True)
    temp_file = f"{file_path}.tmp"
    with open(temp_file, "w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=4)
    os.replace(temp_file, file_path)


def remove_file(file_path):
    if os.path.exists(file_path):
        os.remove(file_path)


def relation_key(item):
    return (
        item.get("concept1", ""),
        item.get("concept2", ""),
        item.get("reference_file", ""),
    )


def unique_by_key(items, key_func):
    unique_items = []
    seen = set()
    for item in items:
        key = key_func(item)
        if key in seen:
            continue
        seen.add(key)
        unique_items.append(item)
    return unique_items


def has_text(value):
    return bool(str(value).strip())


def is_valid_triple(item):
    return (
        has_text(item.get("concept1", ""))
        and has_text(item.get("concept2", ""))
        and has_text(item.get("reference_file", ""))
        and has_text(item.get("relation", ""))
    )


def get_step1_state_file(relation_file):
    return os.path.join(os.path.dirname(relation_file), "relation_step1_state.json")


def get_step2_state_file(triple_file):
    return os.path.join(os.path.dirname(triple_file), "triple_step2_state.json")


def get_step1_manifest_file(relation_file):
    return os.path.join(os.path.dirname(relation_file), "relation_step1_manifest.json")


def load_step1_state(relation_file):
    state = load_json_dict(get_step1_state_file(relation_file))
    return {
        "processed_files": [
            file_path
            for file_path in state.get("processed_files", [])
            if str(file_path).strip()
        ],
        "failed_files": [
            file_path
            for file_path in state.get("failed_files", [])
            if str(file_path).strip()
        ],
        "file_signatures": state.get("file_signatures", {}),
    }


def save_step1_state(relation_file, processed_files, failed_files, file_signatures=None):
    save_json(
        get_step1_state_file(relation_file),
        {
            "processed_files": sorted(set(processed_files)),
            "failed_files": sorted(set(failed_files)),
            "file_signatures": file_signatures or {},
        },
    )


def clear_step1_state(relation_file):
    remove_file(get_step1_state_file(relation_file))


def load_step1_manifest(relation_file):
    manifest = load_json_dict(get_step1_manifest_file(relation_file))
    return {
        "processed_files": [
            file_path
            for file_path in manifest.get("processed_files", [])
            if str(file_path).strip()
        ],
        "file_signatures": manifest.get("file_signatures", {}),
    }


def save_step1_manifest(relation_file, processed_files, file_signatures):
    save_json(
        get_step1_manifest_file(relation_file),
        {
            "processed_files": sorted(set(processed_files)),
            "file_signatures": file_signatures,
        },
    )


def load_step2_state(triple_file):
    state = load_json_dict(get_step2_state_file(triple_file))
    failed_relations = [
        item
        for item in state.get("failed_relations", [])
        if isinstance(item, dict) and relation_key(item) != ("", "", "")
    ]
    return {"failed_relations": failed_relations}


def save_step2_state(triple_file, failed_relations):
    save_json(
        get_step2_state_file(triple_file),
        {"failed_relations": unique_by_key(failed_relations, relation_key)},
    )


def clear_step2_state(triple_file):
    remove_file(get_step2_state_file(triple_file))


def step1_is_complete(pic_dir, relation_file):
    if not os.path.exists(relation_file) or os.path.exists(get_step1_state_file(relation_file)):
        return False
    files = list_image_files(pic_dir)
    current_signatures = image_signatures(files)
    manifest = load_step1_manifest(relation_file)
    processed_files = set(manifest["processed_files"])
    previous_signatures = manifest["file_signatures"]
    return all(
        file_path in processed_files
        and previous_signatures.get(file_path) == current_signatures.get(file_path)
        for file_path in files
    )


def step2_is_complete(relation_file, triple_file):
    if (
        not os.path.exists(relation_file)
        or not os.path.exists(triple_file)
        or os.path.exists(get_step2_state_file(triple_file))
    ):
        return False
    relations = load_json_list(relation_file)
    triples = load_json_list(triple_file)
    relation_keys = {relation_key(item) for item in relations}
    triple_keys = {relation_key(item) for item in triples if is_valid_triple(item)}
    return relation_keys.issubset(triple_keys)


def output_missing_or_stale(source_file, output_file):
    if not os.path.exists(output_file):
        return True
    if not os.path.exists(source_file):
        return True
    return os.path.getmtime(source_file) > os.path.getmtime(output_file)


def step4_needs_run(source_file, output_file):
    return output_missing_or_stale(source_file, output_file)


def remove_downstream_outputs(*file_paths):
    for file_path in file_paths:
        remove_file(file_path)


def clean_concept_map(value):
    if not isinstance(value, dict):
        return {}
    return {
        str(key).replace("[", "").replace("]", "").replace('"', "").replace("'", "").strip(): item
        for key, item in value.items()
    }


def parse_knowledge_line(response, file_path):
    triples = []
    concept_chain = response.get("concept_chain", "")
    concept_chain = concept_chain.replace("，", ",").replace(" ", "")
    concept_chain = concept_chain.replace('"', "").replace("'", "")
    concept_chain = concept_chain.replace("[", "").replace("]", "")
    concepts = [concept.strip() for concept in concept_chain.split("-") if concept.strip()]

    interpretation_map = clean_concept_map(response.get("interpretation", {}))
    reference_map = clean_concept_map(response.get("reference", {}))
    level_map = clean_concept_map(response.get("abstraction_level", {}))

    for index in range(len(concepts) - 1):
        concept1 = concepts[index]
        concept2 = concepts[index + 1]
        triples.append(
            {
                "concept1": concept1,
                "concept2": concept2,
                "reference_file": file_path,
                "concept1_level": level_map.get(concept1, "具体"),
                "concept2_level": level_map.get(concept2, "具体"),
                "interpretation": {
                    "concept1": interpretation_map.get(concept1, ""),
                    "concept2": interpretation_map.get(concept2, ""),
                },
                "reference": {
                    "concept1": reference_map.get(concept1, ""),
                    "concept2": reference_map.get(concept2, ""),
                },
            }
        )
    return triples


def parse_triple(relation, response):
    triple = {
        "concept1": relation.get("concept1", ""),
        "relation": response.get("relation", ""),
        "concept2": relation.get("concept2", ""),
        "reference_file": relation.get("reference_file", ""),
        "concept1_level": relation.get("concept1_level", "具体"),
        "concept2_level": relation.get("concept2_level", "具体"),
        "interpretation": {},
        "reference": {},
    }

    response_interpretation = response.get("interpretation", "")
    relation_interpretation = relation.get("interpretation", {})
    if isinstance(response_interpretation, str):
        triple["interpretation"]["relation"] = response_interpretation
    elif isinstance(response_interpretation, dict):
        triple["interpretation"].update(response_interpretation)
    if isinstance(relation_interpretation, dict):
        for key, value in relation_interpretation.items():
            if key not in triple["interpretation"]:
                triple["interpretation"][key] = value

    response_reference = response.get("reference", "")
    relation_reference = relation.get("reference", {})
    if isinstance(response_reference, str):
        triple["reference"]["relation"] = response_reference
    elif isinstance(response_reference, dict):
        triple["reference"].update(response_reference)
    if isinstance(relation_reference, dict):
        for key, value in relation_reference.items():
            if key not in triple["reference"]:
                triple["reference"][key] = value

    return triple


async def step1_extract_concept_chains(
    pic_dir,
    output_file,
    model,
    max_retries=3,
):
    print("=== Module 1: Concept Chain Extraction ===")
    print(f"Image directory: {pic_dir}")

    files = list_image_files(pic_dir)
    print(f"Total images: {len(files)}")
    current_signatures = image_signatures(files)

    prompt_text = get_concept_chain_prompt()
    has_state = os.path.exists(get_step1_state_file(output_file))
    if has_state:
        all_relations = load_json_list(output_file)
        original_relations = list(all_relations)
        state = load_step1_state(output_file)
        processed_files = set(state["processed_files"])
        failed_files = set(state["failed_files"])
        previous_signatures = state["file_signatures"]
    else:
        all_relations = load_json_list(output_file)
        original_relations = list(all_relations)
        manifest = load_step1_manifest(output_file)
        processed_files = set(manifest["processed_files"])
        failed_files = set()
        previous_signatures = manifest["file_signatures"]

    file_set = set(files)
    processed_files = {
        file_path
        for file_path in processed_files.intersection(file_set)
        if previous_signatures.get(file_path) == current_signatures.get(file_path)
    }
    failed_files = failed_files.intersection(file_set)
    pending_files = sorted((file_set - processed_files).union(failed_files))
    pending_file_set = set(pending_files)
    if pending_file_set:
        all_relations = [
            item
            for item in all_relations
            if item.get("reference_file", "") not in pending_file_set
        ]

    if all_relations:
        print(f"Loaded checkpoint: {len(all_relations)} concept pairs")
    if processed_files:
        print(
            f"Processed images: {len(processed_files)}, pending: {len(pending_files)}"
        )
    if failed_files:
        print(
            f"Failed images from the last run: {len(failed_files)}; retrying unfinished items"
        )

    batch_size = 10
    for start in range(0, len(pending_files), batch_size):
        batch = pending_files[start : start + batch_size]
        remaining = len(pending_files) - start - len(batch)
        print(
            f"  Processing pending images {start + 1}-{start + len(batch)}, remaining {remaining}"
        )

        retry_files = list(batch)
        for retry_index in range(max_retries):
            contents = [
                [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{encode_image_to_base64(file_path)}"
                        },
                    },
                    {"type": "text", "text": prompt_text},
                ]
                for file_path in retry_files
            ]

            try:
                responses = await get_model_res(
                    contents,
                    model,
                    format="json_object",
                )
                retry_failed_files = []
                for response, file_path in zip(responses, retry_files):
                    try:
                        if response:
                            relations = parse_knowledge_line(response, file_path)
                            all_relations.extend(relations)
                            all_relations = unique_by_key(all_relations, relation_key)
                            processed_files.add(file_path)
                            previous_signatures[file_path] = current_signatures[file_path]
                            failed_files.discard(file_path)
                        else:
                            retry_failed_files.append(file_path)
                    except Exception as exc:
                        print(f"    Failed to parse {file_path}: {exc}")
                        retry_failed_files.append(file_path)

                failed_files.update(retry_failed_files)
                save_json(output_file, all_relations)
                save_step1_state(
                    output_file,
                    processed_files,
                    failed_files,
                    previous_signatures,
                )
                print(f"  Checkpoint saved: {len(all_relations)} concept pairs")

                if not retry_failed_files:
                    break
                if retry_index < max_retries - 1:
                    wait_time = 2 ** retry_index
                    print(
                        f"  {len(retry_failed_files)} images failed; retrying in {wait_time} seconds..."
                    )
                    await asyncio.sleep(wait_time)
                    retry_files = retry_failed_files
                    continue
                break
            except Exception as exc:
                wait_time = 2 ** retry_index
                if retry_index < max_retries - 1:
                    print(f"  Batch failed (retry {retry_index + 1}/{max_retries}): {exc}")
                    print(f"  Retrying in {wait_time} seconds...")
                    await asyncio.sleep(wait_time)
                else:
                    print(f"  Batch failed permanently: {exc}")
                    failed_files.update(retry_files)
                    save_json(output_file, all_relations)
                    save_step1_state(
                        output_file,
                        processed_files,
                        failed_files,
                        previous_signatures,
                    )

    save_json(output_file, all_relations)
    unprocessed_files = set(files) - processed_files
    if failed_files or unprocessed_files:
        save_step1_state(output_file, processed_files, failed_files, previous_signatures)
    else:
        clear_step1_state(output_file)
        save_step1_manifest(output_file, processed_files, previous_signatures)

    if failed_files:
        print(f"  Warning: {len(failed_files)} files failed")

    print(f"Module 1 complete: {len(all_relations)} concept pairs")
    return all_relations != original_relations


async def step2_extract_relations(
    relation_file,
    triple_file,
    model,
    max_retries=3,
):
    print("\n=== Module 2: Relation Extraction ===")

    relations = load_json_list(relation_file)
    print(f"Total concept pairs: {len(relations)}")

    relation_keys = {relation_key(item) for item in relations}
    all_triples = [
        item
        for item in load_json_list(triple_file)
        if relation_key(item) in relation_keys and is_valid_triple(item)
    ]
    original_triples = list(all_triples)
    completed_keys = {relation_key(item) for item in all_triples}
    pending_relations = [
        relation for relation in relations if relation_key(relation) not in completed_keys
    ]
    state = load_step2_state(triple_file)
    failed_relations = [
        relation
        for relation in state["failed_relations"]
        if relation_key(relation) in relation_keys
        and relation_key(relation) not in completed_keys
    ]

    if all_triples:
        print(f"Loaded checkpoint: {len(all_triples)} triples")
    if completed_keys:
        print(
            f"Processed relations: {len(completed_keys)}, pending: {len(pending_relations)}"
        )
    if failed_relations:
        print(
            f"Failed relations from the last run: {len(failed_relations)}; retrying unfinished items"
        )

    batch_size = 10
    for start in range(0, len(pending_relations), batch_size):
        batch = pending_relations[start : start + batch_size]
        remaining = len(pending_relations) - start - len(batch)
        print(
            f"  Processing pending relations {start + 1}-{start + len(batch)}, remaining {remaining}"
        )

        retry_relations = list(batch)
        for retry_index in range(max_retries):
            contents = [
                [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": (
                                "data:image/jpeg;base64,"
                                f"{encode_image_to_base64(relation['reference_file'])}"
                            )
                        },
                    },
                    {
                        "type": "text",
                        "text": get_relation_extraction_prompt(
                            relation["concept1"],
                            relation["concept2"],
                        ),
                    },
                ]
                for relation in retry_relations
            ]

            try:
                responses = await get_model_res(
                    contents,
                    model,
                    format="json_object",
                )
                retry_failed_relations = []
                for response, relation in zip(responses, retry_relations):
                    try:
                        if response:
                            triple = parse_triple(relation, response)
                            if is_valid_triple(triple):
                                all_triples.append(triple)
                                completed_keys.add(relation_key(relation))
                                failed_relations = [
                                    item
                                    for item in failed_relations
                                    if relation_key(item) != relation_key(relation)
                                ]
                            else:
                                retry_failed_relations.append(relation)
                        else:
                            retry_failed_relations.append(relation)
                    except Exception as exc:
                        print(
                            f"    Failed to parse {relation.get('concept1', '')} -> "
                            f"{relation.get('concept2', '')}: {exc}"
                        )
                        retry_failed_relations.append(relation)

                failed_relations = unique_by_key(
                    failed_relations + retry_failed_relations,
                    relation_key,
                )
                save_json(triple_file, all_triples)
                if failed_relations:
                    save_step2_state(triple_file, failed_relations)
                print(f"  Checkpoint saved: {len(all_triples)} triples")

                if not retry_failed_relations:
                    break
                if retry_index < max_retries - 1:
                    wait_time = 2 ** retry_index
                    print(
                        f"  {len(retry_failed_relations)} relations failed; retrying in {wait_time} seconds..."
                    )
                    await asyncio.sleep(wait_time)
                    retry_relations = retry_failed_relations
                    continue
                break
            except Exception as exc:
                wait_time = 2 ** retry_index
                if retry_index < max_retries - 1:
                    print(f"  Batch failed (retry {retry_index + 1}/{max_retries}): {exc}")
                    print(f"  Retrying in {wait_time} seconds...")
                    await asyncio.sleep(wait_time)
                else:
                    print(f"  Batch failed permanently: {exc}")
                    failed_relations = unique_by_key(
                        failed_relations + retry_relations,
                        relation_key,
                    )
                    save_json(triple_file, all_triples)
                    save_step2_state(triple_file, failed_relations)

    save_json(triple_file, all_triples)
    if failed_relations:
        save_step2_state(triple_file, failed_relations)
    else:
        clear_step2_state(triple_file)

    if failed_relations:
        print(f"  Warning: {len(failed_relations)} relations failed")

    print(f"Module 2 complete: {len(all_triples)} triples")
    return all_triples != original_triples


def step3_align_concepts(triple_file, output_file, embedding_file, similarity_threshold):
    print("\n=== Module 3: Concept Alignment ===")
    align_concepts(
        triple_file,
        output_file,
        embedding_file,
        similarity_threshold=similarity_threshold,
    )


async def step4_refine_graph(triple_file, output_file, refinement_threshold):
    print("\n=== Module 4: Graph Refinement ===")
    await refine_graph(
        triple_file,
        output_file,
        threshold=refinement_threshold,
    )


async def main(
    pic_dir,
    model="qwen3-vl-plus",
    refinement_threshold=DEFAULT_REFINEMENT_THRESHOLD,
    output_dir: Optional[str] = None,
    cache_dir: Optional[str] = None,
    alignment_threshold=DEFAULT_ALIGNMENT_THRESHOLD,
):
    pic_dir = os.path.abspath(os.path.expanduser(pic_dir))
    if not os.path.isdir(pic_dir):
        raise FileNotFoundError(f"图片目录不存在或不是目录: {pic_dir}")

    if output_dir is None or cache_dir is None:
        raise ValueError("output_dir 和 cache_dir 必须显式提供")

    run_slug = output_slug_from_pic_dir(pic_dir)
    output_dir = os.path.abspath(os.path.expanduser(output_dir))
    cache_dir = os.path.abspath(os.path.expanduser(cache_dir))
    embedding_file = os.path.join(cache_dir, "vocab_embeddings.json")

    print(f"\n{'=' * 60}")
    print(
        "Starting pipeline - "
        f"PIC_DIR={pic_dir}, run_slug={run_slug}, Graph Refinement threshold {refinement_threshold}"
    )
    print(f"Output directory: {output_dir}")
    print(f"{'=' * 60}\n")

    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(cache_dir, exist_ok=True)

    relation_file = os.path.join(output_dir, "relation.json")
    triple_file = os.path.join(output_dir, "triple.json")
    alignment_file = os.path.join(output_dir, "triple_alignment.json")
    refined_file = os.path.join(output_dir, "result.json")

    step1_changed = False
    if not step1_is_complete(pic_dir, relation_file):
        step1_changed = await step1_extract_concept_chains(
            pic_dir,
            relation_file,
            model,
        )
    else:
        print(f"Module 1 skipped (already exists: {relation_file})")

    step2_changed = False
    if not step2_is_complete(relation_file, triple_file):
        step2_changed = await step2_extract_relations(
            relation_file,
            triple_file,
            model,
        )
    else:
        print(f"Module 2 skipped (already exists: {triple_file})")

    if step1_changed or step2_changed:
        remove_downstream_outputs(
            alignment_file,
            refined_file,
        )

    if output_missing_or_stale(triple_file, alignment_file):
        step3_align_concepts(
            triple_file,
            alignment_file,
            embedding_file,
            similarity_threshold=alignment_threshold,
        )
    else:
        print(f"Module 3 skipped (already exists: {alignment_file})")

    if step4_needs_run(alignment_file, refined_file):
        await step4_refine_graph(
            alignment_file,
            refined_file,
            refinement_threshold=refinement_threshold,
        )
    else:
        print(f"Module 4 skipped (already exists: {refined_file})")

    pending_state_files = [
        file_path
        for file_path in (
            get_step1_state_file(relation_file),
            get_step2_state_file(triple_file),
        )
        if os.path.exists(file_path)
    ]

    status = "完成（有未完成项）" if pending_state_files else "完成"
    print(f"\nFinal result: {refined_file}")
    if pending_state_files:
        print("Pending state files:")
        for file_path in pending_state_files:
            print(f"  - {file_path}")

    print(f"\n{'=' * 60}")
    print(f"Pipeline {status} - PIC_DIR={pic_dir}")
    print(f"{'=' * 60}\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Concept graph construction pipeline")
    parser.add_argument("--pic-dir", "-p", required=True, help="Input image directory")
    parser.add_argument(
        "--model",
        "-m",
        default="doubao-seed-1-6-251015",
        help="Model name",
    )
    parser.add_argument(
        "--refinement-threshold",
        "-t",
        type=float,
        default=DEFAULT_REFINEMENT_THRESHOLD,
        help=f"Graph Refinement threshold (default: {DEFAULT_REFINEMENT_THRESHOLD})",
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        default=None,
        help="Output directory; defaults to output/<model_short>/<dataset_name>",
    )
    parser.add_argument(
        "--cache-dir",
        default=None,
        help="Cache directory; defaults to cache",
    )
    parser.add_argument(
        "--alignment-threshold",
        type=float,
        default=DEFAULT_ALIGNMENT_THRESHOLD,
        help=f"Concept Alignment threshold (default: {DEFAULT_ALIGNMENT_THRESHOLD})",
    )
    args = parser.parse_args()

    pic_dir = os.path.abspath(os.path.expanduser(args.pic_dir))
    run_slug = output_slug_from_pic_dir(pic_dir)
    model_short = args.model.split("-")[0]
    output_dir = (
        os.path.abspath(os.path.expanduser(args.output_dir))
        if args.output_dir is not None
        else os.path.join(PROJECT_ROOT, "output", model_short, run_slug)
    )
    cache_dir = (
        os.path.abspath(os.path.expanduser(args.cache_dir))
        if args.cache_dir is not None
        else os.path.join(PROJECT_ROOT, "cache")
    )

    asyncio.run(
        main(
            pic_dir=pic_dir,
            model=args.model,
            refinement_threshold=args.refinement_threshold,
            output_dir=output_dir,
            cache_dir=cache_dir,
            alignment_threshold=args.alignment_threshold,
        )
    )
