"""Format / Progress / Outcome scorer for tree trajectories.

Implements the Distance-guided Tree-rollout Policy Optimization (DTPO) reward
design from ISP-KGR:
- Format reward R_format in {0, 1}
- Distance-guided progress reward R_progress in {-1, 0, +1}, including
  aggregation handling (counting & constrained queries)
- Outcome reward R_outcome = F1 in [0, 1] (gated when format or progress fails)
- Per-node scalar reward:
    R(t_i, c_i) = 0.1 * R_format + 0.6 * R_progress + max_tau (0.3 * R_outcome)

Entry points:
- `compute_distance_to_answer(entities, gt, kg_client, max_distance, ...)`
- `score_trajectory_path(path_ids, trajectory_tree, gt, trajectory_final_f1,
   kg_client, max_distance, question) -> list[step_score_dict]`
- `score_tree(trajectory_tree, sample_summaries, gt, kg_client, max_distance,
   question) -> dict[node_id, reward_float]`
"""

from __future__ import annotations

import ast
import logging
import re
from collections import defaultdict
from typing import Any

from .kg_client import KGClient
from .kg_utils import (
    F1_score,
    check_sparql_syntax,
    check_xml_enter,
    is_failure,
    validate_xml_tags,
)

logger = logging.getLogger(__name__)

W_FORMAT = 0.1
W_PROGRESS = 0.6
W_OUTCOME = 0.3

_CONSTRAINED_QUESTION_RE = re.compile(
    r"\b(most|least|largest|smallest|highest|lowest|longest|shortest|oldest|newest|"
    r"youngest|tallest|biggest|best|worst|first|last|second|third|earliest|latest|"
    r"maximum|minimum|max|min|top|before|after|between|greater\s+than|less\s+than|"
    r"more\s+than|fewer\s+than|at\s+least|at\s+most)\b",
    re.IGNORECASE,
)

_SPARQL_CONSTRAINT_RE = re.compile(
    r"\bORDER\s+BY\b|\bLIMIT\s+\d+|\bOFFSET\s+\d+|\bFILTER\s*\(|\bMIN\s*\(|\bMAX\s*\(|\bGROUP\s+BY\b|\bHAVING\s*\(",
    re.IGNORECASE,
)


def extract_node_content(output_text: str) -> str | None:
    m = re.search(r"<node>\n\s*(.*?)\s*</node>", output_text, re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else None


def extract_sparql_from_text(output_text: str) -> str | None:
    m = re.search(r"<sparql>\n\s*(.*?)\s*</sparql>", output_text, re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else None


def extract_mention_entity(prompt: str):
    """Lift the mention-entity hint out of the prompt template tail."""
    try:
        tail = (
            prompt.split(
                "The standard name of the entity involved in the question in the knowledge graph is:\n"
            )[-1]
            .split("<|im_end|>")[0]
            .strip()
        )
        if tail:
            return ast.literal_eval(tail)
    except Exception:
        return []
    return []


def extract_question_from_prompt(prompt: str) -> str:
    """Extract the natural-language question from the prompt."""
    m = re.search(r"Question:\s*(.+?)(?:\n|$)", prompt)
    return m.group(1).strip() if m else ""


def extract_select_variable(sparql: str) -> str | None:
    m = re.search(r"SELECT\s+(?:DISTINCT\s+)?(\?\w+)", sparql, re.IGNORECASE)
    return m.group(1) if m else None


def is_count_query(sparql: str) -> bool:
    """Return True if the SPARQL query uses a COUNT aggregation."""
    return bool(re.search(r"\bCOUNT\s*\(", sparql, re.IGNORECASE))


def decompose_count_sparql(sparql: str) -> str | None:
    """Remove COUNT(...) from SELECT to expose the underlying entity retrieval query."""
    m = re.search(
        r"(SELECT\s+(?:DISTINCT\s+)?)(?:\(\s*)?COUNT\s*\(\s*(?:DISTINCT\s+)?(\?\w+|\*)\s*\)(?:\s+AS\s+\?\w+\s*\))?",
        sparql,
        flags=re.IGNORECASE,
    )
    if not m:
        return None
    target_var = m.group(2)
    return sparql[: m.start()] + f"SELECT DISTINCT {target_var}" + sparql[m.end() :]


def has_sparql_constraint(sparql: str) -> bool:
    """Return True if the SPARQL query applies an ordering/limit/filter/aggregation constraint."""
    return bool(_SPARQL_CONSTRAINT_RE.search(sparql))


def is_constrained_question(question: str) -> bool:
    """Return True if the question involves superlative, ordinal, or comparative constraints."""
    return bool(question and _CONSTRAINED_QUESTION_RE.search(question))


def is_scalar_ground_truth(ground_truth: list[str]) -> bool:
    """Return True if ground-truth answers are purely numeric scalars (e.g., counting answers)."""
    if not ground_truth:
        return False
    return all(bool(re.fullmatch(r"-?\d+(?:\.\d+)?", str(ans).strip())) for ans in ground_truth)


def check_action_format(output_text: str) -> float:
    """Strict binary format reward: 1.0 iff output has one valid <think> + one valid command pair, else 0.0."""
    think_open = len(re.findall(r"<think>", output_text, re.IGNORECASE))
    think_close = len(re.findall(r"</think>", output_text, re.IGNORECASE))
    if think_open != 1 or think_close != 1:
        return 0.0

    cmd_count = sum(
        len(re.findall(rf"<{tag}>", output_text, re.IGNORECASE))
        for tag in ("node", "sparql", "answer")
    )
    if cmd_count != 1:
        return 0.0

    if not validate_xml_tags(output_text):
        return 0.0
    if not check_xml_enter(output_text)[0]:
        return 0.0
    return 1.0


def flatten_sparql_result(query_result: Any) -> list[str]:
    if not query_result:
        return []
    if isinstance(query_result, list):
        if not query_result:
            return []
        if isinstance(query_result[0], str):
            return query_result
        if isinstance(query_result[0], dict):
            out: list[str] = []
            for item in query_result:
                for v in item.values():
                    out.append(str(v))
            return out
    return []


async def compute_distance_to_answer(
    entities: list[str],
    ground_truth: list[str],
    kg_client: KGClient,
    max_distance: int = 3,
    is_constrained: bool = False,
    has_constraint: bool = False,
) -> float:
    """Return a normalized proximity score in [0, 1] where higher = closer to ground truth.

    For constrained queries (superlatives / ordinals):
    - Retrieving candidates containing the answer without applying the constraint
      is assigned d_post = 1 -> (max_distance - 1) / max_distance.
    - Applying the constraint and matching the answer is assigned d_post = 0 -> 1.0.
    """
    if not entities or not ground_truth:
        return 0.0

    try:
        f1 = F1_score(entities, ground_truth)
        if f1 >= 0.9:
            if is_constrained and not has_constraint and len(entities) > len(ground_truth):
                return (max_distance - 1) / max_distance
            return 1.0
        if f1 > 0:
            if is_constrained and not has_constraint:
                return (max_distance - 1) / max_distance
            return 0.5 + f1 * 0.5
    except Exception:
        pass

    distance = await kg_client.entity_distance(
        set_a=list(entities),
        set_b=list(ground_truth),
        max_distance=max_distance,
        early_stop_global_min=1,
    )
    if distance is None:
        return 0.0
    return (max_distance - distance) / max_distance


async def score_trajectory_path(
    path_ids: list[str],
    trajectory_tree: dict[str, dict],
    ground_truth: list[str],
    trajectory_final_f1: float,
    kg_client: KGClient,
    max_distance: int = 3,
    question: str = "",
) -> list[dict]:
    """Score every node in one root-to-leaf trajectory path.

    Returns a list of per-step dicts with keys:
    `trajectory_id, step, output, query_type, progress_score, format_score,
    outcome_score, total_score, current_distance`.

    total_score = 0.1 * format + 0.6 * progress + 0.3 * outcome
    """
    if not path_ids:
        return []

    root = trajectory_tree[path_ids[0]]
    root_prompt = root.get("prompt", "")
    if not question:
        question = extract_question_from_prompt(root_prompt)
    constrained_q = is_constrained_question(question)

    mention_entity = extract_mention_entity(root_prompt)
    mention_entity_score = 0.0
    if mention_entity and not is_scalar_ground_truth(ground_truth):
        mention_entity_score = await compute_distance_to_answer(
            [mention_entity] if not isinstance(mention_entity, list) else mention_entity,
            ground_truth,
            kg_client,
            max_distance,
        )

    variable_scores: dict[str, float] = {}
    executed_sparqls: set[str] = set()
    prev_node_state = {"type": "START", "score": mention_entity_score}
    step_scores: list[dict] = []

    for node_id in path_ids:
        if node_id not in trajectory_tree:
            continue
        tree_node = trajectory_tree[node_id]
        output_text = tree_node.get("output", "")
        query_type = tree_node.get("query_type")

        # ----- Format (strict binary {0, 1}) -----
        format_score = check_action_format(output_text)

        # ----- Progress ({-1, 0, +1}) -----
        progress_score = 0.0
        current_node_type = "OTHER"
        current_node_score = 0.0

        if query_type == "node":
            current_node_type = "NODE"
            node_content = extract_node_content(output_text)
            node_result = tree_node.get("query_result", [])

            is_mention = (
                mention_entity
                and node_content
                and (
                    node_content in mention_entity
                    if isinstance(mention_entity, (list, tuple))
                    else node_content == mention_entity
                )
            )
            is_variable = node_content in variable_scores if node_content else False
            has_node_result = bool(node_result) and not is_failure(node_result)

            if not has_node_result:
                progress_score = -1.0
                current_node_score = 0.0
            elif is_mention:
                progress_score = 0.0
                current_node_score = mention_entity_score
            elif is_variable:
                progress_score = 0.0
                current_node_score = variable_scores[node_content]
            else:
                progress_score = -1.0
                current_node_score = 0.0

        elif query_type == "sparql":
            current_node_type = "SPARQL"
            sparql = extract_sparql_from_text(output_text)

            if not sparql or not check_sparql_syntax(sparql):
                progress_score = -1.0
            elif sparql in executed_sparqls:
                progress_score = -1.0
            else:
                executed_sparqls.add(sparql)

                query_result = tree_node.get("query_result", [])
                if is_failure(query_result):
                    progress_score = -1.0
                    current_node_score = 0.0
                else:
                    if isinstance(query_result, str):
                        try:
                            query_result = ast.literal_eval(query_result)
                        except Exception:
                            query_result = []
                    flat_result = flatten_sparql_result(query_result)

                    if not flat_result:
                        # Empty query result -> penalty -1 per Sec 4.3.2
                        progress_score = -1.0
                        current_node_score = 0.0
                    else:
                        if is_count_query(sparql):
                            # Appendix F.8: decompose COUNT query to evaluate underlying entity retrieval
                            entity_sparql = decompose_count_sparql(sparql)
                            entity_flat: list[str] = []
                            if entity_sparql:
                                entity_res = await kg_client.query_full_sparql(entity_sparql)
                                entity_flat = flatten_sparql_result(entity_res)

                            if not entity_flat:
                                progress_score = -1.0
                                current_node_score = 0.0
                            elif is_scalar_ground_truth(ground_truth):
                                count_f1 = F1_score(flat_result, ground_truth)
                                if count_f1 >= 0.9:
                                    result_score = 1.0
                                else:
                                    result_score = (max_distance - 1) / max_distance
                                current_node_score = result_score
                                progress_score = (
                                    1.0 if result_score > prev_node_state["score"] else 0.0
                                )
                            else:
                                result_score = await compute_distance_to_answer(
                                    entity_flat,
                                    ground_truth,
                                    kg_client,
                                    max_distance,
                                )
                                current_node_score = result_score
                                progress_score = (
                                    1.0 if result_score > prev_node_state["score"] else 0.0
                                )
                        else:
                            has_constraint = has_sparql_constraint(sparql)
                            result_score = await compute_distance_to_answer(
                                flat_result,
                                ground_truth,
                                kg_client,
                                max_distance,
                                is_constrained=constrained_q,
                                has_constraint=has_constraint,
                            )
                            current_node_score = result_score

                            selected_var = extract_select_variable(sparql)
                            if selected_var:
                                old = variable_scores.get(selected_var, 0.0)
                                variable_scores[selected_var] = max(old, result_score)

                            if prev_node_state["type"] in ("NODE", "SPARQL", "START"):
                                progress_score = (
                                    1.0 if result_score > prev_node_state["score"] else 0.0
                                )
                            else:
                                f1 = F1_score(flat_result, ground_truth)
                                progress_score = (
                                    1.0
                                    if (f1 >= 0.9 and (not constrained_q or has_constraint))
                                    else 0.0
                                )

        elif "</answer>" in output_text.lower():
            current_node_type = "ANSWER"
            progress_score = 0.0
        else:
            progress_score = 0.0

        # ----- Outcome -----
        if format_score == 0.0 or progress_score < 0.0:
            outcome_score = 0.0
        else:
            outcome_score = trajectory_final_f1

        total_score = (
            W_FORMAT * format_score
            + W_PROGRESS * progress_score
            + W_OUTCOME * outcome_score
        )

        if current_node_type == "NODE" and progress_score >= 0.0:
            prev_node_state = {"type": "NODE", "score": current_node_score}
        elif current_node_type == "SPARQL" and progress_score >= 0.0:
            prev_node_state = {"type": "SPARQL", "score": current_node_score}
        elif progress_score < 0.0:
            prev_node_state = {"type": "INVALID", "score": 0.0}

        step_scores.append(
            {
                "trajectory_id": node_id,
                "step": tree_node.get("step", 0),
                "output": output_text,
                "query_type": query_type,
                "progress_score": progress_score,
                "format_score": format_score,
                "outcome_score": outcome_score,
                "total_score": round(total_score, 4),
                "current_distance": current_node_score,
            }
        )

    return step_scores


async def score_tree(
    trajectory_tree: dict[str, dict],
    sample_summaries_for_question: list[dict],
    ground_truth: list[str],
    kg_client: KGClient,
    max_distance: int = 3,
    question: str = "",
) -> dict[str, float]:
    """Aggregate per-node rewards across all trajectories passing through them.

    Returns:
        node_id -> aggregated reward (max over all trajectories passing through).
    """
    if isinstance(ground_truth, str):
        ground_truth = [ground_truth]

    node_scores: dict[str, list[float]] = defaultdict(list)

    for traj in sample_summaries_for_question:
        predict = traj.get("predict", "")
        if predict:
            if isinstance(predict, str):
                predict = [predict]
            trajectory_f1 = F1_score(predict, ground_truth)
        else:
            trajectory_f1 = 0.0

        step_scores = await score_trajectory_path(
            path_ids=traj["path"],
            trajectory_tree=trajectory_tree,
            ground_truth=ground_truth,
            trajectory_final_f1=trajectory_f1,
            kg_client=kg_client,
            max_distance=max_distance,
            question=question,
        )
        for step in step_scores:
            node_scores[step["trajectory_id"]].append(step["total_score"])

    return {node_id: max(scores) for node_id, scores in node_scores.items()}
