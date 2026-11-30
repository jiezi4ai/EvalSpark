"""Anti-contamination dataset refresh utilities: seed rotation, AST mutation, and HF fetch."""

from __future__ import annotations

import ast
import json
import logging
import random
import re
from pathlib import Path
from typing import Any

import httpx

from eval_pack.config import get_project_root, resolve_safe_path

logger = logging.getLogger(__name__)


class _SymbolRenamer(ast.NodeTransformer):
    """AST transformer renaming a target function or class symbol safely across code."""

    def __init__(self, old_name: str, new_name: str) -> None:
        self.old_name = old_name
        self.new_name = new_name

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        if node.name == self.old_name:
            node.name = self.new_name
        return self.generic_visit(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
        if node.name == self.old_name:
            node.name = self.new_name
        return self.generic_visit(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.AST:
        if node.name == self.old_name:
            node.name = self.new_name
        return self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> ast.AST:
        if node.id == self.old_name:
            node.id = self.new_name
        return self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> ast.AST:
        for alias in node.names:
            if alias.name == self.old_name:
                alias.name = self.new_name
        return node

    def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
        if node.attr == self.old_name:
            node.attr = self.new_name
        return self.generic_visit(node)


def rename_symbol_in_python(code: str, old_name: str, new_name: str) -> str:
    """Safely rename a Python entry-point symbol via AST without corrupting unrelated substrings."""
    if not code.strip() or not old_name or old_name == new_name:
        return code
    tree = ast.parse(code)
    transformed = _SymbolRenamer(old_name=old_name, new_name=new_name).visit(tree)
    ast.fix_missing_locations(transformed)
    return ast.unparse(transformed)


def mutate_coding_item(item: dict[str, Any], seed: int) -> dict[str, Any]:
    """Create a semantically equivalent coding variant by mutating entry-point identifiers."""
    entry_point = str(item.get("entry_point", "")).strip()
    if not entry_point or not entry_point.isidentifier():
        return dict(item)

    rng = random.Random(f"{seed}:{item.get('id', entry_point)}")
    suffix = f"v{rng.randint(100, 999)}"
    # Preserve PascalCase for classes and snake_case for functions
    if entry_point[0].isupper():
        new_name = f"{entry_point}{suffix.upper()}"
    else:
        new_name = f"{entry_point}_{suffix}"

    word_pattern = re.compile(rf"\b{re.escape(entry_point)}\b")
    mutated = dict(item)
    mutated["id"] = f"{item['id']}_{suffix}"
    mutated["entry_point"] = new_name
    mutated["prompt"] = word_pattern.sub(new_name, item["prompt"])

    if item.get("starter_code"):
        mutated["starter_code"] = rename_symbol_in_python(item["starter_code"], entry_point, new_name)
    if item.get("reference_solution"):
        mutated["reference_solution"] = rename_symbol_in_python(
            item["reference_solution"], entry_point, new_name
        )
    if item.get("tests"):
        mutated["tests"] = rename_symbol_in_python(item["tests"], entry_point, new_name)
    return mutated


def mutate_coding_dataset(
    source_path: str | Path,
    output_path: str | Path,
    seed: int,
) -> int:
    """Write an AST-mutated copy of a coding JSONL dataset to output_path."""
    root = get_project_root()
    src = source_path if isinstance(source_path, Path) else resolve_safe_path(root, source_path)
    dst = output_path if isinstance(output_path, Path) else resolve_safe_path(root, output_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    with src.open("r", encoding="utf-8") as fin, dst.open("w", encoding="utf-8") as fout:
        for raw_line in fin:
            stripped = raw_line.strip()
            if not stripped:
                continue
            item = json.loads(stripped)
            mutated = mutate_coding_item(item, seed=seed)
            fout.write(json.dumps(mutated, ensure_ascii=False) + "\n")
            count += 1
    return count


def update_env_private_seed(env_path: Path, new_seed: int) -> None:
    """Update or append EVAL_PRIVATE_SEED in a `.env` file while preserving other entries."""
    lines: list[str] = []
    if env_path.is_file():
        lines = env_path.read_text(encoding="utf-8").splitlines()

    replaced = False
    updated: list[str] = []
    for line in lines:
        if line.strip().startswith("EVAL_PRIVATE_SEED="):
            updated.append(f"EVAL_PRIVATE_SEED={new_seed}")
            replaced = True
        else:
            updated.append(line)

    if not replaced:
        updated.append(f"EVAL_PRIVATE_SEED={new_seed}")

    env_path.write_text("\n".join(updated) + "\n", encoding="utf-8")


def fetch_hf_rows(
    dataset_repo: str,
    config_name: str,
    split: str = "test",
    limit: int = 20,
    after_date: str | None = None,
    date_field: str = "contest_date",
    timeout_seconds: int = 30,
) -> list[dict[str, Any]]:
    """Fetch rows from HuggingFace Datasets Server API with optional post-cutoff date filtering."""
    url = "https://datasets-server.huggingface.co/rows"
    params = {
        "dataset": dataset_repo,
        "config": config_name,
        "split": split,
        "offset": 0,
        "length": min(max(limit * 3, 20), 100),
    }
    with httpx.Client(timeout=timeout_seconds) as client:
        response = client.get(url, params=params)
        response.raise_for_status()
        payload = response.json()

    rows: list[dict[str, Any]] = []
    for item in payload.get("rows", []):
        row = item.get("row", {})
        if after_date and date_field in row:
            row_date = str(row[date_field])[:10]
            if row_date < after_date:
                continue
        rows.append(row)
        if len(rows) >= limit:
            break
    return rows
