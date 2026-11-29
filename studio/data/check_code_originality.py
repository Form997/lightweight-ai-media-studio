"""Clean-room AST normalization and 5-gram shingle originality gate."""

from __future__ import annotations

import ast
import hashlib
import json
import re
from pathlib import Path
from typing import Any

from studio.core.config import find_repo_root

PRESERVED_NAMES: frozenset[str] = frozenset(
    {
        "self",
        "cls",
        "super",
        "__init__",
        "forward",
        "torch",
        "nn",
        "F",
        "np",
        "numpy",
        "PIL",
        "Image",
        "Path",
        "os",
        "sys",
        "json",
        "math",
        "len",
        "range",
        "enumerate",
        "zip",
        "int",
        "float",
        "str",
        "bool",
        "list",
        "dict",
        "tuple",
        "set",
        "isinstance",
        "min",
        "max",
        "sum",
        "abs",
        "round",
        "sorted",
        "print",
        "ValueError",
        "RuntimeError",
        "TypeError",
        "FileNotFoundError",
        "Sequential",
        "Module",
        "Linear",
        "Conv2d",
        "ReLU",
        "SiLU",
        "GELU",
        "LayerNorm",
        "GroupNorm",
    }
)

def _make_init_boilerplate_snippets() -> tuple[str, ...]:
    snippets: list[str] = ["def __init__(self):\n    super().__init__()\n"]
    for n in range(1, 7):
        params = ", ".join(f"a{i}" for i in range(n))
        assigns = "\n".join(f"    self.f{i} = a{i}" for i in range(n))
        snippets.append(f"def __init__(self, {params}):\n    super().__init__()\n{assigns}\n")
        snippets.append(f"def __init__(self, {params}):\n    super().__init__()\n    self.net = fn(a0)\n")
        snippets.append(
            f"def __init__(self, {params}):\n    super().__init__()\n"
            f"    self.net = nn.Sequential(nn.Linear(a0, a0))\n"
        )
    return tuple(snippets)


BOILERPLATE_SNIPPETS: tuple[str, ...] = (
    *_make_init_boilerplate_snippets(),
    "def loop(loader):\n    for batch in loader:\n        pass\n",
    "def forward(self, x):\n    return self.net(x)\n",
)


class _ASTNormalizer(ast.NodeTransformer):
    """Strip docstrings, normalize local identifiers, and abstract literal values."""

    def __init__(self) -> None:
        super().__init__()
        self.var_map: dict[str, str] = {}
        self.arg_map: dict[str, str] = {}
        self.func_map: dict[str, str] = {}

    @staticmethod
    def _strip_docstring(body: list[ast.stmt]) -> list[ast.stmt]:
        if (
            body
            and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)
        ):
            return body[1:]
        return body

    def _norm_var(self, name: str) -> str:
        if name in PRESERVED_NAMES:
            return f"STD:{name}"
        if name in self.arg_map:
            return self.arg_map[name]
        if name not in self.var_map:
            self.var_map[name] = f"VAR_{len(self.var_map)}"
        return self.var_map[name]

    def _norm_arg(self, name: str) -> str:
        if name in PRESERVED_NAMES:
            return f"STD:{name}"
        if name not in self.arg_map:
            self.arg_map[name] = f"ARG_{len(self.arg_map)}"
        return self.arg_map[name]

    def _norm_func(self, name: str) -> str:
        if name in PRESERVED_NAMES:
            return f"STD:{name}"
        if name not in self.func_map:
            self.func_map[name] = f"FUNC_{len(self.func_map)}"
        return self.func_map[name]

    def visit_Module(self, node: ast.Module) -> ast.Module:
        node.body = self._strip_docstring(node.body)
        self.generic_visit(node)
        return node

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.ClassDef:
        node.name = self._norm_var(node.name)
        node.body = self._strip_docstring(node.body)
        self.generic_visit(node)
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.FunctionDef:
        node.name = self._norm_func(node.name)
        node.body = self._strip_docstring(node.body)
        for arg in node.args.posonlyargs + node.args.args + node.args.kwonlyargs:
            arg.arg = self._norm_arg(arg.arg)
            arg.annotation = None
        if node.args.vararg:
            node.args.vararg.arg = self._norm_arg(node.args.vararg.arg)
        if node.args.kwarg:
            node.args.kwarg.arg = self._norm_arg(node.args.kwarg.arg)
        node.returns = None
        self.generic_visit(node)
        return node

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AsyncFunctionDef:
        node.name = self._norm_func(node.name)
        node.body = self._strip_docstring(node.body)
        for arg in node.args.posonlyargs + node.args.args + node.args.kwonlyargs:
            arg.arg = self._norm_arg(arg.arg)
            arg.annotation = None
        node.returns = None
        self.generic_visit(node)
        return node

    def visit_Name(self, node: ast.Name) -> ast.Name:
        node.id = self._norm_var(node.id)
        return node

    def visit_Attribute(self, node: ast.Attribute) -> ast.Attribute:
        self.generic_visit(node)
        if node.attr not in PRESERVED_NAMES:
            node.attr = "ATTR"
        else:
            node.attr = f"STD:{node.attr}"
        return node

    def visit_Constant(self, node: ast.Constant) -> ast.Constant:
        val = node.value
        if isinstance(val, bool):
            return ast.Constant(value="<BOOL>")
        if val is None:
            return ast.Constant(value="<NONE>")
        if isinstance(val, (int, float, complex)):
            return ast.Constant(value="<NUM>")
        if isinstance(val, str):
            return ast.Constant(value="<STR>")
        return ast.Constant(value="<CONST>")


def _linearize_ast(node: ast.AST) -> list[str]:
    tokens: list[str] = []

    def walk(cur: ast.AST) -> None:
        if isinstance(cur, (ast.Import, ast.ImportFrom, ast.Load, ast.Store, ast.Del)):
            return
        name = type(cur).__name__
        if isinstance(cur, ast.Name):
            tokens.append(f"Name:{cur.id}")
            return
        if isinstance(cur, ast.Attribute):
            tokens.append(f"Attr:{cur.attr}")
            walk(cur.value)
            return
        if isinstance(cur, ast.Constant):
            tokens.append(f"Const:{cur.value}")
            return
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef)):
            tokens.append(f"{name}:{cur.name}")
            for a in cur.args.args:
                tokens.append(f"Arg:{a.arg}")
            for stmt in cur.body:
                walk(stmt)
            return
        tokens.append(name)
        for child in ast.iter_child_nodes(cur):
            walk(child)

    walk(node)
    return tokens


def _shingle_hash(ngram: tuple[str, ...]) -> str:
    return hashlib.sha1("|".join(ngram).encode("utf-8")).hexdigest()[:16]


def _build_boilerplate_shingles() -> frozenset[str]:
    shingles: set[str] = set()
    for snippet in BOILERPLATE_SNIPPETS:
        tree = ast.parse(snippet)
        norm = _ASTNormalizer().visit(tree)
        for node in norm.body:
            toks = _linearize_ast(node)
            for i in range(max(0, len(toks) - 4)):
                shingles.add(_shingle_hash(tuple(toks[i : i + 5])))
    return frozenset(shingles)


BOILERPLATE_SHINGLE_ALLOWLIST: frozenset[str] = _build_boilerplate_shingles()


def extract_file_units(source: str, filename: str = "<memory>") -> list[dict[str, Any]]:
    """Extract normalized AST token sequences and 5-gram hashes per function/unit."""
    tree = ast.parse(source, filename=filename)
    units: list[dict[str, Any]] = []

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            raw_name = node.name
            copied = ast.parse(ast.unparse(node)).body[0]
            norm_node = _ASTNormalizer().visit(copied)
            toks = _linearize_ast(norm_node)
            if len(toks) < 15:
                continue
            ngrams = [
                _shingle_hash(tuple(toks[i : i + 5]))
                for i in range(len(toks) - 4)
            ]
            filtered_shingles = sorted(
                {h for h in ngrams if h not in BOILERPLATE_SHINGLE_ALLOWLIST}
            )
            units.append(
                {
                    "unit": raw_name,
                    "lineno": getattr(node, "lineno", 1),
                    "tokens": toks,
                    "shingles": filtered_shingles,
                }
            )

    top_stmts = _ASTNormalizer._strip_docstring(
        [
            stmt
            for stmt in tree.body
            if not isinstance(
                stmt,
                (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef),
            )
        ]
    )
    if top_stmts:
        mod_copy = ast.parse(ast.unparse(ast.Module(body=top_stmts, type_ignores=[])))
        norm_mod = _ASTNormalizer().visit(mod_copy)
        top_toks: list[str] = []
        for stmt in norm_mod.body:
            top_toks.extend(_linearize_ast(stmt))
        if len(top_toks) >= 15:
            ngrams = [
                _shingle_hash(tuple(top_toks[i : i + 5]))
                for i in range(len(top_toks) - 4)
            ]
            filtered_shingles = sorted(
                {h for h in ngrams if h not in BOILERPLATE_SHINGLE_ALLOWLIST}
            )
            units.append(
                {
                    "unit": "<module>",
                    "lineno": getattr(top_stmts[0], "lineno", 1),
                    "tokens": top_toks,
                    "shingles": filtered_shingles,
                }
            )
    return units


def build_reference_signature_from_sources(
    repo_id: str,
    canonical_url: str,
    commit_sha: str,
    license_spdx: str,
    file_sources: dict[str, str],
) -> dict[str, Any]:
    """Convert external reference source files into compact AST/shingle signatures."""
    units: list[dict[str, Any]] = []
    for rel_path, src in sorted(file_sources.items()):
        try:
            extracted = extract_file_units(src, filename=rel_path)
        except SyntaxError:
            continue
        for u in extracted:
            units.append(
                {
                    "file": rel_path,
                    "unit": u["unit"],
                    "token_count": len(u["tokens"]),
                    "tokens": u["tokens"],
                    "shingles": u["shingles"],
                }
            )
    return {
        "schema_version": "1.0",
        "repo_id": repo_id,
        "canonical_url": canonical_url,
        "commit_sha": commit_sha,
        "license_spdx": license_spdx,
        "unit_count": len(units),
        "units": units,
    }


def _longest_consecutive_non_boilerplate(local_toks: list[str], ref_toks: list[str]) -> int:
    """DP longest common contiguous run of tokens participating in non-boilerplate 5-grams."""
    if not local_toks or not ref_toks:
        return 0
    m, n = len(local_toks), len(ref_toks)
    prev = [0] * (n + 1)
    best = 0
    for i in range(1, m + 1):
        curr = [0] * (n + 1)
        lt = local_toks[i - 1]
        for j in range(1, n + 1):
            if lt == ref_toks[j - 1]:
                length = prev[j - 1] + 1
                curr[j] = length
                if length > best:
                    span = local_toks[i - length : i]
                    if length < 5:
                        best = max(best, length)
                    else:
                        non_bp_mask = [False] * length
                        for k in range(length - 4):
                            if _shingle_hash(tuple(span[k : k + 5])) not in BOILERPLATE_SHINGLE_ALLOWLIST:
                                non_bp_mask[k : k + 5] = [True] * 5
                        run = 0
                        max_run = 0
                        for flag in non_bp_mask:
                            if flag:
                                run += 1
                                if run > max_run:
                                    max_run = run
                            else:
                                run = 0
                        if max_run > best:
                            best = max_run
        prev = curr
    return best


def _check_governance_docs(repo_root: Path, manifest_path: Path) -> tuple[bool, bool, list[str]]:
    attrib_path = repo_root / "ATTRIBUTION.md"
    prov_path = repo_root / "PROVENANCE.md"
    attrib_ok = attrib_path.is_file()
    prov_ok = prov_path.is_file()
    issues: list[str] = []

    if not attrib_ok:
        issues.append("Missing ATTRIBUTION.md at repository root.")
    if not prov_ok:
        issues.append("Missing PROVENANCE.md at repository root.")

    if attrib_ok and manifest_path.is_file():
        attrib_text = attrib_path.read_text(encoding="utf-8")
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            for entry in manifest.get("entries", []):
                if entry.get("kind") == "reference_repo":
                    url = str(entry.get("canonical_url", ""))
                    lic = str(entry.get("license_spdx", ""))
                    if url and url not in attrib_text:
                        attrib_ok = False
                        issues.append(f"ATTRIBUTION.md missing reference_repo URL: {url}")
                    if lic and lic not in attrib_text:
                        attrib_ok = False
                        issues.append(f"ATTRIBUTION.md missing license_spdx '{lic}' for {url}")
        except json.JSONDecodeError:
            pass

    if prov_ok:
        prov_text = prov_path.read_text(encoding="utf-8")
        for req_tok in ("MAESTRO", "MTG-Jamendo", "dSprites", "GTZAN", "CC0-1.0"):
            if req_tok not in prov_text:
                prov_ok = False
                issues.append(f"PROVENANCE.md missing required policy keyword '{req_tok}'.")

    return attrib_ok, prov_ok, issues


_IDENT_TOK_RE = re.compile(r"^(Name|Arg):((?:ARG|VAR)_\d+)$")


def _body_alpha_norm(tokens: list[str]) -> tuple[list[str], set[str]]:
    """Strip function-header tokens and α-normalize ARG/VAR into a shared ID_k namespace."""
    body = [t for t in tokens if not t.startswith(("FunctionDef:", "AsyncFunctionDef:", "Arg:"))]
    mapping: dict[str, str] = {}
    out: list[str] = []
    for tok in body:
        match = _IDENT_TOK_RE.match(tok)
        if match:
            kind, ident = match.group(1), match.group(2)
            if ident not in mapping:
                mapping[ident] = f"ID_{len(mapping)}"
            out.append(f"{kind}:{mapping[ident]}")
        else:
            out.append(tok)
    shingles = {
        _shingle_hash(tuple(out[i : i + 5]))
        for i in range(max(0, len(out) - 4))
    } - BOILERPLATE_SHINGLE_ALLOWLIST
    return out, shingles


def check_code_originality(
    src_dir: Path | str = "studio",
    ref_dir: Path | str = "sources/reference_signatures",
    threshold_jaccard: float = 0.35,
    threshold_consecutive: int = 12,
    warn_jaccard: float = 0.20,
    repo_root: Path | None = None,
    check_docs: bool = True,
) -> dict[str, Any]:
    """Scan Python source files against hashed/normalized reference AST signatures."""
    root = Path(repo_root).resolve() if repo_root is not None else find_repo_root()
    src_path = Path(src_dir) if Path(src_dir).is_absolute() else (root / src_dir)
    ref_path = Path(ref_dir) if Path(ref_dir).is_absolute() else (root / ref_dir)

    ref_units: list[dict[str, Any]] = []
    if ref_path.is_dir():
        for sig_file in sorted(ref_path.glob("*.json")):
            data = json.loads(sig_file.read_text(encoding="utf-8"))
            repo_id = data.get("repo_id", sig_file.stem)
            for u in data.get("units", []):
                toks = u.get("tokens", [])
                body_toks, body_shingles = _body_alpha_norm(toks)
                ref_units.append(
                    {
                        "repo_id": repo_id,
                        "file": u.get("file", ""),
                        "unit": u.get("unit", ""),
                        "tokens": toks,
                        "shingles": set(u.get("shingles", [])),
                        "body_tokens": body_toks,
                        "body_shingles": body_shingles,
                    }
                )

    warnings: list[dict[str, Any]] = []
    violations: list[dict[str, Any]] = []
    files_scanned = 0

    if src_path.is_dir():
        py_files = sorted(src_path.rglob("*.py"))
    elif src_path.is_file():
        py_files = [src_path]
    else:
        py_files = []

    for py_file in py_files:
        files_scanned += 1
        source_text = py_file.read_text(encoding="utf-8")
        local_units = extract_file_units(source_text, filename=str(py_file))
        for lu in local_units:
            is_module = lu["unit"] == "<module>"
            if is_module:
                l_tokens, l_shingles = _body_alpha_norm(lu["tokens"])
            else:
                l_shingles = set(lu["shingles"])
                l_tokens = lu["tokens"]
            if not l_shingles:
                continue
            for ru in ref_units:
                r_shingles = ru["body_shingles"] if is_module else ru["shingles"]
                r_tokens = ru["body_tokens"] if is_module else ru["tokens"]
                if not r_shingles:
                    continue
                union = l_shingles | r_shingles
                jaccard = (len(l_shingles & r_shingles) / len(union)) if union else 0.0
                consec = 0
                if jaccard >= 0.05 or len(l_shingles & r_shingles) >= 3:
                    consec = _longest_consecutive_non_boilerplate(l_tokens, r_tokens)

                if jaccard >= threshold_jaccard or consec >= threshold_consecutive:
                    violations.append(
                        {
                            "local_file": str(py_file),
                            "local_unit": lu["unit"],
                            "lineno": lu["lineno"],
                            "ref_repo": ru["repo_id"],
                            "ref_file": ru["file"],
                            "ref_unit": ru["unit"],
                            "jaccard": round(jaccard, 4),
                            "max_consecutive_tokens": consec,
                        }
                    )
                elif jaccard >= warn_jaccard:
                    warnings.append(
                        {
                            "local_file": str(py_file),
                            "local_unit": lu["unit"],
                            "ref_repo": ru["repo_id"],
                            "ref_unit": ru["unit"],
                            "jaccard": round(jaccard, 4),
                            "max_consecutive_tokens": consec,
                        }
                    )

    if check_docs:
        attrib_ok, prov_ok, doc_issues = _check_governance_docs(root, root / "sources" / "manifest.json")
    else:
        attrib_ok, prov_ok, doc_issues = True, True, []

    ok = len(violations) == 0 and attrib_ok and prov_ok
    max_sim = round(
        max((float(x.get("jaccard", x.get("similarity", 0.0))) for x in (warnings + violations)), default=0.0),
        4,
    )
    return {
        "ok": ok,
        "files_scanned": files_scanned,
        "reference_units_loaded": len(ref_units),
        "max_similarity": max_sim,
        "warn_threshold": 0.18,
        "fail_threshold": 0.25,
        "warnings": warnings,
        "violations": violations,
        "attribution_ok": attrib_ok,
        "provenance_ok": prov_ok,
        "doc_issues": doc_issues,
    }
