import ast
import re
import tokenize
import io
import sys
import time
import traceback
from flask import Flask, render_template, request, jsonify
from collections import defaultdict

app = Flask(__name__)

# ─────────────────────────────────────────────
# ANALYSIS ENGINE
# ─────────────────────────────────────────────

class CodeAnalyzer(ast.NodeVisitor):
    def __init__(self):
        self.issues = []
        self.functions = []
        self.classes = []
        self.imports = []
        self.variables = set()
        self.long_functions = []
        self.complex_functions = []
        self.unused_imports = []
        self.duplicate_code_blocks = []

    def visit_FunctionDef(self, node):
        func_info = {
            "name": node.name,
            "line": node.lineno,
            "args": [a.arg for a in node.args.args],
            "lines": node.end_lineno - node.lineno + 1 if hasattr(node, 'end_lineno') else 0,
            "complexity": self._cyclomatic_complexity(node),
            "has_docstring": ast.get_docstring(node) is not None,
        }
        self.functions.append(func_info)

        if func_info["lines"] > 30:
            self.long_functions.append(func_info)
            self.issues.append({
                "type": "warning",
                "category": "Maintainability",
                "line": node.lineno,
                "message": f"Function `{node.name}` is {func_info['lines']} lines long (>30). Consider refactoring.",
            })

        if func_info["complexity"] > 10:
            self.complex_functions.append(func_info)
            self.issues.append({
                "type": "error",
                "category": "Complexity",
                "line": node.lineno,
                "message": f"Function `{node.name}` has cyclomatic complexity {func_info['complexity']} (>10). Simplify control flow.",
            })
        elif func_info["complexity"] > 5:
            self.issues.append({
                "type": "warning",
                "category": "Complexity",
                "line": node.lineno,
                "message": f"Function `{node.name}` has moderate complexity {func_info['complexity']}. Consider simplifying.",
            })

        if not func_info["has_docstring"]:
            self.issues.append({
                "type": "info",
                "category": "Documentation",
                "line": node.lineno,
                "message": f"Function `{node.name}` is missing a docstring.",
            })

        self.generic_visit(node)

    def visit_AsyncFunctionDef(self, node):
        self.visit_FunctionDef(node)

    def visit_ClassDef(self, node):
        class_info = {
            "name": node.name,
            "line": node.lineno,
            "has_docstring": ast.get_docstring(node) is not None,
            "methods": [],
        }
        for item in node.body:
            if isinstance(item, ast.FunctionDef):
                class_info["methods"].append(item.name)
        self.classes.append(class_info)

        if not class_info["has_docstring"]:
            self.issues.append({
                "type": "info",
                "category": "Documentation",
                "line": node.lineno,
                "message": f"Class `{node.name}` is missing a docstring.",
            })
        self.generic_visit(node)

    def visit_Import(self, node):
        for alias in node.names:
            self.imports.append({"module": alias.name, "alias": alias.asname, "line": node.lineno})

    def visit_ImportFrom(self, node):
        for alias in node.names:
            self.imports.append({
                "module": f"{node.module}.{alias.name}",
                "alias": alias.asname,
                "line": node.lineno
            })

    def _cyclomatic_complexity(self, node):
        complexity = 1
        for child in ast.walk(node):
            if isinstance(child, (ast.If, ast.For, ast.While, ast.ExceptHandler,
                                   ast.With, ast.Assert, ast.comprehension)):
                complexity += 1
            elif isinstance(child, ast.BoolOp):
                complexity += len(child.values) - 1
        return complexity


def check_style_issues(source: str):
    issues = []
    lines = source.split('\n')

    for i, line in enumerate(lines, 1):
        stripped = line.rstrip('\n')

        # Long lines
        if len(stripped) > 120:
            issues.append({
                "type": "warning",
                "category": "Style",
                "line": i,
                "message": f"Line {i} is {len(stripped)} characters long (>120). Consider wrapping.",
            })

        # Trailing whitespace
        if stripped != stripped.rstrip():
            issues.append({
                "type": "info",
                "category": "Style",
                "line": i,
                "message": f"Line {i} has trailing whitespace.",
            })

        # Magic numbers
        magic = re.findall(r'\b(?<!\.)(?<!def )(?<!class )(\d{2,})\b', stripped)
        if magic and not stripped.strip().startswith('#'):
            for m in magic:
                if int(m) not in (10, 16, 32, 64, 100, 128, 256, 512, 1000, 1024):
                    issues.append({
                        "type": "info",
                        "category": "Code Quality",
                        "line": i,
                        "message": f"Magic number `{m}` found. Consider using a named constant.",
                    })
                    break

        # TODO / FIXME
        if re.search(r'\b(TODO|FIXME|HACK|XXX)\b', stripped, re.IGNORECASE):
            match = re.search(r'\b(TODO|FIXME|HACK|XXX)\b.*', stripped, re.IGNORECASE)
            issues.append({
                "type": "info",
                "category": "Technical Debt",
                "line": i,
                "message": f"Found technical debt marker: {match.group(0).strip()[:80]}",
            })

        # bare except
        if re.search(r'\bexcept\s*:', stripped):
            issues.append({
                "type": "error",
                "category": "Error Handling",
                "line": i,
                "message": "Bare `except:` clause catches all exceptions including SystemExit. Use specific exception types.",
            })

        # print statement (debug leftovers)
        if re.match(r'\s*print\(', stripped) and not stripped.strip().startswith('#'):
            issues.append({
                "type": "info",
                "category": "Code Quality",
                "line": i,
                "message": f"Line {i}: `print()` detected — consider using logging module in production code.",
            })

    return issues


def detect_duplicate_blocks(source: str):
    issues = []
    lines = source.split('\n')
    block_size = 5
    blocks = {}

    for i in range(len(lines) - block_size + 1):
        block = tuple(l.strip() for l in lines[i:i + block_size] if l.strip())
        if len(block) < block_size:
            continue
        key = '\n'.join(block)
        if key in blocks:
            issues.append({
                "type": "warning",
                "category": "Duplication",
                "line": i + 1,
                "message": f"Possible code duplication detected near line {i+1} (similar to line {blocks[key]+1}). Consider extracting to a function.",
            })
        else:
            blocks[key] = i

    return issues


def compute_metrics(source: str, tree, analyzer: CodeAnalyzer):
    lines = source.split('\n')
    code_lines = [l for l in lines if l.strip() and not l.strip().startswith('#')]
    comment_lines = [l for l in lines if l.strip().startswith('#')]

    total_complexity = sum(f["complexity"] for f in analyzer.functions) or 0
    avg_complexity = round(total_complexity / len(analyzer.functions), 2) if analyzer.functions else 0

    maintainability = max(0, 100
        - len(analyzer.long_functions) * 5
        - len(analyzer.complex_functions) * 8
        - len([i for i in analyzer.issues if i["type"] == "error"]) * 3
        - len([i for i in analyzer.issues if i["type"] == "warning"]) * 1
    )

    return {
        "total_lines": len(lines),
        "code_lines": len(code_lines),
        "comment_lines": len(comment_lines),
        "blank_lines": len([l for l in lines if not l.strip()]),
        "functions": len(analyzer.functions),
        "classes": len(analyzer.classes),
        "imports": len(analyzer.imports),
        "avg_complexity": avg_complexity,
        "maintainability_index": min(100, maintainability),
        "issues_total": len(analyzer.issues),
        "issues_error": len([i for i in analyzer.issues if i["type"] == "error"]),
        "issues_warning": len([i for i in analyzer.issues if i["type"] == "warning"]),
        "issues_info": len([i for i in analyzer.issues if i["type"] == "info"]),
    }


def generate_refactoring_suggestions(analyzer: CodeAnalyzer, metrics: dict):
    suggestions = []

    if analyzer.long_functions:
        names = ', '.join(f"`{f['name']}`" for f in analyzer.long_functions[:3])
        suggestions.append({
            "priority": "High",
            "title": "Break Down Long Functions",
            "description": f"Functions {names} exceed 30 lines. Extract logical sub-tasks into smaller, single-responsibility functions.",
            "pattern": "Extract Method",
        })

    if analyzer.complex_functions:
        names = ', '.join(f"`{f['name']}`" for f in analyzer.complex_functions[:3])
        suggestions.append({
            "priority": "High",
            "title": "Reduce Cyclomatic Complexity",
            "description": f"Functions {names} have high complexity. Replace nested conditionals with guard clauses, polymorphism, or strategy pattern.",
            "pattern": "Simplify Conditionals",
        })

    no_doc = [f for f in analyzer.functions if not f["has_docstring"]]
    if no_doc:
        suggestions.append({
            "priority": "Medium",
            "title": "Add Docstrings",
            "description": f"{len(no_doc)} function(s) lack docstrings. Add PEP 257-compliant documentation for maintainability.",
            "pattern": "Documentation",
        })

    if metrics["comment_lines"] / max(metrics["code_lines"], 1) < 0.05:
        suggestions.append({
            "priority": "Low",
            "title": "Improve Code Comments",
            "description": "Comment density is below 5%. Add inline comments for complex logic sections.",
            "pattern": "Documentation",
        })

    undoc_classes = [c for c in analyzer.classes if not c["has_docstring"]]
    if undoc_classes:
        suggestions.append({
            "priority": "Medium",
            "title": "Document Classes",
            "description": f"{len(undoc_classes)} class(es) lack docstrings. Add class-level documentation.",
            "pattern": "Documentation",
        })

    return suggestions


# ─────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/analyze', methods=['POST'])
def analyze():
    data = request.get_json()
    source = data.get('code', '').strip()

    if not source:
        return jsonify({"error": "No code provided."}), 400

    start = time.time()

    try:
        tree = ast.parse(source)
    except SyntaxError as e:
        return jsonify({
            "error": f"Syntax Error at line {e.lineno}: {e.msg}",
            "line": e.lineno,
        }), 422

    analyzer = CodeAnalyzer()
    analyzer.visit(tree)

    style_issues = check_style_issues(source)
    dup_issues = detect_duplicate_blocks(source)
    analyzer.issues.extend(style_issues)
    analyzer.issues.extend(dup_issues)

    # Sort by line
    analyzer.issues.sort(key=lambda x: x.get("line", 0))

    metrics = compute_metrics(source, tree, analyzer)
    suggestions = generate_refactoring_suggestions(analyzer, metrics)

    elapsed = round((time.time() - start) * 1000, 2)

    return jsonify({
        "metrics": metrics,
        "issues": analyzer.issues,
        "functions": analyzer.functions,
        "classes": analyzer.classes,
        "imports": analyzer.imports,
        "suggestions": suggestions,
        "elapsed_ms": elapsed,
    })


@app.route('/refactor', methods=['POST'])
def refactor():
    """Auto-apply safe refactoring transformations."""
    data = request.get_json()
    source = data.get('code', '').strip()

    if not source:
        return jsonify({"error": "No code provided."}), 400

    refactored = source
    changes = []

    # Remove trailing whitespace
    new_lines = []
    for line in refactored.split('\n'):
        stripped = line.rstrip()
        if stripped != line:
            changes.append("Removed trailing whitespace")
        new_lines.append(stripped)
    refactored = '\n'.join(new_lines)

    # Ensure file ends with newline
    if not refactored.endswith('\n'):
        refactored += '\n'
        changes.append("Added trailing newline")

    # Replace bare except with except Exception
    new_refactored = re.sub(r'\bexcept\s*:', 'except Exception:', refactored)
    if new_refactored != refactored:
        changes.append("Replaced bare `except:` with `except Exception:`")
        refactored = new_refactored

    # Normalize multiple blank lines to max 2
    new_refactored = re.sub(r'\n{4,}', '\n\n\n', refactored)
    if new_refactored != refactored:
        changes.append("Normalized excessive blank lines (max 2)")
        refactored = new_refactored

    return jsonify({
        "refactored_code": refactored,
        "changes": list(set(changes)),
        "change_count": len(set(changes)),
    })


if __name__ == '__main__':
    app.run(debug=True, port=5003)