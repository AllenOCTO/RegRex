---
name: tutorial-docs
description: Write, repair, or review RegRex tutorials and worked documentation examples, including their execution and rendered outputs. Use for teaching workflows, not routine docstring or spelling edits.
---

# Tutorial Documentation

Make one biological or modeling workflow easy to try and understand.

1. Identify the reader and the question using the relevant
   [user profile](../code-review/personas.md). Inspect the nearest existing example
   and current API; do not present proposed APIs as working code.
2. Follow [editing-docs.md](../../../docs/contributing/editing-docs.md) for writing,
   inputs, execution, and preview requirements. Edit percent-format tutorial sources
   and their manifest entries; generated notebooks are artifacts.
3. Show a small runnable example and visible result early. Where useful, offer one
   parameter or selection to change, explain the resulting difference, and preserve
   a readable static version. Link supporting theory and advanced options.
4. Validate using the existing `scripts/tutorial_docs.py` workflow. Execute affected
   examples within available resources, inspect rendered figures and links, and
   distinguish source-only validation from executed results. For review-only tasks,
   report needed repairs without changing files. Publishing and remote compute need
   authorization; the skill itself grants neither.
5. Report the outcome, validation, and any execution limits briefly, linking the
   rendered page or artifact when available.
