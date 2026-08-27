---
applyTo: "**/*.py"
---

# Python conventions — RegRex

## Naming

- `snake_case` for functions, methods, variables, module names
- `PascalCase` for classes
- `UPPER_SNAKE_CASE` for module-level constants
- Private helpers: single leading underscore (`_helper_fn`)
- Test classes: `TestFeatureName`, test functions: `test_specific_behavior`

## Type hints

- Required on all public function signatures (parameters and return type)
- Required on non-trivial internal logic where types are not obvious
- Use `torch.Tensor` (not `Tensor`) for tensor types
- Use `tuple[int, ...]` not `Tuple[int, ...]` (Python 3.12+)
- Use `X | None` not `Optional[X]` (Python 3.12+)
- Avoid `Any` — prefer specific types or `object`

## Docstrings

- Use concise Google-style docstrings.
- Document tensor shapes in Args with dimension semantics (B, L, C)
- Keep descriptions to one sentence when possible
- Args/Returns only when non-obvious from type hints
- Comments explain *why*, not *what*

## Test patterns

- Keep tests short and test behavior, not implementation
- Use synthetic data; unit tests must not depend on external files
- Use `torch.testing.assert_close()` for floating-point tensor comparisons
- Prefer real behavior to mocks
- Mark expensive tests: `@pytest.mark.slow`
- Mark tests needing external resources: `@pytest.mark.integration`

## Ruff rules enforced (not auto-fixable ones to watch for)

- **B006**: Mutable default arguments — use `None` + assignment in body
- **B007**: Unused loop variable — prefix with `_`
- **UP**: Use modern Python syntax (3.10+ patterns, `|` union types, etc.)
- **C4**: Unnecessary list/dict comprehension wrapping (use generator directly)
- **I001**: Import sorting — stdlib, third-party, first-party (`regrex`)
