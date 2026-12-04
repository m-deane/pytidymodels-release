# Workflow Guidelines

## Core Principles

- Never use mock data, results or workarounds
- Implement tests after every checkpoint and verify all tests pass
- Update progress in `.claude_plans/` directory only
- Write all tests to `tests/` folder
- Keep root directory clean - sort files into appropriate locations
- Use the `py-tidymodels2` virtual environment

## Naming Conventions (Python)

- Variables/functions: `snake_case`
- Classes: `PascalCase`
- Constants: `SCREAMING_SNAKE_CASE`
- Private: `_leading_underscore`

_See root `CLAUDE.md` for file boundaries, testing protocol, and architecture._
