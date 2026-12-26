# llm-router-oop

A pure-Python simulation of a production LLM provider router and token budget tracker, built to practice core OOP design, exception handling, unit testing, and Git/GitHub CI workflows.

## Project Structure

```text
llm-router-oop/
├── llm_router/
│   ├── __init__.py
│   ├── exceptions.py   # Custom exception hierarchy
│   ├── models.py       # Immutable request/response dataclasses
│   ├── providers.py    # ABC, encapsulation, mixins, and duck-typed mock
│   ├── tracker.py      # Context-managed budget and spend tracker
│   └── router.py       # Composition-based router with fallback logic
├── tests/
│   └── test_router.py  # Automated unittest suite (10 tests)
├── .github/workflows/
│   └── ci.yml          # GitHub Actions CI pipeline
└── main.py             # End-to-end demo entrypoint
