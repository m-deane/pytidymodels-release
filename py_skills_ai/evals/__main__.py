"""Run the committed cases. Exit 0 only when none failed."""

from py_skills_ai import run_evals


def main() -> int:
    report = run_evals()
    print(f"{report['passed']} passed, {report['failed']} failed")
    return 0 if report["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
