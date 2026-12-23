"""Preflight for archived validation scripts whose reference files left Git in 354cb16."""
from pathlib import Path

HISTORICAL_COMMIT = "354cb16~1"
SUMMARY_PATH = Path(__file__).with_name("historical_phase_summary.json")


class HistoricalInputMissingError(FileNotFoundError):
    def __init__(self, script, missing, commit):
        self.script = script
        self.missing = missing
        self.commit = commit
        self.commands = [
            f"git show {commit}:validation/{path.name} > validation/{path.name}"
            for path in missing
        ]
        super().__init__("\n".join([
            f"{script} requires missing historical inputs",
            *(f"  {path}" for path in missing),
            f"Source commit {commit} (removed in 354cb16). Restore from the repository root with",
            *(f"  {cmd}" for cmd in self.commands),
            "Do NOT regenerate baselines with the current codebase and compare them "
            "against historical regression or performance targets.",
            f"See validation/{SUMMARY_PATH.name} for compact historical metrics.",
        ]))


def require_historical_inputs(script_name: str, files, *, commit: str = HISTORICAL_COMMIT) -> None:
    """Check all required paths before a coordinator starts any work."""
    missing = [p for p in map(Path, files) if not p.is_file()]
    if missing:
        raise HistoricalInputMissingError(script_name, missing, commit)
