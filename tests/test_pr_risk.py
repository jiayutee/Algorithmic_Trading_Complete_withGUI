"""Tests for scripts/pr_risk.py: the path rules that decide who may merge a PR."""
import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "pr_risk", Path(__file__).resolve().parents[1] / "scripts" / "pr_risk.py")
pr_risk = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pr_risk)


def test_docs_tests_ui_are_low():
    assert pr_risk.classify(["docs/team/BOARD.md", "tests/test_x.py", "dash_app/layout.py", "ui/main_window.py"])["tier"] == "LOW"


def test_core_code_is_medium():
    assert pr_risk.classify(["docs/a.md", "core/data_loader.py"])["tier"] == "MEDIUM"


def test_agent_and_rule_files_are_medium():
    for p in [".claude/agents/reviewer.md", "CLAUDE.md", "AGENTS.md", ".github/workflows/ci.yml", "scripts/pr_risk.py"]:
        assert pr_risk.tier_for_path(p) == "MEDIUM", p


def test_money_and_research_paths_are_high():
    for p in ["brokers/simulatedbroker.py", "core/execution/risk.py", "core/trading_status.py",
              "docs/PHASE_10_0_PREREGISTRATION.md", "training_ground/results/x.json", "requirements.txt"]:
        assert pr_risk.tier_for_path(p) == "HIGH", p


def test_highest_tier_wins():
    assert pr_risk.classify(["docs/a.md", "core/x.py", "brokers/y.py"])["tier"] == "HIGH"


def test_live_setting_in_diff_makes_low_file_high():
    patch = "@@ -1 +1 @@\n-x = 1\n+os.environ['LIVE_TRADING_ENABLED'] = 'true'\n"
    r = pr_risk.classify(["tests/test_x.py"], {"tests/test_x.py": patch})
    assert r["tier"] == "HIGH" and r["reasons"]


def test_context_lines_do_not_count():
    patch = "@@ -1 +1 @@\n LIVE_DRY_RUN stays on\n+print('hi')\n"
    assert pr_risk.classify(["tests/test_x.py"], {"tests/test_x.py": patch})["tier"] == "LOW"


def test_empty_change_is_not_low():
    assert pr_risk.classify([])["tier"] == "MEDIUM"


def test_main_exit_code(monkeypatch, capsys):
    import io
    monkeypatch.setattr("sys.stdin", io.StringIO("docs/a.md\nbrokers/b.py\n"))
    assert pr_risk.main([]) == 2
    assert '"HIGH"' in capsys.readouterr().out
