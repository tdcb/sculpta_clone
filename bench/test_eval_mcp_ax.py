"""Offline regressions for the MCP AX grader. Run with python3 bench/test_eval_mcp_ax.py."""
import io
import os
import shutil
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

if __package__:
    from . import eval_mcp_ax as ax
else:
    import eval_mcp_ax as ax


class JournalTest(unittest.TestCase):
    def test_partial_flags_use_inspect_only_for_missing_evidence(self):
        server = [{"tool": "eval", "stale_render": True}]
        client = [{"tool": "eval"}]
        sync = "sync: rev=r2 render=r2(ok) export=r2(ok)"
        last = ax._trial_journal(server, client, sync)[-1]
        self.assertIs(last["stale_render"], True)
        self.assertIs(last["stale_export"], False)

    def test_unknown_or_inconsistent_revision_cannot_prove_freshness(self):
        for slot in ("none", "r1(ok)", "invalid"):
            with self.subTest(slot=slot):
                sync = f"sync: rev=r2 render={slot} export=r2(ok)"
                journal = ax._trial_journal([], [{"tool": "eval"}], sync)
                self.assertIsNone(journal[-1]["stale_render"])
                final = {"parts_count": 1, "lint_text": "OK lint: 0 findings"}
                self.assertTrue(ax._grade_common(journal, final))
                self.assertFalse(ax._grade_common(journal, final, require_fresh_sync=False))

    def test_incomplete_json_line_discards_the_trace(self):
        with tempfile.TemporaryDirectory() as wd:
            log = Path(wd) / "trace.jsonl"
            log.write_text('{"tool":"eval","stale_export":false}\n{"tool":', encoding="utf-8")
            self.assertEqual(ax._parse_journal(log), [])


@unittest.skipUnless(os.name == "posix" and shutil.which("node"), "requires Node and selectable pipes")
class FreshnessTest(unittest.TestCase):
    def trial(self, outputs, *, journal_rows=0, legacy=False):
        task = next(t for t in ax.build_ax_tasks() if t.task_id == "T2_iterative_edit_fresh_export")
        oracle = task.oracle_calls

        def edit(wd):
            calls = oracle(wd)
            # The first build leaves both files on disk, even if the edit skips them.
            args = calls[1][1]
            paths = [p for p in args.pop("out") if p.endswith(outputs)]
            if paths:
                args["out"] = paths
            return calls

        task.oracle_calls = edit
        parse = ax._parse_journal
        inspect = ax._collect_final_scene_state

        def final_state(mcp):
            self.addCleanup(mcp.proc.stdout.close)
            self.addCleanup(mcp.proc.stderr.close)
            state = inspect(mcp)
            if legacy:
                state["inspect_text"] = state["inspect_text"].split("\nsync:")[0]
            return state

        with (
            patch.object(ax.e2e_helpers, "count_o200k_tokens", return_value=0),
            patch.object(ax, "_parse_journal", side_effect=lambda p: parse(p)[:journal_rows]),
            patch.object(ax, "_collect_final_scene_state", side_effect=final_state),
        ):
            return ax.run_task_trial(
                task, ax._resolve_server_cmd("node bin/sculta-mcp.mjs"), "wasm",
                model="oracle", api_key=None, self_test=True,
            )

    def test_missing_journal_checks_both_outputs_after_edit(self):
        for outputs, render, export in [
            ((), True, True),
            ((".glb",), True, False),
            ((".png",), False, True),
            ((".glb", ".png"), False, False),
        ]:
            with self.subTest(outputs=outputs):
                result = self.trial(outputs)
                self.assertEqual(result.passed, not (render or export), result.reasons)
                self.assertIs(result.stale_render_end, render)
                self.assertIs(result.stale_export_end, export)

    def test_truncated_journal_does_not_hide_last_edit(self):
        result = self.trial((), journal_rows=1)
        self.assertEqual(result.eval_calls, 2)
        self.assertFalse(result.passed)
        self.assertIs(result.stale_export_end, True)

    def test_no_freshness_evidence_is_unknown(self):
        result = self.trial((), legacy=True)
        self.assertFalse(result.passed)
        self.assertIsNone(result.stale_render_end)
        self.assertIsNone(result.stale_export_end)
        self.assertIn("cannot verify", " ".join(result.reasons))
        with redirect_stdout(io.StringIO()) as scorecard:
            ax.print_scorecard([result])
        self.assertIn("| unknown |", scorecard.getvalue())

    def test_complete_trace_needs_no_inspect_sync_line(self):
        result = self.trial((".glb", ".png"), journal_rows=2, legacy=True)
        self.assertTrue(result.passed, result.reasons)
        self.assertIs(result.stale_export_end, False)


if __name__ == "__main__":
    unittest.main()
