"""Check that the scripts in this folder are complete, unchanged and valid Python.

    python -I -B test_release_sources.py

Standard library only (Python 3.12). The script reads the fixed list of source files below, compares their collective
SHA-256 digest with EXPECTED and parses each file without importing it. There is no network access, no external data
and no output file. Success establishes integrity and syntax, nothing about the results.

README.md describes the folder, run_checks.py runs the other checks that need no data, and TABLES_AND_FIGURES.md
connects tables and figures to scripts.
"""
import ast
import hashlib
import stat
import sys
from pathlib import Path


# Hash lines are the lowercase byte digest, two spaces, POSIX path and LF.
# The fixed set intentionally excludes this file to avoid a circular digest.
EXPECTED = "9607dcbde1a9517a99c6c8cf8ea1579d5f2ad0304637cd405ae8dc90876a5222"
SOURCES = (
    "ours/add_arm_configs.py",
    "ours/as09_asof_map.py",
    "ours/cokt_network.py",
    "ours/int_times.py",
    "ours/kt12_generic.py",
    "ours/kt12b_generic.py",
    "ours/kt13b_leak_check_kt14.py",
    "ours/kt14_pairs2.py",
    "ours/kt15_infgram.py",
    "ours/kt17_backoff.py",
    "ours/kt17_cokt.py",
    "ours/kt17_more.py",
    "ours/kt17_plugin.py",
    "ours/kt17_tune.py",
    "ours/kt1_gbdt.py",
    "ours/kt25_bestlrplus.py",
    "ours/kt26_significance.py",
    "ours/kt7_semantic.py",
    "ours/kt8_rich.py",
    "ours/kt9_rich2.py",
    "ours/make_gt.py",
    "ours/prepare_junyi.py",
    "ours/prepare_xes.py",
    "ours/score_after_cut.py",
    "p5/audit/adapters/add_alias.py",
    "p5/audit/adapters/exercise_adapters.py",
    "p5/audit/adapters/model_commands.py",
    "p5/audit/adapters/prepare_runtime.py",
    "p5/audit/aggregate/test_aggregate.py",
    "p5/audit/between/pair_partition.py",
    "p5/audit/between/verify_pair_table.py",
    "p5/audit/catalog/catalogue.py",
    "p5/audit/catalog/catalogue_score.py",
    "p5/audit/catalog/check_catalogue.py",
    "p5/audit/challenger/compare_challengers.py",
    "p5/audit/compact/quantile_bounds.py",
    "p5/audit/crossrow/crossrow_audit.py",
    "p5/audit/ednet/ednet_bounds.py",
    "p5/audit/example/check_example.py",
    "p5/audit/example/paired.py",
    "p5/audit/example/rebuild.py",
    "p5/audit/keys/panel_keys.py",
    "p5/audit/keys/verify_scored_keys.py",
    "p5/audit/length/length_audit.py",
    "p5/audit/logistic/column_check.py",
    "p5/audit/logistic/paired_gain.py",
    "p5/audit/logistic/rank_shift.py",
    "p5/audit/matchcat/matched_catalogue.py",
    "p5/audit/matchcat/paired_catalogue.py",
    "p5/audit/mc/check_rows.py",
    "p5/audit/mc/mc_audit.py",
    "p5/audit/mc/paired_draws.py",
    "p5/audit/panels/panels_audit.py",
    "p5/audit/pipelines/pipelines_audit.py",
    "p5/audit/rankunit/check_pair_support.py",
    "p5/audit/rankunit/check_rank_table.py",
    "p5/audit/rankunit/rank_units.py",
    "p5/audit/reference/paired_reference.py",
    "p5/audit/reference/reference_panel.py",
    "p5/audit/retrieval/audit_index.py",
    "p5/audit/retrieval/history_windows.py",
    "p5/audit/retrieval/peer_replay.py",
    "p5/audit/route/prepare_route.py",
    "p5/audit/route/score_route.py",
    "p5/audit/route/train_route.py",
    "p5/audit/rules/check_rules.py",
    "p5/audit/strata/horizon_holm.py",
    "p5/audit/support/concordance_sign.py",
    "p5/audit/support/support_audit.py",
    "p5/audit/sv/sv_reconcile.py",
    "p5/audit/ties/tied_history.py",
    "p5/audit/tworow/retrieval_boundary.py",
    "p5/c0_all.py",
    "p5/c0_check.py",
    "p5/claims_5c.py",
    "p5/dispatch_top2.py",
    "p5/explain/p5_explain_data.py",
    "p5/explain/p5_explain_extract.py",
    "p5/firstkc/aggregate.py",
    "p5/firstkc/audit.py",
    "p5/firstkc/check_v2.py",
    "p5/firstkc/detail.py",
    "p5/firstkc/fit.py",
    "p5/firstkc/inputs.py",
    "p5/firstkc/protocol.py",
    "p5/firstkc/render.py",
    "p5/firstkc/row_source.py",
    "p5/firstkc/scope.py",
    "p5/firstkc/score.py",
    "p5/firstkc/validate.py",
    "p5/kt14p5_var.py",
    "p5/kt17_backoff_tune.py",
    "p5/kt17_cokt_tune.py",
    "p5/kt17_iekt.py",
    "p5/kt17_iekt_tune.py",
    "p5/kt17_more_tune.py",
    "p5/kt18p5_finer.py",
    "p5/kt25x_factorial.py",
    "p5/m11/bind.py",
    "p5/m11/layout.py",
    "p5/m11/m11_gen.py",
    "p5/m11/render.py",
    "p5/m11/supp_extra.py",
    "p5/p5_compare.py",
    "p5/p5_ext.py",
    "p5/rt_table.py",
    "p5/s9/dbe_kt22_check.py",
    "p5/s9/dbe_kt22_idsplit.py",
    "p5/s9/dbe_kt22_preprocess.py",
    "p5/s9/dbe_kt22_schema_check.py",
    "p5/s9/dbe_opponents.py",
    "p5/s9/s9_cpu_launch.py",
    "p5/s9/s9_extra.py",
    "p5/s9/s9_launch.py",
    "p5/s9/s9_ledger.py",
    "p5/s9/s9_trace.py",
    "p5/s9/test_s9_extra.py",
    "p5/select_tune.py",
    "p5/sh117_trace.py",
    "p5/strict_gen.py",
    "p5/test_kt25x.py",
    "p5/test_p5_compare.py",
    "p5/test_select_tune.py",
    "p5/tests_5c/test_claims_5c.py",
    "p5/tests_a5/ext/test_p5_ext.py",
    "p5/tests_a5/make_syn_a5.py",
    "p5/tests_a5/run_capture.py",
    "p5/tests_a5/test_c0_all.py",
    "p5/tests_a5/test_dispatch_top2.py",
    "p5/tests_a5/test_kt14p5_var.py",
    "paper5/make_p5_figs.py",
    "paper5/make_p5_peropp.py",
    "run_checks.py",
)


def checked_bytes(root, name):
    path = root
    for component in name.split("/"):
        path = path / component
        mode = path.lstat()
        if stat.S_ISLNK(mode.st_mode) or getattr(mode, "st_file_attributes", 0) & 0x400:
            raise SystemExit(f"Linked path refused for {name}")
    if not stat.S_ISREG(mode.st_mode) or mode.st_nlink != 1:
        raise SystemExit(f"Expected a single regular source file for {name}")
    return path.read_bytes()


def main():
    if len(sys.argv) != 1:
        raise SystemExit("This source check takes no arguments")
    if tuple(sorted(set(SOURCES))) != SOURCES:
        raise SystemExit("The source list is out of order or has duplicates")
    root = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for name in SOURCES:
        data = checked_bytes(root, name)
        digest.update(f"{hashlib.sha256(data).hexdigest()}  {name}\n".encode("utf-8"))
        text = data.decode("utf-8-sig" if name.endswith(".py") else "utf-8")
        if name.endswith(".py"):
            ast.parse(text, filename=name)
        elif name != "p5/firstkc/compile.sh" or not text.startswith("#!/bin/bash\n"):
            raise SystemExit(f"Unexpected script format for {name}")
    if digest.hexdigest() != EXPECTED:
        raise SystemExit("Source bytes differ. Preserve line endings during transfer.")
    print(f"Verified {len(SOURCES)} source files. SHA-256 {EXPECTED}")


if __name__ == "__main__":
    main()
