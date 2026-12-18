"""End-to-end tests for the Week 9 parsing & chunking benchmark harness."""

from __future__ import annotations

from pathlib import Path

from enterprise_rag_assistant.benchmark import (
    format_benchmark_markdown,
    run_benchmark_suite,
)
from enterprise_rag_assistant.cli import main as cli_main
from enterprise_rag_assistant.corpus_generator import generate_all_corpus_files


def test_benchmark_proves_layout_aware_beats_naive_baseline(tmp_path: Path) -> None:
    pdf_path, md_path = generate_all_corpus_files(tmp_path)
    rows = run_benchmark_suite(pdf_path, md_path)
    by_key = {(r.document, r.pipeline): r for r in rows}

    naive_pdf = by_key[(pdf_path.name, "naive_pdf + recursive")]
    layout_pdf = by_key[(pdf_path.name, "layout_pdf + layout_aware")]
    semantic_pdf = by_key[(pdf_path.name, "layout_pdf + semantic")]

    assert naive_pdf.header_footer_leaks > 0
    assert naive_pdf.intact_table_pct == 0.0
    assert naive_pdf.section_citation_pct == 0.0

    assert layout_pdf.header_footer_leaks == 0
    assert layout_pdf.intact_table_pct == 100.0
    assert layout_pdf.section_citation_pct > 90.0
    assert layout_pdf.chopped_starts == 0

    assert semantic_pdf.header_footer_leaks == 0
    assert semantic_pdf.intact_table_pct == 100.0
    assert semantic_pdf.chopped_starts == 0

    table_md = format_benchmark_markdown(rows)
    assert "| Document | Pipeline |" in table_md
    assert "layout_pdf + layout_aware" in table_md


def test_cli_offline_benchmark_exit_zero(tmp_path: Path) -> None:
    exit_code = cli_main(
        ["--raw-dir", str(tmp_path), "--regenerate", "--show-transitions"]
    )
    assert exit_code == 0
    assert (tmp_path / "q4_retention_policy_playbook.pdf").exists()
    assert (tmp_path / "billing_escalation_sop.md").exists()
