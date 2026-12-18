"""CLI entry point (`rag-benchmark`) to generate corpus and compare chunkers."""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from enterprise_rag_assistant.benchmark import (
    format_benchmark_markdown,
    run_benchmark_suite,
)
from enterprise_rag_assistant.chunkers import SemanticChunker
from enterprise_rag_assistant.config import RagSettings
from enterprise_rag_assistant.corpus_generator import (
    DEFAULT_RAW_DIR,
    MARKDOWN_FILENAME,
    PDF_FILENAME,
    generate_all_corpus_files,
)
from enterprise_rag_assistant.embeddings import (
    Embedder,
    GeminiEmbedder,
    LocalLexicalEmbedder,
)
from enterprise_rag_assistant.parsers import LayoutAwarePdfParser

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="rag-benchmark",
        description="Compare naive, layout-aware, and semantic chunking trade-offs.",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help="Directory containing (or to generate) raw corpus files.",
    )
    parser.add_argument(
        "--regenerate",
        action="store_true",
        help="Regenerate the synthetic PDF and Markdown corpus before benchmarking.",
    )
    parser.add_argument(
        "--live-gemini",
        action="store_true",
        help="Use live Gemini API embeddings (requires RAG_GEMINI_API_KEY in .env).",
    )
    parser.add_argument(
        "--show-transitions",
        action="store_true",
        help="Also display Section 3 semantic similarity transitions on the PDF.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the Week 9 parsing & chunking benchmark CLI."""
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    args = build_parser().parse_args(argv)

    pdf_path = args.raw_dir / PDF_FILENAME
    md_path = args.raw_dir / MARKDOWN_FILENAME
    if args.regenerate or not pdf_path.exists() or not md_path.exists():
        generate_all_corpus_files(args.raw_dir)

    embedder: Embedder
    if args.live_gemini:
        settings = RagSettings()
        if settings.gemini_api_key is None or not (
            settings.gemini_api_key.get_secret_value().strip()
        ):
            logger.error(
                "RAG_GEMINI_API_KEY is required when --live-gemini is set."
            )
            return 2
        embedder = GeminiEmbedder(
            api_key=settings.gemini_api_key,
            model=settings.embedding_model,
            output_dimensionality=settings.embedding_dimensions,
            batch_size=settings.embedding_batch_size,
            base_url=settings.gemini_api_base_url,
            timeout_seconds=settings.http_timeout_seconds,
        )
    else:
        embedder = LocalLexicalEmbedder()

    rows = run_benchmark_suite(pdf_path, md_path, embedder=embedder)
    sys.stdout.write(f"\nEmbedder: {embedder.model_name}\n\n")
    sys.stdout.write(format_benchmark_markdown(rows) + "\n")

    if args.show_transitions:
        doc = LayoutAwarePdfParser().parse(pdf_path)
        chunker = SemanticChunker(embedder=embedder, breakpoint_mode="local_valley")
        transitions = chunker.inspect_transitions(doc, section_filter="3. Operational")
        sys.stdout.write("\nSection 3 Semantic Transitions (local_valley mode):\n")
        for t in transitions:
            marker = " <-- SPLIT" if t.is_breakpoint else ""
            sys.stdout.write(
                f"  sim={t.cosine_similarity:.3f} | "
                f"{t.left_preview[:30]}... -> {t.right_preview[:30]}...{marker}\n"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
