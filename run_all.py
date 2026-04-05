
import sys
import time
import argparse
import traceback

PARTS = [
    ("Part 1", "Text Processing & Normalization",  "part1_text_processing",    "main"),
    ("Part 2", "Text Representation",               "part2_text_representation", "main"),
    ("Part 3", "Word Embeddings",                   "part3_word_embeddings",     "main"),
    ("Part 4", "Language Models",                   "part4_language_models",     "main"),
    ("Part 5", "Generative AI & LLMs",              "part5_generative_ai",       "main"),
    ("Part 6", "Classification",                    "part6_classification",      "main"),
]

BANNER = """
╔══════════════════════════════════════════════════════════════════╗
║                                                                  ║
║        ███╗   ██╗██╗     ██████╗     ██████╗ ██████╗  ██████╗  ║
║        ████╗  ██║██║     ██╔══██╗    ██╔══██╗██╔══██╗██╔═══██╗ ║
║        ██╔██╗ ██║██║     ██████╔╝    ██████╔╝██████╔╝██║   ██║ ║
║        ██║╚██╗██║██║     ██╔═══╝     ██╔═══╝ ██╔══██╗██║   ██║ ║
║        ██║ ╚████║███████╗██║         ██║      ██║  ██║╚██████╔╝ ║
║        ╚═╝  ╚═══╝╚══════╝╚═╝         ╚═╝      ╚═╝  ╚═╝ ╚═════╝  ║
║                                                                  ║
║            Natural Language Processing & LLM Project            ║
║                       All 6 Parts                               ║
╚══════════════════════════════════════════════════════════════════╝
"""


def run_part(module_name: str, func_name: str) -> bool:
    """Dynamically import and call a part's main() function."""
    try:
        import importlib
        module = importlib.import_module(module_name)
        getattr(module, func_name)()
        return True
    except Exception as e:
        print(f"\n  Error in {module_name}: {e}")
        traceback.print_exc()
        return False


def parse_args():
    parser = argparse.ArgumentParser(description="NLP & LLM Project Runner")
    parser.add_argument("--part",  type=int, default=None,
                        help="Run only this part number (1–6)")
    parser.add_argument("--skip",  type=int, nargs="*", default=[],
                        help="Part numbers to skip (e.g. --skip 3 5)")
    return parser.parse_args()


def main():
    args   = parse_args()
    print(BANNER)

    parts_to_run = []
    for i, (label, title, module, func) in enumerate(PARTS, start=1):
        if args.part and i != args.part:
            continue
        if i in (args.skip or []):
            print(f"  ⏭   Skipping {label}: {title}")
            continue
        parts_to_run.append((i, label, title, module, func))

    print(f"\n    Running {len(parts_to_run)} part(s)…")
    print("  " + "─" * 60)

    summary = []
    total_t = time.perf_counter()

    for i, label, title, module, func in parts_to_run:
        print(f"\n\n  ▶   {label}: {title}")
        t0      = time.perf_counter()
        success = run_part(module, func)
        elapsed = time.perf_counter() - t0
        status  = " OK" if success else " FAIL"
        summary.append((label, title, f"{elapsed:.1f}s", status))

    total_elapsed = time.perf_counter() - total_t

    # ── Final Summary ─────────────────────────────────────────────────────
    print("\n\n" + "═" * 65)
    print("  FINAL SUMMARY")
    print("═" * 65)
    from tabulate import tabulate
    print(tabulate(summary, headers=["Part", "Title", "Time", "Status"],
                   tablefmt="rounded_outline"))
    print(f"\n  Total time: {total_elapsed:.1f}s")

    outputs = [
        "outputs/part1_processed.pkl     — Processed DataFrame",
        "outputs/task4_ngrams.png        — N-gram frequency plots",
        "outputs/task5_vectorization.png — TF-IDF vs Count comparison",
        "outputs/task6_embeddings.png    — Word2Vec 2D projection",
        "outputs/word2vec.model          — Trained Word2Vec model",
        "outputs/task10_llm_results.json — LLM capability results",
        "outputs/task12_classification.png — Classifier comparison plots",
        "outputs/classifiers.pkl         — Saved sklearn models",
    ]
    print("\n   Generated outputs:")
    for o in outputs:
        print(f"      {o}")

    print("\n  🎉  Project complete!\n")


if __name__ == "__main__":
    main()
