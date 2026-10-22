"""Command-line entry point; checkpoint-specific commands are added incrementally."""

import argparse


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="flydriver", description="A simplified controller based on real fly connectivity."
    )
    parser.parse_args(argv)
    parser.print_help()
    return 0
