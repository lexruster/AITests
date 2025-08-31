from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate multi-label classifier (placeholder)")
    parser.add_argument("--data-root", type=str, default="data/raw", help="Dataset root")
    parser.add_argument("--checkpoint", type=str, required=False, help="Path to model checkpoint")
    args = parser.parse_args()

    print("[eval_classifier] Placeholder ready.")
    print(f"Data root: {args.data_root}")
    print(f"Checkpoint: {args.checkpoint}")
    print("Implementation pending in next step.")


if __name__ == "__main__":
    main()


