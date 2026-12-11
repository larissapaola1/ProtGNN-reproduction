"""Run the scripted bridge oversight experiment in a fresh output directory."""
import argparse
from pathlib import Path

from .episodes import SOURCE, generate
from .fit import fit_stage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="a new results directory")
    parser.add_argument("--replay-cuda", action="store_true", help="also verify the CPU checkpoints on CUDA")
    parser.add_argument("--bridge-results", type=Path, default=SOURCE, help="topologies and exact edge labels")
    args = parser.parse_args()
    out = args.output.resolve()
    episodes, traces = generate(out, args.bridge_results)
    for name in ["logs", "checkpoints"]:
        (out / name).mkdir()
    dev = episodes[episodes.split.isin(["train", "validation"])]
    fit_stage(out, dev, {e: traces[e] for e in dev.episode})
    from .evaluate import evaluate
    evaluate(out)
    from .audit import audit
    audit(out, replay_cuda=args.replay_cuda)


if __name__ == "__main__":
    main()
