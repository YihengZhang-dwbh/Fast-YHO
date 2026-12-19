"""Single-device entry points. Full-size training requires an explicit --full."""
import argparse
from pathlib import Path

import torch


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", choices=["tiny", "qwen", "decoder"])
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true", help="Small model, synthetic data, no downloads")
    mode.add_argument("--full", action="store_true", help="Paper dimensions and training duration")
    parser.add_argument("--arm", choices=["muon", "yho"])
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--phase", choices=["scout", "pair", "long"], help="1.34B only")
    parser.add_argument("--epsilon", type=float, help="1.34B Fast YHO only")
    parser.add_argument("--refresh", action="store_true", help="1.34B long .001 fork")
    parser.add_argument("--fork", type=Path, help="Directory of the frozen long .001 branch")
    parser.add_argument("--stage", type=int, choices=[1, 2], help="4B only")
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error("Use a fresh --out directory")
    if args.device == "cpu" and args.full:
        parser.error("CPU is for smoke tests only")
    if args.project != "qwen" and (args.phase or args.refresh or args.epsilon is not None):
        parser.error("Only qwen accepts --phase, --refresh or --epsilon")
    if (args.project == "decoder") != (args.stage is not None):
        parser.error("Specify --stage 1 or 2 only for decoder")
    if args.project == "qwen" and not args.phase:
        parser.error("qwen requires --phase scout, pair or long")
    if args.phase == "scout":
        if args.arm or args.epsilon is not None:
            parser.error("Scout uses Muon automatically")
    elif not args.arm:
        parser.error("Choose --arm muon or yho")
    if args.epsilon is not None and args.arm != "yho":
        parser.error("Only a yho branch accepts epsilon")
    if args.project == "qwen" and args.arm == "yho":
        from .qwen import GRID
        if args.epsilon is None:
            args.epsilon = .025
        if args.epsilon not in GRID:
            parser.error(f"Choose one of {GRID}")
    if args.refresh and (args.phase != "long" or args.epsilon != .001):
        parser.error("--refresh requires long yho with --epsilon .001")
    if args.refresh != bool(args.fork):
        parser.error("Use --refresh and --fork together")
    if (args.phase in ("pair", "long") or args.stage == 2) != bool(args.parent):
        parser.error("Supply --parent only for a continuation")
    if args.parent and not args.parent.is_file():
        parser.error("Parent checkpoint is missing")
    if args.device == "cuda":
        if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
            parser.error("Expose exactly one BF16 CUDA device")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    else:
        torch.set_num_threads(1)
    if args.project == "tiny":
        from .tiny import run
    elif args.project == "qwen":
        from .qwen import run
    else:
        from .decoder import run
    run(args)


if __name__ == "__main__":
    main()
