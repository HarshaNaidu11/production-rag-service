import argparse
import json
from pathlib import Path
import sys

from app.config import Settings
from app.database import engine_for
from app.evaluation import SUITES, run_evaluation


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--use-model", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--suite", choices=SUITES, default="all")
    parser.add_argument("--progress", action="store_true")
    parser.add_argument("--checkpoint", type=Path, help="Resume completed variants from this JSON checkpoint")
    args = parser.parse_args()
    settings = Settings.from_env()
    if args.use_model and settings.model_mode != "gemini":
        parser.error("MODEL_MODE=gemini required")
    engine = engine_for(settings.database_url)
    checkpoint = json.loads(args.checkpoint.read_text(encoding="utf-8")) if args.checkpoint and args.checkpoint.exists() else None

    def save_checkpoint(report):
        if args.checkpoint:
            temporary = args.checkpoint.with_suffix(args.checkpoint.suffix+".tmp")
            temporary.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
            temporary.replace(args.checkpoint)

    try:
        report = run_evaluation(engine,settings,use_model=args.use_model,suite=args.suite,
                                checkpoint=checkpoint,on_checkpoint=save_checkpoint,
                                progress=lambda message: print(message,file=sys.stderr,flush=True) if args.progress else None)
    finally:
        engine.dispose()
    result = json.dumps(report,indent=2)
    if args.output:
        args.output.write_text(result+"\n",encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
