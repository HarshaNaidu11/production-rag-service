import argparse
import json
from pathlib import Path

from app.config import Settings
from app.database import engine_for
from app.evaluation import run_evaluation


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--use-model", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    settings = Settings.from_env()
    if args.use_model and settings.model_mode != "gemini":
        parser.error("MODEL_MODE=gemini required")
    engine = engine_for(settings.database_url)
    try:
        report = run_evaluation(engine,settings,use_model=args.use_model)
    finally:
        engine.dispose()
    result = json.dumps(report,indent=2)
    if args.output:
        args.output.write_text(result+"\n",encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
