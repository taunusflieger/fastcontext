import argparse
import asyncio
import os
from datetime import datetime

from fastcontext.agent.agent_factory import make_fastcontext_agent


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return float(value)
    except ValueError as e:
        raise SystemExit(f"{name} must be a float, got {value!r}") from e


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError as e:
        raise SystemExit(f"{name} must be an integer, got {value!r}") from e


def main():
    """FastContext Command Line Interface"""
    parser = argparse.ArgumentParser(
        description="FastContext CLI",
    )

    parser.add_argument("--query", "-q", type=str, help="query to ask the agent")
    parser.add_argument(
        "--traj",
        "-t",
        type=str,
        help="agent trajectory file",
        default=f".fastcontext/trajectory_{datetime.now().strftime('%Y-%m-%d-%H%M%S')}.jsonl",
    )
    parser.add_argument("--max-turns", type=int, help="maximum number of turns", default=4)
    parser.add_argument(
        "--temperature",
        type=float,
        help="sampling temperature for the model",
        default=_env_float("FASTCONTEXT_TEMPERATURE", _env_float("TEMPERATURE", 1.0)),
    )
    parser.add_argument(
        "--top-p",
        type=float,
        help="nucleus sampling top_p for the model",
        default=_env_float("FASTCONTEXT_TOP_P", _env_float("TOP_P", 0.95)),
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        help="maximum completion tokens for the model",
        default=_env_int("FASTCONTEXT_MAX_TOKENS", _env_int("MAX_TOKENS", 32_000)),
    )
    parser.add_argument("--verbose", action="store_true", help="whether to run in verbose mode")
    parser.add_argument("--citation", action="store_true", help="Only return the citations in the final answer")

    args = parser.parse_args()

    work_dir = os.getcwd()
    agent = make_fastcontext_agent(
        trajectory_file=args.traj,
        work_dir=work_dir,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
    )

    prompt = args.query
    final_output = asyncio.run(
        agent.run(prompt=prompt, max_turns=args.max_turns, verbose=args.verbose, citation=args.citation)
    )
    print(final_output)


if __name__ == "__main__":
    main()
