"""One process per side. All elapsed times are seconds on a monotonic clock."""

import argparse
import hashlib
import json
import random
from time import perf_counter as clock


def plan(profile, width):
    if profile == "mixed":
        return [(32, 128), (512, 512), (2048, 256), (8192, 128)]
    if profile == "smoke":
        return [(32, 16), (64, 16), (128, 16), (256, 16)]
    n, m = map(int, profile.split("x"))
    if min(n, m) < 1:
        raise ValueError("Both lengths must be positive")
    return [(n, m)] * width


def digest(obj):
    return hashlib.sha256(json.dumps(obj).encode()).hexdigest()


def emit(**fields):
    print(json.dumps(fields), flush=True)


def prompts(spec, seed=42):
    rng = random.Random(seed)
    words = [
        "red",
        "green",
        "blue",
        "black",
        "white",
        "yellow",
        "brown",
        "pink",
        "silver",
        "gold",
    ]
    return ["".join(" " + rng.choice(words) for _ in range(n)) for n, _ in spec]


def chat_turns(args, spec):
    """Reuse a system message but change the user text for every trial."""
    from pathlib import Path

    from mlx_lm.utils import load_tokenizer

    tokenizer = load_tokenizer(Path(args.model))
    system = prompts([(args.system_tokens, 0)], seed=17)[0]
    if len(tokenizer.encode(system, add_special_tokens=False)) != args.system_tokens:
        raise ValueError("Unexpected system token count")
    turns = []
    sizes = set()
    for trial in range(args.trials + 1):
        user = prompts(spec, seed=42 + trial)[0]
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        tokens = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, enable_thinking=False
        )
        sizes.add(len(tokens))
        turns.append([messages])
    if len(sizes) != 1 or len({turn[0][1]["content"] for turn in turns}) != len(turns):
        raise ValueError("Expected distinct user messages of equal token length")
    return turns, [(sizes.pop(), spec[0][1])]


def engine(args, spec, texts):
    import mlx.core as mx
    from mlx_lm import batch_generate, load, stream_generate

    model, tokenizer = load(args.model)
    tokenizer._eos_token_ids = set()
    ids = [tokenizer.encode(t) for t in texts]
    lengths, limits = map(list, zip(*spec))
    if list(map(len, ids)) != lengths:
        raise ValueError(f"Unexpected tokenization: {list(map(len, ids))}")
    for trial in range(args.trials + 1):
        for mode in ["serial", "batch"] if trial % 2 else ["batch", "serial"]:
            inputs = [p.copy() for p in ids]
            mx.synchronize()
            start = clock()
            if mode == "batch":
                out = batch_generate(
                    model,
                    tokenizer,
                    inputs,
                    max_tokens=limits.copy(),
                    return_token_ids=True,
                    prefill_step_size=args.prefill,
                )
                generated = out.token_ids
                stats = [(out.stats.prompt_tps, out.stats.generation_tps)]
            else:
                generated = []
                stats = []
                for p, limit in zip(inputs, limits):
                    tokens = []
                    for response in stream_generate(
                        model,
                        tokenizer,
                        p,
                        max_tokens=limit,
                        prefill_step_size=args.prefill,
                    ):
                        tokens.append(int(response.token))
                    generated.append(tokens)
                    stats.append((response.prompt_tps, response.generation_tps))
            mx.synchronize()
            elapsed = clock() - start
            if list(map(len, generated)) != limits:
                raise ValueError("Output length mismatch")
            emit(
                mode=mode,
                trial=trial,
                seconds=elapsed,
                output=limits,
                ids=[digest(x) for x in generated],
                rates=stats,
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("mode", choices=["engine", "http", "apple"])
    parser.add_argument("profile", help="smoke, mixed or INPUTxOUTPUT")
    parser.add_argument("--width", type=int, choices=[1, 2, 4, 8, 16], default=4)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument(
        "--arrival", choices=["burst", "stagger", "poisson"], default="burst"
    )
    parser.add_argument("--rate", type=float, default=4)
    parser.add_argument("--cache", type=int, default=0)
    parser.add_argument(
        "--prefill", type=int, choices=[128, 256, 512, 1024, 2048], default=2048
    )
    parser.add_argument("--system-tokens", type=int, default=0)
    args = parser.parse_args()
    if args.system_tokens and (
        args.system_tokens < 1 or args.width != 1 or args.mode != "http"
    ):
        parser.error("Shared system prompts require HTTP, width 1 and positive length")
    if args.mode != "http" and args.cache:
        parser.error("Prompt caching requires HTTP")
    if args.trials < 1 or args.cache < 0 or not 0 < args.rate < float("inf"):
        parser.error("Invalid trial count, cache size or arrival rate")
    spec = plan(args.profile, args.width)
    if len(spec) != args.width:
        parser.error("Mixed and smoke require width 4")
    texts = prompts(spec)
    import mlx.core as mx
    import mlx_lm

    if args.system_tokens:
        texts, spec = chat_turns(args, spec)
    emit(
        mode="plan",
        system_tokens=args.system_tokens,
        workload=args.mode,
        spec=spec,
        trials=args.trials,
        cache=args.cache,
        prefill=args.prefill,
        arrival=args.arrival,
        rate=args.rate,
        prompts=digest(texts) if args.mode != "apple" else None,
        mlx_lm=mlx_lm.__version__,
        mlx=mx.__version__,
    )
    if args.mode == "http":
        from serving import serve

        serve(args, spec, texts, emit)
    elif args.mode == "engine":
        engine(args, spec, texts)
    else:
        if len(set(spec)) != 1:
            parser.error("Apple requires equal lengths")
        import contextlib
        import io
        import sys

        from mlx_lm import benchmark

        n, m = spec[0]
        sys.argv = [
            "benchmark",
            "--model",
            args.model,
            "-p",
            str(n),
            "-g",
            str(m),
            "-b",
            str(args.width),
            "--prefill-step-size",
            str(args.prefill),
            "-n",
            str(args.trials),
        ]
        with contextlib.redirect_stdout(io.StringIO()) as log:
            benchmark.main()
        emit(mode="apple", lines=log.getvalue().splitlines())


if __name__ == "__main__":
    main()
