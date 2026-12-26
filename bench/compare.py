#!/usr/bin/env python3
"""Compares the speed of llama2.hs with several builds of llama2.c.

Every program gets the same model, prompt, seed and number of steps, and is
timed from the outside in the same way: the time of a 1-step run (start-up and
loading) is subtracted from the time of a long run, leaving the generation of
the remaining tokens. Runs are interleaved and the median is reported.
"""
import argparse
import os
import statistics
import subprocess
import tempfile
import time

SETTINGS = {"temperature": "0.8", "top_p": "0.9", "seed": "123"}
PROMPT = "In that little town"
# Without -Ofast, gcc has to add the products up one by one, in order
C_BUILDS = [  # name, flags, uses SIMD for the matrix products
    ("C -O3", ["-O3"], "partly"),
    ("C -Ofast -march=native", ["-Ofast", "-march=native"], "yes"),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--llama2c", required=True, help="path to a clone of llama2.c")
    parser.add_argument("--haskell", required=True, help="path to the llama2 executable")
    parser.add_argument("--models", nargs="+", default=["15M", "42M", "110M"])
    parser.add_argument("--threads", nargs="+", type=int, default=[1, 8])
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    if args.steps < 2:
        parser.error("--steps must be at least 2")

    with tempfile.TemporaryDirectory() as build_dir:
        programs = []  # name, SIMD, threads, command for (model, steps)
        for threads in args.threads:
            for index, (name, flags, simd) in enumerate(C_BUILDS):
                binary = os.path.join(build_dir, f"run{index}")
                if not os.path.exists(binary):
                    source = os.path.join(args.llama2c, "run.c")
                    subprocess.run(["gcc", *flags, "-fopenmp", "-o", binary, source, "-lm"], check=True)
                programs.append((name, simd, threads, c_command(binary)))
            programs.append(("Haskell", "128-bit", threads, haskell_command(args.haskell, threads)))
        for model in args.models:
            compare(model, programs, args.steps, args.rounds)


def c_command(binary):
    return lambda model, steps: [
        binary, model, "-z", "data/tokenizer.bin", "-n", str(steps), "-t", SETTINGS["temperature"],
        "-p", SETTINGS["top_p"], "-s", SETTINGS["seed"], "-i", PROMPT]


def haskell_command(binary, threads):
    return lambda model, steps: [
        binary, "--model-file", model, "--threads", str(threads), "--steps", str(steps),
        "--temperature", SETTINGS["temperature"], "--top-p", SETTINGS["top_p"], "--seed", SETTINGS["seed"], PROMPT]


def timed_run(command, threads):
    env = dict(os.environ, OMP_NUM_THREADS=str(threads))
    start = time.perf_counter()
    output = subprocess.run(command, env=env, check=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL).stdout
    return time.perf_counter() - start, output


def story(output):
    """The generated text alone, without the markers and timing of the Haskell version."""
    return output.removeprefix(b"<s>\n").split(b"\nduration:")[0].rstrip(b"\n")


def compare(name, programs, steps, rounds):
    model = f"data/stories{name}.bin"
    speeds = [[] for _ in programs]
    loads = [[] for _ in programs]
    stories = [None] * len(programs)
    for _ in range(rounds):
        for i, (_, _, threads, command) in enumerate(programs):
            load, _ = timed_run(command(model, 1), threads)
            total, output = timed_run(command(model, steps), threads)
            loads[i].append(load)
            speeds[i].append((steps - 1) / (total - load))
            stories[i] = story(output)
    if any(text.endswith(b"\n<s>") for text in stories):
        raise SystemExit(f"{name}: the story ended before {steps} steps, use a lower --steps")

    print(f"\n### {name} model\n")
    print("| Version | SIMD | Threads | Tokens/s | Range | Start-up (s) | Same text |")
    print("|---|---|---|---|---|---|---|")
    for (version, simd, threads, _), speed, load, text in zip(programs, speeds, loads, stories):
        same = "yes" if text == stories[0] else "no"
        print(f"| {version} | {simd} | {threads} | {statistics.median(speed):.0f} "
              f"| {min(speed):.0f}–{max(speed):.0f} | {statistics.median(load):.2f} | {same} |", flush=True)


if __name__ == "__main__":
    main()
