## llama2.hs

<p align="center">
  <img src="assets/llama_cute.jpg" width="300" height="300" alt="Cute Llama">
</p>

Have you ever wanted to inference a baby [Llama 2](https://ai.meta.com/llama/) model in pure Haskell? No? Well, now you can!

This is a fork of Andrej Karpathy's [llama2.c](https://github.com/karpathy/llama2.c), implemented in pure [Haskell](https://haskell.org).

Thanks to GitHub [codespaces](https://github.com/codespaces) you don't even need to have a Haskell compiler installed on your computer. Simply create a new Code Space pointing to this repo, and you will get a brand new remote machine with all the tooling already installed and accessible directly from your browser. All you need is a coffee machine nearby, because downloading all the Haskell libraries takes several minutes the first time you launch the executable.

## Quick start

The [Makefile](Makefile) has shortcuts for everything below. Run `make` to list them:

```shell
make run                                            # download the 15M model if needed, and tell a story
make run MODEL=110M PROMPT="Once upon a time"       # bigger model, other prompt
make reproduce                                      # fixed seed, always the same story
make bench                                          # time the C and Haskell versions
```

## Running the llama2

You will need to install a few training sets,
for example the mini stories from [Hugging Face](https://huggingface.co/karpathy/tinyllamas/tree/main):

```shell
wget --directory-prefix=data https://huggingface.co/karpathy/tinyllamas/resolve/main/stories15M.bin
```

There are also bigger models, for better stories:

```shell
wget --directory-prefix=data https://huggingface.co/karpathy/tinyllamas/resolve/main/stories110M.bin
```

Once a model is downloaded, you can then run the llama2 right away: 

```shell
cabal run -- llama2 --model-file data/stories15M.bin --temperature 0.8 --steps 256 "In that little town"
```

Options:

| Option | Default | Meaning |
|---|---|---|
| `--model-file` | `./data/stories15M.bin` | Model weights |
| `--tokenizer-file` | `./data/tokenizer.bin` | Tokenizer |
| `--temperature` | `0.0` | Randomness; `0` always picks the likeliest token |
| `--top-p` | `0.9` | Only sample among the likeliest tokens that add up to this probability; `1` to disable |
| `--steps` | `256` | Maximum number of tokens, limited to what the model supports; `0` for the maximum |
| `--seed` | current time | Fixes the random choices (positive number) |
| `--threads` | half the logical processors, at most 8 | Number of threads |

This is the kind of output you will get (here using the 110M model, with `--seed 123`):

```text
<s>
In that little town, there was a boy named Tim. Tim was an obedient boy who always listened to his mom and dad. One day, Tim's mom told him, "Tim, you must behave when we go to the store." Tim said, "Yes, mom."
At the store, Tim saw a big red ball. He wanted to play with it. But he remembered what his mom said about behaving. So, he did not play with the ball. He just looked at it from far away.
When they got home, Tim's mom saw that he had behaved well. She was very happy. She said, "Good job, Tim! You are a good boy for listening." Tim smiled and felt proud. He knew that being obedient made his mom and dad happy.
<s>
```

## Reproducible output

With a fixed seed, the output is always the same, whatever the number of threads. The samplers work the same way, so [llama2.c](https://github.com/karpathy/llama2.c) should tell the same story when given the same settings:

```shell
cabal run -- llama2 --model-file data/stories42M.bin --temperature 0.8 --steps 256 --seed 123 "In that little town"
```

```text
<s>
In that little town, there was a big fire. The fire was near a house. A family lived in the house. The family had a mom, a dad, and a little girl. The little girl was scared. She saw the fire and felt ashamed.
The mom saw the little girl was scared. She wanted to help her. So, she told the little girl to cover her head with her hands. The little girl did what her mom said. She covered her head with her hands. The mom hugged her tight.
The family in the town worked together to stop the fire. They used water and sand to put out the fire. The little girl was not scared anymore. She was happy. The mom and dad were proud of their little girl. They all lived happily ever after.
<s>
```

## Testing performance

`make compare` measures this version against [llama2.c](https://github.com/karpathy/llama2.c), like for like. It needs `gcc`, Python 3 and a clone of llama2.c:

```shell
git clone https://github.com/karpathy/llama2.c ../llama2.c
make compare LLAMA2_C=../llama2.c
```

Every program gets the same model, prompt, seed and thread count, and has to write the same text. They are timed from the outside in the same way: the time of a 1-step run, which covers start-up and loading, is subtracted from the time of a 100-step run. The figures are medians of 3 rounds, in tokens per second, on an AMD Ryzen 7 8845HS (8 cores) with GHC 9.12.4:

| Version | SIMD | Threads | 15M | 42M | 110M |
|---|---|---|---|---|---|
| C, `gcc -O3` | partly | 1 | 122 | 42 | 15 |
| Haskell | 128-bit | 1 | 449 | 223 | 92 |
| C, `gcc -Ofast -march=native` | yes | 1 | 609 | 268 | 109 |
| C, `gcc -O3` | partly | 8 | 595 | 234 | 88 |
| Haskell | 128-bit | 8 | 448 | 216 | 97 |
| C, `gcc -Ofast -march=native` | yes | 8 | 686 | 262 | 120 |

- The C versions are built with `-fopenmp`, which is how llama2.c uses several threads.
- `-O3` keeps additions in order, so only the multiplications use SIMD. `-Ofast` allows reordering them, which makes full use of it.
- The Haskell version uses the 128-bit SIMD operations that GHC's native code generator supports since 9.12, in the SIMD section of [Main.hs](project/llama2/Main.hs). LLVM isn't needed. The C build with `-march=native` can use wider ones.
- Extra threads bring Haskell little here, most likely because memory speed is the limit on the bigger models, and handing work to the threads costs too much on the small one.
- Start-up isn't included. With the 110M model it takes about 0.3 s in Haskell, which reads the whole file, and less than 0.1 s in C, which maps the file into memory.

`make bench` is a quicker check that simply runs both programs on the 110M model. It uses a single-threaded `./run` executable that you provide, or `C_RUN=/path/to/run`.
