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
| `--steps` | `256` | Maximum number of tokens |
| `--seed` | current time | Fixes the random choices |
| `--threads` | half the logical processors, at most 8 | Number of threads |

This is the kind of output you will get (here using the 110M model):

```text
<s>
In that little town, there was a humble house. In the house lived a kind man named Tom. Tom had a big potato farm. He loved to grow potatoes and share them with his friends.
One day, a little girl named Lily came to Tom's house. She was hungry and asked, "Can I have a potato, please?" Tom smiled and said, "Of course, Lily! I have many potatoes to offer you."
Tom gave Lily a big potato from his farm. Lily was very happy and said, "Thank you, Tom!" She went back to her home and ate the potato. It was the best potato she had ever tasted.
The next day, Lily came back to Tom's house with a big smile. She had a big bag of coins. "Tom, I want to give you this coins to say thank you for the potato," she said. Tom was very happy and thanked Lily for the coins.
From that day on, Lily and Tom became good friends. They would often talk and share potatoes from the humble little house. And they all lived happily ever after.
<s>
```

## Reproducible output

With a fixed seed, the output is always the same, whatever the number of threads:

```shell
cabal run -- llama2 --model-file data/stories42M.bin --temperature 0.8 --steps 256 --seed 123 "In that little town"
```

```text
<s>
In that little town, there was a store. The store was very popular. Everyone loved to go there. The store had many toys and treats for the kids.<0x0A>One day, a little girl named Lily went to the store with her mom. Lily saw a big teddy bear. She asked her mom if she could have it. Her mom said yes. Lily was very happy.<0x0A>When they got home, Lily put the teddy bear in her room. She gave it a hug and a kiss. The teddy bear was her new best friend. They played together all day long.
<s>
```

## Testing performance

`make bench` runs both versions on the 110M model with a temperature of 0.8, 256 steps and seed 123. The C version is not part of this repository: build it from [llama2.c](https://github.com/karpathy/llama2.c) and copy the `run` executable here, or pass its location with `make bench C_RUN=/path/to/run`.

Results on an AMD Ryzen 7 8845HS (8 cores), with GHC 9.6.7:

| Version | Threads | Tokens/s |
|---|---|---|
| C | 1 | 15 |
| Haskell | 1 | 22 |
| Haskell | 8 | 74 |

The C figure depends a lot on the compiler flags used to build `run`. The two versions pick random numbers differently, so they tell different stories for the same seed.

To run them by hand:

```shell
time ./run data/stories110M.bin -z data/tokenizer.bin -t 0.8 -n 256 -s 123 -i "In that little town"
time cabal run -- llama2 --model-file data/stories110M.bin --temperature 0.8 --steps 256 --seed 123 "In that little town"
```
