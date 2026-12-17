<p align="center"><img src="media/title.png"/></p>

<p align="center">
<img src="media/cover.jpg" width="320" alt="Book cover: a girl skateboarding down an ink brushstroke shaped like a loss curve"/>
</p>

<p align="center">
<b>Learn AI by building one.</b><br>
A book by Martin Bustos Roman.<br><br>
<!-- AMAZON_URL --><b>Buy on Amazon: coming soon</b><!-- /AMAZON_URL -->
</p>

---

This is the companion repository of *Build an LLM from Scratch (The Fun Way)*. The chapters live in the book. Everything the book tells you to run lives here: every quest, solved and commented, plus a few scripts that let you skip ahead.

The book starts with an empty Python file and zero programming knowledge, and ends with **Blurb**: a small GPT-style language model, trained on 132,000 real Steam games, that invents video games that don't exist. A name and the short description you'd read on its store page. No black boxes, no paid APIs, no wall of math. You write the neuron, the gradient, the tokenizer and the attention layer yourself, and only then let PyTorch do the heavy lifting.

## What you'll build

Here are five games the 5.8 million parameter Blurb wrote at the end of Chapter 4.4, unedited:

```text
The Fussy Heir -- | a short psychological horror game with a mysterious atmosphere. your objective is to find your way out of the house and uncover the secrets of the mysterious 'bussy heir'.
My First Love: Alex And The Bureauca | alex, a young man who is summoned to a bureaucratic island to find his missing sister.
Alexander | alexander is a sci-fi rpg with elements of rpg and sci-fi combat.
Pawslinger | pawslinger is a relaxing game where you create the perfect pawslinging pawsling with your own hands.
Dirty And Mystery Solitaire | a unique and relaxing 3rd person adventure game
```

"Pawslinger" is not a word. Blurb built it from tokens, then wrote a description that treats it like a real brand. By the end of the book you'll know exactly why it does that, and why "Bureauca" got cut in half.

- **Blurb on Bluesky:** one new game a day, picked and filtered by the script from Chapter 5.4. [@blurb.llm.bsky.social](https://bsky.app/profile/blurb.llm.bsky.social)
- **The dataset:** the Steam Games Dataset, 155,369 games. [huggingface.co/datasets/FronkonGames/steam-games-dataset](https://huggingface.co/datasets/FronkonGames/steam-games-dataset)
- **The trained model:** <!-- HF_MODEL_URL -->on Hugging Face soon<!-- /HF_MODEL_URL -->

## The path

```mermaid
flowchart LR
    A["Python<br/>from zero"] --> B["A neural network<br/>by hand"]
    B --> C["Data and<br/>tokens"]
    C --> D["Attention and<br/>the transformer"]
    D --> E["Train Blurb"]
    E --> F["Make it speak,<br/>judge it, ship it"]
    F --> G["How the big<br/>models work"]
```

And what Blurb looks like inside, once you've built it:

```mermaid
flowchart LR
    T["Steam text"] --> K["BPE tokenizer<br/>4,000 tokens"]
    K --> E["Token +<br/>position embeddings"]
    E --> B["6 transformer blocks<br/>attention + MLP"]
    B --> H["Output head"]
    H --> P["Next-token<br/>probabilities"]
    P -->|sample, repeat| K
```

<p align="center"><img src="media/training_loss.png" width="560" alt="Blurb's training and validation loss over 15,000 steps"/></p>

## Contents

<p align="center"><img src="media/chapters.jpg" alt="The chapter covers, from 1.0 to 7.2"/></p>

Every chapter ends with a quest. Its solution is in `code/section_N/chapter_N_M/`, named after the file the quest asks you to create.

### Section 0. Introduction

| Chapter | What happens |
| --- | --- |
| 0.0 Welcome to the Arena | Who the book is for, what an LLM is, why Python, and the road ahead. |

### Section 1. Python from Zero

| Chapter | What happens | Code |
| --- | --- | --- |
| 1.0 Setting Up the Playground | Install Python, VS Code and `uv`, and run your first script. | [chapter_1_0](code/section_1/chapter_1_0) |
| 1.1 Master the Fundamentals | Variables, types, strings and f-strings, through a game name generator. | [chapter_1_1](code/section_1/chapter_1_1) |
| 1.2 Control Flow and Logic | `if`, loops and conditions, to filter good and bad names. | [chapter_1_2](code/section_1/chapter_1_2) |
| 1.3 Working with Data Structures | Lists, dictionaries, sets and tuples, in a mini Steam catalog. | [chapter_1_3](code/section_1/chapter_1_3) |
| 1.4 Writing Reusable Code with Functions | Parameters, return values and turning messy code into tools. | [chapter_1_4](code/section_1/chapter_1_4) |
| 1.5 Object-Oriented Programming (Without Pain) | Classes and objects, the shape PyTorch models will take later. | [chapter_1_5](code/section_1/chapter_1_5) |
| 1.6 Errors, Files, and Reality | Exceptions, files and JSON: code that survives the real world. | [chapter_1_6](code/section_1/chapter_1_6) |
| 1.7 Essential Libraries for Our Path | NumPy, Matplotlib, tqdm and a first look at PyTorch. | [chapter_1_7](code/section_1/chapter_1_7) |
| 1.8 Mini Projects & Practice | Three small projects that put the whole section together. | [chapter_1_8](code/section_1/chapter_1_8) |
| 1.9 Why Numbers Can Learn | A line that finds itself by "warmer, colder": learning, before any neuron. | [chapter_1_9](code/section_1/chapter_1_9) |

### Section 2. Neural Networks from Scratch

| Chapter | What happens | Code |
| --- | --- | --- |
| 2.0 What Is a Neural Network? | One neuron, by hand, rating how exciting a game name sounds. | [chapter_2_0](code/section_2/chapter_2_0) |
| 2.1 Teaching a Network to Learn | Loss, derivatives and gradient descent, walking downhill. | [chapter_2_1](code/section_2/chapter_2_1) |
| 2.2 Autograd: Let Python Do the Calculus | A tiny autograd engine: backpropagation in plain Python. | [chapter_2_2](code/section_2/chapter_2_2) |
| 2.3 Neural Networks Meet PyTorch | Everything you wrote, mapped to PyTorch, and why tensors win. | [chapter_2_3](code/section_2/chapter_2_3) |

### Section 3. Data and Tokens

| Chapter | What happens | Code |
| --- | --- | --- |
| 3.0 What Is an LLM, Really? | Next-token prediction, a counting model, and how Blurb compares with the giants. | [chapter_3_0](code/section_3/chapter_3_0) |
| 3.1 From Python to Data | CSV files, plain Python against Pandas. | [chapter_3_1](code/section_3/chapter_3_1) |
| 3.2 Exploring the Steam Dataset | Download 155,369 games, clean them, drop near-duplicates, keep 131,949. | [chapter_3_2](code/section_3/chapter_3_2) |
| 3.3 The Art of Tokenization | Characters, words and subwords: how text becomes numbers. | [chapter_3_3](code/section_3/chapter_3_3) |
| 3.4 Building a Tokenizer from Scratch | Byte pair encoding, merge by merge, in your own code. | [chapter_3_4](code/section_3/chapter_3_4) |
| 3.5 Your Full Tokenizer Pipeline | The fast library version, special tokens, and batches ready for training. | [chapter_3_5](code/section_3/chapter_3_5) |

### Section 4. Building the Model

| Chapter | What happens | Code |
| --- | --- | --- |
| 4.0 Tensors and Embeddings | Shapes, batches and the table that turns a token into a vector. | [chapter_4_0](code/section_4/chapter_4_0) |
| 4.1 The Sequence Problem | Recurrent networks, and why they forget what happened at the start. | [chapter_4_1](code/section_4/chapter_4_1) |
| 4.2 Attention Is the Secret Sauce | Queries, keys and values, the causal mask and multiple heads. | [chapter_4_2](code/section_4/chapter_4_2) |
| 4.3 Building Blurb | The full GPT-2-style model: blocks, residuals, normalization, KV cache. | [chapter_4_3](code/section_4/chapter_4_3) |
| 4.4 Training the Model | The real training run on Steam data, on a laptop or a GPU, and reading the loss. | [chapter_4_4](code/section_4/chapter_4_4) |

### Section 5. Evaluation and Deployment

| Chapter | What happens | Code |
| --- | --- | --- |
| 5.0 Making the Model Speak | Sampling: temperature, top-k and top-p, and what each one does to Blurb. | [chapter_5_0](code/section_5/chapter_5_0) |
| 5.1 Steering Creativity | Prompts that push the model toward a genre. | [chapter_5_1](code/section_5/chapter_5_1) |
| 5.2 Is the Model Any Good? | Perplexity, a publisher's rubric, side-by-side judging and the usual ways a small model fails. | [chapter_5_2](code/section_5/chapter_5_2) |
| 5.3 Saving and Loading | Checkpoints and a small command-line generator. | [chapter_5_3](code/section_5/chapter_5_3) |
| 5.4 The Final Showcase | The final idea generator, and Blurb's daily Bluesky bot. | [chapter_5_4](code/section_5/chapter_5_4) |

### Section 6. How Big Models Work

| Chapter | What happens | Code |
| --- | --- | --- |
| 6.0 How Big Models Grow | Mixture of experts, smaller KV caches, rotary positions, stability tricks. Plus an optional exercise: give Blurb RoPE and watch the loss drop. | [chapter_6_0](code/section_6/chapter_6_0) |
| 6.1 Scaling Laws | How loss falls with parameters, data and compute, tested on Blurb with pretraining. | [chapter_6_1](code/section_6/chapter_6_1) |

### Section 7. Epilogue

| Chapter | What happens |
| --- | --- |
| 7.0 Memory and Reasoning | A network with a notebook: relation networks and relational memory, the ideas around attention. |
| 7.1 Big Ideas: Information, Complexity, and Computation | Minimum description length, complexity, and what computing costs in physics. |
| 7.2 Big Ideas: Graphs and the Road Ahead | Message passing on graphs, where to go from here, and a goodbye. |

**Glossary.** About 100 terms, each with the chapter that explains it.

## Quick start

You need Python 3.13 and [uv](https://docs.astral.sh/uv/), the package manager the book uses. Chapter 1.0 walks you through both.

```bash
git clone https://github.com/FronkonGames/Build-LLM-from-Scratch.git
cd Build-LLM-from-Scratch
uv sync
```

Run every script from the repository root, so paths like `data/` and `artifacts/` land in the same place:

```bash
uv run python code/section_1/chapter_1_0/hello_funny.py
```

Want to skip straight to training? Two commands:

```bash
uv run python code/section_3/chapter_3_2/prepare_games.py   # downloads the dataset (about 1 GB), writes data/processed/games.txt
uv run python code/section_4/chapter_4_4/train_blurb.py     # trains Blurb, saves artifacts/model.pt
```

`prepare_games.py` is Chapter 3.2 in one script and takes a few minutes. `train_blurb.py` picks its size from your hardware:

| Configuration | Parameters | Time | Validation loss |
| --- | --- | --- | --- |
| `--config laptop` (CPU) | about 1.3 million | about 10 minutes on a 16-thread desktop CPU, 20 or so on a 4-thread laptop | 4.08 |
| `--config gpu` (NVIDIA) | 5,795,840 | about 6 minutes on an RTX 5070 Ti | 3.54 |

Then make it talk:

```bash
uv run python code/section_5/chapter_5_3/generate.py --count 5
```

## Repository layout

```text
Build-LLM-from-Scratch/
├── README.md                    this page
├── LICENSE                      MIT
├── pyproject.toml, uv.lock      the libraries the book uses (uv sync installs them)
├── .python-version              Python 3.13
├── media/                       images for this page
└── code/
    ├── section_1/
    │   ├── chapter_1_0/         one folder per chapter: the quest solution,
    │   ├── chapter_1_1/         named after the file the quest asks you to create
    │   └── ...
    ├── section_2/ ... section_6/
    │   ...
    ├── section_3/chapter_3_2/prepare_games.py   Chapter 3.2 in one script (download + clean)
    ├── section_4/chapter_4_4/train_blurb.py     trains Blurb (most later chapters import it)
    └── section_5/chapter_5_0/blurb_tools.py     loader and sampler for Section 5
```

Created when you run the scripts, and kept out of git by `.gitignore`:

```text
data/
├── games.json                   the Steam Games Dataset (about 1 GB, from Hugging Face)
└── processed/games.txt          131,949 games, one "name<TAB>description" per line
artifacts/
├── tokenizer.json               the 4,000-token BPE tokenizer (Chapter 3.5)
├── model.pt                     Blurb's checkpoint (Chapter 4.4)
└── loss.png, train_history.json the training curve
```

## FAQ

**I don't have a GPU.** You don't need one. Every chapter runs on a laptop, and Blurb's laptop configuration trains in about twenty minutes. The GPU only lets you train the bigger version, and quicker.

**`tokenizers` throws `AttributeError: ... has no attribute 'token_to_id'`.** You have version 1.0 or newer, which rewrote the API this book uses. `uv sync` installs a 0.x version; if you install by hand, use `uv pip install "tokenizers<1"`.

**Will Blurb write something inappropriate?** It can. The dataset is the Steam store as it is, and adult games weren't filtered out (Steam moderates its own store). Chapter 3.2 warns about it, and the Bluesky bot filters its posts.

**Blurb wrote a game that already exists.** Small models memorize, especially short, common names. The Bluesky bot in Chapter 5.4 checks every name against the real list before it posts.

**Where is the dataset?** Only on [Hugging Face](https://huggingface.co/datasets/FronkonGames/steam-games-dataset). It's about 1 GB, too big for GitHub. `prepare_games.py` downloads it for you, or follow Chapter 3.2.

## License and credits

The code in this repository is MIT licensed: see [LICENSE](LICENSE). Copyright (c) 2026 Martin Bustos Roman, Fronkon Games.

Written by Martin Bustos Roman ([Fronkon Games](https://github.com/FronkonGames)). The Steam text in the dataset belongs to each game's publisher.

The book stands on the shoulders of Andrej Karpathy's [microGPT](https://karpathy.github.io/2026/02/12/microgpt/), Sebastian Raschka's [LLMs from Scratch](https://github.com/rasbt/LLMs-from-scratch) and Stanford's [CS336](https://cs336.stanford.edu/).
