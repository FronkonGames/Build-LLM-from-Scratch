<p align="center"><img src="media/title.png"/>
Public companion to the book by Martin Bustos Roman.
</p>
<br>

This repository holds the material the book points you to: quest code, chapter scripts and other public extras. The chapters themselves stay in the book.

You start from zero Python and finish with a model trained on '[Steam Games Dataset](https://huggingface.co/datasets/FronkonGames/steam-games-dataset)', that creates original video game ideas.

## What's here

**[code/](https://github.com/FronkonGames/Build-LLM-from-Scratch/tree/main/code)** is every quest from the book. The script name is the one the quest tells you to create. A quest with a "Challenge Yourself" section also has `challenge.py`.

### Section 1. Python

| Chapter | Script | What it does |
| --- | --- | --- |
| [1.0](https://github.com/FronkonGames/Build-LLM-from-Scratch/tree/main/code/section_1/chapter_1_0) | [hello_funny.py](https://github.com/FronkonGames/Build-LLM-from-Scratch/blob/main/code/section_1/chapter_1_0/hello_funny.py) | Prints a joke. Also in this folder: [ascii_art.py](https://github.com/FronkonGames/Build-LLM-from-Scratch/blob/main/code/section_1/chapter_1_0/ascii_art.py) and [personalized_message.py](https://github.com/FronkonGames/Build-LLM-from-Scratch/blob/main/code/section_1/chapter_1_0/personalized_message.py). |
| [1.1](https://github.com/FronkonGames/Build-LLM-from-Scratch/tree/main/code/section_1/chapter_1_1) | [manual_game_name_generator.py](https://github.com/FronkonGames/Build-LLM-from-Scratch/blob/main/code/section_1/chapter_1_1/manual_game_name_generator.py) | Builds a game name from a prefix, a core, and a suffix, then scores it. [challenge.py](https://github.com/FronkonGames/Build-LLM-from-Scratch/blob/main/code/section_1/chapter_1_1/challenge.py) asks you for the three parts. |
| [1.2](https://github.com/FronkonGames/Build-LLM-from-Scratch/tree/main/code/section_1/chapter_1_2) | [game_name_filter.py](https://github.com/FronkonGames/Build-LLM-from-Scratch/blob/main/code/section_1/chapter_1_2/game_name_filter.py) | Uses `if` and loops to accept or reject names. [challenge.py](https://github.com/FronkonGames/Build-LLM-from-Scratch/blob/main/code/section_1/chapter_1_2/challenge.py) scores a whole list. |
| [1.3](https://github.com/FronkonGames/Build-LLM-from-Scratch/tree/main/code/section_1/chapter_1_3) | [mini_steam_catalog.py](https://github.com/FronkonGames/Build-LLM-from-Scratch/blob/main/code/section_1/chapter_1_3/mini_steam_catalog.py) | A small catalog of games in lists and dictionaries. [challenge.py](https://github.com/FronkonGames/Build-LLM-from-Scratch/blob/main/code/section_1/chapter_1_3/challenge.py) adds, filters, and ranks them. |
| [1.4](https://github.com/FronkonGames/Build-LLM-from-Scratch/tree/main/code/section_1/chapter_1_4) | [clean_utilities.py](https://github.com/FronkonGames/Build-LLM-from-Scratch/blob/main/code/section_1/chapter_1_4/clean_utilities.py) | Shared functions for titles, prices, dice, and damage. [challenge.py](https://github.com/FronkonGames/Build-LLM-from-Scratch/blob/main/code/section_1/chapter_1_4/challenge.py) uses them in one fight. |
| [1.5](https://github.com/FronkonGames/Build-LLM-from-Scratch/tree/main/code/section_1/chapter_1_5) | [game_generator_oop.py](https://github.com/FronkonGames/Build-LLM-from-Scratch/blob/main/code/section_1/chapter_1_5/game_generator_oop.py) | The name generator as a class. [challenge.py](https://github.com/FronkonGames/Build-LLM-from-Scratch/blob/main/code/section_1/chapter_1_5/challenge.py) makes ten names and saves them. |
| [1.6](https://github.com/FronkonGames/Build-LLM-from-Scratch/tree/main/code/section_1/chapter_1_6) | [save_load_names.py](https://github.com/FronkonGames/Build-LLM-from-Scratch/blob/main/code/section_1/chapter_1_6/save_load_names.py) | Loads and saves names, and survives a missing file. [challenge.py](https://github.com/FronkonGames/Build-LLM-from-Scratch/blob/main/code/section_1/chapter_1_6/challenge.py) adds search, backups, and CSV. |
| [1.7](https://github.com/FronkonGames/Build-LLM-from-Scratch/tree/main/code/section_1/chapter_1_7) | [visualize_words.py](https://github.com/FronkonGames/Build-LLM-from-Scratch/blob/main/code/section_1/chapter_1_7/visualize_words.py) | Counts words and draws the chart. [challenge.py](https://github.com/FronkonGames/Build-LLM-from-Scratch/blob/main/code/section_1/chapter_1_7/challenge.py) adds the length histogram and the coverage curve. |
| [1.8](https://github.com/FronkonGames/Build-LLM-from-Scratch/tree/main/code/section_1/chapter_1_8) | [line_fitter.py](https://github.com/FronkonGames/Build-LLM-from-Scratch/blob/main/code/section_1/chapter_1_8/line_fitter.py) | Searches for the line that best fits a few dots. [challenge.py](https://github.com/FronkonGames/Build-LLM-from-Scratch/blob/main/code/section_1/chapter_1_8/challenge.py) nudges the line, then fits a plane. |

### Section 2. Your First Brain

| Chapter | Script | What it does |
| --- | --- | --- |
| [2.0](https://github.com/FronkonGames/Build-LLM-from-Scratch/tree/main/code/section_2/chapter_2_0) | [first_neuron.py](https://github.com/FronkonGames/Build-LLM-from-Scratch/blob/main/code/section_2/chapter_2_0/first_neuron.py) | One neuron that scores how exciting a game name sounds. [challenge.py](https://github.com/FronkonGames/Build-LLM-from-Scratch/blob/main/code/section_2/chapter_2_0/challenge.py) adds a third feature and a two-layer network. |
| [2.1](https://github.com/FronkonGames/Build-LLM-from-Scratch/tree/main/code/section_2/chapter_2_1) | [gradient_descent.py](https://github.com/FronkonGames/Build-LLM-from-Scratch/blob/main/code/section_2/chapter_2_1/gradient_descent.py) | Trains a line by walking the loss downhill. [challenge.py](https://github.com/FronkonGames/Build-LLM-from-Scratch/blob/main/code/section_2/chapter_2_1/challenge.py) tries three learning rates and noisy data. |
| [2.2](https://github.com/FronkonGames/Build-LLM-from-Scratch/tree/main/code/section_2/chapter_2_2) | [autograd_engine.py](https://github.com/FronkonGames/Build-LLM-from-Scratch/blob/main/code/section_2/chapter_2_2/autograd_engine.py) | A tiny autograd engine, then a neuron trained with it. [challenge.py](https://github.com/FronkonGames/Build-LLM-from-Scratch/blob/main/code/section_2/chapter_2_2/challenge.py) adds Adam and a three-input neuron. |
| [2.3](https://github.com/FronkonGames/Build-LLM-from-Scratch/tree/main/code/section_2/chapter_2_3) | [pytorch_bridge.py](https://github.com/FronkonGames/Build-LLM-from-Scratch/blob/main/code/section_2/chapter_2_3/pytorch_bridge.py) | The same classifier written with PyTorch. [challenge.py](https://github.com/FronkonGames/Build-LLM-from-Scratch/blob/main/code/section_2/chapter_2_3/challenge.py) compares SGD and Adam, then saves the model. |
| [2.4](https://github.com/FronkonGames/Build-LLM-from-Scratch/tree/main/code/section_2/chapter_2_4) | [csv_detective.py](https://github.com/FronkonGames/Build-LLM-from-Scratch/blob/main/code/section_2/chapter_2_4/csv_detective.py) | Reads a game CSV with plain Python and with Pandas. [challenge.py](https://github.com/FronkonGames/Build-LLM-from-Scratch/blob/main/code/section_2/chapter_2_4/challenge.py) counts genres and merges two files. |

... TODO