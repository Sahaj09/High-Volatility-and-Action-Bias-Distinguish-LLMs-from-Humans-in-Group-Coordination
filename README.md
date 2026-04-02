# High Volatility and Action Bias Distinguish LLMs from Humans in Group Coordination

This project allows you to run group coordination games with various LLMs as players and analyze the results. You can create homogeneous groups (all players using the same model) or heterogeneous groups (players using different models).

## Installation

```bash
pip install -r requirements.txt
```

## Running Experiments

Set your API keys in `main.py` in the `api_key_dict` dictionary (keys: `claude`, `google`, `deepseek`). To run Llama, you need a local [ollama](https://ollama.com/) server running with the `llama3.3:70b-instruct-fp16` model pulled.

```bash
python main.py [options]
```

### Model Reference

| Model Name     | API Model             |
|----------------|------------------------|
| sonnet         | Claude 3.7 Sonnet      |
| gemini         | Gemini Flash 2.0       |
| llama          | Llama 3.3 70B          |
| deepseek       | Deepseek R1            |
| deepseek_v3    | Deepseek V3            |

### Arguments

#### Required -
- `--day_number DAY`: Human experiments were conducted across days, with each day having a different number of players and a list of numbers for the games to be played across the experiment. DAY specifies the list of numbers to be used during the experiment, and the number of players based on the human experiment data.

- Model Selection (choose one)
  - `--model_name MODEL_NAME`: Uses the same model for all players. Number of players in the game will be decided based on the day number.
    - Choices: "sonnet", "gemini", "llama", "deepseek", "deepseek_v3"
  - `--model_name_list MODEL_NAME_1 MODEL_NAME_2 ...`: Use different models for each player. Models listed determine the number of players. This number should match the number of players based on the day number.
    - Choices: "sonnet", "gemini", "llama", "deepseek_v3" (note: "deepseek" / R1 is not supported in heterogeneous mode)

#### Optional -
- `--seed SEED`: Random seed for generating mystery numbers (default: 1)
- `--prompt_type TYPE`: Type of prompt to use (default: zero-shot)
  - Choices: zero-shot, zero-shot-cot
- `--log_path PATH`: Directory where logs will be saved (default: current directory)

- Temperature Control (choose one, or ignore to use default model temperature values mentioned in the paper)
  - `--temperature TEMP`: Same temperature to use for all players
  - `--temperature_list TEMP_1 TEMP_2 ...`: List of temperatures to use (should match number of players)

### Experiment Examples

```bash
# Run a game with the setup equivalent to the experiment conducted on the 3rd day (which had 3-players) using Llama 3.3 70B
python main.py --model_name "llama" --day_number 3 --seed 42 --prompt_type "zero-shot"

# Run a game with the setup equivalent to the experiment conducted on the 3rd day (which had 3-players) using different models and save the logs to a specified path
python main.py --model_name_list "gemini" "deepseek_v3" "llama" --day_number 3 --seed 123 --prompt_type "zero-shot-cot" --log_path "./log"

# Run a game with the same model but different temperatures for each player
python main.py --model_name "sonnet" --day_number 3 --temperature_list 0.3 0.7 1.0 --seed 42

# Run a game with different models and a uniform temperature
python main.py --model_name_list "gemini" "llama" "deepseek_v3" --day_number 3 --temperature 0.5 --seed 42
```

## Running Analysis

Analysis pipeline that generates all tables, plots, and statistical analyses from experiment log files.

```bash
python Analysis.py [--only STEP] [--condition NAME] [--day N] [--feedback TYPE] [--list]
```

| Argument | Description |
|---|---|
| `--only STEP` | Run a single pipeline step (see below). Omit to run everything. |
| `--condition NAME` | Restrict to one condition (e.g. `small_group_zero_shot`). |
| `--day N` | Day number for gameplay plots. |
| `--feedback TYPE` | `numerical` or `directional` for gameplay plots. |
| `--list` | Print available conditions and exit. |

### Pipeline Steps (`--only`)

| Step | Output |
|---|---|
| `tables` | Markdown tables of mean/std rounds to solution per model |
| `plots` | Scatter + fit plots (rounds vs game number, response to feedback), decision traces, proportion-of-change |
| `histograms` | Per-condition decision value and switch magnitude histograms |
| `combined-histograms` | Grid histograms merging small/medium/large groups |
| `combined-feedback` | Combined response-to-feedback grid (directional + numerical, split by prompt) |
| `combined-rounds` | Combined rounds-to-solution grid (3x3 main + 1x3 numerical CoT) |
| `slopes` | Per-run learning slopes (rounds vs game number) with bootstrap CIs |
| `reaction-slopes` | Per-condition reaction slopes (group reaction vs disparity) for directional and numerical feedback |
| `temperature` | Temperature ablation tables and plots |
| `gameplay` | Gameplay grids: one row per model, one column per game |
| `coordination` | Game-level coordination metrics, CSVs, and signature scatter plots |
| `roles` | Numerical stay profiles, feedback change profiles, stay extremes |

### Analysis Examples

```bash
# Run everything
python Analysis.py

# Generate combined response-to-feedback plots
python Analysis.py --only combined-feedback

# Reaction slope analysis (over/under-reaction to feedback)
python Analysis.py --only reaction-slopes

# Gameplay plots for a specific day
python Analysis.py --only gameplay --condition small_group_zero_shot --day 3

# Learning slope analysis with bootstrap CIs
python Analysis.py --only slopes
```

## Data Layout

```
LLM_Responses_And_Gameplay_Information/LLM_Responses/
  {condition}/{Model}/{run_id}/
    log_file.json
    log_file.log
```

- The `.json` files contain game information used for analysis, and the `.log` files contain the **text outputs from the models**.
- Games alternate between **directional** (even indices: "too high"/"too low") and **numerical** (odd indices: "too high by X") feedback.
- Gameplay plots for all experiments can be found in `LLM_Responses_And_Gameplay_Information/Game_Plots/`. Analysis-generated plots are also saved there as PDFs.
