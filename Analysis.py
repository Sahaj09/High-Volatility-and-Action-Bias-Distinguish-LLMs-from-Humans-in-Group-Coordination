# %%
from __future__ import annotations

from matplotlib import pyplot as plt
from matplotlib import colors as mcolors
from matplotlib.lines import Line2D
import numpy as np
import json
import os
import re
from pathlib import Path
from tabulate import tabulate
from typing import Optional

import pandas as pd



plt.rc('figure', dpi=300)

plt.rcParams.update({
    'font.size': 13,           # Base font size
    'legend.frameon': False,
    'legend.fontsize': 11,     # Legend text size
    'legend.title_fontsize': 12  # Legend title size
})


colors = [
    "#E69F00",  # orange
    "#D55E00",  # red,
    "#0096A5", # teal
    #"#56B4E9",  # sky blue
    "#009E73",  # green
    
    "#CC79A7",  # pink
    "#D4C86A",  # yellow "#F0E442"
    "#9370DB",  # purple
]

# MODEL_TO_COLOR = {"Humans": 3,
#                   "Llama 3.3": 4,
#                   "Gemini 2.0 Flash": 2,
#                   "Deepseek-V3": 1,
#                   "Deepseek-R1": 0,
#                   "Mixed": 5,
#                   "Deepseek-V3.1":6}

MODEL_TO_COLOR = {"Humans": 3,
                  "Llama 3.3": 4,
                  "Gemini 2.0 Flash": 2,
                  "Deepseek-V3": 1,
                  "Mixed": 5,
                  "Deepseek-V3.1-T":0}

MODEL_MARKER = {
    "Humans": "o",
    "Deepseek-V3": "s",
    "Deepseek-V3.1-T": "P",
    "Gemini 2.0 Flash": "D",
    "Llama 3.3": "^",
    "Mixed": "X",
}

GROUP_BLEND = {
    "Small": 0.55,
    "Medium": 0.3,
    "Large": 0.0,
}


def model_color(model: str) -> str:
    return colors[MODEL_TO_COLOR.get(model, 0)]


def blend_with_white(color: str, amount: float) -> tuple[float, float, float]:
    base = np.asarray(mcolors.to_rgb(color))
    white = np.ones(3)
    return tuple(base * (1 - amount) + white * amount)


def to_numeric(value):
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)) and np.isfinite(value):
        if float(value).is_integer():
            return int(float(value))
        return float(value)
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            try:
                f = float(value)
                if np.isfinite(f):
                    return int(f) if f == int(f) else f
            except ValueError:
                pass
    return np.nan


def clean_sequence(seq):
    return [to_numeric(value) for value in seq]


def is_int(string):
    # This function checks if a string can be converted to an integer.
    try:
        int(string)
        return True
    except ValueError:
        return False

def get_decisions_from_json(file_path:str):
    # This function reads the JSON file and extracts the decisions and mystery number.
    with open(file_path, 'r') as file:
        data = json.load(file)
        # print(data)
    return {"decisions": data["model_outcomes"], "mystery_number": data["random_chosen_number_across_games"]}


def get_data_in_dict(folder_path: str):
    # This function reads the JSON files from the specified folder structure and organizes the data into a nested dictionary.

    data_dict = {i:{j:get_decisions_from_json(os.path.join(folder_path,i,j,"log_file.json")) for j in sorted(os.listdir(os.path.join(folder_path, i))) if not j.startswith(".")} for i in sorted(os.listdir(folder_path)) if not i.startswith(".")}


    """
    data_dict = {
    model_1:
        {model_run:
            {
            decisions:[{'A':[1,2,...], ..}, ..],
            mystery_number: [4,5,...] 
            }
        }, 
        ...
    }
    """

    for model in data_dict:
        for model_run in data_dict[model]:
            decisions_dict = {i:[] for i in data_dict[model][model_run]["decisions"][0].keys()}
            for round in range(len(data_dict[model][model_run]["decisions"])):
                for player in data_dict[model][model_run]["decisions"][round]:
                    # added this if condition
                    # print()
                    # print(data_dict[model][model_run]["decisions"][round].keys())
                    # print(player)
                    # print(model)
                    # print(model_run)
                    # print(round)
                    # print(decisions_dict.keys())
                    decisions_dict[player].append(data_dict[model][model_run]["decisions"][round][player])

            data_dict[model][model_run]["decisions_dict"] = decisions_dict
            
            data_dict[model][model_run]["length_of_directional_rounds"] = [len(data_dict[model][model_run]["decisions_dict"]["A"][i]) for i in range(0,len(data_dict[model][model_run]["decisions_dict"]["A"])) if i%2==0]
            data_dict[model][model_run]["length_of_numerical_rounds"] = [len(data_dict[model][model_run]["decisions_dict"]["A"][i]) for i in range(0,len(data_dict[model][model_run]["decisions_dict"]["A"])) if i%2!=0]
            del data_dict[model][model_run]["decisions"] 

    # print(json.dumps(data_dict, indent=4, sort_keys=True))
    return data_dict

def create_padded_array(list_of_rows):
    # This function takes a list of lists and pads them to create a 2D numpy array with NaN values for missing entries.
    
    max_len = 5 #max(len(row) for row in list_of_rows)
    list_of_rows = [i[:max_len] for i in list_of_rows]
    
    # Create a padded array filled with NaN values
    padded_array = np.full((len(list_of_rows), max_len), np.nan)
    
    # Fill in the actual values
    for i, row in enumerate(list_of_rows):
        padded_array[i, :len(row)] = row
    
    return padded_array

def calculate_averages_std_across_runs_for_each_model(data_dict: dict):
    # This function calculates the mean and standard deviation of the lengths of directional and numerical rounds across runs for each model.

    mean_std_dict = {i:{"directional": {}, "numerical": {}} for i in data_dict.keys()}
    mean_std_across_rounds_dict = {i:{"directional": {}, "numerical": {}} for i in data_dict.keys()}
    for m in data_dict: # m is model
        list_mean_length_directional=[]
        list_mean_length_numerical =[]
        list_length_decisions_across_rounds_directional = []
        list_length_decisions_across_rounds_numerical = []
        for r in data_dict[m]: # r is runs
            # print(f"{len(data_dict[m][r]['length_of_directional_rounds'])=}")
            if len(data_dict[m][r]['length_of_directional_rounds'])>5:
                data_dict[m][r]['length_of_directional_rounds'] = data_dict[m][r]['length_of_directional_rounds'][:5]
            if len(data_dict[m][r]['length_of_numerical_rounds'])>5:
                data_dict[m][r]['length_of_numerical_rounds'] = data_dict[m][r]['length_of_numerical_rounds'][:5]

            list_mean_length_directional+=[np.mean(data_dict[m][r]['length_of_directional_rounds'])]
            list_mean_length_numerical+= [np.mean(data_dict[m][r]['length_of_numerical_rounds'])]
            list_length_decisions_across_rounds_directional.append(data_dict[m][r]['length_of_directional_rounds'])
            list_length_decisions_across_rounds_numerical.append(data_dict[m][r]['length_of_numerical_rounds'])
        
        # print(list_mean_length_directional)
        # print(list_mean_length_numerical)
        # print()
        # print(list_length_decisions_across_rounds_directional)
        # print()
        # print(list_length_decisions_across_rounds_numerical)
        # break
        # print(len(list_mean_length_directional))
        
        mean_std_dict[m]["directional"]["mean"] = np.mean(list_mean_length_directional)
        mean_std_dict[m]["directional"]["std"] = np.std(list_mean_length_directional, ddof=1)

        mean_std_dict[m]["numerical"]["mean"] = np.mean(list_mean_length_numerical)
        mean_std_dict[m]["numerical"]["std"] = np.std(list_mean_length_numerical, ddof=1)

        # print(f"{list_length_decisions_across_rounds_directional=}")
        # print(f"{list_length_decisions_across_rounds_numerical=}")

        try:
            mean_std_across_rounds_dict[m]["directional"]["mean"] = np.mean(list_length_decisions_across_rounds_directional,
                                                                            axis=0)
            mean_std_across_rounds_dict[m]["directional"]["std"] = np.std(list_length_decisions_across_rounds_directional, 
                                                                        axis=0, ddof=1)

            mean_std_across_rounds_dict[m]["numerical"]["mean"] = np.mean(list_length_decisions_across_rounds_numerical, axis=0)
            mean_std_across_rounds_dict[m]["numerical"]["std"] = np.std(list_length_decisions_across_rounds_numerical, axis=0, ddof=1)
        except Exception as e:
            # print(f"for model {m} got the error - {e}")
            list_length_decisions_across_rounds_directional = create_padded_array(list_length_decisions_across_rounds_directional)
            list_length_decisions_across_rounds_numerical = create_padded_array(list_length_decisions_across_rounds_numerical)
            # print(f"after padding - {list_length_decisions_across_rounds_directional=}")
            # print(f"after padding - {list_length_decisions_across_rounds_numerical=}")
            
            mean_std_across_rounds_dict[m]["directional"]["mean"] = np.nanmean(list_length_decisions_across_rounds_directional,
                                                                            axis=0)
            mean_std_across_rounds_dict[m]["directional"]["std"] = np.nanstd(list_length_decisions_across_rounds_directional, 
                                                                        axis=0, ddof=1)

            mean_std_across_rounds_dict[m]["numerical"]["mean"] = np.nanmean(list_length_decisions_across_rounds_numerical, axis=0)
            mean_std_across_rounds_dict[m]["numerical"]["std"] = np.nanstd(list_length_decisions_across_rounds_numerical, axis=0, ddof=1)


    
    return mean_std_dict, mean_std_across_rounds_dict



def get_table_for_mean_std(mean_std: dict):
    # This function creates a markdown table from the mean and standard deviation data for each model.
    table_data = []
    for model, metrics in mean_std.items():
        row = [model, 
            metrics['numerical']['mean'], 
            metrics['numerical']['std'],
            metrics['directional']['mean'], 
            metrics['directional']['std'],]
        table_data.append(row)

    headers = ['Model', 'Numerical_Mean', 'Numerical_Std', 'Directional_Mean', 'Directional_Std']
    markdown_table2 = tabulate(table_data, headers=headers, tablefmt='pipe')
    # print("\nAlternative format:")
    print(markdown_table2)


def get_table_for_intercept_and_slope(slope_intercept_dict: dict):
    # This function creates a markdown table from the slope and intercept data for each model.
    table_data = []
    for model, metrics in slope_intercept_dict.items():
        row = [model, 
            metrics['numerical']['a'], 
            metrics['numerical']['b'],
            metrics['directional']['a'], 
            metrics['directional']['b'],]
        table_data.append(row)

    headers = ['Model', 'Numerical_Intercept', 'Numerical_Slope', 'Directional_Intercept', 'Directional_Slope']
    markdown_table2 = tabulate(table_data, headers=headers, tablefmt='pipe')
    # print("\nAlternative format:")
    print(markdown_table2)


def get_plot_mean_across_rounds(mean_std_across_rounds, plots_dir: str, legend_font_size: Optional[int] = None):
    # This function generates scatter plots for the mean number of rounds taken to reach a solution across different games for each model. (Eg. Figure 3(a) in the paper)
    
    os.makedirs(plots_dir, exist_ok=True)
    for color_index, i in enumerate(mean_std_across_rounds):
        
        indices = [k for k in range(1,len(mean_std_across_rounds[i]["directional"]["mean"])+1)]
        values = mean_std_across_rounds[i]["directional"]["mean"]
        plt.scatter(indices, values, color = colors[MODEL_TO_COLOR[i]], alpha = 0.3)
        b, a = np.polyfit(indices, values, deg=1)
        xseq = np.linspace(1,5, num=5)
        plt.plot(xseq, a + b * xseq, color = colors[MODEL_TO_COLOR[i]], lw=2.5, label = i)
    

    plt.yticks(range(0,16))
    plt.xticks(range(1,6))
    plt.xlabel("Game Number")
    plt.ylabel("Average Rounds for Solution")
    plt.title("Directional Feedback")
    plt.legend(fontsize = legend_font_size)
    plt.savefig(os.path.join(plots_dir, "directional_feedback.pdf"), dpi=300, bbox_inches = 'tight')
    # plt.show()
    plt.clf()


    for color_index, i in enumerate(mean_std_across_rounds):
        # print(len(mean_std_across_rounds[i]["numerical"]["mean"])+1)
        indices = [k for k in range(1,len(mean_std_across_rounds[i]["numerical"]["mean"])+1)]
        values = mean_std_across_rounds[i]["numerical"]["mean"]
        plt.scatter(indices, values, color = colors[MODEL_TO_COLOR[i]], alpha = 0.3)
        b, a = np.polyfit(indices, values, deg=1)
        xseq = np.linspace(1,5, num=5)
        plt.plot(xseq, a + b * xseq, color = colors[MODEL_TO_COLOR[i]], lw=2.5, label = i)
    

    plt.yticks(range(0,16))
    plt.xticks(range(1,6))
    plt.xlabel("Game Number")
    plt.ylabel("Average Rounds for Solution")
    plt.title("Numerical Feedback")
    plt.legend(fontsize = legend_font_size)
    plt.savefig(os.path.join(plots_dir, "numerical_feedback.pdf"), dpi=300, bbox_inches = 'tight')
    # plt.show()
    plt.clf()


def calculate_response_to_feedback(mystery_number_list:list[int], decisions_dict: dict[str,list[int]]):
    # This function calculates the response to feedback for both directional and numerical decisions. (Eg. Figure 3(b) in the paper)

    numerical_decisions = {i:[] for i in decisions_dict.keys()}
    numerical_mystery_number_list = []
    directional_decisions = {i:[] for i in decisions_dict.keys()}
    directional_mystery_number_list = []

    for index in range(0, len(mystery_number_list)):
        if index%2==0:
            directional_mystery_number_list.append(mystery_number_list[index])
        else:
            numerical_mystery_number_list.append(mystery_number_list[index])

    
    for player in decisions_dict:
        for game_number in range(0, len(decisions_dict[player])):
            if game_number%2==0:
                directional_decisions[player].append(decisions_dict[player][game_number])
                # directional_mystery_number_list.append(mystery_number_list[game_number])
            else:
                numerical_decisions[player].append(decisions_dict[player][game_number])
                # numerical_mystery_number_list.append(mystery_number_list[game_number])
    
    dir_response_feedback = []
    dir_group_reaction =[]

    for game_number in range(0, len(directional_mystery_number_list)):
        # print(game_number)
        # print(len(directional_decisions['A']))
        for i in range(1,len(directional_decisions['A'][game_number])):
            total_sum_previous_round = 0
            total_sum_new_round = 0
            for player in directional_decisions:
                if is_int(directional_decisions[player][game_number][i-1]):
                    total_sum_previous_round+=directional_decisions[player][game_number][i-1]
                if is_int(directional_decisions[player][game_number][i]):
                    total_sum_new_round+=directional_decisions[player][game_number][i]
            x = total_sum_previous_round - directional_mystery_number_list[game_number]
            y = total_sum_new_round - total_sum_previous_round
            dir_response_feedback.append(x)
            dir_group_reaction.append(y)
    
    num_response_feedback = []
    num_group_reaction = []

    for game_number in range(0, len(numerical_mystery_number_list)):
        for i in range(1,len(numerical_decisions['A'][game_number])):
            total_sum_previous_round = 0
            total_sum_new_round = 0
            for player in numerical_decisions:
                if is_int(numerical_decisions[player][game_number][i-1]):
                    total_sum_previous_round+=numerical_decisions[player][game_number][i-1]
                if is_int(numerical_decisions[player][game_number][i]):
                    total_sum_new_round+=numerical_decisions[player][game_number][i]
            x = total_sum_previous_round - numerical_mystery_number_list[game_number]
            y = total_sum_new_round - total_sum_previous_round
            num_response_feedback.append(x)
            num_group_reaction.append(y)
    
    return dir_response_feedback, dir_group_reaction, num_response_feedback, num_group_reaction


def get_plot_response_to_feedback(data_dict, plots_dir: str, legend_font_size: Optional[int] = None):
    # This function generates scatter plots for the response to feedback for both directional and numerical decisions. (Eg. Figure 3(b) in the paper)

    os.makedirs(plots_dir, exist_ok=True)
    

    dir_response = {i:[] for i in data_dict}
    dir_reaction = {i:[] for i in data_dict}
    num_response = {i:[] for i in data_dict}
    num_reaction = {i:[] for i in data_dict}

    for model in data_dict:
        for run in data_dict[model]:
            d_res, dir_reac, num_res, num_reac = calculate_response_to_feedback(data_dict[model][run]['mystery_number'],
                                                                                data_dict[model][run]['decisions_dict'])
            dir_response[model]+=d_res
            dir_reaction[model]+=dir_reac
            num_response[model]+=num_res
            num_reaction[model]+=num_reac
    
    min_seq = min(min(dir_response[model]) for model in data_dict)
    max_seq = max(max(dir_response[model]) for model in data_dict)

    # print(dir_response['gemini'])
    # print(dir_response.values())
    slope_intercept_dict = {mmm:{} for mmm in data_dict}

    for color_index, model in enumerate(data_dict):
        plt.scatter(dir_response[model], dir_reaction[model], color = colors[MODEL_TO_COLOR[model]], alpha = 0.3, s=5)
        b, a = np.polyfit(dir_response[model], dir_reaction[model], deg=1)
        slope_intercept_dict[model]['directional'] = {}
        slope_intercept_dict[model]['directional']['a'] = a
        slope_intercept_dict[model]['directional']['b'] = b
        # min_seq, max_seq = np.min(dir_response[model]), np.max(dir_response[model])
        xseq = np.linspace(min_seq, max_seq+1, num = max_seq - min_seq +1)
        plt.plot(xseq, a + b * xseq, color = colors[MODEL_TO_COLOR[model]], lw=1.5, label = model)
    # print(max_seq)
    # print(min_seq)
    # print(len(xseq))
    

    plt.plot(xseq, -xseq, color = 'k', lw=1.5, linestyle='--')
    plt.xlabel("Numeric Disparity")
    plt.ylabel("Group Reaction")
    plt.title("Directional Feedback")
    plt.legend(fontsize = legend_font_size)
    plt.savefig(os.path.join(plots_dir, "directional_feedback.pdf"), dpi=300, bbox_inches = 'tight')
    # plt.show()
    plt.clf()

    min_seq = min(min(num_response[model]) for model in data_dict)
    max_seq = max(max(num_response[model]) for model in data_dict)

    # min_seq, max_seq = min(min(num_response.values())), max(max(num_response.values()))
    
    for color_index, model in enumerate(data_dict):
        plt.scatter(num_response[model], num_reaction[model], color = colors[MODEL_TO_COLOR[model]], alpha = 0.3, s=5)
        b, a = np.polyfit(num_response[model], num_reaction[model], deg=1)
        slope_intercept_dict[model]['numerical'] = {}
        slope_intercept_dict[model]['numerical']['a'] = a
        slope_intercept_dict[model]['numerical']['b'] = b
        # min_seq, max_seq = np.min(num_response[model]), np.max(num_response[model])
        xseq = np.linspace(min_seq, max_seq+1, num=max_seq - min_seq +1)
        plt.plot(xseq, a + b * xseq, color = colors[MODEL_TO_COLOR[model]], lw=1.5, label = model)
    
    
    
    plt.plot(xseq, -xseq, color = 'k', lw=1.5, linestyle='--')
    plt.xlabel("Numeric Response")
    plt.ylabel("Group Reaction")
    plt.title("Numerical Feedback")
    plt.legend(fontsize = legend_font_size)
    plt.savefig(os.path.join(plots_dir, "numerical_feedback.pdf"), dpi=300, bbox_inches = 'tight')
    # plt.show()
    plt.clf()

    return slope_intercept_dict


def _plot_single_game(decisions_by_all_players, sum_across_rounds, mystery_number, file_path):
    # Helper to plot a single game's round-by-round decisions (NeurIPS style).
    from matplotlib.lines import Line2D
    import matplotlib.cm as cm

    fig, ax = plt.subplots(figsize=(6, 4))

    n_players = len(decisions_by_all_players)
    player_cmap = cm.get_cmap('tab20', max(n_players, 2))

    # Individual player lines
    for idx, player_decisions in enumerate(decisions_by_all_players):
        ax.plot(player_decisions, linestyle='--', linewidth=1.0, alpha=0.45,
                color=player_cmap(idx), marker='o', markersize=3, zorder=1)

    # Group sum line
    ax.plot(range(len(sum_across_rounds)), sum_across_rounds,
            color='#2166AC', linewidth=2.5, marker='s', markersize=5, zorder=3, label='Group Sum')

    # Mystery number target line
    ax.axhline(y=mystery_number, color='#B2182B', linewidth=2.0, linestyle='-', zorder=2, label='Target')

    # Shaded region between group sum and target
    ax.fill_between(range(len(sum_across_rounds)), sum_across_rounds, mystery_number,
                    color='#2166AC', alpha=0.07, zorder=0)

    ax.set_ylim([0, 150])
    ax.set_xlim([0, len(sum_across_rounds) - 1])
    tick_positions = range(len(sum_across_rounds))
    ax.set_xticks(tick_positions)
    ax.set_xticklabels([i + 1 for i in tick_positions], rotation=30, ha='right')
    ax.set_xlabel('Round Number', fontsize=18)
    ax.set_ylabel('Guess Value, Group Sum', fontsize=18)
    ax.tick_params(axis='both', labelsize=15)

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(True, axis='y', alpha=0.2, linewidth=0.5)

    fig.savefig(file_path, dpi=300, bbox_inches='tight')
    plt.close(fig)


def _save_game_plots_legend(plot_dir: str):
    """Save a standalone horizontal legend figure for the game plots."""
    from matplotlib.lines import Line2D

    legend_handles = [
        Line2D([0], [0], color='grey', linestyle='--', linewidth=1.0, alpha=0.6,
               marker='o', markersize=3, label='Individual Guesses'),
        Line2D([0], [0], color='#2166AC', linewidth=2.5, marker='s', markersize=5, label='Group Sum'),
        Line2D([0], [0], color='#B2182B', linewidth=2.0, linestyle='-', label='Target'),
    ]

    fig, ax = plt.subplots(figsize=(6, 0.4))
    ax.axis('off')
    ax.legend(handles=legend_handles, loc='center', ncol=3, fontsize=11,
              frameon=False, borderpad=0, columnspacing=1.5)
    fig.savefig(os.path.join(plot_dir, "legend.pdf"), dpi=300, bbox_inches='tight')
    plt.close(fig)


def make_plots_for_rounds(data_dict: dict, plot_dir: str):
    # This function generates plots for the decisions made by all players across rounds for both directional and numerical feedback. (Eg. Figure 2 in the paper)

    original_params = plt.rcParams.copy()
    plt.rcParams.update({
        'font.size': 14,
        'font.family': 'serif',
        'mathtext.fontset': 'cm',
        'axes.linewidth': 0.8,
        'xtick.major.width': 0.8,
        'ytick.major.width': 0.8,
    })
    for model in data_dict:
        for run in data_dict[model]:
            temp_1=1
            temp_2=1
            for game_index in range(len(data_dict[model][run]['mystery_number'])):
                decisions_by_all_players =[]
                for player in data_dict[model][run]['decisions_dict']:
                    if "Nan" in data_dict[model][run]['decisions_dict'][player][game_index]:
                        data_dict[model][run]['decisions_dict'][player][game_index] = [np.nan for _ in range(0, len(data_dict[model][run]['decisions_dict'][player][game_index]))]
                    decisions_by_all_players.append(data_dict[model][run]['decisions_dict'][player][game_index])

                sum_across_rounds = np.nansum(decisions_by_all_players, axis=0)
                mystery_number = data_dict[model][run]['mystery_number'][game_index]

                if game_index%2==0:
                    feedback_type = "directional"
                    os.makedirs(os.path.join(plot_dir, model, run, feedback_type), exist_ok=True)
                    file_path = os.path.join(plot_dir, model, run, feedback_type, str(temp_1)+".pdf")
                    temp_1+=1
                else:
                    feedback_type = "numerical"
                    os.makedirs(os.path.join(plot_dir, model, run, feedback_type), exist_ok=True)
                    file_path = os.path.join(plot_dir, model, run, feedback_type, str(temp_2)+".pdf")
                    temp_2+=1

                _plot_single_game(decisions_by_all_players, sum_across_rounds, mystery_number, file_path)

    # Save a standalone legend figure
    _save_game_plots_legend(plot_dir)
    plt.rcParams.update(original_params)


def load_summary_csv(file_path):
    # This function reads a CSV file containing mean and standard error values and returns them as lists.

    data = pd.read_csv(file_path, index_col=0)
    
    # Extract mean and std into lists
    mean_list = data['mean'].tolist()
    std_err = data['SE'].tolist()
    return mean_list, std_err

def proportion_change_in_decisions(model_dict):
    # This function calculates the proportion of participants who changed their decisions across rounds for each model. (for Figure 4 in the paper)

    num_changed_decisions_list = []
    for run in model_dict:
        # print(run)
        for game_index in range(0, len(model_dict[run]["mystery_number"])):
            # print(game_index)
            number_changed_decisions = np.zeros(14)*np.nan
            length_of_game = len(model_dict[run]['decisions_dict']['A'][game_index])
            if length_of_game<2:
                continue
            for player in model_dict[run]['decisions_dict']:
                for round in range(1,length_of_game):
                    # print(f"{player=}")
                    # print(f"{round=}")
                    # print(f"{length_of_game=}")
                    # print(f"{game_index=}")
                    # print(f"{len(model_dict[run]['decisions_dict'][player][game_index])=}")
                    if model_dict[run]['decisions_dict'][player][game_index][round-1] != model_dict[run]['decisions_dict'][player][game_index][round] and is_int(model_dict[run]['decisions_dict'][player][game_index][round]) and is_int(model_dict[run]['decisions_dict'][player][game_index][round-1]):
                        number_changed_decisions[round-length_of_game]=1 if np.isnan(number_changed_decisions[round-length_of_game]) else number_changed_decisions[round-length_of_game]+1
            # print(number_changed_decisions)

            # TODO: check the following statement
            number_changed_decisions = number_changed_decisions/len([p for p in model_dict[run]['decisions_dict'].keys() if "Nan" not in model_dict[run]['decisions_dict'][p][game_index]])
            # print(number_changed_decisions)        
            num_changed_decisions_list.append(number_changed_decisions)
    
    return np.nanmean(num_changed_decisions_list, axis=0), np.nanstd(num_changed_decisions_list, axis=0, ddof=1)/np.sqrt(len(num_changed_decisions_list))






def calculate_proportion_change(data_dict: dict, plot_dir: str, legend_font_size: Optional[int] = None):
    # This function calculates the proportion of participants who changed their decisions across rounds for each model and generates a plot. (Eg. Figure 4 in the paper)
    original_params = plt.rcParams.copy()
    plt.rcParams.update({'font.size': 16, 'legend.fontsize': 14})

    os.makedirs(plot_dir, exist_ok=True)
    model_mean_proportion = {}
    model_std_proportion = {}
    
    for model in data_dict:
        model_mean_proportion[model], model_std_proportion[model] = proportion_change_in_decisions(data_dict[model])
    

    plt.figure(figsize=(8, 5))
    cnt=0
    for model, mean_values in model_mean_proportion.items():
        rounds = range(1,len(mean_values)+1)
        plt.errorbar(rounds, mean_values, yerr=model_std_proportion[model], color = colors[MODEL_TO_COLOR[model]], capsize=4, label=model, marker='o', linestyle='-')
        cnt+=1

    
    
    plt.ylim([0,1])
    plt.xticks(rounds, rounds[::-1])
    plt.xlabel("Rounds From Solution")
    plt.ylabel("Proportion of Participants Switching")
    
    plt.legend(fontsize=legend_font_size, loc='lower left')
    
    plt.savefig(os.path.join(plot_dir, 'proportion_change.pdf'), dpi=300, bbox_inches = 'tight')
    # plt.show()
    plt.close()

    plt.rcParams.update(original_params)



def histogram_of_decisions(model_dict):
    # This function list all the decisions

    decisions_list_directional = {}
    decisions_list_numerical = {}

    for run in model_dict:
        for game_index in range(0, len(model_dict[run]["mystery_number"])):
            
            # number_changed_decisions = np.zeros(14)*np.nan
            length_of_game = len(model_dict[run]['decisions_dict']['A'][game_index])
            num_of_players = len(model_dict[run]['decisions_dict'].keys())
            

            if num_of_players not in decisions_list_directional:
                decisions_list_directional[num_of_players] = []
            if num_of_players not in decisions_list_numerical:
                decisions_list_numerical[num_of_players] = []
            
            for player in model_dict[run]['decisions_dict']:
                # print(f"{model_dict[run]['decisions_dict'][player]=}") # [game_index][round]
                # print(f"{len(model_dict[run]['decisions_dict'][player])=}")
                if game_index%2==0:
                    decisions_list_directional[num_of_players].append(model_dict[run]['decisions_dict'][player][game_index])
                else:
                    decisions_list_numerical[num_of_players].append(model_dict[run]['decisions_dict'][player][game_index])
    
    flatten = lambda lst: [item for sublist in lst for item in sublist if isinstance(item, int) or isinstance(item, float)]

    assert decisions_list_directional.keys() == decisions_list_numerical.keys(), "Mismatch in player counts between directional and numerical decisions."

    for key in decisions_list_directional:
        decisions_list_directional[key] = flatten(decisions_list_directional[key])
        decisions_list_numerical[key] = flatten(decisions_list_numerical[key])

    return decisions_list_directional, decisions_list_numerical



def consecutive_diff(lst):
    assert len(lst) > 1, "List must contain at least two elements."
    assert all(isinstance(x, (int, float)) for x in lst), "All elements in the list must be numeric."
    
    # print([lst[i+1] - lst[i] for i in range(len(lst) - 1)])
    return [lst[i+1] - lst[i] for i in range(len(lst) - 1)]



def histogram_of_switch_magnitude(model_dict):
    # This function list all the decisions

    decisions_list_directional = {}
    decisions_list_numerical = {}

    for run in model_dict:
        for game_index in range(0, len(model_dict[run]["mystery_number"])):
            # number_changed_decisions = np.zeros(14)*np.nan
            length_of_game = len(model_dict[run]['decisions_dict']['A'][game_index])
            num_of_players = len(model_dict[run]['decisions_dict'].keys())
            

            if num_of_players not in decisions_list_directional:
                decisions_list_directional[num_of_players] = []
            if num_of_players not in decisions_list_numerical:
                decisions_list_numerical[num_of_players] = []
            
            for player in model_dict[run]['decisions_dict']:
                
                # Ensuring there are at least 2 rounds and all entries are numeric
                if length_of_game <= 1 or not all(isinstance(x, (int, float)) for x in model_dict[run]['decisions_dict'][player][game_index]):
                    continue
                else:
                    if game_index%2==0:
                        # print("check - \n ", consecutive_diff(model_dict[run]['decisions_dict'][player][game_index]))
                        decisions_list_directional[num_of_players].append(consecutive_diff(model_dict[run]['decisions_dict'][player][game_index]))
                    else:
                        decisions_list_numerical[num_of_players].append(consecutive_diff(model_dict[run]['decisions_dict'][player][game_index]))
    
    flatten = lambda lst: [item for sublist in lst for item in sublist if isinstance(item, int) or isinstance(item, float)]

    assert decisions_list_directional.keys() == decisions_list_numerical.keys(), "Mismatch in player counts between directional and numerical decisions."

    for key in decisions_list_directional:
        decisions_list_directional[key] = flatten(decisions_list_directional[key])
        decisions_list_numerical[key] = flatten(decisions_list_numerical[key])

    return decisions_list_directional, decisions_list_numerical



def calculate_histogram_of_decisions(data_dict: dict,  plot_dir: str = None, y_lim: Optional[int] = None, decision_switch_magnitude: bool = False, normalize: bool = False):

    original_params = plt.rcParams.copy()
    plt.rcParams.update({'font.size': 16, 'legend.fontsize': 14})

    os.makedirs(plot_dir, exist_ok=True)
    
    decisions_directional = {}
    decisions_numerical = {}
    
    for model in data_dict:
        # print(model)

        if decision_switch_magnitude:
            decisions_directional[model], decisions_numerical[model] = histogram_of_switch_magnitude(data_dict[model])
            x_limits = (-50, 51)
        else:
            decisions_directional[model], decisions_numerical[model] = histogram_of_decisions(data_dict[model])
            x_limits = (0, 51)
    
    # print(decisions_directional)

    for player in decisions_directional[list(decisions_directional.keys())[0]]:
        for model in decisions_directional:
            # print(f"{model=}")
            # print(f"{player=}")
            # print(f"{len(decisions_directional[model][player])=}")

            if normalize:
                _weights_ = np.ones_like(decisions_directional[model][player]) / len(decisions_directional[model][player])
                y_lim=1
            else:
                _weights_ = None


            # print(f"{decisions_directional[model]=}")
            plt.figure(figsize=(12, 6))
            plt.hist(decisions_directional[model][player], bins=np.arange(x_limits[0] - 0.5, x_limits[1] + 1.5, 1), weights=_weights_, range=(x_limits[0], x_limits[1]), edgecolor='black', alpha=0.7, color=colors[MODEL_TO_COLOR[model]])
            plt.xlabel('Decisions')
            plt.ylabel('Frequency')
            plt.title(f'{model} - Directional - {player} Players')
            plt.xticks(range(x_limits[0], x_limits[1], 10))  # Show tick marks every 5 units
            plt.xlim(x_limits[0], x_limits[1])
            plt.ylim(0, y_lim if y_lim is not None else 1000)
            plt.grid(True, alpha=0.3, axis='y')
            plt.savefig(os.path.join(plot_dir, f'directional_{model}_{player}.pdf'), dpi=300, bbox_inches = 'tight')
            # plt.show()
            plt.close()
    
    for player in decisions_numerical[list(decisions_numerical.keys())[0]]:
        for model in decisions_numerical:
            # print(f"{model=}")
            # print(f"{player=}")
            # print(f"{len(decisions_numerical[model][player])=}")
            if normalize:
                _weights_ = np.ones_like(decisions_numerical[model][player]) / len(decisions_numerical[model][player])
                y_lim=1
            else:
                _weights_ = None

            plt.figure(figsize=(12, 6))
            plt.hist(decisions_numerical[model][player], bins=np.arange(x_limits[0] - 0.5, x_limits[1] + 1.5, 1), weights=_weights_, range=(x_limits[0], x_limits[1]), edgecolor='black', alpha=0.7, color=colors[MODEL_TO_COLOR[model]])
            plt.xlabel('Decisions')
            plt.ylabel('Frequency')
            plt.title(f'{model} - Numerical - {player} Players')
            plt.xticks(range(x_limits[0], x_limits[1], 10))  # Show tick marks every 5 units
            plt.xlim(x_limits[0], x_limits[1])
            plt.ylim(0, y_lim if y_lim is not None else 1000)
            plt.grid(True, alpha=0.3, axis='y')
            plt.savefig(os.path.join(plot_dir, f'numerical_{model}_{player}.pdf'), dpi=300, bbox_inches = 'tight')
            # plt.show()
            plt.close()
        
    plt.rcParams.update(original_params)


# %%
# ---------------------------------------------------------------------------
# Consolidated histogram grid plots
# ---------------------------------------------------------------------------

MODEL_ORDER_HIST = ["Humans", "Deepseek-V3", "Deepseek-V3.1-T", "Gemini 2.0 Flash", "Llama 3.3", "Mixed"]


def plot_histogram_grid(data_dict: dict, plot_dir: str,
                        decision_switch_magnitude: bool = False,
                        normalize: bool = True,
                        exclude_models: list = None,
                        file_prefix: str = ""):
    """Generate consolidated histogram grid PDFs.

    Produces one PDF per (feedback_type, player_count) combination.
    Each PDF is a grid: models as rows, single column per player count.
    When there are multiple player counts they share one figure with
    models as rows and player counts as columns.
    """
    original_params = plt.rcParams.copy()
    plt.rcParams.update({
        'font.family': 'serif',
        'mathtext.fontset': 'cm',
        'axes.linewidth': 0.6,
        'xtick.major.width': 0.6,
        'ytick.major.width': 0.6,
    })

    os.makedirs(plot_dir, exist_ok=True)

    # Collect histogram data per model
    decisions_directional = {}
    decisions_numerical = {}
    for model in data_dict:
        if decision_switch_magnitude:
            decisions_directional[model], decisions_numerical[model] = histogram_of_switch_magnitude(data_dict[model])
            x_limits = (-25, 26)
        else:
            decisions_directional[model], decisions_numerical[model] = histogram_of_decisions(data_dict[model])
            x_limits = (0, 51)

    bin_edges = np.arange(x_limits[0] - 0.5, x_limits[1] + 1.5, 1)

    # Determine model order and player counts
    if exclude_models is None:
        exclude_models = []
    models = [m for m in MODEL_ORDER_HIST if m in data_dict and m not in exclude_models]
    models += [m for m in data_dict if m not in models and m not in exclude_models]

    first_model = list(decisions_directional.keys())[0]
    player_counts = sorted(decisions_directional[first_model].keys())

    hist_type = "switch_magnitude" if decision_switch_magnitude else "decisions"

    for feedback_type, feedback_data in [("directional", decisions_directional),
                                          ("numerical", decisions_numerical)]:
        # Transposed layout: player counts as rows, models as columns
        n_rows = len(player_counts)
        n_cols = len(models)

        fig, axes = plt.subplots(
            n_rows, n_cols,
            figsize=(5.5, 8.5),
            sharex=True, sharey=True,
            squeeze=False,
            gridspec_kw={"hspace": 0.2, "wspace": 0.15},
        )

        for col, model in enumerate(models):
            for row, n_players in enumerate(player_counts):
                ax = axes[row, col]

                values = feedback_data[model].get(n_players, [])
                if not values:
                    ax.axis("off")
                    continue

                if normalize:
                    weights = np.ones_like(values) / len(values)
                    y_max = 0.65
                else:
                    weights = None
                    y_max = None

                ax.hist(values, bins=bin_edges, weights=weights,
                        range=(x_limits[0], x_limits[1]),
                        edgecolor='black', linewidth=0.4, alpha=0.7,
                        color=colors[MODEL_TO_COLOR[model]])

                ax.set_xlim(x_limits[0] - 0.5, x_limits[1])
                if y_max is not None:
                    ax.set_ylim(0, y_max)
                if decision_switch_magnitude:
                    ax.set_xticks([-25, 0, 25])
                else:
                    ax.set_xticks([0, 25, x_limits[1] - 1])
                ax.tick_params(axis='both', labelsize=6)
                if decision_switch_magnitude:
                    ax.tick_params(axis='x', rotation=30)
                ax.grid(True, alpha=0.2, axis='y', linewidth=0.5)
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)

                # Column titles on top row
                if row == 0:
                    ax.set_title(model, fontsize=6, fontweight="bold", pad=4)

        # Row labels
        for row, n_players in enumerate(player_counts):
            axes[row, 0].set_ylabel(f"{n_players} Players", fontsize=6, fontweight="bold", labelpad=2)

        xlabel = "Decision Switch Magnitude" if decision_switch_magnitude else "Decision Value"
        ylabel = "Relative Frequency" if normalize else "Frequency"

        fig.supxlabel(xlabel, fontsize=8, y=0.06)
        fig.supylabel(ylabel, fontsize=8, x=0.03)

        suffix = f"{feedback_type}_{hist_type}"
        filename = f"{file_prefix}_{suffix}.pdf" if file_prefix else f"{suffix}.pdf"
        out_path = os.path.join(plot_dir, filename)
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {out_path}")

    plt.rcParams.update(original_params)


# %%
# ---------------------------------------------------------------------------
# Coordination signature analysis
# ---------------------------------------------------------------------------

def collect_game_metrics(data_dict: dict, prompt_label: str, group_label: str):
    rows = []

    for model, runs in data_dict.items():
        if model == 'Humans':
            population = 'Humans'
        elif model == 'Mixed':
            population = 'Mixed'
        else:
            population = 'LLMs'
        for run_name, run_data in runs.items():
            primary_player = next(iter(run_data['decisions_dict']))
            n_games = len(run_data['decisions_dict'][primary_player])

            for game_index in range(n_games):
                sequences = [np.asarray(run_data['decisions_dict'][player][game_index], dtype=float) for player in run_data['decisions_dict']]
                valid_sequences = [seq for seq in sequences if np.isfinite(seq).any()]
                if not valid_sequences:
                    continue

                max_len = max(len(seq) for seq in valid_sequences)
                padded = np.full((len(valid_sequences), max_len), np.nan)
                for row_index, seq in enumerate(valid_sequences):
                    padded[row_index, :len(seq)] = seq

                target = run_data['mystery_number'][game_index]
                solved_round = None
                for round_index in range(max_len):
                    values = padded[:, round_index]
                    if np.isfinite(values).any() and np.nansum(values) == target:
                        solved_round = round_index + 1
                        break

                success = solved_round is not None
                rounds_to_solution = solved_round if success else max_len

                stay_flags = []
                late_stay_flags = []
                mixed_adjustment_flags = []
                within_round_sd = []
                unique_fraction = []

                for seq in valid_sequences:
                    deltas = []
                    for round_index in range(1, len(seq)):
                        if np.isfinite(seq[round_index - 1]) and np.isfinite(seq[round_index]):
                            deltas.append(seq[round_index] - seq[round_index - 1])
                    stay_flags.extend(delta == 0 for delta in deltas)
                    late_stay_flags.extend(delta == 0 for delta in deltas[-3:])

                for round_index in range(max_len):
                    values = padded[:, round_index]
                    values = values[np.isfinite(values)]
                    if len(values) == 0:
                        continue
                    within_round_sd.append(float(np.std(values, ddof=0)) if len(values) > 1 else 0.0)
                    unique_fraction.append(len(set(values.tolist())) / len(values))
                    if round_index == 0:
                        continue
                    previous = padded[:, round_index - 1]
                    current = padded[:, round_index]
                    valid = np.isfinite(previous) & np.isfinite(current)
                    if not valid.any():
                        continue
                    changed = current[valid] != previous[valid]
                    mixed_adjustment_flags.append(bool(changed.any() and (~changed).any()))

                rows.append({
                    'group': group_label,
                    'prompt': prompt_label,
                    'feedback': 'Directional' if game_index % 2 == 0 else 'Numerical',
                    'model': model,
                    'population': population,
                    'run': run_name,
                    'game_index': game_index + 1,
                    'group_size': len(valid_sequences),
                    'rounds_to_solution': rounds_to_solution,
                    'success': success,
                    'stay_rate': float(np.mean(stay_flags)) if stay_flags else np.nan,
                    'late_stay_rate': float(np.mean(late_stay_flags)) if late_stay_flags else np.nan,
                    'switch_rate': float(1 - np.mean(stay_flags)) if stay_flags else np.nan,
                    'within_group_sd': float(np.mean(within_round_sd)) if within_round_sd else np.nan,
                    'unique_fraction': float(np.mean(unique_fraction)) if unique_fraction else np.nan,
                    'mixed_adjustment_rate': float(np.mean(mixed_adjustment_flags)) if mixed_adjustment_flags else np.nan,
                })

    return pd.DataFrame(rows)


def summarize_game_metrics(metrics_df: pd.DataFrame, group_cols):
    summary = (
        metrics_df
        .groupby(group_cols, dropna=False)
        .agg(
            games=('rounds_to_solution', 'size'),
            mean_rounds=('rounds_to_solution', 'mean'),
            sd_rounds=('rounds_to_solution', 'std'),
            success_rate=('success', 'mean'),
            stay_rate=('stay_rate', 'mean'),
            stay_rate_sd=('stay_rate', 'std'),
            late_stay_rate=('late_stay_rate', 'mean'),
            within_group_sd=('within_group_sd', 'mean'),
            within_group_sd_sd=('within_group_sd', 'std'),
            unique_fraction=('unique_fraction', 'mean'),
            mixed_adjustment_rate=('mixed_adjustment_rate', 'mean'),
        )
        .reset_index()
    )
    summary['stay_rate_sem'] = summary['stay_rate_sd'] / np.sqrt(summary['games'])
    summary['within_group_sd_sem'] = summary['within_group_sd_sd'] / np.sqrt(summary['games'])
    return summary


def print_metric_table(df: pd.DataFrame, digits: int = 3):
    display_df = df.copy()
    numeric_columns = display_df.select_dtypes(include=[np.number]).columns
    display_df[numeric_columns] = display_df[numeric_columns].round(digits)
    print(tabulate(display_df, headers='keys', tablefmt='pipe', showindex=False))


def plot_coordination_signature_by_feedback(summary_df: pd.DataFrame, output_dir: str):
    plot_df = summary_df[summary_df['model'] != 'Mixed'].copy()
    plot_df['prompt_style'] = np.where(plot_df['prompt'] == 'Zero-shot CoT', 'open', 'filled')

    model_handles = []
    for model in ['Humans', 'Deepseek-V3', 'Deepseek-V3.1-T', 'Gemini 2.0 Flash', 'Llama 3.3']:
        if model not in plot_df['model'].values:
            continue
        model_handles.append(
            Line2D(
                [0], [0],
                marker=MODEL_MARKER[model],
                color='none',
                markerfacecolor=model_color(model),
                markeredgecolor=model_color(model),
                markersize=8,
                linewidth=0,
                label=model,
            )
        )

    group_handles = [
        Line2D(
            [0], [0],
            marker='o',
            color='none',
            markerfacecolor=blend_with_white('#555555', GROUP_BLEND[group]),
            markeredgecolor=blend_with_white('#555555', GROUP_BLEND[group]),
            markersize=8,
            linewidth=0,
            label=group,
        )
        for group in ['Small', 'Medium', 'Large']
    ]

    prompt_handles = [
        Line2D([0], [0], marker='o', color='none', markerfacecolor='#666666', markeredgecolor='#666666', markersize=8, linewidth=0, label='Zero-shot'),
        Line2D([0], [0], marker='o', color='none', markerfacecolor='white', markeredgecolor='#666666', markersize=8, linewidth=0, label='Zero-shot CoT'),
    ]

    os.makedirs(output_dir, exist_ok=True)

    for feedback in ['Directional', 'Numerical']:
        feedback_df = plot_df[plot_df['feedback'] == feedback].copy()
        if feedback_df.empty:
            continue

        fig, ax = plt.subplots(figsize=(8.8, 6.8))

        for _, row in feedback_df.iterrows():
            fc = blend_with_white(model_color(row['model']), GROUP_BLEND[row['group']])
            marker = MODEL_MARKER[row['model']]
            facecolor = fc if row['prompt_style'] == 'filled' or row['prompt'] == 'Human baseline' else 'white'
            xerr = row['stay_rate_sem'] if np.isfinite(row['stay_rate_sem']) else None
            yerr = row['within_group_sd_sem'] if np.isfinite(row['within_group_sd_sem']) else None

            ax.errorbar(
                row['stay_rate'], row['within_group_sd'],
                xerr=xerr, yerr=yerr,
                fmt='none', ecolor=fc, elinewidth=1.2, capsize=3, alpha=0.7, zorder=1,
            )
            ax.scatter(
                row['stay_rate'], row['within_group_sd'],
                s=110, marker=marker,
                facecolors=facecolor, edgecolors=fc,
                linewidths=1.8, alpha=0.95, zorder=2,
            )

        ax.set_xlabel('Stay Probability')
        ax.set_ylabel('Within-Group SD')
        ax.set_title(f'{feedback} Feedback')
        ax.grid(alpha=0.25)

        x_pad = feedback_df['stay_rate_sem'].fillna(0).max() + 0.03
        y_pad = feedback_df['within_group_sd_sem'].fillna(0).max() + 0.6
        ax.set_xlim(max(0, feedback_df['stay_rate'].min() - x_pad), min(1, feedback_df['stay_rate'].max() + x_pad))
        ax.set_ylim(max(0, feedback_df['within_group_sd'].min() - y_pad), feedback_df['within_group_sd'].max() + y_pad)

        legend_models = ax.legend(handles=model_handles, title='Model', loc='upper left', bbox_to_anchor=(1.02, 1.0))
        ax.add_artist(legend_models)
        legend_groups = ax.legend(handles=group_handles, title='Group Size', loc='upper left', bbox_to_anchor=(1.02, 0.56))
        ax.add_artist(legend_groups)
        ax.legend(handles=prompt_handles, title='Prompt', loc='upper left', bbox_to_anchor=(1.02, 0.28))

        file_name = f'coordination_signature_{feedback.lower()}.pdf'
        fig.savefig(os.path.join(output_dir, file_name), dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"Saved {os.path.join(output_dir, file_name)}")


# %%
# ---------------------------------------------------------------------------
# Combined group-reaction-to-feedback grid
# ---------------------------------------------------------------------------

COMBINED_FEEDBACK_CONFIGS = [
    # (condition_folder, prompt_label, group_label)
    ("small_group_zero_shot", "Zero-shot", "Small"),
    ("small_group_zero_shot_COT", "Zero-shot CoT", "Small"),
    ("medium_group_zero_shot", "Zero-shot", "Medium"),
    ("medium_group_zero_shot_COT", "Zero-shot CoT", "Medium"),
    ("large_group_zero_shot", "Zero-shot", "Large"),
    ("large_group_zero_shot_COT", "Zero-shot CoT", "Large"),
]


def _collect_feedback_data(base_data: str, configs: list) -> pd.DataFrame:
    """Collect response-to-feedback data across all conditions into a DataFrame."""
    rows = []
    for folder_name, prompt_label, group_label in configs:
        folder_path = os.path.join(base_data, folder_name)
        if not os.path.isdir(folder_path):
            continue
        data_dict = get_data_in_dict(folder_path)
        for model in data_dict:
            prompt = "Human baseline" if model == "Humans" else prompt_label
            for run in data_dict[model]:
                d_res, d_reac, n_res, n_reac = calculate_response_to_feedback(
                    data_dict[model][run]["mystery_number"],
                    data_dict[model][run]["decisions_dict"],
                )
                for x, y in zip(d_res, d_reac):
                    rows.append({
                        "group": group_label, "feedback": "Directional",
                        "prompt": prompt, "model": model,
                        "disparity": x, "reaction": y,
                    })
                for x, y in zip(n_res, n_reac):
                    rows.append({
                        "group": group_label, "feedback": "Numerical",
                        "prompt": prompt, "model": model,
                        "disparity": x, "reaction": y,
                    })
    return pd.DataFrame(rows)


def plot_combined_response_to_feedback(base_data: str, output_dir: str) -> None:
    """Generate two 2x3 grids of group-reaction-to-feedback scatter plots.

    One plot for directional feedback, one for numerical.
    Rows: Zero-shot | Zero-shot CoT.  Columns: Small | Medium | Large.
    Each panel has scatter + linear fit per model. The ideal y = -x line is
    shown as a black dotted reference. Humans appear in the zero-shot rows.
    """
    os.makedirs(output_dir, exist_ok=True)

    df = _collect_feedback_data(base_data, COMBINED_FEEDBACK_CONFIGS)
    if df.empty:
        print("No feedback data found.")
        return

    # Deduplicate humans (present in both zero-shot and CoT configs)
    human_mask = df["model"] == "Humans"
    df = pd.concat([
        df[~human_mask],
        df[human_mask].drop_duplicates(),
    ], ignore_index=True)

    groups = ["Small", "Medium", "Large"]
    model_order = [m for m in MODEL_TO_COLOR if m in df["model"].unique()]

    # Each entry: (feedback_type, x_label, prompt_filters, filename)
    plot_defs = [
        ("Directional", "Numeric Disparity",  ["Zero-shot", "Human baseline"], "Zero-shot",     "combined_response_to_feedback_directional.pdf"),
        ("Directional", "Numeric Disparity",  ["Zero-shot CoT"],               "Zero-shot CoT", "combined_response_to_feedback_directional_cot.pdf"),
        ("Numerical",   "Numerical Response",  ["Zero-shot", "Human baseline"], "Zero-shot",     "combined_response_to_feedback_numerical.pdf"),
        ("Numerical",   "Numerical Response",  ["Zero-shot CoT"],               "Zero-shot CoT", "combined_response_to_feedback_numerical_cot.pdf"),
    ]

    # Directional: keep as 2x3 (ZS + CoT rows)
    for feedback_type in ["Directional"]:
        x_label = "Numeric Disparity"
        row_defs = [
            (["Zero-shot", "Human baseline"], "Zero-shot"),
            (["Zero-shot CoT", "Human baseline"], "Zero-shot CoT"),
        ]

        fig, axes = plt.subplots(
            len(row_defs), len(groups),
            figsize=(5.5 * len(groups), 5.0 * len(row_defs)),
            squeeze=False,
        )

        for row_idx, (prompts, row_title) in enumerate(row_defs):
            for col_idx, group in enumerate(groups):
                ax = axes[row_idx, col_idx]
                cell_df = df[
                    (df["group"] == group)
                    & (df["feedback"] == feedback_type)
                    & (df["prompt"].isin(prompts))
                ]

                if cell_df.empty:
                    ax.set_axis_off()
                    continue

                global_min = cell_df["disparity"].min()
                global_max = cell_df["disparity"].max()
                xseq = np.linspace(global_min, global_max, 200)

                for model in model_order:
                    color = colors[MODEL_TO_COLOR[model]]
                    sub = cell_df[cell_df["model"] == model]
                    if sub.empty:
                        continue
                    ax.scatter(sub["disparity"], sub["reaction"],
                               color=color, alpha=0.25, s=4, zorder=1)
                    if len(sub) >= 2:
                        b, a = np.polyfit(sub["disparity"], sub["reaction"], deg=1)
                        ax.plot(xseq, a + b * xseq, color=color, linewidth=1.8,
                                label=model, zorder=2)

                ax.plot(xseq, -xseq, color="k", linewidth=2.0, linestyle="--", alpha=0.7, zorder=4)
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
                ax.grid(alpha=0.15)
                ax.tick_params(labelsize=14)

                if row_idx == 0:
                    ax.set_title(f"{group} Group", fontsize=20, fontweight="bold", pad=10)
                if col_idx == 0:
                    ax.set_ylabel(row_title, fontsize=17, fontweight="bold")

        fig.supxlabel(x_label, fontsize=22)
        fig.supylabel("Group Reaction", fontsize=22, x=0.005)

        seen = {}
        unique_handles, unique_labels = [], []
        for ax_row in axes:
            for ax in ax_row:
                for h, l in zip(*ax.get_legend_handles_labels()):
                    if l not in seen:
                        seen[l] = True
                        unique_handles.append(h)
                        unique_labels.append(l)
        if unique_handles:
            fig.legend(unique_handles, unique_labels, loc="upper center",
                       ncol=min(6, len(unique_handles)), fontsize=18,
                       frameon=False, bbox_to_anchor=(0.5, 1.04))

        fig.tight_layout(rect=[0, 0, 1, 0.95])
        out_path = os.path.join(output_dir, "combined_response_to_feedback_directional.pdf")
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {out_path}")

    # Numerical: separate 1x3 plot for each prompt type
    numerical_plots = [
        (["Zero-shot", "Human baseline"], "combined_response_to_feedback_numerical_zs.pdf"),
        (["Zero-shot CoT", "Human baseline"], "combined_response_to_feedback_numerical_cot.pdf"),
    ]

    for prompts, filename in numerical_plots:
        fig, axes = plt.subplots(
            1, len(groups),
            figsize=(5.5 * len(groups), 5.0),
            squeeze=False,
        )

        for col_idx, group in enumerate(groups):
            ax = axes[0, col_idx]
            cell_df = df[
                (df["group"] == group)
                & (df["feedback"] == "Numerical")
                & (df["prompt"].isin(prompts))
            ]

            if cell_df.empty:
                ax.set_axis_off()
                continue

            global_min = cell_df["disparity"].min()
            global_max = cell_df["disparity"].max()
            xseq = np.linspace(global_min, global_max, 200)

            for model in model_order:
                color = colors[MODEL_TO_COLOR[model]]
                sub = cell_df[cell_df["model"] == model]
                if sub.empty:
                    continue
                ax.scatter(sub["disparity"], sub["reaction"],
                           color=color, alpha=0.25, s=4, zorder=1)
                if len(sub) >= 2:
                    b, a = np.polyfit(sub["disparity"], sub["reaction"], deg=1)
                    ax.plot(xseq, a + b * xseq, color=color, linewidth=1.8,
                            label=model, zorder=2)

            ax.plot(xseq, -xseq, color="k", linewidth=2.0, linestyle="--", alpha=0.7, zorder=4)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.grid(alpha=0.15)
            ax.tick_params(labelsize=14)
            ax.set_title(f"{group} Group", fontsize=20, fontweight="bold", pad=10)

        fig.supxlabel("Numerical Response", fontsize=22)
        fig.supylabel("Group Reaction", fontsize=22, x=0.005)

        seen = {}
        unique_handles, unique_labels = [], []
        for ax_row in axes:
            for ax in ax_row:
                for h, l in zip(*ax.get_legend_handles_labels()):
                    if l not in seen:
                        seen[l] = True
                        unique_handles.append(h)
                        unique_labels.append(l)
        if unique_handles:
            fig.legend(unique_handles, unique_labels, loc="upper center",
                       ncol=min(6, len(unique_handles)), fontsize=18,
                       frameon=False, bbox_to_anchor=(0.5, 1.06))

        fig.tight_layout(rect=[0, 0, 1, 0.92])
        out_path = os.path.join(output_dir, filename)
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {out_path}")


def run_combined_feedback_plot():
    """Runner for the combined response-to-feedback grid."""
    plot_combined_response_to_feedback(
        base_data=os.path.join("LLM_Responses_And_Gameplay_Information", "LLM_Responses"),
        output_dir=os.path.join("LLM_Responses_And_Gameplay_Information", "Game_Plots", "combined_feedback"),
    )


# %%
# ---------------------------------------------------------------------------
# Combined average-rounds-to-solution grid
# ---------------------------------------------------------------------------

def _collect_rounds_data(base_data: str, configs: list) -> pd.DataFrame:
    """Collect average rounds-to-solution data across all conditions into a DataFrame.

    Returns a DataFrame with columns: group, feedback, prompt, model, game_number, avg_rounds.
    """
    rows = []
    for folder_name, prompt_label, group_label in configs:
        folder_path = os.path.join(base_data, folder_name)
        if not os.path.isdir(folder_path):
            continue
        data_dict = get_data_in_dict(folder_path)
        for model in data_dict:
            prompt = "Human baseline" if model == "Humans" else prompt_label
            _, mean_std_across_rounds = calculate_averages_std_across_runs_for_each_model(
                {model: data_dict[model]}
            )
            for feedback_key, feedback_label in [("directional", "Directional"), ("numerical", "Numerical")]:
                means = mean_std_across_rounds[model][feedback_key]["mean"]
                for game_idx, val in enumerate(means):
                    rows.append({
                        "group": group_label,
                        "feedback": feedback_label,
                        "prompt": prompt,
                        "model": model,
                        "game_number": game_idx + 1,
                        "avg_rounds": val,
                    })
    return pd.DataFrame(rows)


def plot_combined_rounds_to_solution(base_data: str, output_dir: str) -> None:
    """Generate a 4x3 grid of avg rounds-to-solution vs game number plots.

    Rows: Directional Zero-shot | Directional CoT | Numerical Zero-shot | Numerical CoT.
    Columns: Small | Medium | Large group size.
    Each panel has scatter + linear fit per model.
    """
    os.makedirs(output_dir, exist_ok=True)

    df = _collect_rounds_data(base_data, COMBINED_FEEDBACK_CONFIGS)
    if df.empty:
        print("No rounds data found.")
        return

    # Deduplicate humans
    human_mask = df["model"] == "Humans"
    df = pd.concat([
        df[~human_mask],
        df[human_mask].drop_duplicates(),
    ], ignore_index=True)

    groups = ["Small", "Medium", "Large"]
    model_order = [m for m in MODEL_TO_COLOR if m in df["model"].unique()]

    # Helper to generate one rounds-to-solution grid
    def _rounds_grid(row_defs, filename, single_row=False):
        n_rows = len(row_defs)
        fig, axes = plt.subplots(
            n_rows, len(groups),
            figsize=(5.5 * len(groups), 5.0 * n_rows),
            squeeze=False,
        )

        for row_idx, (feedback, prompts, row_title) in enumerate(row_defs):
            for col_idx, group in enumerate(groups):
                ax = axes[row_idx, col_idx]
                cell_df = df[
                    (df["group"] == group)
                    & (df["feedback"] == feedback)
                    & (df["prompt"].isin(prompts))
                ]

                if cell_df.empty:
                    ax.set_axis_off()
                    continue

                for model in model_order:
                    color = colors[MODEL_TO_COLOR[model]]
                    sub = cell_df[cell_df["model"] == model]
                    if sub.empty:
                        continue

                    ax.scatter(
                        sub["game_number"], sub["avg_rounds"],
                        color=color, alpha=0.4, s=20, zorder=1,
                    )

                    if len(sub) >= 2:
                        b, a = np.polyfit(sub["game_number"], sub["avg_rounds"], deg=1)
                        xseq = np.linspace(1, 5, num=5)
                        ax.plot(
                            xseq, a + b * xseq,
                            color=color, linewidth=1.8,
                            label=model, zorder=2,
                        )

                ax.set_yticks(range(0, 16))
                ax.set_xticks(range(1, 6))
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
                ax.grid(alpha=0.15)
                ax.tick_params(labelsize=14)

                if row_idx == 0:
                    ax.set_title(f"{group} Group", fontsize=20, fontweight="bold", pad=10)
                if col_idx == 0:
                    ax.set_ylabel(row_title, fontsize=17, fontweight="bold")

        fig.supxlabel("Game Number", fontsize=22)
        fig.supylabel("Average Rounds for Solution", fontsize=22, x=0.005)

        seen = {}
        unique_handles, unique_labels = [], []
        for ax_row in axes:
            for ax in ax_row:
                for h, l in zip(*ax.get_legend_handles_labels()):
                    if l not in seen:
                        seen[l] = True
                        unique_handles.append(h)
                        unique_labels.append(l)
        if unique_handles:
            anchor_y = 1.06 if single_row else 1.01
            fig.legend(unique_handles, unique_labels, loc="upper center",
                       ncol=min(6, len(unique_handles)), fontsize=18,
                       frameon=False, bbox_to_anchor=(0.5, anchor_y))

        rect_top = 0.92 if single_row else 0.97
        fig.tight_layout(rect=[0, 0, 1, rect_top])
        out_path = os.path.join(output_dir, filename)
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {out_path}")

    # Main plot: 3x3 (Dir ZS, Dir CoT, Num ZS)
    _rounds_grid([
        ("Directional", ["Zero-shot", "Human baseline"],     "Directional\nZero-shot"),
        ("Directional", ["Zero-shot CoT", "Human baseline"], "Directional\nZero-shot CoT"),
        ("Numerical",   ["Zero-shot", "Human baseline"],     "Numerical\nZero-shot"),
    ], "combined_rounds_to_solution.pdf")

    # Separate plot: 1x3 (Num CoT)
    _rounds_grid([
        ("Numerical", ["Zero-shot CoT", "Human baseline"], ""),
    ], "combined_rounds_to_solution_numerical_cot.pdf", single_row=True)


def run_combined_rounds_plot():
    """Runner for the combined rounds-to-solution grid."""
    plot_combined_rounds_to_solution(
        base_data=os.path.join("LLM_Responses_And_Gameplay_Information", "LLM_Responses"),
        output_dir=os.path.join("LLM_Responses_And_Gameplay_Information", "Game_Plots", "combined_feedback"),
    )


# %%
# ---------------------------------------------------------------------------
# Slope analysis — per-run slopes with bootstrap CIs
# ---------------------------------------------------------------------------

SLOPE_CONDITIONS = [
    ("small_group_zero_shot", "Small", "Zero-shot"),
    ("small_group_zero_shot_COT", "Small", "Zero-shot CoT"),
    ("medium_group_zero_shot", "Medium", "Zero-shot"),
    ("medium_group_zero_shot_COT", "Medium", "Zero-shot CoT"),
    ("large_group_zero_shot", "Large", "Zero-shot"),
    ("large_group_zero_shot_COT", "Large", "Zero-shot CoT"),
]

N_BOOTSTRAP = 10000


def compute_per_run_slopes(data_dict: dict) -> dict:
    """Compute per-run slopes (rounds vs game number) for each model.

    Returns: {model: {"directional": [slope_per_run], "numerical": [slope_per_run]}}
    """
    results = {}
    for model in data_dict:
        dir_slopes = []
        num_slopes = []
        for run in data_dict[model]:
            run_data = data_dict[model][run]

            dir_rounds = [
                len(run_data["decisions_dict"]["A"][i])
                for i in range(len(run_data["decisions_dict"]["A"]))
                if i % 2 == 0
            ][:5]
            num_rounds = [
                len(run_data["decisions_dict"]["A"][i])
                for i in range(len(run_data["decisions_dict"]["A"]))
                if i % 2 != 0
            ][:5]

            if len(dir_rounds) >= 2:
                game_nums = np.arange(1, len(dir_rounds) + 1)
                b, _ = np.polyfit(game_nums, dir_rounds, deg=1)
                dir_slopes.append(b)

            if len(num_rounds) >= 2:
                game_nums = np.arange(1, len(num_rounds) + 1)
                b, _ = np.polyfit(game_nums, num_rounds, deg=1)
                num_slopes.append(b)

        results[model] = {
            "directional": dir_slopes,
            "numerical": num_slopes,
        }
    return results


def bootstrap_ci(slopes: list, n_bootstrap: int = N_BOOTSTRAP, ci: float = 0.95) -> tuple:
    """Compute bootstrap CI for the mean of slopes."""
    if len(slopes) < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(42)
    slopes_arr = np.array(slopes)
    boot_means = np.array([
        rng.choice(slopes_arr, size=len(slopes_arr), replace=True).mean()
        for _ in range(n_bootstrap)
    ])
    alpha = (1 - ci) / 2
    lo = np.percentile(boot_means, 100 * alpha)
    hi = np.percentile(boot_means, 100 * (1 - alpha))
    return (lo, hi)


def summarize_slopes(slopes: list, label: str) -> dict:
    """Compute summary statistics for a list of per-run slopes."""
    if not slopes:
        return None
    slopes_arr = np.array(slopes)
    mean = float(np.mean(slopes_arr))
    ci_lo, ci_hi = bootstrap_ci(slopes)
    pct_negative = float(np.mean(slopes_arr < 0) * 100)
    n_runs = len(slopes)
    return {
        "feedback": label,
        "n_runs": n_runs,
        "mean_slope": mean,
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "pct_negative": pct_negative,
    }


def run_slope_analysis(model_filter: str = None):
    """Run pooled slope analysis, printing tables for Zero-shot and Zero-shot CoT."""
    base_data = os.path.join("LLM_Responses_And_Gameplay_Information", "LLM_Responses")
    zs_conditions = [(c, g, p) for c, g, p in SLOPE_CONDITIONS if "COT" not in c]
    cot_conditions = [(c, g, p) for c, g, p in SLOPE_CONDITIONS if "COT" in c]

    for prompt_label, cond_set in [("Zero-shot", zs_conditions), ("Zero-shot CoT", cot_conditions)]:
        pooled = {}
        seen_human_folders = set()

        for folder, group, prompt in cond_set:
            folder_path = os.path.join(base_data, folder)
            if not os.path.isdir(folder_path):
                continue
            data_dict = get_data_in_dict(folder_path)
            slopes_by_model = compute_per_run_slopes(data_dict)

            for model in slopes_by_model:
                if model == "Humans" and folder in seen_human_folders:
                    continue
                if model == "Humans":
                    seen_human_folders.add(folder)

                if model not in pooled:
                    pooled[model] = {"directional": [], "numerical": []}
                pooled[model]["directional"].extend(slopes_by_model[model]["directional"])
                pooled[model]["numerical"].extend(slopes_by_model[model]["numerical"])

        print(f"\n{'='*80}")
        print(f"POOLED — {prompt_label}")
        print(f"{'='*80}")

        table_rows = []
        models = sorted(pooled.keys())
        if model_filter:
            models = [m for m in models if m == model_filter]

        for model in models:
            for feedback_key, feedback_label in [("directional", "Directional"),
                                                  ("numerical", "Numerical")]:
                slopes = pooled[model][feedback_key]
                summary = summarize_slopes(slopes, feedback_label)
                if summary is None:
                    continue
                table_rows.append([
                    model,
                    feedback_label,
                    summary["n_runs"],
                    f"{summary['mean_slope']:.2f}",
                    f"[{summary['ci_lo']:.2f}, {summary['ci_hi']:.2f}]",
                    f"{summary['pct_negative']:.0f}%",
                ])

        if table_rows:
            print(tabulate(
                table_rows,
                headers=["Model", "Feedback", "Runs", "Mean Slope", "95% Bootstrap CI", "% Negative"],
                tablefmt="pipe",
            ))


# ---------------------------------------------------------------------------
# Reaction slope analysis — per-run slopes of group reaction vs disparity
# ---------------------------------------------------------------------------



def compute_all_observations_reaction_slope(data_dict: dict) -> dict:
    """Compute reaction slope by fitting one line to ALL observations across runs.

    This matches how the plots work: all (disparity, reaction) points from every
    run are combined and a single np.polyfit is computed.

    Returns: {model: {"directional": slope_or_nan, "numerical": slope_or_nan}}
    """
    results = {}
    for model in data_dict:
        all_dir_x, all_dir_y = [], []
        all_num_x, all_num_y = [], []
        for run in data_dict[model]:
            run_data = data_dict[model][run]
            dir_resp, dir_react, num_resp, num_react = calculate_response_to_feedback(
                run_data["mystery_number"], run_data["decisions_dict"]
            )
            all_dir_x.extend(dir_resp)
            all_dir_y.extend(dir_react)
            all_num_x.extend(num_resp)
            all_num_y.extend(num_react)

        dir_slope = np.nan
        if len(all_dir_x) >= 2:
            dir_slope, _ = np.polyfit(all_dir_x, all_dir_y, deg=1)
        num_slope = np.nan
        if len(all_num_x) >= 2:
            num_slope, _ = np.polyfit(all_num_x, all_num_y, deg=1)

        results[model] = {"directional": float(dir_slope), "numerical": float(num_slope)}
    return results


def run_reaction_slope_analysis(model_filter: str = None):
    """Run reaction slope analysis with per-condition and pooled tables."""
    base_data = os.path.join("LLM_Responses_And_Gameplay_Information", "LLM_Responses")

    # --- Per-condition breakdown (all-observations slope) ---
    for feedback_key, feedback_label in [("directional", "Directional"), ("numerical", "Numerical")]:
        print(f"\n{'='*80}")
        print(f"REACTION SLOPES — PER CONDITION ({feedback_label} feedback, all-observations fit)")
        print(f"Ideal slope = -1.0 | More negative = overreaction | Less negative = underreaction")
        print(f"{'='*80}")

        per_cond_rows = []
        for folder, group, prompt in SLOPE_CONDITIONS:
            folder_path = os.path.join(base_data, folder)
            if not os.path.isdir(folder_path):
                continue
            data_dict = get_data_in_dict(folder_path)
            all_obs = compute_all_observations_reaction_slope(data_dict)

            for model in sorted(all_obs.keys()):
                if model_filter and model != model_filter:
                    continue
                slope = all_obs[model][feedback_key]
                if np.isnan(slope):
                    continue
                per_cond_rows.append([
                    f"{group} {prompt}",
                    model,
                    f"{slope:.3f}",
                ])

        if per_cond_rows:
            print(tabulate(
                per_cond_rows,
                headers=["Condition", "Model", f"{feedback_label} Slope"],
                tablefmt="pipe",
            ))



# %%
# ---------------------------------------------------------------------------
# Condition registry — each entry defines one experiment condition
# ---------------------------------------------------------------------------

import argparse

BASE_DATA = os.path.join("LLM_Responses_And_Gameplay_Information", "LLM_Responses")
BASE_PLOTS = os.path.join("LLM_Responses_And_Gameplay_Information", "Game_Plots")

CONDITIONS = [
    {
        "name": "small_group_zero_shot",
        "data_dir": "small_group_zero_shot",
        "legend_font_size": 10,
        "histogram_prefix": "small_group_zs",
    },
    {
        "name": "small_group_zero_shot_COT",
        "data_dir": "small_group_zero_shot_COT",
        "legend_font_size": 10,
        "histogram_prefix": "small_group_zs_cot",
    },
    {
        "name": "medium_group_zero_shot",
        "data_dir": "medium_group_zero_shot",
        "histogram_prefix": "medium_group_zs",
    },
    {
        "name": "medium_group_zero_shot_COT",
        "data_dir": "medium_group_zero_shot_COT",
        "histogram_prefix": "medium_group_zs_cot",
    },
    {
        "name": "large_group_zero_shot",
        "data_dir": "large_group_zero_shot",
        "histogram_prefix": "large_group_zs",
    },
    {
        "name": "large_group_zero_shot_COT",
        "data_dir": "large_group_zero_shot_COT",
        "histogram_prefix": "large_group_zs_cot",
    },
    {
        "name": "small_group_zero_shot_mixture_of_temperatures",
        "data_dir": "small_group_zero_shot_mixture_of_temperatures",
        "histogram_prefix": None,
    },
]

# Table-only conditions (no plots, no histograms)
TABLE_ONLY_CONDITIONS = [
    {
        "name": "mixed_group_seperated_by_num_of_players",
        "data_dir": "mixed_group_seperated_by_num_of_players",
    },
]

# ---------------------------------------------------------------------------
# Temperature ablation registry
# ---------------------------------------------------------------------------

TEMPERATURES = [
    ("temperature_2", 0.2),
    ("temperature_4", 0.4),
    ("temperature_6", 0.6),
    ("temperature_8", 0.8),
    ("temperature_10", 1.0),
]

TEMPERATURE_ABLATIONS = [
    {
        "name": "zero_shot",
        "data_folder": "small_group_zero_shot_temperature_ablations",
        "plots_folder": "small_group_zero_shot_temperature_ablations",
    },
    {
        "name": "cot",
        "data_folder": "small_group_zero_shot_cot_temperature_ablations",
        "plots_folder": "small_group_zero_shot_cot_temperature_ablations",
    },
    {
        "name": "alt_prompt",
        "data_folder": "small_group_zeroshot_alt_prompt_temperature_analysis",
        "plots_folder": "small_group_zeroshot_alt_prompt_temperature_analysis",
    },
]

# ---------------------------------------------------------------------------
# Temperature summary plot data (hardcoded from manual computation)
# ---------------------------------------------------------------------------

TEMPERATURE_SUMMARY_DATA = {
    "zero_shot": {
        "numerical_mean": {
            "Deepseek-V3": [8.66667, 8.81667, 8.46111, 8.47222, 9.06667],
            "Gemini 2.0 Flash": [7.22778, 7.91667, 9.12778, 8.72778, 8.70556],
            "Llama 3.3": [13.2278, 11.3333, 12.4611, 12.55, 12.8167],
        },
        "numerical_std": {
            "Deepseek-V3": [2.74773, 3.61836, 3.01888, 3.92326, 3.22645],
            "Gemini 2.0 Flash": [2.16205, 3.27452, 2.90077, 3.06095, 3.27151],
            "Llama 3.3": [1.99799, 3.47851, 2.25136, 2.18346, 2.06579],
        },
        "directional_mean": {
            "Deepseek-V3": [7.51667, 8.18889, 7.6, 8.70556, 7.95556],
            "Gemini 2.0 Flash": [8.85, 9.11667, 8.66667, 8.53333, 10.0556],
            "Llama 3.3": [9.67222, 9.02222, 9.58889, 9.72222, 9.32222],
        },
        "directional_std": {
            "Deepseek-V3": [2.3211, 2.55267, 2.0199, 2.43778, 1.97934],
            "Gemini 2.0 Flash": [2.75273, 1.77694, 2.98831, 1.67631, 2.53136],
            "Llama 3.3": [2.18391, 2.74672, 3.20876, 2.1632, 2.38316],
        },
        "numerical_output": "numerical_feedback_temp_analysis.pdf",
        "directional_output": "directional_feedback_temp_analysis.pdf",
    },
    "cot": {
        "numerical_mean": {
            "Deepseek-V3": [5.29444, 5.16111, 5.37222, 5.6, 5.61111],
            "Gemini 2.0 Flash": [9.47778, 9.45, 10.7667, 9.35, 8.97778],
            "Llama 3.3": [11.15, 12.6167, 10.3444, 11.8556, 11.3111],
        },
        "numerical_std": {
            "Deepseek-V3": [1.89216, 1.95796, 1.47036, 1.33417, 1.32895],
            "Gemini 2.0 Flash": [3.96541, 3.40808, 1.89077, 3.03356, 2.08193],
            "Llama 3.3": [2.6467, 2.03039, 3.34407, 2.23109, 2.73699],
        },
        "directional_mean": {
            "Deepseek-V3": [7.45556, 7.19444, 6.72222, 6.93333, 7.16667],
            "Gemini 2.0 Flash": [9.30556, 9.17222, 7.53333, 9.07222, 8.09444],
            "Llama 3.3": [7.07778, 8.60556, 7.21111, 8.07222, 7.89444],
        },
        "directional_std": {
            "Deepseek-V3": [1.2441, 1.47149, 1.39084, 2.10476, 1.1],
            "Gemini 2.0 Flash": [2.44904, 3.00032, 2.3388, 2.71513, 1.88355],
            "Llama 3.3": [1.75056, 2.38281, 1.02767, 1.96645, 1.88355],
        },
        "numerical_output": "numerical_feedback_temp_analysis_cot.pdf",
        "directional_output": "directional_feedback_temp_analysis_cot.pdf",
    },
    "alt_prompt": {
        "numerical_mean": {
            "Deepseek-V3": [8.66667, 9.37222, 10.3056, 10.2611, 10.6111],
            "Gemini 2.0 Flash": [11.6222, 10.4556, 11.6444, 10.7944, 10.8778],
            "Llama 3.3": [10.35, 9.97222, 9.28333, 9.28333, 9.28333],
        },
        "numerical_std": {
            "Deepseek-V3": [3.72156, 4.37344, 3.86106, 3.54628, 2.50222],
            "Gemini 2.0 Flash": [3.14236, 3.30874, 3.7733, 3.1977, 3.1693],
            "Llama 3.3": [3.58748, 3.70229, 4.18987, 3.97586, 3.97586],
        },
        "directional_mean": {
            "Deepseek-V3": [8.88889, 9.08889, 9.12222, 9.53889, 9.59444],
            "Gemini 2.0 Flash": [11.9333, 11.0056, 11.2222, 10.4833, 11.4611],
            "Llama 3.3": [9.72222, 10.0944, 9.42778, 9.76667, 9.56667],
        },
        "directional_std": {
            "Deepseek-V3": [3.28041, 2.57509, 2.45447, 2.37668, 2.56326],
            "Gemini 2.0 Flash": [2.06398, 2.13548, 2.46261, 2.20964, 2.70067],
            "Llama 3.3": [2.71467, 3.37087, 2.83275, 2.85132, 2.43824],
        },
        "numerical_output": "strategy_numerical_feedback_temp_analysis.pdf",
        "directional_output": "strategy_directional_feedback_temp_analysis.pdf",
    },
}


# %%
# ---------------------------------------------------------------------------
# Runner functions
# ---------------------------------------------------------------------------

def run_condition(cfg: dict, only: str | None = None):
    """Run the full analysis pipeline for one experiment condition.

    only: if set, run only that step ("tables", "plots", "histograms").
          If None, run everything.
    """
    name = cfg["name"]
    print(f"\n{'='*60}\nRunning condition: {name}\n{'='*60}")

    file_path_dir = os.path.join(BASE_DATA, cfg["data_dir"])
    plots_dir = os.path.join(BASE_PLOTS, cfg["data_dir"])

    data_dict = get_data_in_dict(file_path_dir)

    # Tables
    if only in (None, "tables"):
        mean_std, mean_std_across_rounds = calculate_averages_std_across_runs_for_each_model(data_dict)
        get_table_for_mean_std(mean_std)
    else:
        mean_std, mean_std_across_rounds = calculate_averages_std_across_runs_for_each_model(data_dict)

    # Plots
    if only in (None, "plots"):
        get_plot_mean_across_rounds(
            mean_std_across_rounds=mean_std_across_rounds,
            plots_dir=os.path.join(plots_dir, "mean_across_rounds"),
            legend_font_size=cfg.get("legend_font_size"),
        )

        slope_intercept_dict = get_plot_response_to_feedback(
            data_dict=data_dict,
            plots_dir=os.path.join(plots_dir, "response_to_feedback"),
        )
        if only is None:
            get_table_for_intercept_and_slope(slope_intercept_dict)

        make_plots_for_rounds(data_dict=data_dict, plot_dir=plots_dir)

        calculate_proportion_change(
            data_dict=data_dict,
            plot_dir=os.path.join(plots_dir, "proportion_change"),
        )

    # Histograms
    hist_prefix = cfg.get("histogram_prefix")
    if hist_prefix and only in (None, "histograms"):
        hist_base = os.path.join(BASE_PLOTS, "histograms", hist_prefix, "histograms_normalized")
        calculate_histogram_of_decisions(
            data_dict=data_dict,
            plot_dir=os.path.join(hist_base, "decision_histogram"),
            normalize=True,
        )
        calculate_histogram_of_decisions(
            data_dict=data_dict,
            decision_switch_magnitude=True,
            plot_dir=os.path.join(hist_base, "decision_switch_magnitude_histogram"),
            normalize=True,
        )


def run_table_only(cfg: dict):
    """Run only the table output for a condition (no plots)."""
    name = cfg["name"]
    print(f"\n{'='*60}\nRunning table-only condition: {name}\n{'='*60}")

    file_path_dir = os.path.join(BASE_DATA, cfg["data_dir"])
    data_dict = get_data_in_dict(file_path_dir)

    mean_std, mean_std_across_rounds = calculate_averages_std_across_runs_for_each_model(data_dict)
    get_table_for_mean_std(mean_std)


def run_temperature_ablations():
    """Run the per-temperature analysis for all ablation groups."""
    for ablation in TEMPERATURE_ABLATIONS:
        print(f"\n{'='*60}\nTemperature ablation: {ablation['name']}\n{'='*60}")
        for temp_folder, temp_val in TEMPERATURES:
            print(f"\n  Temperature {temp_val}")
            file_path_dir = os.path.join(BASE_DATA, ablation["data_folder"], temp_folder)
            plots_dir = os.path.join(BASE_PLOTS, ablation["plots_folder"])

            data_dict = get_data_in_dict(file_path_dir)

            mean_std, mean_std_across_rounds = calculate_averages_std_across_runs_for_each_model(data_dict)
            get_table_for_mean_std(mean_std)

            get_plot_mean_across_rounds(
                mean_std_across_rounds=mean_std_across_rounds,
                plots_dir=os.path.join(plots_dir, temp_folder, "mean_across_rounds"),
            )
            slope_intercept_dict = get_plot_response_to_feedback(
                data_dict=data_dict,
                plots_dir=os.path.join(plots_dir, temp_folder, "response_to_feedback"),
            )
            get_table_for_intercept_and_slope(slope_intercept_dict)

            make_plots_for_rounds(data_dict=data_dict, plot_dir=os.path.join(plots_dir, temp_folder))
            calculate_proportion_change(
                data_dict=data_dict,
                plot_dir=os.path.join(plots_dir, temp_folder, "proportion_change"),
            )


def plot_temperature_summary(summary_data: dict, output_dir: str):
    """Plot temperature-vs-rounds summary for one ablation group (numerical + directional)."""
    temperatures = [0.2, 0.4, 0.6, 0.8, 1.0]
    markers = {"Deepseek-V3": "o", "Gemini 2.0 Flash": "s", "Llama 3.3": "^"}

    for feedback_type, title, output_key in [
        ("numerical", "Numerical Feedback", "numerical_output"),
        ("directional", "Directional Feedback", "directional_output"),
    ]:
        mean_data = summary_data[f"{feedback_type}_mean"]
        std_data = summary_data[f"{feedback_type}_std"]

        for model in mean_data:
            mean_vals = mean_data[model]
            std_vals = std_data[model]
            plt.plot(temperatures, mean_vals,
                     label=model, color=colors[MODEL_TO_COLOR[model]],
                     marker=markers[model], linewidth=3, markersize=8, zorder=3)
            upper = [m + s for m, s in zip(mean_vals, std_vals)]
            lower = [m - s for m, s in zip(mean_vals, std_vals)]
            plt.fill_between(temperatures, lower, upper,
                             color=colors[MODEL_TO_COLOR[model]], alpha=0.2, zorder=1)

        plt.xlabel("Temperature")
        plt.ylabel("Rounds For Solution")
        plt.title(title)
        plt.legend()
        plt.xticks(temperatures)
        plt.ylim(0, 17)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, summary_data[output_key]),
                    dpi=300, bbox_inches="tight")
        plt.close()


def run_temperature_summaries():
    """Generate all temperature summary plots from hardcoded data."""
    for key, summary_data in TEMPERATURE_SUMMARY_DATA.items():
        print(f"\nGenerating temperature summary plots: {key}")
        plot_temperature_summary(summary_data, BASE_PLOTS)


# %%
# ---------------------------------------------------------------------------
# Coordination summary analysis
# ---------------------------------------------------------------------------

COORDINATION_CONFIGS = [
    ("small_group_zero_shot", "Zero-shot", "Small"),
    ("small_group_zero_shot_COT", "Zero-shot CoT", "Small"),
    ("medium_group_zero_shot", "Zero-shot", "Medium"),
    ("medium_group_zero_shot_COT", "Zero-shot CoT", "Medium"),
    ("large_group_zero_shot", "Zero-shot", "Large"),
    ("large_group_zero_shot_COT", "Zero-shot CoT", "Large"),
]


def run_coordination_summary():
    """Collect game-level coordination metrics and generate summary CSVs + signature plots."""
    summary_dir = os.path.join(
        "LLM_Responses_And_Gameplay_Information",
        "Game_Plots",
        "summary_metrics",
    )
    os.makedirs(summary_dir, exist_ok=True)

    metric_frames = []
    for folder_name, prompt_label, group_label in COORDINATION_CONFIGS:
        data_dict = get_data_in_dict(
            os.path.join(
                "LLM_Responses_And_Gameplay_Information",
                "LLM_Responses",
                folder_name,
            )
        )
        metric_frames.append(
            collect_game_metrics(
                data_dict,
                prompt_label=prompt_label,
                group_label=group_label,
            )
        )

    main_metrics_raw = pd.concat(metric_frames, ignore_index=True)

    # Deduplicate human baselines (same humans appear across prompt conditions)
    human_metrics = (
        main_metrics_raw[main_metrics_raw["model"] == "Humans"]
        .sort_values(["group", "feedback", "run", "game_index", "prompt"])
        .drop_duplicates(subset=["group", "feedback", "model", "run", "game_index"])
        .assign(prompt="Human baseline")
    )
    non_human_metrics = main_metrics_raw[main_metrics_raw["model"] != "Humans"]
    main_metrics = (
        pd.concat([human_metrics, non_human_metrics], ignore_index=True)
        .sort_values(["group", "prompt", "feedback", "model", "run", "game_index"])
        .reset_index(drop=True)
    )
    main_metrics.to_csv(os.path.join(summary_dir, "main_game_metrics.csv"), index=False)
    print(f"Saved main_game_metrics.csv ({len(main_metrics)} rows)")

    # Pooled population summary
    signature_metrics = main_metrics[main_metrics["population"].isin(["Humans", "LLMs"])]
    pooled_summary = summarize_game_metrics(
        signature_metrics,
        ["group", "feedback", "population"],
    )
    print_metric_table(pooled_summary)
    pooled_summary.to_csv(os.path.join(summary_dir, "pooled_population_summary.csv"), index=False)

    # Mixed group summary
    mixed_summary = summarize_game_metrics(
        main_metrics[main_metrics["population"] == "Mixed"],
        ["group", "feedback", "population"],
    )
    if not mixed_summary.empty:
        print_metric_table(mixed_summary)
        mixed_summary.to_csv(os.path.join(summary_dir, "mixed_group_summary.csv"), index=False)

    # Per-model summary
    model_summary = summarize_game_metrics(
        main_metrics,
        ["group", "prompt", "feedback", "model", "population"],
    )
    model_summary.to_csv(os.path.join(summary_dir, "model_condition_summary.csv"), index=False)

    # Competitive conditions (LLMs beating humans)
    human_baseline = (
        model_summary[model_summary["model"] == "Humans"]
        [["group", "feedback", "mean_rounds"]]
        .drop_duplicates(subset=["group", "feedback"])
        .rename(columns={"mean_rounds": "human_mean_rounds"})
    )
    competitive_conditions = (
        model_summary[model_summary["population"] == "LLMs"]
        .merge(human_baseline, on=["group", "feedback"], how="left")
    )
    competitive_conditions = (
        competitive_conditions[
            competitive_conditions["mean_rounds"] < competitive_conditions["human_mean_rounds"]
        ][["group", "prompt", "feedback", "model", "mean_rounds", "human_mean_rounds", "success_rate"]]
        .sort_values(["group", "feedback", "prompt", "model"])
        .drop_duplicates()
        .reset_index(drop=True)
    )
    print_metric_table(competitive_conditions)
    competitive_conditions.to_csv(os.path.join(summary_dir, "competitive_conditions.csv"), index=False)

    # Numerical benefit analysis
    pooled_numerical_benefit = (
        pooled_summary
        .pivot_table(index=["group", "population"], columns="feedback", values="mean_rounds")
        .reset_index()
    )
    pooled_numerical_benefit["numerical_benefit"] = (
        pooled_numerical_benefit["Directional"] - pooled_numerical_benefit["Numerical"]
    )
    print_metric_table(pooled_numerical_benefit)
    pooled_numerical_benefit.to_csv(os.path.join(summary_dir, "pooled_numerical_benefit.csv"), index=False)

    model_numerical_benefit = (
        model_summary
        .pivot_table(
            index=["group", "prompt", "model", "population"],
            columns="feedback",
            values="mean_rounds",
        )
        .reset_index()
    )
    model_numerical_benefit["numerical_benefit"] = (
        model_numerical_benefit["Directional"] - model_numerical_benefit["Numerical"]
    )
    model_numerical_benefit.to_csv(
        os.path.join(summary_dir, "numerical_benefit_summary.csv"),
        index=False,
    )

    # Remove legacy file if present
    legacy_signature_path = Path(summary_dir) / "pooled_coordination_signature.pdf"
    if legacy_signature_path.exists():
        legacy_signature_path.unlink()

    # Coordination signature plots
    plot_coordination_signature_by_feedback(
        model_summary,
        output_dir=summary_dir,
    )

    print(f"\nCoordination summary complete. Outputs in {summary_dir}/")


# %%
# ---------------------------------------------------------------------------
# Role differentiation analysis
# ---------------------------------------------------------------------------

def format_ci_row(row, metric):
    mean = row[f'{metric}_mean']
    low = row[f'{metric}_ci_low']
    high = row[f'{metric}_ci_high']
    if pd.notna(low) and pd.notna(high):
        return f'{mean:.3f} [{low:.3f}, {high:.3f}]'
    return f'{mean:.3f}'


def run_role_differentiation():
    """Run player-level role differentiation analysis and print formatted tables."""
    from role_differentiation_utils import run_role_differentiation_analysis

    summary_dir = os.path.join(
        "LLM_Responses_And_Gameplay_Information",
        "Game_Plots",
        "summary_metrics",
    )

    role_results = run_role_differentiation_analysis(
        base_dir=Path('LLM_Responses_And_Gameplay_Information') / 'LLM_Responses',
        summary_dir=Path(summary_dir),
    )

    print(f"\nRole differentiation analysis complete.")


# %%
# ---------------------------------------------------------------------------
# Gameplay grid plots (merged from plot_gameplay.py)
# ---------------------------------------------------------------------------

N_GAMES = 5
GAMEPLAY_OUTPUT_DIR = os.path.join("LLM_Responses_And_Gameplay_Information", "Game_Plots", "gameplay_figures")

GAMEPLAY_COLORS = {
    "group_sum": "#2166AC",
    "target": "#B2182B",
    "fill": "#2166AC",
}


def pick_run(model_dict: dict, day: int = 3):
    """Pick the first run matching the given day number, else the first run."""
    pattern = re.compile(rf"day_{day}(?!\d)")
    for run_name in model_dict:
        if pattern.search(run_name):
            return run_name
    return next(iter(model_dict))


def extract_games(run_data: dict, n_games: int, feedback: str = "numerical"):
    """Return up to *n_games* games of the given feedback type.

    feedback: "numerical" (odd indices), "directional" (even indices), or "all".
    """
    games = []
    for game_idx in range(len(run_data["mystery_number"])):
        if feedback == "numerical" and game_idx % 2 == 0:
            continue
        if feedback == "directional" and game_idx % 2 == 1:
            continue
        decisions = []
        for player in run_data["decisions_dict"]:
            rounds = run_data["decisions_dict"][player][game_idx]
            if "Nan" in rounds:
                rounds = [np.nan] * len(rounds)
            decisions.append([int(v) if isinstance(v, (int, float)) and not np.isnan(v) else np.nan for v in rounds])
        sums = np.nansum(decisions, axis=0)
        mystery = run_data["mystery_number"][game_idx]
        games.append((decisions, sums, mystery))
        if len(games) >= n_games:
            break
    return games


def plot_gameplay_grid(data_dict: dict, model_order: list, n_games: int,
                       output_path: str, day: int = 3, feedback: str = "numerical"):
    """Plot a grid of gameplay traces: one row per model, one column per game."""
    from matplotlib.lines import Line2D

    n_rows = len(model_order)
    n_cols = n_games

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(3.0 * n_cols, 2.8 * n_rows),
        sharey=True,
        squeeze=False,
        gridspec_kw={"hspace": 0.45, "wspace": 0.15},
    )

    player_cmap = plt.colormaps.get_cmap("tab10").resampled(10)

    for row, model in enumerate(model_order):
        if model not in data_dict:
            continue
        run_name = pick_run(data_dict[model], day=day)
        games = extract_games(data_dict[model][run_name], n_games, feedback=feedback)

        for col in range(n_cols):
            ax = axes[row, col]

            if col >= len(games):
                ax.axis("off")
                continue

            decisions, sums, mystery = games[col]
            n_rounds = len(sums)
            xs = np.arange(n_rounds)

            # Individual player lines
            for pidx, player_dec in enumerate(decisions):
                ax.plot(
                    xs, player_dec,
                    linestyle="--", linewidth=0.9, alpha=0.5,
                    color=player_cmap(pidx), marker="o", markersize=2.5,
                    zorder=1,
                )

            # Group sum
            ax.plot(
                xs, sums,
                color=GAMEPLAY_COLORS["group_sum"], linewidth=2.0,
                marker="s", markersize=3.5, zorder=3,
            )

            # Target line
            ax.axhline(y=mystery, color=GAMEPLAY_COLORS["target"], linewidth=1.5, zorder=2)

            # Shaded gap
            ax.fill_between(xs, sums, mystery, color=GAMEPLAY_COLORS["fill"], alpha=0.08, zorder=0)

            # Axes styling
            ax.set_ylim(0, 150)
            ax.set_xlim(0, 14)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.grid(axis="y", alpha=0.15, linewidth=0.5)

            # X ticks — only label bottom row
            tick_pos = [0, 4, 9, 14]
            ax.set_xticks(tick_pos)
            if row == n_rows - 1:
                ax.set_xticklabels([t + 1 for t in tick_pos], fontsize=14)
            else:
                ax.set_xticklabels([])

            ax.tick_params(axis="y", labelsize=14)

            # Column titles on top row
            if row == 0:
                ax.set_title(f"Game {col + 1}", fontsize=16, pad=8)

        # Row label (model name)
        axes[row, 0].set_ylabel(model, fontsize=15, fontweight="bold", labelpad=10)

    # Shared axis labels
    fig.supxlabel("Round Number", fontsize=18, y=0.035)
    fig.supylabel("Guess Value, Group Sum", fontsize=18, x=0.035)

    # Legend
    legend_handles = [
        Line2D([0], [0], color="grey", linestyle="--", linewidth=0.9, alpha=0.6,
               marker="o", markersize=4, label="Individual guess"),
        Line2D([0], [0], color=GAMEPLAY_COLORS["group_sum"], linewidth=2.0,
               marker="s", markersize=5, label="Group sum"),
        Line2D([0], [0], color=GAMEPLAY_COLORS["target"], linewidth=1.5, label="Target"),
    ]
    fig.legend(
        handles=legend_handles, loc="upper center",
        ncol=3, fontsize=16, frameon=False,
        bbox_to_anchor=(0.5, 0.98),
    )

    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved to {output_path}")


def discover_days(data_dict: dict) -> list:
    """Return sorted list of unique day numbers across all models in data_dict."""
    days = set()
    for model in data_dict:
        for run_name in data_dict[model]:
            match = re.search(r"day_(\d+)", run_name)
            if match:
                days.add(int(match.group(1)))
    return sorted(days)


def get_model_order(data_dict: dict) -> list:
    """Return model names in a canonical display order."""
    preferred = ["Humans", "Deepseek-V3", "Deepseek-V3.1-T", "Gemini 2.0 Flash", "Llama 3.3", "Mixed"]
    models = list(data_dict.keys())
    ordered = [m for m in preferred if m in models]
    ordered += [m for m in models if m not in ordered]
    return ordered


def generate_all_gameplay(base_dir: str, output_dir: str, n_games: int,
                          condition_filter: str | None = None,
                          day_filter: int | None = None,
                          feedback_filter: str | None = None):
    """Generate gameplay plots for all (condition, day) combinations."""
    os.makedirs(output_dir, exist_ok=True)

    conditions = sorted([
        c for c in os.listdir(base_dir)
        if not c.startswith(".") and os.path.isdir(os.path.join(base_dir, c))
    ])

    if condition_filter:
        conditions = [c for c in conditions if c == condition_filter]

    for condition in conditions:
        cond_path = os.path.join(base_dir, condition)
        try:
            data_dict = get_data_in_dict(cond_path)
        except (FileNotFoundError, KeyError):
            continue

        if not data_dict:
            continue

        model_order = get_model_order(data_dict)
        days = discover_days(data_dict)

        if day_filter is not None:
            days = [d for d in days if d == day_filter]

        for day in days:
            day_pattern = re.compile(rf"day_{day}(?!\d)")
            has_day = any(
                any(day_pattern.search(run) for run in data_dict[model])
                for model in model_order
            )
            if not has_day:
                continue

            feedback_types = [feedback_filter] if feedback_filter else ["numerical", "directional"]
            for feedback in feedback_types:
                out_path = os.path.join(output_dir, f"{condition}_day_{day}_{feedback}.pdf")
                print(f"Generating {condition} day {day} {feedback} ({len(model_order)} models)...")
                plot_gameplay_grid(data_dict, model_order, n_games, out_path, day=day, feedback=feedback)


def run_gameplay_plots(condition=None, day=None, feedback=None):
    """Generate gameplay grid plots."""
    plt.rcParams.update({
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
    })
    generate_all_gameplay(
        BASE_DATA, GAMEPLAY_OUTPUT_DIR, N_GAMES,
        condition_filter=condition,
        day_filter=day,
        feedback_filter=feedback,
    )


# %%
# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

# Groups of conditions to merge for combined histogram grids.
# Each entry: output folder name -> list of condition data_dir values to merge.
COMBINED_HISTOGRAM_GROUPS = [
    {
        "name": "all_groups_zero_shot",
        "data_dirs": ["small_group_zero_shot", "medium_group_zero_shot", "large_group_zero_shot"],
        "file_prefix": "zero_shot",
    },
    {
        "name": "all_groups_zero_shot_COT",
        "data_dirs": ["small_group_zero_shot_COT", "medium_group_zero_shot_COT", "large_group_zero_shot_COT"],
        "file_prefix": "zero_shot_COT",
    },
]


def run_combined_histogram_grids():
    """Merge data across group sizes and generate combined histogram grids."""
    for group in COMBINED_HISTOGRAM_GROUPS:
        print(f"\n{'='*60}\nCombined histogram grid: {group['name']}\n{'='*60}")
        combined = {}
        for data_dir in group["data_dirs"]:
            dd = get_data_in_dict(os.path.join(BASE_DATA, data_dir))
            for model in dd:
                if model not in combined:
                    combined[model] = {}
                combined[model].update(dd[model])
        if not combined:
            print(f"  No data found, skipping.")
            continue
        grid_dir = os.path.join(BASE_PLOTS, "histograms", "all_groups")
        prefix = group.get("file_prefix", "")
        plot_histogram_grid(combined, grid_dir, decision_switch_magnitude=False, normalize=True, file_prefix=prefix)
        plot_histogram_grid(combined, grid_dir, decision_switch_magnitude=True, normalize=True, file_prefix=prefix)


def run_all(args):
    """Execute the full analysis pipeline based on CLI arguments."""
    if args.list:
        print("Available conditions:")
        for c in CONDITIONS:
            print(f"  {c['name']}")
        print("\nTable-only conditions:")
        for c in TABLE_ONLY_CONDITIONS:
            print(f"  {c['name']}")
        print("\nTemperature ablation groups:")
        for a in TEMPERATURE_ABLATIONS:
            print(f"  {a['name']}")
        print("\nCombined histogram groups:")
        for g in COMBINED_HISTOGRAM_GROUPS:
            print(f"  {g['name']}")
        print("\nCoordination configs:")
        for folder, prompt, group in COORDINATION_CONFIGS:
            print(f"  {folder} ({prompt}, {group})")
        print("\n--only choices: tables, plots, histograms, combined-histograms, combined-feedback, combined-rounds, slopes, reaction-slopes, temperature, gameplay, coordination, roles")
        return

    only = args.only

    # Combined feedback grid — can be run standalone
    if only == "combined-feedback":
        run_combined_feedback_plot()
        return

    if only == "combined-rounds":
        run_combined_rounds_plot()
        return

    if only == "slopes":
        run_slope_analysis()
        return

    if only == "reaction-slopes":
        run_reaction_slope_analysis()
        return

    # Combined histogram grids — can be run standalone
    if only == "combined-histograms":
        run_combined_histogram_grids()
        return

    # Gameplay — can be run standalone
    if only == "gameplay":
        run_gameplay_plots(
            condition=args.condition,
            day=getattr(args, "day", None),
            feedback=getattr(args, "feedback", None),
        )
        return

    # Coordination summary — can be run standalone
    if only == "coordination":
        run_coordination_summary()
        return

    # Role differentiation — can be run standalone
    if only == "roles":
        run_role_differentiation()
        return

    # Temperature — can be run standalone
    if only == "temperature":
        if args.condition:
            matching = [a for a in TEMPERATURE_ABLATIONS if a["name"] == args.condition]
            if matching:
                orig = TEMPERATURE_ABLATIONS.copy()
                TEMPERATURE_ABLATIONS.clear()
                TEMPERATURE_ABLATIONS.extend(matching)
                run_temperature_ablations()
                run_temperature_summaries()
                TEMPERATURE_ABLATIONS.clear()
                TEMPERATURE_ABLATIONS.extend(orig)
        else:
            run_temperature_ablations()
            run_temperature_summaries()
        return

    # Main conditions
    for cfg in CONDITIONS:
        if args.condition and cfg["name"] != args.condition:
            continue
        run_condition(cfg, only=only)

    # Combined histogram grids (when running everything)
    if only in (None, "histograms") and not args.condition:
        run_combined_histogram_grids()

    # Table-only conditions
    if only in (None, "tables"):
        for cfg in TABLE_ONLY_CONDITIONS:
            if args.condition and cfg["name"] != args.condition:
                continue
            run_table_only(cfg)

    # Temperature ablations (when running everything)
    if only is None and not args.condition:
        run_temperature_ablations()
        run_temperature_summaries()
    elif only is None and args.condition:
        matching = [a for a in TEMPERATURE_ABLATIONS if a["name"] == args.condition]
        if matching:
            orig = TEMPERATURE_ABLATIONS.copy()
            TEMPERATURE_ABLATIONS.clear()
            TEMPERATURE_ABLATIONS.extend(matching)
            run_temperature_ablations()
            run_temperature_summaries()
            TEMPERATURE_ABLATIONS.clear()
            TEMPERATURE_ABLATIONS.extend(orig)

    # Gameplay plots (when running everything)
    if only is None:
        run_gameplay_plots(
            condition=args.condition,
            day=getattr(args, "day", None),
            feedback=getattr(args, "feedback", None),
        )

    # Combined feedback plot (when running everything)
    if only is None:
        run_combined_feedback_plot()

    # Coordination summary (when running everything)
    if only is None:
        run_coordination_summary()

    # Role differentiation (when running everything)
    if only is None:
        run_role_differentiation()


# %%
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run the full analysis pipeline for the LLM group coordination study. "
                    "Generates tables, plots, and histograms for all experiment conditions."
    )
    parser.add_argument("--condition", type=str, default=None,
                        help="Run only a single condition by name (e.g. 'small_group_zero_shot'). "
                             "If omitted, all conditions are run.")
    parser.add_argument("--only", type=str, default=None,
                        choices=["tables", "plots", "histograms", "combined-histograms", "combined-feedback", "combined-rounds", "slopes", "reaction-slopes", "temperature", "gameplay", "coordination", "roles"],
                        help="Run only a specific step of the pipeline.")
    parser.add_argument("--day", type=int, default=None,
                        help="Day number for gameplay plots (e.g. 3, 14).")
    parser.add_argument("--feedback", type=str, default=None,
                        choices=["numerical", "directional"],
                        help="Feedback type for gameplay plots (default: both).")
    parser.add_argument("--list", action="store_true",
                        help="Print all available condition names and exit without running anything.")
    args = parser.parse_args()

    run_all(args)

# %%



