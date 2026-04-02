from __future__ import annotations

"""Player-level role-differentiation analyses used in the manuscript."""

import json
import math
import re
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib import colors as mcolors
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

DEFAULT_PERMUTATIONS = 1000
MAIN_CONFIGS: List[Tuple[str, str, str]] = [
    ("small_group_zero_shot", "Zero-shot", "Small"),
    ("small_group_zero_shot_COT", "Zero-shot CoT", "Small"),
    ("medium_group_zero_shot", "Zero-shot", "Medium"),
    ("medium_group_zero_shot_COT", "Zero-shot CoT", "Medium"),
    ("large_group_zero_shot", "Zero-shot", "Large"),
    ("large_group_zero_shot_COT", "Zero-shot CoT", "Large"),
]
MODEL_COLORS = {
    "Humans": "#009E73",
    "Deepseek-V3": "#D55E00",
    "Deepseek-V3.1-T": "#E69F00",
    "Gemini 2.0 Flash": "#0096A5",
    "Llama 3.3": "#CC79A7",
    "Mixed": "#D4C86A",
}

MODEL_MARKERS = {
    "Humans": "o",
    "Deepseek-V3": "s",
    "Deepseek-V3.1-T": "P",
    "Gemini 2.0 Flash": "D",
    "Llama 3.3": "^",
    "Mixed": "X",
}

GROUP_BLEND = {
    "Small": 0.55,
    "Medium": 0.30,
    "Large": 0.0,
}
def population_for_model(model: str) -> str:
    if model == "Humans":
        return "Humans"
    if model == "Mixed":
        return "Mixed"
    return "LLMs"
def blend_with_white(color: str, amount: float) -> tuple[float, float, float]:
    base = np.asarray(mcolors.to_rgb(color))
    white = np.ones(3)
    return tuple(base * (1 - amount) + white * amount)


def short_run_label(run_name: str) -> str:
    day_match = re.search(r"day_(\d+)", run_name)
    if day_match:
        return f"day {day_match.group(1)}"
    return run_name.replace("_", " ")


def condition_label(model: str, prompt: str) -> str:
    if model == "Humans":
        return "Humans"
    if model == "Mixed":
        return "Mixed"
    if prompt == "Zero-shot CoT":
        return f"{model} CoT"
    return model
def _iter_main_runs(base_dir: Path) -> Iterable[Tuple[str, str, str, str, str, str, dict]]:
    for folder_name, prompt_label, group_label in MAIN_CONFIGS:
        folder = base_dir / folder_name
        for model_dir in sorted(path for path in folder.iterdir() if path.is_dir()):
            model = model_dir.name
            if model == "Humans" and prompt_label == "Zero-shot CoT":
                continue
            prompt = "Human baseline" if model == "Humans" else prompt_label
            population = population_for_model(model)
            for run_dir in sorted(path for path in model_dir.iterdir() if path.is_dir()):
                log_path = run_dir / "log_file.json"
                if not log_path.exists():
                    continue
                data = json.loads(log_path.read_text())
                yield (
                    folder_name,
                    group_label,
                    prompt,
                    model,
                    population,
                    run_dir.name,
                    data,
                )


def build_player_round_metrics(base_dir: Path) -> pd.DataFrame:
    """Return one row per run, game, round, and player for the main study."""
    rows: List[Dict[str, object]] = []
    for folder_name, group_label, prompt, model, population, run_name, data in _iter_main_runs(base_dir):
        targets = data["random_chosen_number_across_games"]
        for game_zero_index, game in enumerate(data["model_outcomes"]):
            feedback = "Directional" if game_zero_index % 2 == 0 else "Numerical"
            feedback_game_index = game_zero_index // 2 + 1
            if feedback_game_index > 5:
                continue
            players = list(game.keys())
            sequences = {player: [float(value) for value in game[player]] for player in players}
            n_players = len(players)
            n_rounds = len(next(iter(sequences.values())))
            for round_zero_index in range(n_rounds):
                prev_guesses = (
                    {player: sequences[player][round_zero_index - 1] for player in players}
                    if round_zero_index > 0
                    else None
                )
                group_sum_prev = float(sum(prev_guesses.values())) if prev_guesses is not None else np.nan
                group_error_prev = (
                    float(targets[game_zero_index] - group_sum_prev)
                    if prev_guesses is not None
                    else np.nan
                )
                error_sign_prev = np.sign(group_error_prev) if prev_guesses is not None else np.nan
                for player in players:
                    guess = sequences[player][round_zero_index]
                    prev_guess = prev_guesses[player] if prev_guesses is not None else np.nan
                    delta = guess - prev_guess if prev_guesses is not None else np.nan
                    rows.append(
                        {
                            "group": group_label,
                            "prompt": prompt,
                            "feedback": feedback,
                            "model": model,
                            "population": population,
                            "run": run_name,
                            "source_folder": folder_name,
                            "game_index": game_zero_index + 1,
                            "feedback_game_index": feedback_game_index,
                            "player_id": player,
                            "n_players": n_players,
                            "target": float(targets[game_zero_index]),
                            "round_index": round_zero_index + 1,
                            "guess": guess,
                            "prev_guess": prev_guess,
                            "delta": delta,
                            "stayed": float(delta == 0) if prev_guesses is not None else np.nan,
                            "abs_delta": abs(delta) if prev_guesses is not None else np.nan,
                            "group_sum_prev": group_sum_prev,
                            "group_error_prev": group_error_prev,
                            "goal_consistent_update": (
                                float(error_sign_prev * delta)
                                if prev_guesses is not None and group_error_prev != 0
                                else np.nan
                            ),
                        }
                    )
    return pd.DataFrame(rows)

def compute_numerical_stay_profiles(
    player_round_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute per-game and per-session stay profiles for numerical games."""
    subset = player_round_df[
        (player_round_df["feedback"] == "Numerical")
        & (player_round_df["round_index"] > 1)
        & (player_round_df["population"].isin(["Humans", "LLMs", "Mixed"]))
    ].copy()

    game_group_cols = [
        "group",
        "feedback",
        "prompt",
        "model",
        "population",
        "run",
        "n_players",
        "game_index",
        "feedback_game_index",
        "player_id",
    ]
    per_game = (
        subset.groupby(game_group_cols, sort=False)["stayed"]
        .agg(stay_probability="mean", stay_rounds="size")
        .reset_index()
    )

    player_group_cols = [
        "group",
        "feedback",
        "prompt",
        "model",
        "population",
        "run",
        "n_players",
        "player_id",
    ]
    player_summary = (
        per_game.groupby(player_group_cols, sort=False)["stay_probability"]
        .agg(
            mean_stay_probability="mean",
            sd_stay_probability="std",
            valid_games="size",
        )
        .reset_index()
    )
    player_summary["se_stay_probability"] = (
        player_summary["sd_stay_probability"].fillna(0.0)
        / np.sqrt(player_summary["valid_games"].clip(lower=1))
    )
    return per_game, player_summary


def compute_numerical_feedback_change_profiles(
    player_round_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize signed residual feedback minus player change for numerical games."""
    subset = player_round_df[
        (player_round_df["feedback"] == "Numerical")
        & (player_round_df["round_index"] > 1)
        & player_round_df["group_error_prev"].notna()
        & player_round_df["delta"].notna()
    ].copy()
    subset["feedback_change_gap"] = subset["group_error_prev"] - subset["delta"]

    per_game = (
        subset.groupby(
            [
                "group",
                "feedback",
                "prompt",
                "model",
                "population",
                "run",
                "n_players",
                "game_index",
                "feedback_game_index",
                "player_id",
            ],
            as_index=False,
        )
        .agg(
            mean_feedback_change_gap=("feedback_change_gap", "mean"),
            rounds_used=("feedback_change_gap", "size"),
        )
    )

    player_summary = (
        per_game.groupby(
            [
                "group",
                "feedback",
                "prompt",
                "model",
                "population",
                "run",
                "n_players",
                "player_id",
            ],
            as_index=False,
        )
        .agg(
            mean_feedback_change_gap=("mean_feedback_change_gap", "mean"),
            sd_feedback_change_gap=("mean_feedback_change_gap", "std"),
            valid_games=("mean_feedback_change_gap", "size"),
        )
    )
    player_summary["se_feedback_change_gap"] = (
        player_summary["sd_feedback_change_gap"].fillna(0.0)
        / np.sqrt(player_summary["valid_games"].clip(lower=1))
    )
    return per_game, player_summary


def summarize_numerical_stay_by_day(
    player_summary_df: pd.DataFrame,
) -> pd.DataFrame:
    """Average player stay profiles within each run/day."""
    summary = player_summary_df.copy()
    summary["day"] = summary["run"].str.extract(r"day_(\d+)").astype(int)
    summary["condition"] = summary.apply(
        lambda row: condition_label(row["model"], row["prompt"]),
        axis=1,
    )
    rows: List[Dict[str, object]] = []
    group_cols = [
        "group",
        "feedback",
        "prompt",
        "model",
        "population",
        "run",
        "day",
        "condition",
    ]
    for keys, run_df in summary.groupby(group_cols, sort=False):
        values = run_df["mean_stay_probability"].to_numpy(dtype=float)
        rows.append(
            {
                **dict(zip(group_cols, keys)),
                "participants": int(len(run_df)),
                "mean_stay_probability_across_participants": float(values.mean()),
                "sd_stay_probability_across_participants": (
                    float(values.std(ddof=1)) if len(values) > 1 else 0.0
                ),
                "se_stay_probability_across_participants": (
                    float(values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else 0.0
                ),
            }
        )
    return pd.DataFrame(rows)


def summarize_numerical_stay_trajectories(
    per_game_df: pd.DataFrame,
) -> pd.DataFrame:
    """Average player stay probability within each run and numerical game."""
    summary = per_game_df.copy()
    rows: List[Dict[str, object]] = []
    group_cols = [
        "group",
        "feedback",
        "prompt",
        "model",
        "population",
        "run",
        "feedback_game_index",
    ]
    for keys, game_df in summary.groupby(group_cols, sort=False):
        values = game_df["stay_probability"].to_numpy(dtype=float)
        rows.append(
            {
                **dict(zip(group_cols, keys)),
                "participants": int(len(game_df)),
                "mean_stay_probability_across_participants": float(values.mean()),
                "sd_stay_probability_across_participants": (
                    float(values.std(ddof=1)) if len(values) > 1 else 0.0
                ),
                "se_stay_probability_across_participants": (
                    float(values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else 0.0
                ),
            }
        )
    return pd.DataFrame(rows)


def compute_numerical_stay_extremes(
    per_game_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute run-level and grouped proportions of players with per-game stay probability 0 or 1."""
    summary = per_game_df.copy()
    summary["condition"] = summary.apply(
        lambda row: condition_label(row["model"], row["prompt"]),
        axis=1,
    )
    summary["stay_prob_zero"] = np.isclose(summary["stay_probability"], 0.0).astype(float)
    summary["stay_prob_one"] = np.isclose(summary["stay_probability"], 1.0).astype(float)

    game_group_cols = [
        "group",
        "feedback",
        "prompt",
        "model",
        "population",
        "run",
        "condition",
        "game_index",
    ]
    by_game = (
        summary.groupby(game_group_cols, sort=False)[["stay_prob_zero", "stay_prob_one"]]
        .mean()
        .reset_index()
        .rename(
            columns={
                "stay_prob_zero": "proportion_stay_probability_zero",
                "stay_prob_one": "proportion_stay_probability_one",
            }
        )
    )

    run_group_cols = [
        "group",
        "feedback",
        "prompt",
        "model",
        "population",
        "run",
        "condition",
    ]
    by_run = (
        by_game.groupby(run_group_cols, sort=False)[
            ["proportion_stay_probability_zero", "proportion_stay_probability_one"]
        ]
        .mean()
        .reset_index()
    )

    rows: List[Dict[str, object]] = []
    group_cols = ["group", "feedback", "prompt", "model", "population", "condition"]
    for keys, group_df in by_run.groupby(group_cols, sort=False):
        zero_vals = group_df["proportion_stay_probability_zero"].to_numpy(dtype=float)
        one_vals = group_df["proportion_stay_probability_one"].to_numpy(dtype=float)
        n_runs = len(group_df)
        rows.append(
            {
                **dict(zip(group_cols, keys)),
                "runs": int(n_runs),
                "proportion_stay_probability_zero_mean": float(zero_vals.mean()),
                "proportion_stay_probability_zero_se": (
                    float(zero_vals.std(ddof=1) / np.sqrt(n_runs)) if n_runs > 1 else 0.0
                ),
                "proportion_stay_probability_one_mean": float(one_vals.mean()),
                "proportion_stay_probability_one_se": (
                    float(one_vals.std(ddof=1) / np.sqrt(n_runs)) if n_runs > 1 else 0.0
                ),
            }
        )
    return by_run, pd.DataFrame(rows)
def plot_numerical_stay_profiles(
    per_game_df: pd.DataFrame,
    ranked_summary_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Plot per-session numerical stay profiles with one subplot per five-game block."""
    panel_order = [
        ("Humans", "Human baseline", "Humans"),
        ("Deepseek-V3", "Zero-shot", "DeepSeek-V3"),
        ("Deepseek-V3", "Zero-shot CoT", "DeepSeek-V3 CoT"),
        ("Deepseek-V3.1-T", "Zero-shot CoT", "DeepSeek-V3.1-T CoT"),
        ("Gemini 2.0 Flash", "Zero-shot", "Gemini 2.0 Flash"),
        ("Gemini 2.0 Flash", "Zero-shot CoT", "Gemini 2.0 Flash CoT"),
        ("Llama 3.3", "Zero-shot", "Llama 3.3"),
        ("Llama 3.3", "Zero-shot CoT", "Llama 3.3 CoT"),
        ("Mixed", "Zero-shot", "Mixed"),
    ]
    groups = ["Small", "Medium", "Large"]
    game_shades = {
        1: 0.72,
        2: 0.54,
        3: 0.36,
        4: 0.18,
        5: 0.0,
    }

    with PdfPages(output_path) as pdf:
        for model, prompt, row_title in panel_order:
            for group in groups:
                condition_summary = ranked_summary_df[
                    (ranked_summary_df["group"] == group)
                    & (ranked_summary_df["model"] == model)
                    & (ranked_summary_df["prompt"] == prompt)
                ].copy()
                if condition_summary.empty:
                    continue

                condition_games = per_game_df[
                    (per_game_df["group"] == group)
                    & (per_game_df["model"] == model)
                    & (per_game_df["prompt"] == prompt)
                ].copy()
                run_names = list(condition_summary["run"].drop_duplicates())
                n_runs = len(run_names)
                ncols = 3 if n_runs >= 5 else 2
                nrows = math.ceil(n_runs / ncols)
                fig, axes = plt.subplots(
                    nrows,
                    ncols,
                    figsize=(4.3 * ncols, 3.25 * nrows),
                    squeeze=False,
                    sharey=True,
                )
                axes_flat = axes.flatten()
                base_color = MODEL_COLORS.get(model, "#444444")

                for ax, run_name in zip(axes_flat, run_names):
                    run_summary = condition_summary[condition_summary["run"] == run_name].copy()
                    run_games = condition_games[condition_games["run"] == run_name].copy()
                    player_ids = sorted(run_summary["player_id"].tolist())
                    x_positions = np.arange(len(player_ids))

                    for x_index, player_id in enumerate(player_ids):
                        player_games = run_games[
                            run_games["player_id"] == player_id
                        ].sort_values("feedback_game_index")
                        game_vals = player_games["stay_probability"].to_numpy(dtype=float)
                        if game_vals.size > 0:
                            jitter = np.linspace(-0.12, 0.12, game_vals.size)
                            for x_jitter, (_, row) in zip(jitter, player_games.iterrows()):
                                marker_color = blend_with_white(
                                    base_color,
                                    game_shades.get(int(row["feedback_game_index"]), 0.0),
                                )
                                ax.scatter(
                                    x_index + x_jitter,
                                    float(row["stay_probability"]),
                                    s=22,
                                    color=marker_color,
                                    alpha=0.85,
                                    edgecolors="white",
                                    linewidths=0.5,
                                    zorder=1,
                                )

                    run_summary = run_summary.sort_values("player_id")
                    ax.errorbar(
                        x_positions,
                        run_summary["mean_stay_probability"],
                        yerr=run_summary["se_stay_probability"],
                        fmt=MODEL_MARKERS.get(model, "o"),
                        color=base_color,
                        markerfacecolor=base_color if prompt != "Zero-shot CoT" else "white",
                        markeredgecolor=base_color,
                        markersize=6,
                        linewidth=1.4,
                        elinewidth=1.4,
                        capsize=3,
                        zorder=2,
                    )
                    ax.set_title(short_run_label(run_name))
                    ax.set_xticks(x_positions)
                    ax.set_xticklabels(player_ids)
                    ax.set_ylim(-0.02, 1.02)
                    ax.grid(axis="y", alpha=0.22)
                    valid_games = int(run_summary["valid_games"].min())
                    ax.text(
                        0.97,
                        0.06,
                        f"G={valid_games}",
                        transform=ax.transAxes,
                        ha="right",
                        va="bottom",
                        fontsize=8.5,
                        color="#4f5b62",
                    )

                for ax in axes_flat[n_runs:]:
                    ax.set_axis_off()

                for ax in axes[:, 0]:
                    ax.set_ylabel("Mean stay probability")
                for ax in axes[-1, :]:
                    if ax.has_data():
                        ax.set_xlabel("Player")

                fig.suptitle(
                    f"{row_title} | {group} numerical sessions\n"
                    "Points: per-game stay probability (game 1 lightest, game 5 darkest); "
                    "markers and error bars: mean ± SE across games",
                    y=0.995,
                    fontsize=13,
                )
                fig.tight_layout(rect=[0, 0, 1, 0.97])
                pdf.savefig(fig, bbox_inches="tight")
                plt.close(fig)


def plot_selected_numerical_stay_profiles(
    per_game_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Plot the selected numerical stay profiles used in the paper."""
    row_order = [
        ("Humans", "Human baseline", "Humans"),
        ("Deepseek-V3", "Zero-shot", "Deepseek-V3"),
        ("Deepseek-V3.1-T", "Zero-shot CoT", "Deepseek-V3.1-T"),
        ("Gemini 2.0 Flash", "Zero-shot", "Gemini 2.0 Flash"),
        ("Llama 3.3", "Zero-shot", "Llama 3.3"),
        ("Mixed", "Zero-shot", "Mixed"),
    ]
    selected_columns = [
        ("Small", "day_10"),
        ("Medium", "day_1"),
        ("Large", "day_15"),
    ]
    game_shades = {
        1: 0.72,
        2: 0.54,
        3: 0.36,
        4: 0.18,
        5: 0.0,
    }

    fig, axes = plt.subplots(
        len(row_order),
        len(selected_columns),
        figsize=(13.8, 15.6),
        squeeze=False,
        sharey=True,
    )

    for col_index, (group, day_token) in enumerate(selected_columns):
        group_summary = summary_df[
            (summary_df["group"] == group) & (summary_df["run"].str.contains(day_token))
        ]
        if group_summary.empty:
            continue
        n_players = int(group_summary["n_players"].iloc[0])
        axes[0, col_index].set_title(
            f"{n_players}-player session",
            fontsize=15,
            pad=10,
        )

    for row_index, (model, prompt, row_label) in enumerate(row_order):
        base_color = MODEL_COLORS.get(model, "#444444")
        for col_index, (group, day_token) in enumerate(selected_columns):
            ax = axes[row_index, col_index]
            run_summary = summary_df[
                (summary_df["group"] == group)
                & (summary_df["model"] == model)
                & (summary_df["prompt"] == prompt)
                & (summary_df["run"].str.contains(day_token))
            ].copy()
            run_games = per_game_df[
                (per_game_df["group"] == group)
                & (per_game_df["model"] == model)
                & (per_game_df["prompt"] == prompt)
                & (per_game_df["run"].str.contains(day_token))
            ].copy()

            if run_summary.empty:
                ax.set_axis_off()
                continue

            run_name = run_summary["run"].iloc[0]
            run_summary = run_summary[run_summary["run"] == run_name].sort_values("player_id")
            run_games = run_games[run_games["run"] == run_name].sort_values(
                ["player_id", "feedback_game_index"]
            )

            player_ids = run_summary["player_id"].tolist()
            x_positions = np.arange(len(player_ids))

            for x_index, player_id in enumerate(player_ids):
                player_games = run_games[run_games["player_id"] == player_id]
                if player_games.empty:
                    continue
                jitter = np.linspace(-0.12, 0.12, len(player_games))
                for x_jitter, (_, game_row) in zip(jitter, player_games.iterrows()):
                    marker_color = blend_with_white(
                        base_color,
                        game_shades.get(int(game_row["feedback_game_index"]), 0.0),
                    )
                    ax.scatter(
                        x_index + x_jitter,
                        float(game_row["stay_probability"]),
                        s=30,
                        color=marker_color,
                        alpha=0.9,
                        edgecolors="white",
                        linewidths=0.6,
                        zorder=1,
                    )

            ax.errorbar(
                x_positions,
                run_summary["mean_stay_probability"],
                yerr=run_summary["se_stay_probability"],
                fmt=MODEL_MARKERS.get(model, "o"),
                color=base_color,
                markerfacecolor=base_color if prompt != "Zero-shot CoT" else "white",
                markeredgecolor=base_color,
                markersize=8,
                linewidth=1.6,
                elinewidth=1.4,
                capsize=3,
                zorder=2,
            )
            ax.set_xticks(x_positions)
            ax.set_xticklabels(player_ids, fontsize=11)
            ax.set_ylim(-0.02, 1.02)
            ax.grid(axis="y", alpha=0.22)
            ax.tick_params(axis="y", labelsize=11)
            if row_index == len(row_order) - 1:
                ax.set_xlabel("Player", fontsize=13)
            if col_index == 0:
                ax.set_ylabel(f"{row_label}\nMean stay probability", fontsize=13)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)


def plot_numerical_feedback_change_profiles(
    per_game_df: pd.DataFrame,
    player_summary_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Plot per-session numerical feedback-minus-change profiles with one subplot per five-game block."""
    panel_order = [
        ("Humans", "Human baseline", "Humans"),
        ("Deepseek-V3", "Zero-shot", "DeepSeek-V3"),
        ("Deepseek-V3", "Zero-shot CoT", "DeepSeek-V3 CoT"),
        ("Deepseek-V3.1-T", "Zero-shot CoT", "DeepSeek-V3.1-T CoT"),
        ("Gemini 2.0 Flash", "Zero-shot", "Gemini 2.0 Flash"),
        ("Gemini 2.0 Flash", "Zero-shot CoT", "Gemini 2.0 Flash CoT"),
        ("Llama 3.3", "Zero-shot", "Llama 3.3"),
        ("Llama 3.3", "Zero-shot CoT", "Llama 3.3 CoT"),
        ("Mixed", "Zero-shot", "Mixed"),
    ]
    groups = ["Small", "Medium", "Large"]
    game_shades = {
        1: 0.72,
        2: 0.54,
        3: 0.36,
        4: 0.18,
        5: 0.0,
    }

    with PdfPages(output_path) as pdf:
        for model, prompt, row_title in panel_order:
            for group in groups:
                condition_summary = player_summary_df[
                    (player_summary_df["group"] == group)
                    & (player_summary_df["model"] == model)
                    & (player_summary_df["prompt"] == prompt)
                ].copy()
                if condition_summary.empty:
                    continue

                condition_games = per_game_df[
                    (per_game_df["group"] == group)
                    & (per_game_df["model"] == model)
                    & (per_game_df["prompt"] == prompt)
                ].copy()
                run_names = list(condition_summary["run"].drop_duplicates())
                n_runs = len(run_names)
                ncols = 3 if n_runs >= 5 else 2
                nrows = math.ceil(n_runs / ncols)
                fig, axes = plt.subplots(
                    nrows,
                    ncols,
                    figsize=(4.3 * ncols, 3.35 * nrows),
                    squeeze=False,
                    sharey=True,
                )
                axes_flat = axes.flatten()
                base_color = MODEL_COLORS.get(model, "#444444")

                y_values_all: List[float] = []

                for ax, run_name in zip(axes_flat, run_names):
                    run_summary = condition_summary[condition_summary["run"] == run_name].copy()
                    run_games = condition_games[condition_games["run"] == run_name].copy()
                    player_ids = sorted(run_summary["player_id"].tolist())
                    x_positions = np.arange(len(player_ids))

                    for x_index, player_id in enumerate(player_ids):
                        player_games = run_games[
                            run_games["player_id"] == player_id
                        ].sort_values("feedback_game_index")
                        game_vals = player_games["mean_feedback_change_gap"].to_numpy(dtype=float)
                        if game_vals.size > 0:
                            y_values_all.extend(game_vals.tolist())
                            jitter = np.linspace(-0.12, 0.12, game_vals.size)
                            for x_jitter, (_, row) in zip(jitter, player_games.iterrows()):
                                marker_color = blend_with_white(
                                    base_color,
                                    game_shades.get(int(row["feedback_game_index"]), 0.0),
                                )
                                ax.scatter(
                                    x_index + x_jitter,
                                    float(row["mean_feedback_change_gap"]),
                                    s=22,
                                    color=marker_color,
                                    alpha=0.85,
                                    edgecolors="white",
                                    linewidths=0.5,
                                    zorder=1,
                                )

                    run_summary = run_summary.sort_values("player_id")
                    ax.errorbar(
                        x_positions,
                        run_summary["mean_feedback_change_gap"],
                        yerr=run_summary["se_feedback_change_gap"],
                        fmt=MODEL_MARKERS.get(model, "o"),
                        color=base_color,
                        markerfacecolor=base_color if prompt != "Zero-shot CoT" else "white",
                        markeredgecolor=base_color,
                        markersize=6,
                        linewidth=1.4,
                        elinewidth=1.4,
                        capsize=3,
                        zorder=2,
                    )
                    ax.axhline(0.0, color="#9aa0a6", linewidth=1.0, linestyle="--", alpha=0.85)
                    ax.set_title(short_run_label(run_name))
                    ax.set_xticks(x_positions)
                    ax.set_xticklabels(player_ids)
                    ax.grid(axis="y", alpha=0.22)
                    valid_games = int(run_summary["valid_games"].min())
                    ax.text(
                        0.97,
                        0.06,
                        f"G={valid_games}",
                        transform=ax.transAxes,
                        ha="right",
                        va="bottom",
                        fontsize=8.5,
                        color="#4f5b62",
                    )

                if y_values_all:
                    y_arr = np.asarray(y_values_all, dtype=float)
                    ymax = np.nanmax(np.abs(y_arr))
                    pad = max(2.0, 0.08 * ymax)
                    ylim = max(5.0, ymax + pad)
                else:
                    ylim = 5.0

                for ax in axes_flat[:n_runs]:
                    ax.set_ylim(-ylim, ylim)

                for ax in axes_flat[n_runs:]:
                    ax.set_axis_off()

                for ax in axes[:, 0]:
                    ax.set_ylabel("Mean numerical feedback - player change")
                for ax in axes[-1, :]:
                    if ax.has_data():
                        ax.set_xlabel("Player")

                fig.suptitle(
                    f"{row_title} | {group} numerical sessions\n"
                    "Points: per-game mean(feedback - player change) "
                    "(game 1 lightest, game 5 darkest); markers and error bars: mean ± SE across games",
                    y=0.995,
                    fontsize=13,
                )
                fig.tight_layout(rect=[0, 0, 1, 0.97])
                pdf.savefig(fig, bbox_inches="tight")
                plt.close(fig)
def plot_numerical_stay_by_day_barplots(
    by_day_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Plot one day-level bar chart per subplot with model conditions on the x-axis."""
    condition_order = [
        "Humans",
        "Deepseek-V3",
        "Deepseek-V3 CoT",
        "Deepseek-V3.1-T CoT",
        "Gemini 2.0 Flash",
        "Gemini 2.0 Flash CoT",
        "Llama 3.3",
        "Llama 3.3 CoT",
        "Mixed",
    ]
    groups = ["Small", "Medium", "Large"]

    with PdfPages(output_path) as pdf:
        for group in groups:
            group_df = by_day_df[by_day_df["group"] == group].copy()
            if group_df.empty:
                continue
            days = sorted(group_df["day"].unique())
            n_days = len(days)
            ncols = 3
            nrows = math.ceil(n_days / ncols)
            fig, axes = plt.subplots(
                nrows,
                ncols,
                figsize=(4.8 * ncols, 3.6 * nrows),
                squeeze=False,
                sharey=True,
            )
            axes_flat = axes.flatten()
            for ax, day in zip(axes_flat, days):
                day_df = group_df[group_df["day"] == day].copy()
                day_df["condition"] = pd.Categorical(
                    day_df["condition"],
                    categories=condition_order,
                    ordered=True,
                )
                day_df = day_df.sort_values("condition")
                x_positions = np.arange(len(day_df))
                colors = [MODEL_COLORS.get(model, "#444444") for model in day_df["model"]]
                hatches = [
                    "//" if prompt == "Zero-shot CoT" else ""
                    for prompt in day_df["prompt"]
                ]
                bars = ax.bar(
                    x_positions,
                    day_df["mean_stay_probability_across_participants"],
                    color=colors,
                    edgecolor="#444444",
                    linewidth=0.8,
                    alpha=0.85,
                )
                for bar, hatch in zip(bars, hatches):
                    bar.set_hatch(hatch)
                ax.errorbar(
                    x_positions,
                    day_df["mean_stay_probability_across_participants"],
                    yerr=day_df["se_stay_probability_across_participants"],
                    fmt="none",
                    ecolor="#333333",
                    elinewidth=1.0,
                    capsize=3,
                    zorder=3,
                )
                ax.set_title(f"Day {day}")
                ax.set_xticks(x_positions)
                ax.set_xticklabels(day_df["condition"], rotation=45, ha="right")
                ax.set_ylim(0.0, 1.02)
                ax.grid(axis="y", alpha=0.2)
            for ax in axes_flat[n_days:]:
                ax.set_axis_off()
            for ax in axes[:, 0]:
                ax.set_ylabel("Mean stay probability")
            fig.suptitle(
                f"{group} numerical sessions\nMean ± SE across participants within each five-game session",
                y=0.995,
                fontsize=14,
            )
            fig.tight_layout(rect=[0, 0, 1, 0.97])
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)


def plot_numerical_stay_extremes(
    extremes_summary_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Plot mean run-level proportions of players with per-game stay probability 0 and 1."""
    condition_order = [
        "Humans",
        "Deepseek-V3",
        "Deepseek-V3 CoT",
        "Deepseek-V3.1-T CoT",
        "Gemini 2.0 Flash",
        "Gemini 2.0 Flash CoT",
        "Llama 3.3",
        "Llama 3.3 CoT",
        "Mixed",
    ]
    groups = ["Small", "Medium", "Large"]
    metrics = [
        ("proportion_stay_probability_zero", "Proportion with per-game stay probability = 0"),
        ("proportion_stay_probability_one", "Proportion with per-game stay probability = 1"),
    ]

    fig, axes = plt.subplots(1, len(metrics), figsize=(15.6, 4.8), sharey=True)
    x_positions = np.arange(len(condition_order))
    bar_width = 0.24

    for ax, (metric_stub, title) in zip(axes, metrics):
        for offset_idx, group in enumerate(groups):
            group_df = extremes_summary_df[extremes_summary_df["group"] == group].copy()
            group_df["condition"] = pd.Categorical(
                group_df["condition"],
                categories=condition_order,
                ordered=True,
            )
            group_df = group_df.sort_values("condition")
            metric_map = {
                row["condition"]: (
                    float(row[f"{metric_stub}_mean"]),
                    float(row[f"{metric_stub}_se"]),
                )
                for _, row in group_df.iterrows()
            }
            heights = [metric_map.get(condition, (np.nan, np.nan))[0] for condition in condition_order]
            errors = [metric_map.get(condition, (np.nan, np.nan))[1] for condition in condition_order]
            offset = (offset_idx - 1) * bar_width
            bar_colors = []
            for condition in condition_order:
                row = group_df[group_df["condition"] == condition]
                if row.empty:
                    bar_colors.append(blend_with_white("#666666", GROUP_BLEND[group]))
                else:
                    model = row.iloc[0]["model"]
                    bar_colors.append(
                        blend_with_white(MODEL_COLORS.get(model, "#666666"), GROUP_BLEND[group])
                    )
            ax.bar(
                x_positions + offset,
                heights,
                width=bar_width,
                color=bar_colors,
                edgecolor="#444444",
                linewidth=0.8,
                alpha=0.95,
                label=group,
            )
            ax.errorbar(
                x_positions + offset,
                heights,
                yerr=errors,
                fmt="none",
                ecolor="#333333",
                elinewidth=1.0,
                capsize=3,
                zorder=3,
            )

        ax.set_title(title)
        ax.set_xticks(x_positions)
        ax.set_xticklabels(condition_order, rotation=45, ha="right")
        ax.set_ylim(0.0, 1.02)
        ax.grid(axis="y", alpha=0.2)

    axes[0].set_ylabel("Mean across runs")
    legend_handles = [
        Line2D(
            [],
            [],
            color="none",
            marker="s",
            markersize=10,
            markerfacecolor=blend_with_white("#555555", GROUP_BLEND[group]),
            markeredgecolor="#444444",
            label=group,
        )
        for group in groups
    ]
    axes[1].legend(
        handles=legend_handles,
        title="Group Size",
        loc="upper right",
        frameon=False,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

def run_role_differentiation_analysis_from_df(
    player_round_df: pd.DataFrame,
    summary_dir: Path,
    n_perm: int = DEFAULT_PERMUTATIONS,
) -> Dict[str, pd.DataFrame]:
    """Write manuscript role-analysis outputs using an existing player-round table."""
    summary_dir.mkdir(parents=True, exist_ok=True)

    numerical_stay_by_game, numerical_stay_summary = compute_numerical_stay_profiles(
        player_round_df
    )
    numerical_stay_by_game.to_csv(
        summary_dir / "numerical_stay_profile_by_game.csv",
        index=False,
    )
    numerical_stay_summary.to_csv(
        summary_dir / "numerical_stay_profile_summary.csv",
        index=False,
    )
    numerical_feedback_change_by_game, numerical_feedback_change_summary = (
        compute_numerical_feedback_change_profiles(player_round_df)
    )
    numerical_feedback_change_by_game.to_csv(
        summary_dir / "numerical_feedback_change_profile_by_game.csv",
        index=False,
    )
    numerical_feedback_change_summary.to_csv(
        summary_dir / "numerical_feedback_change_profile_summary.csv",
        index=False,
    )
    numerical_stay_trajectory_summary = summarize_numerical_stay_trajectories(
        numerical_stay_by_game
    )
    numerical_stay_trajectory_summary.to_csv(
        summary_dir / "numerical_stay_trajectory_summary.csv",
        index=False,
    )
    numerical_stay_by_day = summarize_numerical_stay_by_day(numerical_stay_summary)
    numerical_stay_by_day.to_csv(
        summary_dir / "numerical_stay_by_day_summary.csv",
        index=False,
    )
    numerical_stay_extremes_by_run, numerical_stay_extremes_summary = (
        compute_numerical_stay_extremes(numerical_stay_by_game)
    )
    numerical_stay_extremes_by_run.to_csv(
        summary_dir / "numerical_stay_extremes_by_run.csv",
        index=False,
    )
    numerical_stay_extremes_summary.to_csv(
        summary_dir / "numerical_stay_extremes_summary.csv",
        index=False,
    )
    plot_numerical_stay_profiles(
        numerical_stay_by_game,
        numerical_stay_summary,
        summary_dir / "numerical_stay_profile_by_run.pdf",
    )
    plot_selected_numerical_stay_profiles(
        numerical_stay_by_game,
        numerical_stay_summary,
        summary_dir / "numerical_stay_profile_selected_days.pdf",
    )
    plot_numerical_feedback_change_profiles(
        numerical_feedback_change_by_game,
        numerical_feedback_change_summary,
        summary_dir / "numerical_feedback_change_profile_by_run.pdf",
    )
    plot_numerical_stay_by_day_barplots(
        numerical_stay_by_day,
        summary_dir / "numerical_stay_by_day_barplots.pdf",
    )
    plot_numerical_stay_extremes(
        numerical_stay_extremes_summary,
        summary_dir / "numerical_stay_extremes_by_group.pdf",
    )

    return {
        "numerical_stay_profile_by_game": numerical_stay_by_game,
        "numerical_stay_profile_summary": numerical_stay_summary,
        "numerical_feedback_change_profile_by_game": numerical_feedback_change_by_game,
        "numerical_feedback_change_profile_summary": numerical_feedback_change_summary,
        "numerical_stay_trajectory_summary": numerical_stay_trajectory_summary,
        "numerical_stay_by_day_summary": numerical_stay_by_day,
        "numerical_stay_extremes_by_run": numerical_stay_extremes_by_run,
        "numerical_stay_extremes_summary": numerical_stay_extremes_summary,
    }


def run_role_differentiation_analysis(
    base_dir: Path,
    summary_dir: Path,
    n_perm: int = DEFAULT_PERMUTATIONS,
) -> Dict[str, pd.DataFrame]:
    """Build the player-round table and regenerate all role-analysis outputs."""
    summary_dir.mkdir(parents=True, exist_ok=True)

    player_round_df = build_player_round_metrics(base_dir)
    player_round_df.to_csv(summary_dir / "player_round_metrics.csv", index=False)
    outputs = run_role_differentiation_analysis_from_df(
        player_round_df=player_round_df,
        summary_dir=summary_dir,
        n_perm=n_perm,
    )
    outputs["player_round_metrics"] = player_round_df
    return outputs


