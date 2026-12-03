"""LC-initialized HC: fixed-base PPO, then local base search with PPO warm starts.

Run: python -m agent.ppo.train_staged_hybrid [--dry-run]
All settings are in configs/default.json. This is a local-search heuristic,
not a claim of joint global optimality or a new gradient-based base policy.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from agent.ppo.agent import PPOAgent
from agent.ppo.train import make_networks
from agent.training_utils import (
    best_config_path, case_stem, collect_metrics, collect_resource_config,
    init_base_env, load_orders, make_episode_env, repo_path, set_seed,
    write_best_config_csv,
)
from environment.class_public import load_config, print_config_source


class FixedScalePPO(PPOAgent):
    """Preserve cost differences: use one fixed reward divisor in both stages."""

    def _preprocess_rewards(self, rewards):
        return rewards / self.parameters["experiment"]["staged_hybrid"]["reward_scale"]


def read_lc_base(path: Path, parameters: dict) -> np.ndarray:
    """Read the actual LC solution, not the hand-entered fixed_hybrid base."""
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    rows = [r for r in rows if int(r["decision_index"]) == 0]
    if len(rows) != 1:
        raise ValueError("LC CSV must contain exactly one decision_index=0 row")
    row = rows[0]
    exp = parameters["experiment"]
    if row["mode"] != "long" or int(row["month"]) != exp["month"] or int(row["item_count"]) != exp["item_scenario"]:
        raise ValueError("LC CSV mode/month/item_count does not match this experiment")
    area_count = int(parameters["warehouse"]["area_num"])
    if area_count > 3:
        raise ValueError("Existing best_config CSV supports at most three picker zones")
    values = [float(row["n_robots_long"])] + [
        float(row[f"n_pickers_long_area{i}"]) for i in range(1, area_count + 1)
    ]
    if any(not math.isfinite(x) or x < 1 or not x.is_integer() for x in values):
        raise ValueError("LC base must contain positive integer long-term counts")
    return np.asarray(values, dtype=int)


def neighbours(base: np.ndarray):
    """Current base plus one-unit changes in one resource at a time."""
    yield base.copy()
    for i in range(len(base)):
        for delta in (-1, 1):
            candidate = base.copy()
            candidate[i] += delta
            if candidate[i] >= 1:
                yield candidate


def metrics_for(env, parameters, episode=0, seed=0):
    exp = parameters["experiment"]
    return collect_metrics(env, episode, exp["item_scenario"], exp["month"], "staged_hybrid", seed)


def full_day_step(env, action, *, first_step=False):
    """Keep an idle final day on the clock and charge retained capacity.

    The existing simulator exits its event loop early after the last completion.
    It still retains those resources; do not let this shorten monthly billing.
    Unfinished-order tardiness at the horizon retains the existing convention.
    """
    end = min(env.current_time + 28800, env.total_time)
    previous_cost = env.total_cost_current
    state, reward, done = env.step(action, first_step=first_step)
    if env.current_time < end:
        if env.orders_not_arrived or env.orders_uncompleted:
            raise RuntimeError("Simulator stopped before day end with outstanding orders")
        env.current_time = end
        env.total_cost_current = (
            sum(o.total_delay_cost(end) for o in env.orders_arrived)
            + sum(r.total_run_cost(end) for r in env.robots_added)
            + sum(p.total_hire_cost(end) for p in env.pickers_added)
        )
        reward = previous_cost - env.total_cost_current
        env.total_cost_last = env.total_cost_current
        env.reward = reward
        state = env.state_extractor()
    env.done = env.current_time >= env.total_time
    return state, reward, env.done


def run_episode(agent, base_env, orders, base, parameters, *, training, seed, episode=0, record=False):
    # Every candidate uses the same designated training/validation seed list.
    set_seed(seed)
    env, _ = make_episode_env(base_env, orders)
    if env.total_time % 28800:
        raise ValueError("Staged training requires a whole number of 8-hour workdays")
    rows = []
    exp = parameters["experiment"]

    def record_step(decision, action, start):
        if record:
            rows.append(collect_resource_config(
                env, episode, decision, action, metrics_for(env, parameters, episode, seed),
                "ppo_local_base_search", exp["item_scenario"], exp["month"],
                "staged_hybrid", seed, decision_start_time=start,
            ))

    # Month-start base is fixed within this entire episode. Day-one cost remains
    # in env.total_cost_current and therefore in the base selection objective.
    state, _, done = full_day_step(env, base, first_step=True)
    record_step(0, base, 0)
    if training:
        agent.buffer.clear()
    decision = 1
    while not done:
        action, logp, value, matrix, scalar = agent.select_action(state, deterministic=not training)
        start = env.current_time
        state, reward, done = full_day_step(env, action)
        if training:
            agent.buffer.add(matrix, scalar, action, logp, reward, done, value)
        record_step(decision, action, start)
        decision += 1
    result = metrics_for(env, parameters, episode, seed)
    if training:
        agent.update(clear_buffer=True)
    return result, rows


def evaluate(agent, base_env, orders, base, parameters, seeds):
    # Evaluation must not perturb the subsequent training random stream.
    py_state, np_state = random.getstate(), np.random.get_state()
    torch_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        results = [run_episode(agent, base_env, orders, base, parameters,
                               training=False, seed=int(s))[0] for s in seeds]
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
        torch.set_rng_state(torch_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)
    costs = [m["total_cost"] for m in results]
    return {"mean_cost": float(np.mean(costs)), "costs": costs,
            "std_cost": float(np.std(costs, ddof=1)) if len(costs) > 1 else 0.0}


def validate_settings(parameters):
    s = parameters["experiment"]["staged_hybrid"]
    for key in ("warmup_episodes", "min_warmup_episodes", "eval_every", "patience",
                "search_rounds", "adapt_episodes"):
        if not isinstance(s[key], int) or isinstance(s[key], bool) or s[key] < 1:
            raise ValueError(f"staged_hybrid.{key} must be a positive integer")
    if s["min_warmup_episodes"] > s["warmup_episodes"]:
        raise ValueError("min_warmup_episodes exceeds warmup_episodes")
    if s["reward_scale"] <= 0 or s["relative_tolerance"] < 0:
        raise ValueError("reward_scale must be positive; relative_tolerance nonnegative")
    validation, test = s["validation_seeds"], s["test_seeds"]
    if not validation or not test or set(validation) & set(test):
        raise ValueError("Provide nonempty, disjoint validation_seeds and test_seeds")
    training_count = s["warmup_episodes"] + s["search_rounds"] * s["adapt_episodes"]
    training_start = int(parameters["experiment"]["seed"])
    if any(training_start <= seed < training_start + training_count for seed in validation + test):
        raise ValueError("Validation/test seeds overlap the training seed range")
    if parameters["experiment"]["work_seconds_per_day"] != 28800:
        raise ValueError("Existing warehouse simulator uses 8-hour days")
    if parameters["ppo"]["gamma"] != 1:
        raise ValueError("Use gamma=1 for this undiscounted monthly-cost experiment")


def resolve_lc_path(parameters):
    exp = parameters["experiment"]
    explicit = exp["staged_hybrid"]["lc_config_csv"]
    if explicit:
        return repo_path(explicit)
    stem = case_stem("long", exp["item_scenario"], exp["month"], exp["seed"])
    return repo_path(parameters["paths"]["ppo_output_dir"]) / f"{stem}_best_config.csv"


def train(parameters, *, orders=None, lc_base=None):
    """Each candidate has its own copied policy; no shared mutable base policy."""
    started = time.perf_counter()
    validate_settings(parameters)
    exp, s = parameters["experiment"], parameters["experiment"]["staged_hybrid"]
    seed = int(exp["seed"])
    set_seed(seed)
    base = read_lc_base(resolve_lc_path(parameters), parameters) if lc_base is None else np.asarray(lc_base, dtype=int)
    initial_base = base.copy()
    if base.shape != (int(parameters["warehouse"]["area_num"]) + 1,) or np.any(base < 1):
        raise ValueError("Invalid LC base dimensions/counts")
    base_env = init_base_env(parameters)
    orders = load_orders(parameters, exp["item_scenario"], exp["month"]) if orders is None else orders
    policy, value = make_networks(base_env, parameters)
    # Deterministic initial policy takes no short-term action: retain LC fallback.
    torch.nn.init.zeros_(policy.action_mean.weight)
    torch.nn.init.zeros_(policy.action_mean.bias)
    agent = FixedScalePPO(policy, value, parameters=parameters, device=exp["device"])
    initial_agent = copy.deepcopy(agent)
    best_agent = copy.deepcopy(agent)
    best_score = evaluate(agent, base_env, orders, base, parameters, s["validation_seeds"])
    lc_score = copy.deepcopy(best_score)
    log = []
    out_dir = repo_path(parameters["paths"]["staged_hybrid_output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = case_stem("staged_hybrid", exp["item_scenario"], exp["month"], seed)
    log_path = out_dir / f"{stem}_search.csv"
    fields = ["stage", "round", "episode", "base", "validation_mean", "validation_std", "selected"]

    def log_candidate(stage, round_index, episode, candidate, score, selected):
        entry = dict(stage=stage, round=round_index, episode=episode,
                     base=json.dumps(candidate.tolist()), validation_mean=score["mean_cost"],
                     validation_std=score["std_cost"], selected=selected)
        log.append(entry)
        with log_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(log)
        print(f"{stage} round={round_index} episode={episode} base={candidate.tolist()} "
              f"validation_mean={score['mean_cost']:.2f} selected={selected}", flush=True)

    log_candidate("lc_fallback", 0, 0, base, best_score, True)
    plateau_reference = best_score["mean_cost"]
    stale = 0
    stable = False
    train_episodes = 0
    for episode in range(1, s["warmup_episodes"] + 1):
        run_episode(agent, base_env, orders, base, parameters, training=True,
                    seed=seed + episode - 1, episode=episode)
        train_episodes += 1
        if episode % s["eval_every"] and episode != s["warmup_episodes"]:
            continue
        score = evaluate(agent, base_env, orders, base, parameters, s["validation_seeds"])
        selected = score["mean_cost"] < best_score["mean_cost"]
        if selected:
            best_score, best_agent = score, copy.deepcopy(agent)
        log_candidate("fixed_base", 0, episode, base, score, selected)
        significant = best_score["mean_cost"] < plateau_reference - s["relative_tolerance"] * max(1.0, abs(plateau_reference))
        if significant:
            plateau_reference, stale = best_score["mean_cost"], 0
        else:
            stale += 1
        if episode >= s["min_warmup_episodes"] and stale >= s["patience"]:
            stable = True
            break

    # All candidates start from the same incumbent, including its optimizer.
    # Freeze the incumbent while candidate-specific short-term policies adapt.
    if stable:
        for round_index in range(1, s["search_rounds"] + 1):
            start_agent, start_base, start_score = copy.deepcopy(best_agent), base.copy(), copy.deepcopy(best_score)
            for candidate in neighbours(start_base):
                trial = copy.deepcopy(start_agent)
                trial.buffer.clear()
                for adapt in range(s["adapt_episodes"]):
                    train_seed = seed + s["warmup_episodes"] + (round_index - 1) * s["adapt_episodes"] + adapt
                    run_episode(trial, base_env, orders, candidate, parameters,
                                training=True, seed=train_seed, episode=adapt + 1)
                    train_episodes += 1
                score = evaluate(trial, base_env, orders, candidate, parameters, s["validation_seeds"])
                selected = score["mean_cost"] < best_score["mean_cost"]
                if selected:
                    best_agent, base, best_score = copy.deepcopy(trial), candidate.copy(), score
                log_candidate("base_search", round_index, s["adapt_episodes"], candidate, score, selected)
            if best_score["mean_cost"] >= start_score["mean_cost"] - s["relative_tolerance"] * max(1.0, abs(start_score["mean_cost"])):
                break

    # Test is run once after selection. These seeds never select a base/policy.
    final_test = evaluate(best_agent, base_env, orders, base, parameters, s["test_seeds"])
    lc_test = evaluate(initial_agent, base_env, orders, initial_base, parameters, s["test_seeds"])
    summary = {"status": "completed" if stable else "warmup_not_stable",
               "initial_lc_base": initial_base.tolist(), "selected_base": base.tolist(),
               "lc_validation": lc_score, "selected_validation": best_score,
               "lc_test": lc_test, "selected_test": final_test,
               "training_episodes": train_episodes,
               "simulation_episodes_including_final_trace": train_episodes + len(log) * len(s["validation_seeds"]) + 2 * len(s["test_seeds"]) + 1,
               "evaluation_scope": "Same order trace; separate dispatcher seeds, not unseen demand traces.",
               "method": "fixed-base PPO warmup, then coordinate neighbourhood search with warm starts",
               "accounting": "Full inferred working-month retention cost; horizon-truncated tardiness."}
    summary_path = out_dir / f"{stem}_summary.json"
    # One representative trace, explicitly not a lowest-cost seed selection.
    _, rows = run_episode(best_agent, base_env, orders, base, parameters,
                          training=False, seed=s["test_seeds"][0], record=True)
    write_best_config_csv(best_config_path(out_dir, stem), rows)
    summary["elapsed_seconds"] = time.perf_counter() - started
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    torch.save({"policy": best_agent.policy.state_dict(), "value": best_agent.value_network.state_dict(),
                "config": parameters, "long_term_base": base.tolist(), "summary": summary},
               out_dir / f"{stem}.pth")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if not stable:
        print("Warmup did not plateau: base search was NOT enabled. Increase warmup budget or inspect the curve.")
    return summary_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    print_config_source()
    parameters = load_config()
    validate_settings(parameters)
    path = resolve_lc_path(parameters)
    print(f"LC configuration: {path}")
    if not path.exists():
        raise FileNotFoundError("Run long-mode PPO first, or set staged_hybrid.lc_config_csv to an existing matching LC CSV")
    print(f"LC base: {read_lc_base(path, parameters).tolist()}")
    if args.dry_run:
        print(json.dumps(parameters["experiment"]["staged_hybrid"], indent=2))
        return
    train(parameters)


if __name__ == "__main__":
    main()
