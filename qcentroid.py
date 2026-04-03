"""
Classical Berth Allocation & Crane Assignment Solver
=====================================================
Algorithm: Priority-Weighted Greedy + 2-Opt Local Search
Hardware:  CPU
Approach:  Sorts vessels by priority-weighted urgency, assigns greedily
           to earliest-available feasible berth, then refines with
           pair-wise swap local search to reduce total cost.

Port of Valencia Use Case — Dynamic BAP + QCA
"""

import logging
import time
import math
import json
import random

logger = logging.getLogger("qcentroid-user-log")


# ── Helpers ──────────────────────────────────────────────────────────────────

def compute_handling_time(volume_teu, cranes, productivity):
    """Hours to handle all TEU given crane count and per-crane productivity."""
    if cranes <= 0 or productivity <= 0:
        return float("inf")
    # Diminishing returns: each additional crane is ~90% as effective
    effective_rate = sum(productivity * (0.9 ** i) for i in range(cranes))
    return volume_teu / effective_rate


def compute_assignment_cost(vessel, berth, start_time, cranes, productivity, weights):
    """Total weighted cost for one vessel-berth-crane assignment."""
    handling_time = compute_handling_time(
        vessel["handling_volume_teu"], cranes, productivity
    )
    end_time = start_time + handling_time
    waiting_time = max(0, start_time - vessel["arrival_time"])

    # Base costs
    waiting_cost = waiting_time * weights.get("waiting_cost_per_hour", 100)
    handling_cost = (cranes * handling_time) * weights.get("handling_cost_per_crane_hour", 50)

    # Delay penalty
    delay = max(0, end_time - vessel.get("max_departure_time", float("inf")))
    delay_cost = delay * weights.get("delay_penalty_per_hour", 500)

    # Priority multiplier (high priority vessels cost more to delay)
    priority = vessel.get("priority", 2)
    priority_mult = weights.get("priority_multiplier", 2.0) if priority == 1 else 1.0

    total = (waiting_cost + handling_cost + delay_cost) * priority_mult
    return total, handling_time, waiting_time, end_time, delay


def is_feasible(vessel, berth):
    """Check physical constraints: length and draft."""
    if vessel.get("length_m", 0) > berth.get("length_m", 0):
        return False
    if vessel.get("draft_m", 0) > berth.get("depth_m", 0):
        return False
    return True


# ── Greedy Construction ──────────────────────────────────────────────────────

def greedy_assign(vessels, berths, cranes_cfg, weights):
    """
    Priority-weighted greedy: sort vessels by urgency score,
    assign each to the berth that minimizes marginal cost.
    """
    total_cranes = cranes_cfg.get("total_available", 6)
    min_cranes = cranes_cfg.get("min_per_vessel", 1)
    max_cranes = cranes_cfg.get("max_per_vessel", 4)

    # Sort by: priority ASC, then arrival ASC, then deadline ASC
    sorted_vessels = sorted(
        vessels,
        key=lambda v: (
            v.get("priority", 2),
            v.get("arrival_time", 0),
            v.get("max_departure_time", 999),
        ),
    )

    # Track berth availability (earliest free time per berth)
    berth_free = {b["id"]: 0.0 for b in berths}
    cranes_in_use_timeline = []  # list of (start, end, count) for crane tracking
    assignments = []

    for vessel in sorted_vessels:
        best_cost = float("inf")
        best_assignment = None

        for berth in berths:
            if not is_feasible(vessel, berth):
                continue

            max_b_cranes = min(max_cranes, berth.get("crane_positions", 3))
            productivity = berth.get("productivity_teu_per_crane_hour", 25)
            earliest_start = max(vessel["arrival_time"], berth_free[berth["id"]])

            # Try different crane counts
            for nc in range(min_cranes, max_b_cranes + 1):
                cost, h_time, w_time, end_t, delay = compute_assignment_cost(
                    vessel, berth, earliest_start, nc, productivity, weights
                )
                if cost < best_cost:
                    best_cost = cost
                    best_assignment = {
                        "vessel_id": vessel["id"],
                        "berth_id": berth["id"],
                        "start_time": round(earliest_start, 2),
                        "end_time": round(end_t, 2),
                        "cranes_assigned": nc,
                        "handling_time_hours": round(h_time, 2),
                        "waiting_time_hours": round(w_time, 2),
                        "cost": round(cost, 2),
                        "delay_hours": round(delay, 2),
                    }

        if best_assignment:
            assignments.append(best_assignment)
            berth_free[best_assignment["berth_id"]] = best_assignment["end_time"]
        else:
            # Infeasible — no berth fits this vessel
            logger.warning(f"No feasible berth for vessel {vessel['id']}")
            assignments.append({
                "vessel_id": vessel["id"],
                "berth_id": "UNASSIGNED",
                "start_time": vessel.get("arrival_time", 0),
                "end_time": vessel.get("arrival_time", 0),
                "cranes_assigned": 0,
                "handling_time_hours": 0,
                "waiting_time_hours": 0,
                "cost": weights.get("delay_penalty_per_hour", 500) * 24,
                "delay_hours": 24,
            })

    return assignments


# ── Local Search (2-opt swap) ────────────────────────────────────────────────

def local_search_2opt(assignments, vessels, berths, cranes_cfg, weights, max_iter=200):
    """
    Try swapping berth assignments between pairs of vessels.
    Accept if total cost decreases.
    """
    vessel_map = {v["id"]: v for v in vessels}
    berth_map = {b["id"]: b for b in berths}
    min_cranes = cranes_cfg.get("min_per_vessel", 1)
    max_cranes = cranes_cfg.get("max_per_vessel", 4)
    improved = True
    iteration = 0

    while improved and iteration < max_iter:
        improved = False
        iteration += 1

        for i in range(len(assignments)):
            for j in range(i + 1, len(assignments)):
                a_i = assignments[i]
                a_j = assignments[j]

                if a_i["berth_id"] == "UNASSIGNED" or a_j["berth_id"] == "UNASSIGNED":
                    continue
                if a_i["berth_id"] == a_j["berth_id"]:
                    continue

                v_i = vessel_map[a_i["vessel_id"]]
                v_j = vessel_map[a_j["vessel_id"]]
                b_i = berth_map[a_i["berth_id"]]
                b_j = berth_map[a_j["berth_id"]]

                # Check if swap is physically feasible
                if not is_feasible(v_i, b_j) or not is_feasible(v_j, b_i):
                    continue

                old_cost = a_i["cost"] + a_j["cost"]

                # Recalculate with swapped berths
                prod_j = b_j.get("productivity_teu_per_crane_hour", 25)
                prod_i = b_i.get("productivity_teu_per_crane_hour", 25)
                max_c_j = min(max_cranes, b_j.get("crane_positions", 3))
                max_c_i = min(max_cranes, b_i.get("crane_positions", 3))

                # vessel i -> berth j
                nc_i = min(a_i["cranes_assigned"], max_c_j)
                nc_i = max(nc_i, min_cranes)
                start_i = max(v_i["arrival_time"], a_j["start_time"])
                cost_i, h_i, w_i, end_i, d_i = compute_assignment_cost(
                    v_i, b_j, start_i, nc_i, prod_j, weights
                )

                # vessel j -> berth i
                nc_j = min(a_j["cranes_assigned"], max_c_i)
                nc_j = max(nc_j, min_cranes)
                start_j = max(v_j["arrival_time"], a_i["start_time"])
                cost_j, h_j, w_j, end_j, d_j = compute_assignment_cost(
                    v_j, b_i, start_j, nc_j, prod_i, weights
                )

                new_cost = cost_i + cost_j

                if new_cost < old_cost * 0.98:  # 2% improvement threshold
                    assignments[i] = {
                        "vessel_id": v_i["id"],
                        "berth_id": b_j["id"],
                        "start_time": round(start_i, 2),
                        "end_time": round(end_i, 2),
                        "cranes_assigned": nc_i,
                        "handling_time_hours": round(h_i, 2),
                        "waiting_time_hours": round(w_i, 2),
                        "cost": round(cost_i, 2),
                        "delay_hours": round(d_i, 2),
                    }
                    assignments[j] = {
                        "vessel_id": v_j["id"],
                        "berth_id": b_i["id"],
                        "start_time": round(start_j, 2),
                        "end_time": round(end_j, 2),
                        "cranes_assigned": nc_j,
                        "handling_time_hours": round(h_j, 2),
                        "waiting_time_hours": round(w_j, 2),
                        "cost": round(cost_j, 2),
                        "delay_hours": round(d_j, 2),
                    }
                    improved = True

    return assignments, iteration


# ── Main entry point ───────────────────────────────────────────────────────

def run(input_data: dict, solver_params: dict, extra_arguments: dict) -> dict:
    """
    Classical BAP+QCA Solver
    Algorithm: Priority-Weighted Greedy + 2-Opt Local Search
    """
    start_time = time.time()
    logger.info("=== Classical BAP+QCA Solver Starting ===")

    # Parse input
    vessels = input_data.get("vessels", [])
    berths = input_data.get("berths", [])
    cranes_cfg = input_data.get("cranes", {"total_available": 6, "min_per_vessel": 1, "max_per_vessel": 4})
    weights = input_data.get("cost_weights", {
        "waiting_cost_per_hour": 100,
        "handling_cost_per_crane_hour": 50,
        "delay_penalty_per_hour": 500,
        "priority_multiplier": 2.0,
    })

    logger.info(f"Problem size: {len(vessels)} vessels, {len(berths)} berths")
    logger.info(f"Crane config: {cranes_cfg}")

    # Phase 1: Greedy construction
    logger.info("Phase 1: Greedy assignment...")
    assignments = greedy_assign(vessels, berths, cranes_cfg, weights)
    greedy_cost = sum(a.get("cost", 0) for a in assignments)
    logger.info(f"Greedy cost: {greedy_cost:.2f}")

    # Phase 2: Local search improvement
    max_ls_iter = solver_params.get("max_local_search_iterations", 200)
    logger.info(f"Phase 2: 2-Opt local search (max {max_ls_iter} iterations)...")
    assignments, ls_iters = local_search_2opt(
        assignments, vessels, berths, cranes_cfg, weights, max_iter=max_ls_iter
    )
    final_cost = sum(a.get("cost", 0) for a in assignments)
    improvement = ((greedy_cost - final_cost) / greedy_cost * 100) if greedy_cost > 0 else 0
    logger.info(f"Final cost: {final_cost:.2f} ({improvement:.1f}% improvement in {ls_iters} iterations)")

    # Compute schedule metrics
    served = [a for a in assignments if a["berth_id"] != "UNASSIGNED"]
    total_waiting = sum(a["waiting_time_hours"] for a in served)
    total_handling = sum(a["handling_time_hours"] for a in served)
    total_crane_hours = sum(a["cranes_assigned"] * a["handling_time_hours"] for a in served)
    on_time = sum(1 for a in served if a["delay_hours"] <= 0)
    makespan = max((a["end_time"] for a in served), default=0)

    # Berth utilization
    total_berth_hours = sum(b.get("length_m", 300) for b in berths) * makespan / 300 if makespan > 0 else 1
    used_berth_hours = sum(a["handling_time_hours"] for a in served)
    utilization = min(100, (used_berth_hours / total_berth_hours * 100)) if total_berth_hours > 0 else 0

    n_served = len(served)
    elapsed = round(time.time() - start_time, 3)

    # Determine solution status
    unassigned = len(assignments) - n_served
    if unassigned > 0:
        status = "feasible"
    elif any(a["delay_hours"] > 0 for a in served):
        status = "feasible"
    else:
        status = "optimal"

    logger.info(f"=== Solver finished in {elapsed}s ===")
    logger.info(f"Served: {n_served}/{len(vessels)}, On-time: {on_time}/{n_served}")

    # Clean assignments for output (remove internal cost field)
    clean_assignments = []
    for a in assignments:
        clean_assignments.append({
            "vessel_id": a["vessel_id"],
            "berth_id": a["berth_id"],
            "start_time": a["start_time"],
            "end_time": a["end_time"],
            "cranes_assigned": a["cranes_assigned"],
            "handling_time_hours": a["handling_time_hours"],
            "waiting_time_hours": a["waiting_time_hours"],
        })

    return {
        "assignments": clean_assignments,
        "objective_value": round(final_cost, 2),
        "solution_status": status,
        "schedule_metrics": {
            "total_vessels_served": n_served,
            "avg_waiting_time_hours": round(total_waiting / max(n_served, 1), 2),
            "avg_handling_time_hours": round(total_handling / max(n_served, 1), 2),
            "total_crane_hours": round(total_crane_hours, 2),
            "berth_utilization_pct": round(utilization, 1),
            "on_time_departure_pct": round(on_time / max(n_served, 1) * 100, 1),
            "makespan_hours": round(makespan, 2),
        },
        "computation_metrics": {
            "wall_time_s": elapsed,
            "algorithm": "Greedy_2Opt_LocalSearch",
            "iterations": ls_iters,
            "greedy_cost": round(greedy_cost, 2),
            "improvement_pct": round(improvement, 1),
        },
        "cost_breakdown": {
            "total_cost": round(final_cost, 2),
            "greedy_cost": round(greedy_cost, 2),
            "local_search_savings": round(greedy_cost - final_cost, 2),
        },
        "benchmark": {
            "execution_cost": {"value": 1.0, "unit": "credits"},
            "time_elapsed": f"{elapsed}s",
            "energy_consumption": 0.0,
        },
    }
