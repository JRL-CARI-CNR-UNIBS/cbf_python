"""Tests verifying operator cueing is completely skipped in offline simulation mode."""

from __future__ import annotations

import numpy as np

from cbf_python.utils.config_loader import load_yaml
from cbf_python.utils.simulation_helpers import HOME
from cbf_python.utils.waypoint_task_manager import WaypointTaskManager, load_stations


def _make_manager(exp_name: str, seed: int = 2026) -> WaypointTaskManager:
    prog_cfg = load_yaml("hri_validation_program.yaml")
    stations = load_stations(prog_cfg)
    exp_cfg = dict(prog_cfg["experiments"][exp_name])
    tm_cfg = dict(prog_cfg.get("task_manager", {}))
    ctrl_cfg = dict(prog_cfg.get("controller", {}))
    dq_max = np.asarray(ctrl_cfg.get("Dq_max", [3.14] * 6), dtype=np.float64) * float(ctrl_cfg.get("dq_scale", 0.25))
    ddq_max = np.asarray(ctrl_cfg.get("DDq_max", [15.7] * 6), dtype=np.float64) * float(ctrl_cfg.get("ddq_scale", 0.125))
    return WaypointTaskManager(
        experiment_name=exp_name,
        stations=stations,
        exp_cfg=exp_cfg,
        tm_cfg=tm_cfg,
        dq_max=dq_max,
        ddq_max=ddq_max,
        seed_override=seed,
        enable_operator_cueing=False,
    )


def test_sim_mode_skips_all_operator_cueing_and_redirection():
    for exp_name in ("exp1_blind_replay", "exp2d_redirection"):
        mgr = _make_manager(exp_name, seed=2026)
        _, _, init_cue = mgr.initialize_first_segment(HOME.copy())
        assert init_cue == ""
        assert mgr.current_display_cue() == "NONE"
        assert mgr.h_goal == "CSV"
        assert mgr.human_phase == "REPLAY"
        assert mgr.scenario_class == "replay"

        # Step through with hand hovering at every station and crossing redirect trigger y
        for st in mgr.stations.values():
            obs = st.xyz[None, :]
            for step_idx in range(25):
                ee = np.array([0.30, 0.20, 1.33])
                t_traj = mgr.T_nom if (step_idx == 24) else 0.1
                switched, human_cue, ep_row = mgr.step_update(
                    dt=0.02,
                    q=HOME.copy(),
                    dq=np.zeros(6),
                    ee_pos=ee,
                    obs_pos=obs,
                    trajectory_time=t_traj,
                    scaling=1.0,
                    h_min_step=0.2,
                    slack=np.zeros(6),
                    unfeasible_status="FEASIBLE",
                )
                assert human_cue is None
                assert mgr.current_display_cue() == "NONE"
                assert mgr.h_goal == "CSV"
                assert mgr.human_phase == "REPLAY"
                ev_types = {ev["event_type"] for ev in mgr.last_events}
                assert not (ev_types & {"REDIRECTION_TRIGGER", "HUMAN_RETREAT_CUE", "HUMAN_REACH_CUE"})
                if switched:
                    assert ep_row is not None
                    assert ep_row["outcome"] == "COMPLETED"
                    assert ep_row["P_h_goal"] == "CSV"


def test_sim_mode_still_classifies_shared_goal_yield_by_proximity():
    mgr = _make_manager("exp1_blind_replay", seed=2026)
    mgr.initialize_first_segment(HOME.copy())
    goal_xyz = mgr.stations[mgr.r_goal].xyz

    # Human standing right on robot's active target triggers SHARED_GOAL_YIELD when stalled
    ep_out = None
    for _ in range(int(mgr.stall_timeout / 0.05) + 5):
        switched, human_cue, ep_row = mgr.step_update(
            dt=0.05,
            q=HOME.copy(),
            dq=np.zeros(6),
            ee_pos=np.array([0.30, 0.0, 1.33]),
            obs_pos=goal_xyz[None, :],
            trajectory_time=0.0,
            scaling=0.0,
            h_min_step=0.0,
            slack=np.zeros(6),
            unfeasible_status="FEASIBLE",
        )
        assert human_cue is None
        if switched:
            ep_out = ep_row
            break

    assert ep_out is not None
    assert ep_out["outcome"] == "SHARED_GOAL_YIELD"


def test_sim_mode_robot_sequence_is_deterministic_for_seed():
    def _collect_sequence(seed: int):
        mgr = _make_manager("exp1_blind_replay", seed=seed)
        mgr.initialize_first_segment(HOME.copy())
        seq = [(mgr.r_start, mgr.r_goal, mgr.r_next)]
        for _ in range(6):
            switched, _, _ = mgr.step_update(
                dt=0.02,
                q=HOME.copy(),
                dq=np.zeros(6),
                ee_pos=np.array([0.30, 0.0, 1.33]),
                obs_pos=np.zeros((0, 3)),
                trajectory_time=mgr.T_nom,
                scaling=1.0,
                h_min_step=1.0,
                slack=np.zeros(6),
                unfeasible_status="FEASIBLE",
            )
            assert switched
            seq.append((mgr.r_start, mgr.r_goal, mgr.r_next))
        return seq

    assert _collect_sequence(2026) == _collect_sequence(2026)
