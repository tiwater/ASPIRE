"""Continuous simulation preparation/exit around a coffee service session."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .joint_planning import plan_joint_path
from .lifecycle import BODY_JOINTS, LifecycleMotion, body_tilt_deg
from .workspace import robot_contacts


class ServiceLifecycle:
    def __init__(self, rollout, plan_path):
        self.rollout = rollout
        self.plan_path = Path(plan_path)
        self.plan = json.loads(self.plan_path.read_text())
        if (
            not self.plan["sampled_prepare_passed"]
            or self.plan["model_sha256"] != rollout.model_hash
        ):
            raise ValueError("lifecycle plan/model mismatch")
        self.points = self.plan["prepare_waypoints"]
        self.motion = LifecycleMotion(rollout)
        self.maximum_tilt_deg = 0.0
        self.collision_samples = 0

    def verify_physics_step(self):
        """Call after each integration step, including during coffee actions."""
        e = self.rollout
        m, d = e.adapter.model, e.adapter.data
        tilt = body_tilt_deg(m, d)
        self.maximum_tilt_deg = max(self.maximum_tilt_deg, tilt)
        if tilt > 10:
            raise RuntimeError("body tilt exceeds 10 degrees")
        if e.stage.startswith(("standing", "prepare_", "exit_")):
            self.collision_samples += 1
            bad = robot_contacts(m, d, normal_force_threshold_n=0.02)
            if bad:
                raise RuntimeError("lifecycle robot contact: " + json.dumps(bad[:4]))

    def pose_evidence(self, *, standing=False, final=False):
        a = self.rollout.adapter
        m, d = a.model, a.data
        if standing and final:
            index = int(self.plan.get("exit_standing_waypoint_index", 0))
        else:
            index = 0 if standing else -1
        target = np.asarray(self.points[index]["qpos"])
        body = np.array([m.jnt_qposadr[m.joint(n).id] for n in BODY_JOINTS])
        body_ok = bool(np.max(np.abs(d.qpos[body] - target[body])) < 0.002)
        arms_ok = all(
            np.max(np.abs(d.qpos[a.qadr[side]] - target[a.qadr[side]])) < 0.002 for side in a.arms
        )
        return (
            {"standing_body_pose": body_ok, "arms_hanging": arms_ok}
            if standing
            else {"working_body_pose": body_ok, "arms_pregrasp": arms_ok}
        )

    def prepare(self):
        e = self.rollout
        if not all(self.pose_evidence(standing=True).values()):
            raise ValueError("preparation requires declared standing initial pose")
        e.parameters.update(
            lifecycle_included=True,
            startup_pose_measured=False,
            physical_motion_allowed=False,
            lifecycle_plan_sha256=hashlib.sha256(self.plan_path.read_bytes()).hexdigest(),
        )
        e.stage = "standing_initial_hold"
        e.hold(8)
        for point in self.points[1:]:
            self.motion.move(point["qpos"], point["stage"])
        if not all(self.pose_evidence().values()):
            raise RuntimeError("preparation final pose not verified")
        e.save_checkpoint(e.output / "prepared_work_pose.npz")
        e.parameters["preparation_completed"] = True

    def _sample_clearance_egress(self, arm, candidate, obstacle_body, clearance_m):
        """Sample a short, contact-free retreat from a sub-clearance start."""
        a = self.rollout.adapter
        m, mj = a.model, a.mj
        qadr = a.qadr[arm]
        start = a.data.qpos[qadr].copy()
        candidate = np.asarray(candidate, dtype=float)
        limits = m.jnt_range[a.joint_ids[arm]]
        if (candidate.shape != (7,) or not np.isfinite(candidate).all()
                or np.any(candidate < limits[:, 0]) or np.any(candidate > limits[:, 1])):
            return {"passed": False, "reason": "candidate_outside_joint_limits"}

        root = m.body("base_link").id
        robot = {root}
        for body in range(root + 1, m.nbody):
            if int(m.body_parentid[body]) in robot:
                robot.add(body)
        arm_root = int(m.jnt_bodyid[a.joint_ids[arm][0]])
        moving_bodies = {arm_root}
        for body in range(arm_root + 1, m.nbody):
            if int(m.body_parentid[body]) in moving_bodies:
                moving_bodies.add(body)
        active = [g for g in range(m.ngeom) if m.geom_contype[g] or m.geom_conaffinity[g]]
        obstacle_id = m.body(obstacle_body).id
        obstacle_geoms = [g for g in active if int(m.geom_bodyid[g]) == obstacle_id]
        moving_geoms = [g for g in active if int(m.geom_bodyid[g]) in moving_bodies]
        pairs = [(g, h) for g in moving_geoms for h in obstacle_geoms
                 if (m.geom_contype[g] & m.geom_conaffinity[h]) or
                    (m.geom_contype[h] & m.geom_conaffinity[g])]
        if not pairs:
            return {"passed": False, "reason": "no_moving_obstacle_geometry_pairs"}
        pair_ids = np.asarray(pairs, dtype=int)
        bounds = m.geom_rbound[pair_ids[:, 0]] + m.geom_rbound[pair_ids[:, 1]] + clearance_m
        data = mj.MjData(m)
        mj.mj_setState(m, data, self._integration_state(), mj.mjtState.mjSTATE_INTEGRATION)
        count = max(1, int(np.ceil(np.max(np.abs(candidate - start)) / np.deg2rad(0.1))))
        clearances = []
        max_contacts = 0
        for index in range(count + 1):
            fraction = index / count
            data.qpos[qadr] = start + (candidate - start) * fraction
            mj.mj_forward(m, data)
            contacts = robot_contacts(m, data)
            max_contacts = max(max_contacts, len(contacts))
            if contacts:
                return {
                    "passed": False, "reason": "robot_contact",
                    "samples": index + 1, "max_contacts": max_contacts,
                }
            offsets = data.geom_xpos[pair_ids[:, 0]] - data.geom_xpos[pair_ids[:, 1]]
            near = np.flatnonzero(np.linalg.norm(offsets, axis=1) <= bounds)
            distances = [
                mj.mj_geomDistance(m, data, int(pair_ids[k, 0]), int(pair_ids[k, 1]), 0.1, None)
                for k in near
            ]
            clearances.append(min(distances, default=float("inf")))
        monotonic = all(after + 1e-4 >= before for before, after in zip(clearances, clearances[1:]))
        passed = monotonic and clearances[-1] >= clearance_m
        return {
            "passed": bool(passed),
            "reason": "sampled_clearance_egress" if passed else "clearance_did_not_recover_monotonically",
            "samples": count + 1,
            "maximum_joint_step_deg": float(np.rad2deg(np.max(np.abs(candidate - start)) / count)),
            "start_clearance_m": float(clearances[0]),
            "minimum_sampled_clearance_m": float(min(clearances)),
            "end_clearance_m": float(clearances[-1]),
            "clearance_monotonic": bool(monotonic),
            "max_robot_contacts": max_contacts,
        }

    def _integration_state(self):
        a = self.rollout.adapter
        state = np.empty(a.mj.mj_stateSize(a.model, a.mj.mjtState.mjSTATE_INTEGRATION))
        a.mj.mj_getState(a.model, a.data, state, a.mj.mjtState.mjSTATE_INTEGRATION)
        return state

    def exit(self, *, transport_timestep=0.001, timestep_ramp_hold_s=0.1):
        e = self.rollout
        a = e.adapter
        m, d = a.model, a.data
        if not np.isfinite([transport_timestep, timestep_ramp_hold_s]).all():
            raise ValueError("exit timestep settings must be finite")
        if transport_timestep <= 0 or timestep_ramp_hold_s < 0:
            raise ValueError("exit timestep must be positive and ramp hold nonnegative")
        required = {
            "pot_stable_after_release",
            "pot_on_hotplate",
            "lid_outlet_aligned",
            "pot_upright",
            "both_grippers_empty",
            "previous_served_cups_preserved",
            "remaining_cups_retained",
        }
        current = a.task_evaluator.update()
        if any(current["evidence"][name].value is not True for name in required):
            raise ValueError("exit requires supported released pot and preserved cups")
        e.required_relations.update(required)
        e.allowed.clear()
        old_timestep = float(m.opt.timestep)
        if timestep_ramp_hold_s and transport_timestep > old_timestep:
            # Deformable fixture contacts can receive a numerical impulse when
            # the integration step jumps directly from contact precision to a
            # coarse transport step. Ramp by at most 2x per transition and
            # recheck the same released-pot and retained-cup predicates at each
            # level before starting the exit motion.
            e.stage = "exit_timestep_ramp"
            timestep = old_timestep
            while timestep < transport_timestep:
                next_timestep = min(transport_timestep, timestep * 2.0)
                e.parameters.setdefault("precision_transitions", []).append(
                    {
                        "time_s": float(d.time),
                        "stage": e.stage,
                        "old_timestep_s": float(timestep),
                        "new_timestep_s": float(next_timestep),
                        "reason": "bounded timestep ramp with preserved fixture predicates",
                    }
                )
                m.opt.timestep = next_timestep
                e.hold(timestep_ramp_hold_s)
                current = a.task_evaluator.update()
                missing = [
                    name for name in required
                    if current["evidence"][name].value is not True
                ]
                if missing:
                    raise RuntimeError(
                        "exit timestep ramp lost required relations: " + str(missing)
                    )
                timestep = next_timestep
        else:
            e.parameters.setdefault("precision_transitions", []).append(
                {
                    "time_s": float(d.time),
                    "stage": "exit_preparation",
                    "old_timestep_s": old_timestep,
                    "new_timestep_s": transport_timestep,
                    "reason": "empty-hand exit after supported release",
                }
            )
            m.opt.timestep = transport_timestep
        # Match the aperture for which the preparation route was planned.
        e.stage = "exit_empty_gripper_aperture"
        e.close_gripper("left", 0.23)
        work = np.asarray(self.points[-1]["qpos"])
        for arm in ["left", "right"]:
            route = plan_joint_path(
                a, arm, work[a.qadr[arm]], seed=52, iterations=3000,
                resolution_rad=0.005, obstacle_body="pot", clearance_m=0.005,
            )
            if not route["found"] and route["reason"] == "start_or_goal_collision":
                current = a.data.qpos[a.qadr[arm]].copy()
                egress_candidates = []
                for joint_index, delta_deg in ((2, 0.5), (3, 0.5), (1, -0.5), (1, 0.5),
                                               (2, -0.5), (3, -0.5)):
                    candidate = current.copy()
                    candidate[joint_index] += np.deg2rad(delta_deg)
                    sampled = self._sample_clearance_egress(arm, candidate, "pot", 0.005)
                    sampled.update({"joint_index_1based": joint_index + 1,
                                    "delta_deg": delta_deg})
                    egress_candidates.append((candidate, sampled))
                    if sampled["passed"]:
                        a.data.qpos[a.qadr[arm]] = candidate
                        mj = a.mj
                        mj.mj_forward(a.model, a.data)
                        candidate_route = plan_joint_path(
                            a, arm, work[a.qadr[arm]], seed=52, iterations=3000,
                            resolution_rad=0.005, obstacle_body="pot", clearance_m=0.005,
                        )
                        sampled["rejoin_plan"] = candidate_route
                        if candidate_route["found"]:
                            route = candidate_route
                            e.parameters.setdefault("exit_clearance_egress", []).append(sampled)
                            self.motion.move(
                                self.motion.arm_target(arm, candidate),
                                "exit_clearance_egress_" + arm,
                            )
                            break
                        a.data.qpos[a.qadr[arm]] = current
                        mj.mj_forward(a.model, a.data)
                else:
                    e.parameters.setdefault("exit_clearance_egress_attempts", []).append(
                        {"arm": arm, "attempts": [sampled for _, sampled in egress_candidates]}
                    )
            e.parameters.setdefault("exit_rejoin_plans", []).append(route)
            if not route["found"]:
                raise RuntimeError("cannot rejoin empty-hand working pose")
            for q in route["waypoints_urdf_rad"][1:]:
                target = self.motion.arm_target(arm, q)
                self.motion.move(target, "exit_rejoin_" + arm)
        # Return along the complete preparation path to its initial hanging
        # posture. The lateral controller-zero T-pose is an intermediate
        # configuration, not the terminal pose for this service contract.
        for i, point in enumerate(reversed(self.points[:-1])):
            self.motion.move(point["qpos"], f"exit_hanging_route_{i:02d}")
        e.stage = "standing_final_hold"
        e.hold(2)
        if not all(self.pose_evidence(standing=True, final=True).values()):
            raise RuntimeError("standing hanging final pose not verified")
        e.parameters["exit_completed"] = True

    def diagnostics(self):
        return {
            "maximum_body_tilt_deg": self.maximum_tilt_deg,
            "lifecycle_physics_collision_samples": self.collision_samples,
            "startup_pose_measured": False,
            "physical_motion_allowed": False,
        }
