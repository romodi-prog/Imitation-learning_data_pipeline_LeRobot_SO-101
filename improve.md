improve.md
Because the repository's subdirectories are restricted from direct inspection, the improvements below target the exact pipeline components and workflows documented in your root repository README and architecture (so101/, omen/publish_d405.py, config/, and scripts/), addressing the current ~15% baseline success rate on so101_bag_clip_bowl.1. Data Hygiene & ZMQ Sensing Pipeline (so101/, omen/publish_d405.py)In a split Mac (control) + Omen (RealSense D405 + overhead RGB over ZMQ) setup, silent sensor desynchronization and teleoperation dead-time are the primary causes of policy stalling and missed grasps.Add a Timestamp Skew Gate & Frame-Drop Guard in the ZMQ ReceiverIf the overhead USB camera and wrist D405 drift by even 2–3 frames (40–60 ms at 50 Hz), the policy conditions its action chunk on mismatched proprioception and depth. Enforce a hard synchronization check before writing any frame to the local episode buffer:Python# In your ZMQ subscriber / episode recorder loop (so101/)
MAX_SKEW_MS = 25.0  # ~1.25 frames at 50 Hz

def validate_sync(ts_proprio_ms: float, ts_overhead_ms: float, ts_wrist_ms: float) -> bool:
    skew_overhead = abs(ts_proprio_ms - ts_overhead_ms)
    skew_wrist = abs(ts_proprio_ms - ts_wrist_ms)
    if skew_overhead > MAX_SKEW_MS or skew_wrist > MAX_SKEW_MS:
        return False
    return True
Omen Publisher (publish_d405.py): Configure the ZMQ PUB socket with zmq.CONFLATE = 1 (or SNDHWM = 2) so the Mac subscriber always consumes the freshest frame rather than draining a stale TCP/ZMQ queue during compute spikes.Depth Post-Processing on D405: Apply RealSense spatial and hole-filling filters on the Omen side before publishing, and clip valid metric depth to [0.07, 0.50] meters (the D405's optimal minimum range is ~7 cm; closer readings return 0 or noise right at grasp contact).Automated Idle-Trimming & Velocity Filtering Post-ProcessorRather than relying purely on manual recording discipline, add a dataset cleaning pass before scripts/10_train_act.sh:Pythonimport numpy as np

def trim_idle_segments(
    actions: np.ndarray,
    observations: dict,
    vel_threshold: float = 0.005,  # rad/step
    max_idle_steps: int = 25,      # 0.5s at 50 Hz
):
    """Collapses stationary pauses > max_idle_steps to prevent ACT stalling."""
    deltas = np.linalg.norm(np.diff(actions, axis=0, prepend=actions[:1]), axis=-1)
    is_moving = deltas > vel_threshold

    keep_indices = []
    idle_run = 0
    for idx, moving in enumerate(is_moving):
        if moving:
            idle_run = 0
            keep_indices.append(idx)
        else:
            idle_run += 1
            if idle_run <= max_idle_steps:
                keep_indices.append(idx)

    trimmed_actions = actions[keep_indices]
    trimmed_obs = {k: v[keep_indices] for k, v in observations.items()}
    return trimmed_actions, trimmed_obs
2. ACT & SmolVLA Training & Inference (config/, scripts/10_train_act.sh, scripts/11_eval_act.sh)To move so101_bag_clip_bowl from ~15% to 65%+ baseline success before running HG-DAgger:Separate Horizon vs. Execution Steps: Set chunk_size to 50 (1.0 s lookahead at 50 Hz), but during closed-loop rollout in 11_eval_act.sh, execute only n_action_steps: 10–15 (0.2–0.3 s) before re-querying the policy, or enable temporal ensembling (temporal_ensemble_coeff: 0.01). Executing full 50-step open-loop chunks makes the SO-101 blind to small shifts when the gripper fingers touch the bag clip.Gripper Binary/Hysteresis Weighting: On low-cost SO-101 servos, small L1 regression errors on the gripper joint often leave the jaws 2–3 mm shy of full closure, causing the bag clip to slip during lift. Upweight the gripper joint loss by 2.0x–3.0x in your ACT loss function, or apply a closing snap threshold during inference when predicted gripper position drops below 20% open.Proprioception Dropout: Randomly zero out or add Gaussian noise (std=0.01 rad) to input joint states during ACT training. Without proprioceptive noise, ACT often overfits to exact joint trajectories and ignores the overhead/wrist cameras when the bag clip moves to a new table position.3. Hybrid Depth-Assisted Grasp (config/hybrid_grasp.yaml, scripts/15_eval_hybrid.sh)Your hybrid controller decouples VLA/ACT approach from analytic contact control using the wrist D405. Two common failure points in D405-gated grasping are minimum-range blind spots and hard switching discontinuities:Enforce a Pre-Grasp Standoff: Trigger the analytic depth-descent phase when the wrist D405 measures 0.10 m – 0.14 m to the target centroid—well inside the D405's clean depth zone (> 0.07 m)—rather than waiting until the jaws are 3 cm away where stereo disparity breaks down.Blend Control Authority Instead of Hard Switching: Use a smooth sigmoid blend weight $\alpha(d)$ based on wrist distance $d$ so the arm does not jerk when transitioning from ACT/SmolVLA to the depth controller:Pythonimport numpy as np

def blend_hybrid_action(
    policy_action: np.ndarray,
    depth_grasp_action: np.ndarray,
    wrist_depth_m: float,
    engage_dist_m: float = 0.13,
    slope: float = 60.0,
) -> np.ndarray:
    """Smoothly transfers control from learned policy to D405 depth controller."""
    if wrist_depth_m <= 0.05:  # Invalid/too-close D405 reading; hold depth controller
        alpha = 1.0
    else:
        alpha = 1.0 / (1.0 + np.exp(slope * (wrist_depth_m - engage_dist_m)))
    return (1.0 - alpha) * policy_action + alpha * depth_grasp_action
4. HG-DAgger & Protocol Evaluation (scripts/18_dagger.sh – 20_rescore_compare.sh)Your README notes that eval runs frequently terminate early without completing the full condition grid or writing summary.json. Harden the evaluation harness before scaling DAgger rounds:Incremental summary.json Checkpointing: Write trial outcomes to disk after every single trial (atomic write via .tmp rename) rather than at the end of the session, and allow 11_eval_act.sh to resume incomplete condition grids from an existing summary.json.Sample-Weighted Replay Buffer in 19_train_dagger.sh: When fine-tuning on aggregated base + HG-DAgger episodes, oversample the human-intervened correction segments (3x–4x sampling weight) and lower the learning rate to 1e-5 (from 1e-4). Training uniformly on the combined dataset dilutes the sparse intervention states and causes catastrophic forgetting of the approach phase.Recommended Next StepIf you paste the contents of so101/ (specifically your ZMQ subscriber, hybrid grasp controller, or ACT config YAML), I can provide exact, drop-in patches tailored to your module interfaces and class signatures.
