# Local Codex handoff — Joint learning of gait and PD gains

**Starting point.** This is a four-week robotics course project starting from an empty local workspace. The required deliverable is a flat-ground Unitree Go2 simulation. A controlled Unitree G1 simulation study is the extension. The local machine has an NVIDIA T600 with 4 GB VRAM. Alibaba Cloud is the default for the first Isaac Lab validation, and AutoDL offers a lower-cost trial if the selected host passes the simulator checks. The formal training stack and spending budget depend on the trial. No training results or rented resources are available at handoff.

## 1. Research question and reference

Can a locomotion policy learn both **where each joint should move** and **how strongly it should track that target**? A conventional position policy outputs joint targets and leaves the low-level PD gains fixed. Following GainAdaptor, we give a second actor control over the gains. Even on level ground, a knee goes through swing, touchdown and load-bearing phases. Whether the learned gains vary meaningfully across those phases is an empirical question.

**Primary reference.** Mincheol Kim, Nahyun Kwon and Jung-Yup Kim (2024), *GainAdaptor: Learning Quadrupedal Locomotion with Dual Actors for Adaptable and Energy-Efficient Walking on Various Terrains*. The paper evaluated Go1 on multiple terrains and used Isaac Gym for simulation. Earlier searches of the three supplied GitHub accounts and GitHub repository metadata found no confirmed official implementation. Plan for a paper-based reimplementation. [arXiv record](https://arxiv.org/abs/2412.09520) · [Full paper](https://arxiv.org/pdf/2412.09520)

**Scope of the adaptation.** Use flat ground throughout and omit the terrain classifier. Retain current observations, history-based state estimation, the two actors and a shared critic. In the paper's Table IV at 1 m/s, the variant with learned gains and no classifier reduced mean joint power from 7.94 to 4.92 W relative to baseline, while speed RMSE increased from 0.107 to 0.168 m/s. These are Go1 results from a different training setup. They motivate measuring tracking and power together.

## 2. Implementation and experiments

### Control and learning

For joint i, the actors produce a position action and two gain adjustments. The paper uses the following mapping:

    q_ref = q_default + 0.25 * a_pos
    Kp    = Kp_base + 0.5 * a_P
    Kd    = Kd_base + 0.5 * a_D
    tau_requested = Kp * (q_ref - q) - Kd * dq

Each action is an offset from a fixed reference. The paper used base gains of 28 and 0.7 on Go1. Start Go2 and G1 from their own working per-joint gains. Document any changes to action scaling, gain bounds or actuator limits. At each physics step, use the current joint state and apply the actuator model once. Record requested and applied torque separately.

Train the two actors using PPO on the same trajectories and reward. Add their log probabilities to obtain the joint action log probability and use the shared advantage for the policy update. Use the paper's Table I to identify velocity tracking, posture, power and smoothness terms. Table II gives actor and critic hidden widths of [512, 256, 128], estimator widths of [256, 128], learning rate 0.001, PPO clip 0.2, discount 0.99 and GAE lambda 0.95. Record implementation choices for unspecified details, including seeds. If normalizing observations or using simulator-only signals, document exactly what each actor and the critic receive.

### Required experiment — Go2 feasibility

1. Load Go2 on flat ground. Use a working fixed-PD configuration to check joint order, action units, velocity commands, resets and rollout logging. A short baseline run is sufficient for this engineering check.
2. Set gain adjustments to zero and verify that the new controller reproduces the original torque on the same state and target. Then change one gain on a joint with nonzero position error or velocity. Check the resulting torque change before and after actuator limits.
3. Train the dual actors. Save a checkpoint and replay it on a recorded forward-speed command sequence. Deliver commanded versus measured speed, a representative joint's gains and torque over time, completion or falls, and the configuration and command needed to repeat the run.

**Completion criterion.** A trained Go2 follows a forward command on flat ground, and the logs show that learned gains enter the applied control path. This supports a feasibility claim. Quantifying a performance improvement would require a matched comparison.

### Optional experiment — G1 comparison

Transfer the controller design and train policies on G1. Compare **A: position actor with G1's fixed PD gains** and **B: position and gain actors initialized around those same gains**. Use the same G1 model, controlled joints, simulator, command distribution, control rate, actuator limits and environment-step budget. Match shared reward terms and record gain-specific terms. Evaluate on the same command sequences, episode durations and seeds.

Report completion rate, forward-speed RMSE in m/s and mean absolute mechanical power per joint in W. For power, compute the mean of abs(applied torque × joint velocity) across joints and time, using samples from the same physics step. Report early falls alongside power and tracking so that short failed episodes remain visible. Claim an efficiency benefit only when the observed power reduction comes with comparable completion and tracking. If time permits, plot knee or ankle gains against foot contact during a gait cycle.

## 3. Timetable and fallback

| Week | Work | Decision or deliverable |
|---|---|---|
| 1 | Select one training stack, run fixed-PD Go2, verify the gain-to-torque path and start dual-actor training. | Record software versions, a working launch command, and timing for the stock Go2 task. Repeat the timing once the dual-actor training loop runs. |
| 2 | Train and replay Go2. Produce the tracking and joint-control plots. | Start G1 only once the Go2 feasibility evidence is saved and the remaining compute budget is credible. |
| 3 | If ready, train the G1 fixed-PD and dual-actor policies. Otherwise finish Go2 debugging and evaluation. | A matched G1 pair or a complete Go2-only experiment. |
| 4 | Repeat key evaluations, export figures and write the report. | Reproducible configuration, checkpoint, plots and conclusions supported by completed runs. |

**If time runs short:** drop exploratory plots first, then drop the entire G1 comparison. Go2 alone can complete the project. If only the G1 baseline runs, label it preliminary. If Go2 itself falls short, show the verified controller checks and measured failure cases, and state that trained walking feasibility remains unverified. Keep week 4 for evaluation and writing.

## 4. Simulator and compute decision

| Available resources | Preferred route | First practical check |
|---|---|---|
| Local T600, 4 GB VRAM only | Native MuJoCo with CPU physics and headless sampling. Reuse an existing Go2 training task where possible. A robot model alone still needs observations, commands, reward, termination and a PPO runner. | Inspect CPU and RAM, then measure total environment steps per second including policy updates. Use this to estimate the Go2 training budget. |
| Compatible remote GPU available within budget | Isaac Lab with Unitree's RL Lab tasks for Go2 and, optionally, G1. Use the same stack for both G1 groups. | Pin a compatible Unitree commit, Isaac Lab/Sim version and driver. Run the compatibility checker and a short headless Go2 training job, save a checkpoint and reload it. |

The paper's legacy Isaac Gym dependency is unnecessary for this adaptation. The T600 falls below the published Isaac Sim 5.1/6.0 minimum GPU configuration. Avoid spending the first week trying to make that local setup work. Cross-simulator validation is outside the four-week core plan. [MuJoCo](https://mujoco.readthedocs.io/en/stable/overview.html) · [Unitree RL Lab](https://github.com/unitreerobotics/unitree_rl_lab) · [Isaac Sim requirements](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/requirements.html)

### Cloud configuration for the validation trial

Use Alibaba Cloud ECS `ecs.gn7i-c16g1.4xlarge` as the default Linux pay-as-you-go instance, subject to availability and budget. AutoDL is the low-cost option for a Go2 trial. Baidu AI Cloud offers another full cloud VM. Rates below are public reference prices checked on 2026-12-07 in CNY per instance-hour. Confirm the price and availability for the selected host or region, and include storage and any network charges.

| Provider and instance | GPU | vCPU | Host RAM | Reference rate |
|---|---|---:|---:|---:|
| Alibaba Cloud ECS `ecs.gn7i-c16g1.4xlarge` | 1 × NVIDIA A10, 24 GB VRAM | 16 | 60 GiB | CNY 10.09/h |
| Alibaba Cloud ECS `ecs.gn7i-c8g1.2xlarge` | 1 × NVIDIA A10, 24 GB VRAM | 8 | 30 GiB | CNY 9.53/h (Beijing reference) |
| Tencent Cloud CVM `PNV4.7XLARGE116` | 1 × NVIDIA A10, 24 GB VRAM | 28 | 116 GiB | CNY 10.69/h (Beijing Linux reference) |
| AutoDL RTX 4090 container | 1 × GeForce RTX 4090, 24 GB VRAM | Varies by host | Varies by host (target about 64 GB for one GPU) | CNY 1.88/h (public listing) |
| Baidu AI Cloud BCC `bcc.gn5.c16m64.1a10` | 1 × NVIDIA A10, 24 GB VRAM | 16 | 64 GB | CNY 9.10/h (public listing) |

The 60 GiB ECS instance provides headroom above the 32 GB host-memory minimum published for Isaac Sim 5.1 at about CNY 0.56/h above the 30 GiB reference price. Both Alibaba instances have the same GPU and VRAM. Extra host memory can help if host memory pressure causes paging or prevents a run from starting. Extra vCPUs can help workloads that saturate several host threads. The GPU capacity stays the same, and actual simulation throughput depends on where the workload spends time. Verify the cloud image, driver and pinned Isaac Sim/Isaac Lab versions with the compatibility checker and the stock Go2 launch. The Alibaba Cloud single-card L20 remains an optional candidate if a suitable region offers it at a confirmed rate.

[Alibaba ECS GPU specifications](https://help.aliyun.com/zh/egs/gpu-accelerated-compute-optimized-instance-families) · [Alibaba ECS pricing](https://www.aliyun.com/price/detail/ecs) · [Alibaba A10 price snapshot](https://auramatrix.ai/zh/compute/a10) · [Alibaba configuration price example](https://netmarket.oss-cn-hangzhou.aliyuncs.com/f0da40b6ed694db99ac1963508fef03f.pdf#page=2) · [Tencent GPU specifications](https://cloud.tencent.com/document/product/560/19700) · [Tencent CVM price calculator](https://buy.cloud.tencent.com/price/cvm/calculator) · [Tencent public price comparison](https://aicheap.dev/en/c/gpu-servers/)

**AutoDL deployment.** The hourly instance is a managed container without nested Docker support. Install the pinned Isaac Sim and Isaac Lab stack directly in that container. Check the host driver against the pinned Isaac Sim release and confirm that `vulkaninfo --summary` lists the NVIDIA GPU. Place large assets and logs on the data disk. Use the stock headless Go2 task to verify rollout, PPO updates, checkpoint saving and checkpoint reload. If the selected host cannot pass these checks, use a full cloud VM for the benchmark. [AutoDL pricing](https://autodl.com/) · [AutoDL instance and storage limits](https://autodl.com/docs/env/) · [AutoDL Vulkan setup](https://api.autodl.com/docs/vulkan/)

**Baidu AI Cloud deployment.** Check for the A10 SKU in the selected region and verify that the Ubuntu image and driver expose Vulkan to Isaac Sim. The GN7 family also lists the 48 GB L20 for workloads that need more VRAM. Confirm its single-GPU configuration, graphics driver support and price before renting. The listed alternatives have yet to be tested with the pinned Go2 stack. [Baidu GPU specifications](https://cloud.baidu.com/product/gpu) · [Baidu GPU reference prices](https://cloud.baidu.com/product-price/gpu.html) · [Baidu pricing calculator](https://cloud.baidu.com/price/calculator?activeTab=1&product=bcc)

### Short training runs and time estimates

1. **Time the stock Go2 flat-ground example first.** Once the simulator and assets are ready, set aside about 15 minutes for the initial launch and short run. Start headless with video recording disabled. Use the intended environment count, for example `--num_envs 2048 --max_iterations 120`. Treat the first 20 PPO iterations as warm-up and use the next 100 for timing. An iteration includes one batch of rollouts and its PPO updates. Record initialization separately. Check that the run can save a checkpoint and that the pinned stack can reload it.
2. **Repeat once the dual-actor loop works.** As soon as the custom controller can collect rollouts, run PPO updates and save a checkpoint, repeat the 120-iteration test. Match the stock task, hardware, environment count, rollout length per environment and PPO update settings for the timing comparison. Record rollout time, update time, total wall time, environment steps per second, and peak host RAM and GPU VRAM. Final plotting and reporting can wait until after this benchmark.
3. **Measure environment scaling if the formal count is open.** Try 1,024, 2,048 and 4,096 parallel environments on the same instance, subject to available memory. Keep rollout length per environment and the other training settings fixed while comparing end-to-end throughput. Compute environment steps per second as environments × rollout steps per environment ÷ iteration wall time. More environments can make an iteration longer while increasing total throughput. They also change how much data PPO receives per iteration, so compare learning curves as well when choosing the formal setting.
4. **Estimate fixed-budget time and validate the stopping point.** For the selected configuration, multiply measured mean seconds per iteration by the planned iteration count and divide by 3,600 for training hours. For example, if the timed 100 iterations take 300 seconds, a 3,000-iteration run would take about 2.5 hours and cost about CNY 25.23 in Alibaba compute charges at the reference rate. This is an illustrative calculation. The number of iterations needed for reliable walking is an empirical result. Use checkpoints and a consistent forward command to evaluate velocity tracking and falls. Include paid setup, asset downloads, launch and evaluation time in the budget, plus disk and network charges. Copy checkpoints, logs and configs before releasing the instance and check remaining disk charges.

When comparing providers, run the same stock task with the same pinned versions, environment count and PPO settings. Divide the hourly compute rate by measured environment steps per hour and multiply by one million to get CNY per million environment steps. Record paid setup time separately for the full budget.

[Unitree training script](https://github.com/unitreerobotics/unitree_rl_lab/blob/main/scripts/rsl_rl/train.py) · [Alibaba GPU billing](https://help.aliyun.com/zh/egs/billing-2/)

**First local Codex task.** Inspect the actual workspace, OS, CPU, RAM, GPU driver and free disk space. Summarize the viable local route and the cloud trial options. Use Alibaba Cloud by default or try AutoDL if the selected host meets the deployment requirements. Establish a reproducible fixed-PD Go2 rollout and record stock timing before changing the policy architecture.
