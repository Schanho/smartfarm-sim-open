"""Physics and learning environments of the smart farm: organs that hang, swing and come off.

organ_params.py     thresholds and tissue numbers per organ class (SOURCED / ASSUMED), the only place for them
organ_physics.py    plant USD + JSON -> articulated USD (plain usd-core, no Isaac needed); which old leaves count as hidden (HIDDEN, HIDDEN_VISIBLE)
organ_view.py       runtime: batched state, attachment load, detaching, cutting, reset (Isaac Sim, GPU)
floating_gripper.py two-finger grippers on a 6-axis gantry, the default "robot" and "holder": kind std, slim (thin fingers) or bunch (80 mm, takes 3 to 6 petioles)
visibility.py       share of an old leaf that the wrist camera sees, computed on the GPU without rendering (leaves, stalks, fruits, flowers, twine and hands hide it)
fruit_touch.py      how deep a hand is inside a fruit that is only a picture (trusses that are not simulated, own and neighbour plants)
removal_env.py      DirectRLEnv: bed segment, plants, camera, robot slot, second hand, tasks old_leaf / hidden_old_leaf / runner / fruit
lab_env.py          the same task code on the lab mock-up: artificial strawberries on the steel rack (task fruit)
train.py            PPO with rsl_rl on any of the tasks, evaluation of a checkpoint; policy_net.py its network
scripted.py         scripted motions of the gantry grippers (grasp, peel, pick)
plan_hidden.py      teacher for hidden_old_leaf: part or bunch the fresh leaves, look, grasp, bend off, let go, once more from another direction if needed (reads the exact state)
reach.py            which way to the petiole is free for a hand: geometry only, with a chance of success fitted to simulated runs; also finds hands inside pictured truss stalks
search_hidden.py    finds such motions for a leaf on random plants and stores them (tests/hidden_plans.json)
hidden_list.py      the 25 hidden old leaves, the identity of a plan, the writer of docs/hidden_leaf_results.md
demo_pull.py        picture sequences of the scripted jobs old_leaf / runner / fruit
demo_hidden.py, render_frames.py   picture sequences of hidden_old_leaf: record the motion, path trace it in the greenhouse
bench.py            speed and GPU memory for N environments
tests/test_removal.py, tests/test_hidden.py, tests/test_reward.py and tests/test_lab.py check it; scripts/hidden_leaf.sh runs search, tests, pictures and speed of the hidden task with one command
tests/table_hidden.py measures the stored motions on all 25 hidden leaves (scripts/hidden_leaf.sh table), result in docs/hidden_leaf_results.md

Old leaf in the middle of the plant, under fresh leaves, with two hands and 64 environments:

    from sfgym.removal_env import RemovalEnv, RemovalEnvCfg            # after AppLauncher(headless=True)
    cfg = RemovalEnvCfg(); cfg.task = "hidden_old_leaf"; cfg.scene.num_envs = 64
    cfg.plants = ("plant_08_lod1",)                                    # () = first plant with a hidden old leaf; two plants for a leaf "between" them
    cfg.target_organ = "old_leaf_51"                                   # "" = drawn at every reset from all hidden ones of the active plants
    cfg.two_hands = True                                               # second, wide gripper; actions 0-7 = robot, 8-15 = holder. False: one hand does it all
    cfg.n_cover = 10; cfg.cover_links = 5                              # fresh leaves that bend, spring back and can be hurt; fewer = faster
    env = RemovalEnv(cfg); obs, _ = env.reset()
    obs, reward, done, late, info = env.step(torch.zeros(64, cfg.action_space, device=env.device))
    env.visible                                                        # share of the target blade in the view of the wrist camera, 0..1 (no camera needed)
    env.terms                                                          # success, detached, wrong_organ, healthy_damaged, crown_pushed, fruit_hit, revealed, grasped, invalid (fruit task: held, dropped, other_ripe)
    env.rew_parts                                                      # progress, success, accident, fruit, overload, time, action: their sum is the reward; weights cfg.rew_*
    env.fruit_peak, env.touch.names                                    # deepest that a hand was inside each pictured fruit in this episode, m

The reward pays progress (difference of a potential), success once and accidents once, waiting is worth nothing; see the head of removal_env.py. A job takes 200 to 270 control steps:
with a discount of .99 the success at its end is worth about a tenth at the start (.13 to .07), take .995 or more.
Fruit trusses are pictures in this task. A hand inside a fruit is reported as fruit_hit and costs half as much as an accident; cfg.fruit_ends_episode = True ends the episode as well.
cfg.sim_trusses = True simulates the trusses of the plants with a target instead (fruits get pushed, swing and tear off). The stored plans keep clear of fruits and nearly always of the stalks of pictured trusses (numbers in docs/hidden_leaf_results.md), but were searched without simulated ones.

Stored plans: json.load(open("tests/hidden_plans.json"))["<plants>/<organ>/<part|bunch|one>"], replayed by plan_hidden.Teacher(env).replay([plan] * num_envs, randomize, seed). A plan holds key frames in the frame of the
plant and is adapted to the plant at hand: the holder moves with the petioles it works on, the way to the target follows its petiole. Plans of another kind or for other plant files (key sig) are ignored.
The second pull does not fit into the 12 s of an episode: Teacher.replay(..., attempts=1) shows what one episode allows.
For a replay set before RemovalEnv(cfg): cfg.action_mode = "absolute"; cfg.terminate = False; cfg.n_cover = 20 (the plans were searched with 20 or more), and cfg.two_hands = False for plans of the kind "one".
With the values of the example above the environment resets itself in the middle of the job and finished jobs are counted as failures.

Pixel share from the images instead: cfg.camera = True, add "instance_id_segmentation_fast" to cfg.wrist_camera.data_types, then env.camera_obs()["visible_px"].
All observations of this task are state for a teacher or critic, see the head of removal_env.py; a student gets rgb and depth of env.camera_obs() and the joints.
"visible_px", "semantic" and "labels" in the same dict are ground truth of the simulator (visible_px even knows which leaf is the target): labels, scores and rewards, not student input.
"""
