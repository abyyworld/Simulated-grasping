# Simulated grasping

I trained a network to make a simulated robot arm pick up objects from one camera picture, and a simple hand-written depth rule beats it.

[![The trained network and the simple rule pick up the same eight objects side by side. The network gets three, the rule seven](media/ai_vs_rule.webp)](media/ai_vs_rule.mp4)

[Watch it with sound](media/ai_vs_rule.mp4). It replays the saved grasps in the simulator, 2.6 times faster, on the first eight new shapes, none left out. The clip stops each win at the moment it is scored, and some would slip out soon after ([more below](#what-is-real-and-what-isnt)).

## What I found

**The result is negative, and that is the point.** On shapes it never trained on, the network succeeds 58.4% of the time (89 tries). The depth rule gets 75.3% on the same scenes.

<!-- RESULTS_TABLE -->

| policy | all (n=200) | seen (n=111) | held-out (n=89) | drop | |
|---|---|---|---|---|---|
| Oracle (ground-truth pose) | 88.5% | 95.5% | 79.8% | +15.7 pp | upper bound: perfect perception |
| Heuristic (depth centroid + PCA) | 82.5% | 88.3% | 75.3% | +13.0 pp | no learning, depth only |
| **CNN (ours)** | 72.5% | 83.8% | 58.4% | +25.4 pp | one RGB-D image, one forward pass |

*One run of 200 trials on identical scenes for every policy, split by category afterwards.*

*The held-out column is thin: the heuristic's 75.3% on 89 trials has a 95% interval of 65.4% to 83.1%. Re-run unchanged on 1,500 held-out scenes in the [scaling study](docs/scaling.md) it scores **79.5%** (95% CI 77.3% to 81.4%). That is the bar a learned policy has to clear.*

<!-- RESULTS_TABLE -->

- It trains on simple shapes. "Held-out" means new ones: ellipsoids, L and T shapes, mugs and dumbbells.
- On new shapes it turns the gripper no better than a random guess.
- A [scaling study](docs/scaling.md) with 32 times more data did not fix it: success stayed consistent with flat, 43.5% to 51.9%. That does not prove more data cannot help, and the model above still beat every point on that curve.

![What the trained network sees. Green lines are grasps that lifted the object, red lines failed](media/predictions.png)

What the network sees. In columns two and four it aims at the end of a dumbbell, not the bar, and closes on nothing.

## How it works

For every pixel and 12 gripper angles, the network scores how likely a grasp is to work. It learns from grasps tried in the simulator, with no human labels. The depth rule goes to the middle of the shape and closes across its narrow side. The "oracle" is told the object's true position.

## Run it

Needs Python 3.10 or newer, `make`, git and about 1 GB of disk.

```bash
git clone https://github.com/abyyworld/Simulated-grasping.git
cd Simulated-grasping
make install     # virtual environment and packages
make assets      # robot model, about 33 MB
make check       # ends with "All checks passed."
make test
make baseline    # oracle and depth rule, 200 tries each
```

`make baseline` overwrites the saved files; `git checkout results` restores them.

Dataset (about 2.5 GB), training and evaluation were **not tested** this time. Trained weights are not included. Steps: [docs/details.md](docs/details.md), [docs/setup.md](docs/setup.md).

## What is real and what isn't

- **All of it is simulated**, in MuJoCo with a Franka Panda model. No real robot.
- One object at a time on a clean table, a depth camera with no noise, grasps from above only. Real success would likely be lower.
- The second clip, below, was made with the **oracle, not the trained network**, and shows only successful grasps.
- The headline table is one run, and 89 tries on new shapes is a small number.
- A success means the object is 8 cm up, 0.4 s after the lift. Not every grasp lasts: replaying the saved grasps and waiting one more second, the network still held 32 of 89 new shapes and the rule 46 of 89. The rule still wins. The rest mostly slid out of the fingers, usually ellipsoids and dumbbells ([script](scripts/hold_check.py), [results](results/hold_check.csv)).
- Using touch to set grip force is only a plan.

![The oracle picking up objects. This is not the trained network](media/grasp_demo.gif)

## Credits and licence

MIT ([LICENSE](LICENSE)). The Panda model comes from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (Apache-2.0). The grasp method follows [GG-CNN](https://arxiv.org/abs/1804.05172), [GR-ConvNet](https://arxiv.org/abs/1909.04810) and [Zeng et al.](https://arxiv.org/abs/1710.01330).

More: [docs/details.md](docs/details.md), [results](docs/results.md), [design notes](docs/design.md).
