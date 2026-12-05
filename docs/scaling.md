# Scaling study: is the orientation failure a data problem?

The reference CNN in this repository loses to a hand-written depth heuristic on
held-out shapes, and the failure analysis in the README traces that to grasp
*orientation*: the network learns where to grasp but not which way to turn the
gripper. The obvious objection is that its 13,482 training samples were too
few. This study tests that objection by training the same network at six
dataset sizes, holding everything else fixed.

**Everything here ran in MuJoCo, on CPU.** The study was first run in a separate
repository, `isaac-grasp-scaling`, which imported this package at commit
[`379e4ca`](https://github.com/abyyworld/Simulated-grasping/commit/379e4cad767cbea029a8c5e0031b414861c517ff)
and also contained a port of the task to NVIDIA Isaac Lab. That port was written
on a machine with no NVIDIA GPU and **was never executed**, so it is not carried
over and no number below comes from Isaac. The MuJoCo code and every result file
were merged into this repository in December 2026, and the old repository was
retired.

![Grasp success and orientation error against training set size](../media/scaling_curve.png)

## Setup

| | value |
|---|---|
| simulator | MuJoCo, this repository's environment, unchanged |
| training data | 6,000 scenes x 3 grasps per scene = 18,000 labelled grasps, seen categories only, contrastive labels (`--angles-per-scene 3`) |
| curve | 6 nested training subsets: 128 to 4,096 scenes, i.e. 384 to 12,288 labelled grasps; fixed validation split |
| model and training | the README's network and loop: 12 epochs, 112 px input, batch 32 (the reference model used 16), no ImageNet initialisation, CPU |
| success evaluation | **1,500 episodes per split** per point, on the held-out evaluation scenes (episode offset 1,000,000) |
| orientation metric | 40 scenes per category; after the determinacy filter each mean rests on **59 seen and 167 held-out grasps** |
| control | the depth heuristic, re-run unchanged on the same 1,500 + 1,500 scenes |
| seed replicates | 2 extra training seeds at 384, 1,536 and 6,144 grasps; identical data and evaluation scenes |
| compute | about 10 CPU hours on a 4-vCPU machine with no GPU |

Training subsets are prefixes of one another and the validation set is fixed,
so along the main curve a difference between points is added data and nothing
else.

## The control, re-run

| heuristic | this study | README headline run |
|---|---|---|
| held-out categories | **79.5%** (n=1,500, 95% CI 77.3 to 81.4) | 75.3% (n=89, 95% CI 65.4 to 83.1) |
| seen categories | 90.5% (n=1,500, 95% CI 88.9 to 91.9) | 88.3% (n=111) |

The two agree within the wide interval of the 89-trial number. The 1,500-trial
figure is the bar a learned policy has to clear.

## The curve

| training scenes | labelled grasps | seen | held-out (95% CI) | gap | angle error, held-out |
|---|---|---|---|---|---|
| 128 | 384 | 57.7% | 43.5% (41.0 to 46.1) | 14.2 pp | 46.5 deg |
| 256 | 768 | 69.5% | 48.5% (45.9 to 51.0) | 21.1 pp | 46.8 deg |
| 512 | 1,536 | 69.8% | 44.7% (42.2 to 47.3) | 25.1 pp | 44.6 deg |
| 1,024 | 3,072 | 77.9% | 51.9% (49.3 to 54.4) | 26.1 pp | 43.6 deg |
| 2,048 | 6,144 | 69.4% | 48.4% (45.9 to 50.9) | 21.0 pp | 45.1 deg |
| 4,096 | 12,288 | 76.9% | 49.6% (47.1 to 52.1) | 27.3 pp | 42.6 deg |

Success rates: n = 1,500 episodes per split per point. Angle errors: n = 167
held-out grasps per point. Random guessing scores 45 degrees. One training seed
(seed 0) per row.

Fitting each quantity against log2(training grasps), over 6 points:

| quantity | slope per doubling | 95% interval | r-squared |
|---|---|---|---|
| seen success | +2.96 pp | -0.49 to +6.41 | 0.59 |
| held-out success | +1.06 pp | -0.70 to +2.83 | 0.41 |
| held-out orientation error | -0.74 deg | -1.39 to -0.08 | 0.71 |

## What a re-run does, measured directly

Same dataset size, same evaluation scenes, only the training seed changed:

| training grasps | seeds | held-out success | spread |
|---|---|---|---|
| 384 | 3 | 43.5, 48.1, 46.1% | 4.6 pp |
| 1,536 | 3 | 44.7, 50.2, 55.7% | 10.9 pp |
| 6,144 | 3 | 48.4, 47.1, 50.1% | 3.0 pp |

Pooled over 6 degrees of freedom: 3.53 points of observed standard deviation,
of which 1.29 is the binomial evaluation floor at n=1,500, leaving **3.29
points of training-seed variance**.

## What this shows

1. **Held-out success is consistent with flat over a 32x range.** The slope
   interval contains zero. Its upper end is the useful part: over this range
   more data buys at most about 2.8 points per doubling on unseen shapes, and
   held-out success stays 28 to 36 points below the heuristic at every size.
2. **Orientation improves with data, but barely.** This is the one trend whose
   interval excludes zero. Held-out angle error goes from 46.5 to 42.6
   degrees and is never more than 2.4 degrees from chance. Extrapolating the
   fit (an extrapolation, not a measurement), reaching the 35.2 degrees that
   contrastive labels once gave on seen shapes (19 grasps, not replicated; see
   the README) would take about 5 further doublings
   at the fastest rate the interval allows and about 10 at the fitted rate:
   roughly 40x to 1,000x the largest dataset here.
3. **The network becomes less angle-sensitive as data grows.** The bin spread
   (range of predicted quality across the twelve gripper angles at the chosen
   pixel) falls from 0.41 to 0.07. Predicting the angle-averaged success rate is
   a minimum of this loss, and more data finds it more reliably. This matches
   the mechanism in the README's failure analysis.
4. **Seed noise is comparable to the whole effect.** The full 32x increase moved
   held-out success by 6.1 points; one re-run with a new seed moves it by 3.3
   points (one standard deviation). A single-seed scaling curve at this scale is
   largely measuring its own noise.

## What it does not show

* **It does not show that more data cannot help.** The largest point, 12,288
  grasps, is just below the reference CNN's 13,482 training samples. Larger
  datasets were not run.
* **It does not explain the reference CNN's higher number.** The reference
  model's 58.4% held-out (n=89, 95% CI 48.0 to 68.1) sits above every point on
  the curve, including 49.6% at 12,288 grasps, a similar amount of data. Its
  interval brackets every point, so the ordering is unresolved. The two also
  differ in batch size (16 against 32), evaluation scenes and n.
* **The seen-category orientation error is too thin to read.** It rests on 59
  grasps per point (most seen shapes are rotationally symmetric and are filtered
  out) and wanders between 43 and 51 degrees.
* **Only one seed per size on the main curve.** The replicates show the noise is
  large; the fitted slopes do not account for it beyond their residuals.
* **The architecture question is suggested, not settled.** The results point
  toward the per-pixel angle head rather than the dataset size, but no
  alternative architecture was trained.
* Same limits as the rest of the repository: one object, clean table,
  noiseless depth, top-down grasps only.

## Reproduce

```bash
make dataset EPISODES=6000 ANGLES=3 DATA=data/mj18k   # 18,000 grasps, ~20 min on 4 cores
make scaling DATA=data/mj18k                           # 6 points, ~5 CPU hours
make scaling-seeds DATA=data/mj18k                     # seeds 1 and 2 at 3 sizes
make scaling-variance                                  # pooled seed variance
```

Or the scripts directly: `scripts/run_scaling.py`, `scripts/seed_variance.py`,
`scripts/rescore_scaling.py` (re-scores finished checkpoints at a new episode
count) and `scripts/plot_scaling.py`. Code: `src/simgrasp/scaling.py`,
`src/simgrasp/angle_metric.py`, `src/simgrasp/scaling_plot.py`.

The five smaller points on the main curve and the control were first evaluated
at 200 episodes per split, then re-scored at 1,500 with `rescore_scaling.py`;
the earlier 200-episode numbers are kept inside those `point.json` files under
`eval_previous`. The largest point (12,288 grasps) and all seed replicates were
evaluated at 1,500 from the start. Checkpoints are not committed.

## Files

`results/scaling/mujoco/`:

* `scaling.json`, `scaling.csv`: the main curve, with config, dataset stats,
  controls, fitted trends and the scatter decomposition
* `scaling_seed1.*`, `scaling_seed2.*`: the replicate sweeps
* `n<scenes>[_seed<k>]/`: per point, `point.json`, evaluation summaries, and
  the training history
* `controls/`: the heuristic at 1,500 episodes per split
* `seed_variance.json`: the replicate analysis
* `collection_throughput.json`: dataset generation time (18,000 grasps in 18
  minutes on 4 vCPU)

The JSON carries a `parity` block and absolute paths from the original run
machine; both are records of where the numbers were produced, not settings.
`tests/test_scaling.py` recomputes every number quoted on this page from these
files.
