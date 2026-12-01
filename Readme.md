# AI Rocket Lander — Neuroevolution from Scratch

An autonomous rocket landing simulation built in **Python**, **Pygame-CE**, and **NumPy**—with zero deep-learning frameworks. A 100-agent swarm evolves a compact **310-parameter neural network** over 4,000+ generations using a custom genetic algorithm to recover from steep entry tilts, counter dynamic crosswinds, and stick precision touchdowns on a 16-bit pixel launchpad.

## Highlights

- **Pure NumPy Neuroevolution:** Custom `8 -> 28 -> 2` feedforward policy (310 trainable parameters) evolved via tournament selection, uniform crossover, Gaussian mutation, and elitism.
- **Anti-Reward-Hacking Fitness Shaping:** Penalizes mid-air hovering frames and episode timeouts worse than crashes, forcing decisive suicide-burn descents rather than balloon-style loitering.
- **Curriculum Difficulty Ramp:** Gradually scales spawn spread, initial tilt, rotational spin, and crosswind velocity across the first 120 generations.
- **Interactive Curriculum Drills & Testing Sandbox (`[T]`):** Click and drag anywhere in the sky to set custom drop coordinates and initial tilt angles (`±75°`), or adjust live crosswinds (`±35`) on the fly—either to drill the 100-rocket swarm for 5 generations or stress-test the saved champion solo.

## Neural Network & Physics Architecture

| Component | Specification |
| :--- | :--- |
| **State Inputs (`8`)** | Relative pad offset (`dx`, `dy`), velocity (`vx`, `vy`), tilt angle, angular velocity, remaining fuel, live crosswind |
| **Hidden Layer** | `28` neurons (`tanh` activation) |
| **Action Outputs (`2`)** | Main engine throttle (`bool`), attitude rotation torque (`[-1.0, 1.0]`) |
| **Evolution Setup** | Population `100`, Top-`8` elitism, `k=5` tournament selection, `7%` mutation rate (`σ = 0.14`) |
| **Touchdown Criteria** | Centered on `84px` pad, `|vy| <= 1.8`, `|vx| <= 1.2`, `|angle| <= 10.3°` |

## Quickstart

```bash
git clone [https://github.com/semicolonsucks/ai-rocket-lander.git](https://github.com/semicolonsucks/ai-rocket-lander.git)
cd ai-rocket-lander
pip install -r requirements.txt
python main.py