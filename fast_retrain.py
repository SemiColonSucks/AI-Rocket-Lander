# fast_retrain.py
import time
import numpy as np
from environment import Environment
from evolution import GeneticAlgorithm, calculate_fitness

MAX_STEPS = 480
TARGET_GENS = 4000
TRIALS_PER_GEN = 3


def create_envs(base_env, pop_size, difficulty):
    base_env.reset(difficulty=difficulty)
    t = base_env.rocket
    envs = []
    for _ in range(pop_size):
        e = Environment()
        e.pad_x, e.pad_y, e.wind = base_env.pad_x, base_env.pad_y, base_env.wind
        e.rocket = e.spawn_rocket(difficulty=difficulty)
        e.rocket.x, e.rocket.y = t.x, t.y
        e.rocket.vx, e.rocket.vy = t.vx, t.vy
        e.rocket.angle, e.rocket.angular_vel = t.angle, t.angular_vel
        envs.append(e)
    return envs


def main():
    base_env = Environment()
    ga = GeneticAlgorithm(pop_size=100, elite_count=8, mutation_rate=0.07, mutation_std=0.14)
    best_all_time = -1e9
    start = time.time()

    for gen in range(1, TARGET_GENS + 1):
        difficulty = min(1.0, gen / 120.0)
        total_fit = np.zeros(ga.pop_size, dtype=np.float32)
        total_landed = np.zeros(ga.pop_size, dtype=np.int32)

        for _ in range(TRIALS_PER_GEN):
            envs = create_envs(base_env, ga.pop_size, difficulty)
            hover_counts = [0] * ga.pop_size
            steps = 0

            while steps < MAX_STEPS:
                any_alive = False
                for idx, (env, brain) in enumerate(zip(envs, ga.population)):
                    if env.rocket.alive:
                        any_alive = True
                        if env.rocket.vy <= 0.15:
                            hover_counts[idx] += 1
                        state = env.rocket.get_normalized_state(env.pad_x, env.pad_y, env.wind)
                        thrust, turn = brain.forward(state)
                        env.step(thrust, turn)
                if not any_alive:
                    break
                steps += 1

            for idx, e in enumerate(envs):
                total_fit[idx] += calculate_fitness(e.rocket, e.pad_x, e.pad_y, steps, hover_counts[idx])
                if e.rocket.landed:
                    total_landed[idx] += 1

        avg_scores = (total_fit / TRIALS_PER_GEN).tolist()
        landed_flags = [c >= 2 for c in total_landed]
        best_fit, avg_fit, land_rate = ga.evolve(avg_scores, landed_flags)

        if gen >= 120 and best_fit > best_all_time:
            best_all_time = best_fit
            ga.best_brain.save("best_rocket_brain.npz")
            ga.best_brain.save("best_rocket_brain_backup.npz")

        if gen % 250 == 0:
            elapsed = time.time() - start
            print(f"Gen {gen:04d} | Best: {best_fit:+.1f} | Land Rate: {land_rate:.1f}% | {elapsed:.1f}s")

    print("Done! Saved best_rocket_brain.npz and best_rocket_brain_backup.npz")


if __name__ == "__main__":
    main()