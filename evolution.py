# evolution.py
import math
import random
import numpy as np
import config
from brain import NeuralNetwork


def calculate_fitness(rocket, pad_x, pad_y, steps_alive, hover_frames=0):
    """Strict anti-ballooning fitness + high reward for precision suicide-burn landings."""
    if not rocket.landed and not rocket.crashed:
        return -500.0 - (hover_frames * 0.5)

    dx = abs(rocket.x - pad_x) / config.WIDTH
    dy = abs(rocket.y - (pad_y - 18)) / config.HEIGHT

    x_score = max(0.0, 1.0 - dx * 1.8) * 300.0
    y_score = max(0.0, 1.0 - dy) * 140.0

    speed = math.sqrt(rocket.vx**2 + rocket.vy**2)
    speed_penalty = speed * 26.0
    angle_penalty = abs(rocket.angle) * 95.0

    hover_penalty = hover_frames * 0.65
    time_penalty = steps_alive * 0.20

    on_pad_zone = abs(rocket.x - pad_x) <= (config.PAD_WIDTH / 2.0)
    pad_zone_bonus = 160.0 if on_pad_zone else 0.0

    fitness = x_score + y_score + pad_zone_bonus - speed_penalty - angle_penalty - hover_penalty - time_penalty

    if rocket.landed:
        fuel_ratio = rocket.fuel / config.MAX_FUEL
        fitness += 800.0 + (fuel_ratio * 250.0)
    elif rocket.crashed:
        if rocket.x <= 22 or rocket.x >= config.WIDTH - 22 or rocket.y <= 2:
            fitness -= 250.0

    return fitness


class GeneticAlgorithm:
    def __init__(self, pop_size=100, elite_count=8, mutation_rate=0.07, mutation_std=0.14):
        self.pop_size = pop_size
        self.elite_count = elite_count
        self.mutation_rate = mutation_rate
        self.mutation_std = mutation_std

        self.generation = 1
        self.population = [NeuralNetwork() for _ in range(pop_size)]
        self.best_brain = self.population[0].clone()

        self.best_fitness_history = []
        self.avg_fitness_history = []
        self.success_rate_history = []

    def _crossover(self, parent_a: NeuralNetwork, parent_b: NeuralNetwork) -> NeuralNetwork:
        child = NeuralNetwork()
        for attr in ("W1", "b1", "W2", "b2"):
            wa = getattr(parent_a, attr)
            wb = getattr(parent_b, attr)
            mask = np.random.rand(*wa.shape) < 0.5
            setattr(child, attr, np.where(mask, wa, wb).astype(np.float32))
        return child

    def _mutate(self, net: NeuralNetwork):
        for attr in ("W1", "b1", "W2", "b2"):
            param = getattr(net, attr)
            mask = np.random.rand(*param.shape) < self.mutation_rate
            noise = np.random.randn(*param.shape).astype(np.float32) * self.mutation_std
            param += mask * noise

    def _tournament_select(self, ranked_pop, k=5):
        contenders = random.sample(ranked_pop, k)
        contenders.sort(key=lambda item: item[1], reverse=True)
        return contenders[0][0]

    def evolve(self, fitness_scores, landed_flags):
        ranked = sorted(
            zip(self.population, fitness_scores),
            key=lambda item: item[1],
            reverse=True
        )

        best_fit = ranked[0][1]
        avg_fit = float(np.mean(fitness_scores))
        success_rate = (sum(landed_flags) / self.pop_size) * 100.0

        self.best_fitness_history.append(best_fit)
        self.avg_fitness_history.append(avg_fit)
        self.success_rate_history.append(success_rate)
        self.best_brain = ranked[0][0].clone()

        next_population = []
        for i in range(self.elite_count):
            next_population.append(ranked[i][0].clone())

        while len(next_population) < self.pop_size:
            parent_a = self._tournament_select(ranked)
            parent_b = self._tournament_select(ranked)
            child = self._crossover(parent_a, parent_b)
            self._mutate(child)
            next_population.append(child)

        self.population = next_population
        self.generation += 1
        return best_fit, avg_fit, success_rate