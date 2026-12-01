# rocket.py
import math
import numpy as np
import config

class Rocket:
    def __init__(self, x, y):
        self.x = float(x)
        self.y = float(y)
        self.vx = 0.0
        self.vy = 0.0
        self.angle = 0.0
        self.angular_vel = 0.0
        self.fuel = config.MAX_FUEL

        self.alive = True
        self.landed = False
        self.crashed = False

        self.thrusting = False

    def step(self, main_thrust: bool, turn: float):
        """Advances rocket physics by one frame."""
        if not self.alive:
            return

        self.thrusting = False

        # 1. Rotation control
        turn = max(-1.0, min(1.0, float(turn)))
        self.angular_vel += turn * (config.ROTATION_SPEED * 0.24)
        self.angle += self.angular_vel
        self.angular_vel *= config.ANGULAR_DAMPING
        self.angle = (self.angle + math.pi) % (2 * math.pi) - math.pi

        # 2. Gravity + Main Engine Thrust
        ax = 0.0
        ay = config.GRAVITY

        if main_thrust and self.fuel > 0:
            self.thrusting = True
            self.fuel = max(0.0, self.fuel - config.FUEL_CONSUMPTION)
            ax += math.sin(self.angle) * config.MAIN_THRUST
            ay -= math.cos(self.angle) * config.MAIN_THRUST

        # 3. Integrate velocity & position
        self.vx += ax
        self.vy += ay
        self.x += self.vx
        self.y += self.vy

    def get_normalized_state(self, pad_x, pad_y, wind=0.0):
        """Returns 8 normalized inputs including live crosswind."""
        return np.array([
            (self.x - pad_x) / config.WIDTH,       # 1. x_relative
            (self.y - pad_y) / config.HEIGHT,      # 2. y_relative
            self.vx / 8.0,                         # 3. vx
            self.vy / 8.0,                         # 4. vy
            self.angle / math.pi,                  # 5. angle
            self.angular_vel / 0.4,                # 6. angular_vel
            self.fuel / config.MAX_FUEL,           # 7. fuel
            wind / 0.04                            # 8. crosswind speed & direction
        ], dtype=np.float32)