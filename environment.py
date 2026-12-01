# environment.py
import random
import config
from rocket import Rocket

class Environment:
    def __init__(self):
        self.pad_x = config.WIDTH / 2.0
        self.pad_y = config.GROUND_Y
        self.wind = 0.0
        self.rocket = self.spawn_rocket()

    def spawn_rocket(self, difficulty=1.0):
        spread_x = 60.0 + 270.0 * difficulty
        x = self.pad_x + random.uniform(-spread_x, spread_x)
        x = max(70.0, min(config.WIDTH - 70.0, x))
        y = random.uniform(45.0, 110.0)

        r = Rocket(x=x, y=y)
        r.vx = random.uniform(-2.2, 2.2) * difficulty
        r.vy = random.uniform(-0.3, 1.2) * difficulty
        r.angle = random.uniform(-0.50, 0.50) * difficulty
        r.angular_vel = random.uniform(-0.08, 0.08) * difficulty
        return r

    def spawn_custom(self, x, y, angle=0.0, wind=0.0):
        self.pad_x = config.WIDTH / 2.0
        self.wind = wind
        r = Rocket(
            x=max(40.0, min(config.WIDTH - 40.0, x)),
            y=max(35.0, min(self.pad_y - 30.0, y))
        )
        r.angle = angle
        r.vx = 0.0
        r.vy = 0.0
        r.angular_vel = 0.0
        self.rocket = r
        return r

    def reset(self, difficulty=1.0):
        self.pad_x = config.WIDTH / 2.0
        self.wind = random.uniform(-0.016, 0.016) * difficulty
        self.rocket = self.spawn_rocket(difficulty)

    def step(self, main_thrust: bool, turn: float):
        r = self.rocket
        if not r.alive:
            return

        r.step(main_thrust, turn)
        r.vx += self.wind

        if r.x < 18 or r.x > config.WIDTH - 18 or r.y < 8:
            r.alive = False
            r.crashed = True
            return

        rocket_bottom = r.y + 18
        if rocket_bottom >= self.pad_y:
            r.y = self.pad_y - 18
            r.alive = False

            on_pad = abs(r.x - self.pad_x) <= (config.PAD_WIDTH / 2.0 - 6)
            safe_vy = abs(r.vy) <= config.MAX_LANDING_VY
            safe_vx = abs(r.vx) <= config.MAX_LANDING_VX
            safe_angle = abs(r.angle) <= config.MAX_LANDING_ANGLE

            if on_pad and safe_vy and safe_vx and safe_angle:
                r.landed = True
            else:
                r.crashed = True