# main.py
import os
import math
import random
import numpy as np
import pygame
from PIL import Image
import config
from environment import Environment
from evolution import GeneticAlgorithm, calculate_fitness

SIM_WIDTH = config.WIDTH                # 760px map viewport
PANEL_WIDTH = 280                       # 280px compact right dashboard
WINDOW_WIDTH = SIM_WIDTH + PANEL_WIDTH  # 1040px total width
WINDOW_HEIGHT = config.HEIGHT           # 580px total height
MAX_STEPS_PER_GEN = 480


class PixelParticle:
    """Crisp pixel exhaust spark fading to smoke."""
    def __init__(self, x, y, vx, vy):
        self.x = x
        self.y = y
        self.vx = vx
        self.vy = vy
        self.life = 1.0

    def update(self):
        self.x += self.vx
        self.y += self.vy
        self.life -= 0.055

    def draw(self, surface):
        if self.life <= 0:
            return
        if self.life > 0.65:
            color = (255, 235, 85)
        elif self.life > 0.35:
            color = (255, 130, 40)
        else:
            color = (220, 230, 240)
        size = 5 if self.life > 0.5 else 3
        pygame.draw.rect(surface, color, (int(self.x - size // 2), int(self.y - size // 2), size, size))


def load_pixel_assets():
    """Loads & keys out pixel_rocket.jpg (cropping static flame & lilac bg) and pixel_clouds.avif."""
    rocket_champ = None
    rocket_ghost = None
    cloud_sprites = []

    rocket_path = os.path.join("assets", "pixel_rocket.jpg")
    if os.path.exists(rocket_path):
        img = Image.open(rocket_path).convert("RGBA")
        w, h = img.size
        img = img.crop((int(w * 0.28), int(h * 0.12), int(w * 0.72), int(h * 0.56)))
        arr = np.array(img)
        r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
        lilac_mask = (b.astype(int) - g.astype(int) > 30) & (r > 125)
        arr[lilac_mask, 3] = 0

        non_empty = np.where(arr[:, :, 3] > 0)
        if len(non_empty[0]) > 0:
            y0, y1 = non_empty[0].min(), non_empty[0].max() + 1
            x0, x1 = non_empty[1].min(), non_empty[1].max() + 1
            arr = arr[y0:y1, x0:x1]

        keyed_img = Image.fromarray(arr, "RGBA").resize((26, 36), Image.Resampling.NEAREST)
        rocket_champ = pygame.image.fromstring(keyed_img.tobytes(), keyed_img.size, "RGBA").convert_alpha()

        ghost_arr = np.array(keyed_img)
        ghost_arr[:, :, 3] = (ghost_arr[:, :, 3] * 0.32).astype(np.uint8)
        rocket_ghost = pygame.image.fromstring(ghost_arr.tobytes(), keyed_img.size, "RGBA").convert_alpha()

    clouds_path = os.path.join("assets", "pixel_clouds.avif")
    if os.path.exists(clouds_path):
        c_img = Image.open(clouds_path).convert("RGBA")
        cw, ch = c_img.size
        c_arr = np.array(c_img)
        r, g, b = c_arr[:, :, 0], c_arr[:, :, 1], c_arr[:, :, 2]
        sky_mask = (r < 145) & (b > 180)
        c_arr[sky_mask, 3] = 0
        clean_clouds = Image.fromarray(c_arr, "RGBA")

        crop_boxes = [
            (0.03, 0.05, 0.22, 0.20),
            (0.25, 0.15, 0.43, 0.30),
            (0.47, 0.24, 0.87, 0.42),
            (0.04, 0.28, 0.27, 0.47),
        ]
        for bx0, by0, bx1, by1 in crop_boxes:
            sub = clean_clouds.crop((int(cw * bx0), int(ch * by0), int(cw * bx1), int(ch * by1)))
            sw, sh = sub.size
            sub = sub.resize((int(sw * 0.65), int(sh * 0.65)), Image.Resampling.NEAREST)
            surf = pygame.image.fromstring(sub.tobytes(), sub.size, "RGBA").convert_alpha()
            cloud_sprites.append(surf)

    return rocket_champ, rocket_ghost, cloud_sprites


def init_pixel_world(cloud_sprites):
    clouds = []
    for _ in range(5):
        x = random.uniform(20, SIM_WIDTH - 80)
        y = random.uniform(25, 210)
        spd = random.uniform(0.08, 0.20)
        spr = random.choice(cloud_sprites) if cloud_sprites else None
        clouds.append([x, y, spd, spr])

    birds = [
        [180.0, 165.0, 0.38, 0.0],
        [560.0, 215.0, -0.32, 1.5],
    ]
    return clouds, birds


def draw_pixel_environment(surface, env, clouds, birds, tick):
    surface.fill((34, 177, 236))
    pygame.draw.rect(surface, (62, 194, 244), (0, env.pad_y - 140, SIM_WIDTH, 100))

    for b in birds:
        b[0] += b[2]
        b[3] += 0.14
        if b[0] > SIM_WIDTH + 20:
            b[0] = -20
        elif b[0] < -20:
            b[0] = SIM_WIDTH + 20
        bx, by = int(b[0]), int(b[1] + math.sin(b[3]) * 2.5)
        wing_y = -2 if math.sin(b[3] * 1.6) > 0 else 2
        pygame.draw.rect(surface, (255, 255, 255), (bx - 5, by + wing_y, 4, 2))
        pygame.draw.rect(surface, (80, 90, 105), (bx - 1, by, 2, 2))
        pygame.draw.rect(surface, (255, 255, 255), (bx + 1, by + wing_y, 4, 2))

    for c in clouds:
        c[0] += c[2] + (env.wind * 24.0)
        w_spr = c[3].get_width() if c[3] else 70
        if c[0] > SIM_WIDTH + 15:
            c[0] = -w_spr
        elif c[0] < -w_spr - 15:
            c[0] = SIM_WIDTH + 10

        if c[3] is not None:
            surface.blit(c[3], (int(c[0]), int(c[1])))
        else:
            cx, cy = int(c[0]), int(c[1])
            pygame.draw.rect(surface, (235, 248, 255), (cx, cy, 60, 16))
            pygame.draw.rect(surface, (255, 255, 255), (cx + 10, cy - 8, 38, 12))

    ocean_y = env.pad_y - 40
    for bank_x in range(-30, SIM_WIDTH + 60, 210):
        pygame.draw.circle(surface, (226, 245, 255), (bank_x + 30, int(ocean_y + 4)), 32)
        pygame.draw.circle(surface, (226, 245, 255), (bank_x + 65, int(ocean_y + 9)), 24)
        pygame.draw.circle(surface, (226, 245, 255), (bank_x + 95, int(ocean_y + 12)), 18)

    pygame.draw.rect(surface, (46, 146, 198), (0, ocean_y, SIM_WIDTH, 20))
    pygame.draw.rect(surface, (33, 122, 174), (0, ocean_y, SIM_WIDTH, 3))
    for wx in range(14, SIM_WIDTH - 14, 38):
        shimmer = int(math.sin(tick * 0.08 + wx * 0.1) * 5)
        pygame.draw.rect(surface, (165, 225, 248), (wx + shimmer, ocean_y + 7, 8, 2))
        pygame.draw.rect(surface, (235, 250, 255), (wx + shimmer + 2, ocean_y + 7, 3, 2))

    grass_y = env.pad_y - 20
    pygame.draw.rect(surface, (0, 168, 68), (0, grass_y, SIM_WIDTH, 22))
    pygame.draw.rect(surface, (38, 198, 92), (0, grass_y, SIM_WIDTH, 3))
    for gx in range(12, SIM_WIDTH - 12, 44):
        pygame.draw.rect(surface, (0, 122, 48), (gx, grass_y + 5, 6, 3))
        pygame.draw.rect(surface, (0, 122, 48), (gx + 18, grass_y + 11, 8, 3))

    dirt_y = env.pad_y + 2
    pygame.draw.rect(surface, (154, 106, 66), (0, dirt_y, SIM_WIDTH, WINDOW_HEIGHT - dirt_y))
    pygame.draw.rect(surface, (124, 82, 48), (0, dirt_y, SIM_WIDTH, 4))
    for dx in range(10, SIM_WIDTH - 10, 30):
        pygame.draw.rect(surface, (130, 86, 52), (dx, dirt_y + 9, 5, 5))
        pygame.draw.rect(surface, (172, 122, 80), (dx + 14, dirt_y + 19, 5, 5))

    pad_left = int(env.pad_x - config.PAD_WIDTH / 2.0)
    pad_w = int(config.PAD_WIDTH)
    pad_top = int(env.pad_y - 5)
    pygame.draw.rect(surface, (62, 68, 78), (pad_left, pad_top, pad_w, 8))
    pygame.draw.rect(surface, (245, 200, 45), (pad_left, pad_top, pad_w, 8), 2)
    for sx in range(pad_left + 6, pad_left + pad_w - 8, 14):
        pygame.draw.rect(surface, (245, 200, 45), (sx, pad_top + 2, 7, 4))

    for fx in (pad_left, pad_left + pad_w - 2):
        pygame.draw.rect(surface, (45, 50, 58), (fx, pad_top - 24, 2, 24))
        beacon_col = (240, 65, 55) if (tick // 15) % 2 == 0 else (255, 215, 65)
        pygame.draw.rect(surface, beacon_col, (fx - 2, pad_top - 28, 6, 5))


def draw_rocket_sprite(surface, rocket, champ_spr, ghost_spr, is_champion=False):
    if not is_champion and rocket.crashed:
        return

    deg = -math.degrees(rocket.angle)
    spr = champ_spr if is_champion else ghost_spr

    if spr is not None:
        rotated = pygame.transform.rotate(spr, deg)
        rect = rotated.get_rect(center=(int(rocket.x), int(rocket.y)))
        surface.blit(rotated, rect.topleft)
        if is_champion and (rocket.landed or rocket.crashed):
            ring_col = (40, 220, 100) if rocket.landed else (235, 55, 55)
            pygame.draw.rect(surface, ring_col, rect.inflate(4, 4), 2)
    else:
        w, h = 22, 32
        temp = pygame.Surface((w, h), pygame.SRCALPHA)
        alpha = 255 if is_champion else 80
        pygame.draw.rect(temp, (245, 245, 248, alpha), (6, 6, 10, 18))
        pygame.draw.rect(temp, (220, 45, 45, alpha), (8, 2, 6, 4))
        pygame.draw.rect(temp, (220, 45, 45, alpha), (2, 16, 4, 9))
        pygame.draw.rect(temp, (220, 45, 45, alpha), (16, 16, 4, 9))
        rotated = pygame.transform.rotate(temp, deg)
        rect = rotated.get_rect(center=(int(rocket.x), int(rocket.y)))
        surface.blit(rotated, rect.topleft)


def draw_wind_and_distance_overlays(surface, rocket, pad_x, pad_y, wind, font_sm):
    cx, cy = rocket.x, rocket.y
    target_y = pad_y - 18
    dx = pad_x - cx
    dy = target_y - cy
    dist = math.hypot(dx, dy)

    if dist > 6:
        dash_len = 7
        steps = int(dist // dash_len)
        for i in range(0, steps, 2):
            t1 = i / steps
            t2 = min(1.0, (i + 1) / steps)
            p1 = (cx + dx * t1, cy + dy * t1)
            p2 = (cx + dx * t2, cy + dy * t2)
            pygame.draw.line(surface, (20, 75, 130), p1, p2, 1)

        mid_x = int(cx + dx * 0.5) + 6
        mid_y = int(cy + dy * 0.5) - 8
        dist_lbl = font_sm.render(f"{dist:.0f}m", True, (15, 55, 100))
        surface.blit(dist_lbl, (mid_x, mid_y))

    arrow_y = max(20, int(cy - 32))
    arrow_cx = int(cx)
    wind_kmh = wind * 1000.0
    arrow_color = (15, 65, 135)

    if abs(wind) < 0.001:
        w_text = font_sm.render("WIND 0.0", True, arrow_color)
        surface.blit(w_text, (arrow_cx - w_text.get_width() // 2, arrow_y - 15))
    else:
        direction = 1 if wind > 0 else -1
        shaft_half = int(min(36, max(14, abs(wind) * 1100)))
        start_x = arrow_cx - direction * shaft_half
        end_x = arrow_cx + direction * shaft_half
        pygame.draw.line(surface, arrow_color, (start_x, arrow_y), (end_x, arrow_y), 2)
        head = [
            (end_x, arrow_y),
            (end_x - direction * 6, arrow_y - 4),
            (end_x - direction * 6, arrow_y + 4),
        ]
        pygame.draw.polygon(surface, arrow_color, head)
        w_text = font_sm.render(f"WIND {abs(wind_kmh):.1f}", True, arrow_color)
        surface.blit(w_text, (arrow_cx - w_text.get_width() // 2, arrow_y - 16))


def draw_fitness_graph(surface, rect, best_hist, avg_hist, font_sm):
    pygame.draw.rect(surface, (22, 25, 34), rect, border_radius=5)
    pygame.draw.rect(surface, (55, 62, 80), rect, 1, border_radius=5)

    title = font_sm.render("FITNESS (Best vs Avg)", True, (170, 180, 200))
    surface.blit(title, (rect.x + 8, rect.y + 6))

    if len(best_hist) < 2:
        hint = font_sm.render("Waiting for Gen 2...", True, (110, 118, 135))
        surface.blit(hint, (rect.x + 8, rect.y + rect.height // 2))
        return

    plot_x = rect.x + 10
    plot_y = rect.y + 24
    plot_w = rect.width - 20
    plot_h = rect.height - 32

    all_vals = best_hist + avg_hist
    min_v = min(all_vals)
    max_v = max(all_vals)
    span = max(1.0, max_v - min_v)

    def to_points(series):
        pts = []
        n = len(series)
        for i, val in enumerate(series):
            px = plot_x + (i / (n - 1)) * plot_w
            py = plot_y + plot_h - ((val - min_v) / span) * plot_h
            pts.append((px, py))
        return pts

    if min_v < 0 < max_v:
        zero_y = plot_y + plot_h - ((0 - min_v) / span) * plot_h
        pygame.draw.line(surface, (60, 65, 78), (plot_x, zero_y), (plot_x + plot_w, zero_y), 1)

    pygame.draw.lines(surface, (90, 165, 245), False, to_points(avg_hist), 2)
    pygame.draw.lines(surface, (80, 225, 145), False, to_points(best_hist), 2)


def draw_dashboard(surface, ga, champ_env, alive_count, speed_mult, paused, testing_mode, champion_only, train_lock_gens, train_custom_wind, last_stats, status_msg, fonts):
    font_title, font_md, font_sm = fonts
    panel_rect = pygame.Rect(SIM_WIDTH, 0, PANEL_WIDTH, WINDOW_HEIGHT)
    pygame.draw.rect(surface, (15, 18, 25), panel_rect)
    pygame.draw.line(surface, (50, 56, 72), (SIM_WIDTH, 0), (SIM_WIDTH, WINDOW_HEIGHT), 2)

    x0 = SIM_WIDTH + 14
    right_x = SIM_WIDTH + PANEL_WIDTH - 14
    y = 12

    header = "SANDBOX // TESTING" if testing_mode else "PIXEL LANDER // AI"
    header_col = (255, 210, 75) if testing_mode else (240, 245, 255)
    surface.blit(font_title.render(header, True, header_col), (x0, y))
    y += 26

    btn_rect = pygame.Rect(x0, y, PANEL_WIDTH - 28, 26)
    btn_col = (225, 155, 35) if testing_mode else (45, 145, 225)
    pygame.draw.rect(surface, btn_col, btn_rect, border_radius=4)
    btn_txt = "TESTING MODE [T -> Train]" if testing_mode else "TRAINING MODE [T -> Test]"
    txt_s = font_sm.render(btn_txt, True, (15, 18, 25) if testing_mode else (245, 250, 255))
    surface.blit(txt_s, (btn_rect.centerx - txt_s.get_width() // 2, btn_rect.centery - txt_s.get_height() // 2))
    y += 34

    rk = champ_env.rocket
    dist_to_pad = math.hypot(champ_env.pad_x - rk.x, (champ_env.pad_y - 18) - rk.y)
    wind_dir = "->" if champ_env.wind > 0.001 else ("<-" if champ_env.wind < -0.001 else "--")
    wind_lock_tag = " [L]" if (not testing_mode and train_custom_wind is not None) else ""
    wind_str = f"{abs(champ_env.wind * 1000):.1f} {wind_dir}{wind_lock_tag}"

    best_fit, avg_fit, success_rate = last_stats
    drill_status = f"Drill ({train_lock_gens}g)" if (not testing_mode and train_lock_gens > 0) else ("TEST" if testing_mode else f"{speed_mult}x | {'1' if champion_only else 'Top12'}")

    metrics = [
        ("Generation:", f"{ga.generation:03d}"),
        ("Alive:", "1 (Best)" if testing_mode else f"{alive_count}/{ga.pop_size}"),
        ("Dist to Pad:", f"{dist_to_pad:.0f} m"),
        ("Fuel Left:", f"{rk.fuel:.0f}/{config.MAX_FUEL:.0f}"),
        ("Tilt Angle:", f"{math.degrees(rk.angle):+.1f}°"),
        ("Wind:", wind_str),
        ("Best Fit:", f"{best_fit:+.1f}"),
        ("Land Rate:", f"{success_rate:.1f}%"),
        ("Mode / View:", drill_status),
    ]

    for label, val in metrics:
        lbl_s = font_md.render(label, True, (150, 160, 180))
        val_s = font_md.render(val, True, (235, 240, 250))
        surface.blit(lbl_s, (x0, y))
        surface.blit(val_s, (right_x - val_s.get_width(), y))
        y += 20

    y += 6
    graph_rect = pygame.Rect(x0, y, PANEL_WIDTH - 28, 112)
    draw_fitness_graph(surface, graph_rect, ga.best_fitness_history, ga.avg_fitness_history, font_sm)
    y += 120

    if testing_mode:
        surface.blit(font_md.render("SANDBOX CONTROLS", True, (255, 210, 75)), (x0, y))
        y += 19
        controls = [
            "[CLICK+DRAG] Spawn & Set Tilt",
            "[LEFT/RIGHT] Adjust Wind Live",
            "[SPACE]      Pause / Freeze",
            "[T]          Back to Training",
            "[K / L]      Save / Load Brain",
        ]
    else:
        surface.blit(font_md.render("TRAINING CONTROLS", True, (200, 210, 230)), (x0, y))
        y += 19
        controls = [
            "[CLICK+DRAG] Drill Custom Drop (5g)",
            "[LEFT/RIGHT] Lock Wind | [C] Clear",
            "[T]          Testing Sandbox",
            "[1/2/3]      1x/5x/20x | [SPACE] Pause",
            "[S / G]      Skip +10 / +50 Gens",
            "[V] Solo/Top12 | [K/L/R] Save/Load/Rst",
        ]

    for line in controls:
        surface.blit(font_sm.render(line, True, (145, 155, 175)), (x0, y))
        y += 17

    if status_msg:
        y += 2
        surface.blit(font_sm.render(status_msg, True, (80, 225, 145)), (x0, y))

    return btn_rect


def create_generation_envs(base_env, pop_size, difficulty=1.0, custom_spawn=None, custom_wind=None):
    base_env.reset(difficulty=difficulty)
    if custom_wind is not None:
        base_env.wind = custom_wind

    if custom_spawn is not None:
        cx, cy, c_angle = custom_spawn
        base_env.spawn_custom(cx, cy, angle=c_angle, wind=base_env.wind)

    template_r = base_env.rocket
    envs = []
    for _ in range(pop_size):
        e = Environment()
        e.pad_x = base_env.pad_x
        e.pad_y = base_env.pad_y
        e.wind = base_env.wind
        e.rocket = e.spawn_rocket(difficulty=difficulty)
        e.rocket.x = template_r.x
        e.rocket.y = template_r.y
        e.rocket.vx = template_r.vx
        e.rocket.vy = template_r.vy
        e.rocket.angle = template_r.angle
        e.rocket.angular_vel = template_r.angular_vel
        envs.append(e)
    return envs


def run_headless_generations(ga, base_env, count, custom_spawn=None, custom_wind=None):
    last_stats = (0.0, 0.0, 0.0)
    trials_per_gen = 3

    for _ in range(count):
        difficulty = min(1.0, ga.generation / 120.0)
        total_fitness = np.zeros(ga.pop_size, dtype=np.float32)
        total_landed = np.zeros(ga.pop_size, dtype=np.int32)

        for _ in range(trials_per_gen):
            envs = create_generation_envs(
                base_env, ga.pop_size, difficulty=difficulty,
                custom_spawn=custom_spawn, custom_wind=custom_wind
            )
            hover_counts = [0] * ga.pop_size
            steps = 0
            while steps < MAX_STEPS_PER_GEN:
                any_alive = False
                for idx, (env, brain) in enumerate(zip(envs, ga.population)):
                    if env.rocket.alive:
                        any_alive = True
                        if env.rocket.vy <= 0.15:
                            hover_counts[idx] += 1
                        state = env.rocket.get_normalized_state(env.pad_x, env.pad_y, env.wind)
                        t, turn = brain.forward(state)
                        env.step(t, turn)
                if not any_alive:
                    break
                steps += 1

            for idx, e in enumerate(envs):
                total_fitness[idx] += calculate_fitness(e.rocket, e.pad_x, e.pad_y, steps, hover_counts[idx])
                if e.rocket.landed:
                    total_landed[idx] += 1

        avg_scores = (total_fitness / trials_per_gen).tolist()
        landed_flags = [c >= 2 for c in total_landed]
        last_stats = ga.evolve(avg_scores, landed_flags)

    return last_stats


def main():
    pygame.init()
    screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
    pygame.display.set_caption("PIXEL LANDER AI — Interactive Curriculum & Sandbox")
    clock = pygame.time.Clock()

    fonts = (
        pygame.font.SysFont("consolas", 17, bold=True),
        pygame.font.SysFont("consolas", 14),
        pygame.font.SysFont("consolas", 12),
    )

    champ_spr, ghost_spr, cloud_sprites = load_pixel_assets()
    base_env = Environment()
    clouds, birds = init_pixel_world(cloud_sprites)
    ga = GeneticAlgorithm(pop_size=100, elite_count=8, mutation_rate=0.07, mutation_std=0.14)

    train_lock_gens = 0
    train_custom_spawn = None
    train_custom_wind = None

    difficulty = min(1.0, ga.generation / 120.0)
    envs = create_generation_envs(base_env, ga.pop_size, difficulty=difficulty)
    hover_counts = [0] * ga.pop_size
    steps_in_gen = 0
    particles = []
    last_stats = (0.0, 0.0, 0.0)
    status_msg = ""
    tick = 0

    speed_mult = 1
    paused = False
    champion_only = False
    testing_mode = False
    test_env = Environment()
    test_wind = 0.0
    drag_start = None
    drag_current = None
    mode_btn_rect = pygame.Rect(SIM_WIDTH + 14, 38, PANEL_WIDTH - 28, 26)

    def enter_testing_mode():
        nonlocal testing_mode, speed_mult, paused, drag_start, drag_current
        testing_mode = True
        speed_mult = 1
        paused = False
        drag_start = None
        drag_current = None
        particles.clear()
        test_env.spawn_custom(SIM_WIDTH * 0.25, 100.0, angle=0.30, wind=test_wind)

    running = True
    while running:
        tick += 1
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                mx, my = event.pos
                if mode_btn_rect.collidepoint(mx, my):
                    if testing_mode:
                        testing_mode = False
                        envs = create_generation_envs(
                            base_env, ga.pop_size, difficulty=min(1.0, ga.generation / 120.0),
                            custom_spawn=train_custom_spawn, custom_wind=train_custom_wind
                        )
                        hover_counts = [0] * ga.pop_size
                        steps_in_gen = 0
                        particles.clear()
                    else:
                        enter_testing_mode()
                elif mx < SIM_WIDTH and my < base_env.pad_y - 25:
                    drag_start = (mx, my)
                    drag_current = (mx, my)

            elif event.type == pygame.MOUSEMOTION and drag_start is not None:
                drag_current = event.pos

            elif event.type == pygame.MOUSEBUTTONUP and event.button == 1 and drag_start is not None:
                sx, sy = drag_start
                ex, ey = event.pos
                custom_angle = max(-1.3, min(1.3, (ex - sx) / 90.0))
                if testing_mode:
                    test_env.spawn_custom(sx, sy, angle=custom_angle, wind=test_wind)
                    status_msg = f"Test Drop ({sx},{sy}) | {math.degrees(custom_angle):+.0f}°"
                else:
                    train_custom_spawn = (sx, sy, custom_angle)
                    train_lock_gens = 5
                    envs = create_generation_envs(
                        base_env, ga.pop_size, difficulty=min(1.0, ga.generation / 120.0),
                        custom_spawn=train_custom_spawn, custom_wind=train_custom_wind
                    )
                    hover_counts = [0] * ga.pop_size
                    steps_in_gen = 0
                    status_msg = f"Drill 5g: ({sx},{sy}) {math.degrees(custom_angle):+.0f}°"
                particles.clear()
                drag_start = None
                drag_current = None

            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_t:
                    if testing_mode:
                        testing_mode = False
                        envs = create_generation_envs(
                            base_env, ga.pop_size, difficulty=min(1.0, ga.generation / 120.0),
                            custom_spawn=train_custom_spawn, custom_wind=train_custom_wind
                        )
                        hover_counts = [0] * ga.pop_size
                        steps_in_gen = 0
                        particles.clear()
                    else:
                        enter_testing_mode()
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_v and not testing_mode:
                    champion_only = not champion_only
                elif event.key == pygame.K_LEFT:
                    if testing_mode:
                        test_wind = max(-0.035, test_wind - 0.005)
                        test_env.wind = test_wind
                    else:
                        base_w = train_custom_wind if train_custom_wind is not None else envs[0].wind
                        train_custom_wind = max(-0.035, base_w - 0.005)
                        for e in envs:
                            e.wind = train_custom_wind
                        status_msg = f"Wind locked: {train_custom_wind * 1000:+.1f}"
                elif event.key == pygame.K_RIGHT:
                    if testing_mode:
                        test_wind = min(0.035, test_wind + 0.005)
                        test_env.wind = test_wind
                    else:
                        base_w = train_custom_wind if train_custom_wind is not None else envs[0].wind
                        train_custom_wind = min(0.035, base_w + 0.005)
                        for e in envs:
                            e.wind = train_custom_wind
                        status_msg = f"Wind locked: {train_custom_wind * 1000:+.1f}"
                elif event.key == pygame.K_c and not testing_mode:
                    train_custom_spawn = None
                    train_custom_wind = None
                    train_lock_gens = 0
                    status_msg = "Cleared custom drill & wind lock"
                elif event.key == pygame.K_1 and not testing_mode:
                    speed_mult = 1
                elif event.key == pygame.K_2 and not testing_mode:
                    speed_mult = 5
                elif event.key == pygame.K_3 and not testing_mode:
                    speed_mult = 20
                elif event.key == pygame.K_s and not testing_mode:
                    last_stats = run_headless_generations(
                        ga, base_env, 10, custom_spawn=train_custom_spawn, custom_wind=train_custom_wind
                    )
                    if train_lock_gens > 0:
                        train_lock_gens = max(0, train_lock_gens - 10)
                        if train_lock_gens == 0:
                            train_custom_spawn = None
                    envs = create_generation_envs(
                        base_env, ga.pop_size, difficulty=min(1.0, ga.generation / 120.0),
                        custom_spawn=train_custom_spawn, custom_wind=train_custom_wind
                    )
                    hover_counts = [0] * ga.pop_size
                    steps_in_gen = 0
                    particles.clear()
                    speed_mult = 1
                elif event.key == pygame.K_g and not testing_mode:
                    last_stats = run_headless_generations(
                        ga, base_env, 50, custom_spawn=train_custom_spawn, custom_wind=train_custom_wind
                    )
                    if train_lock_gens > 0:
                        train_lock_gens = max(0, train_lock_gens - 50)
                        if train_lock_gens == 0:
                            train_custom_spawn = None
                    envs = create_generation_envs(
                        base_env, ga.pop_size, difficulty=min(1.0, ga.generation / 120.0),
                        custom_spawn=train_custom_spawn, custom_wind=train_custom_wind
                    )
                    hover_counts = [0] * ga.pop_size
                    steps_in_gen = 0
                    particles.clear()
                    speed_mult = 1
                elif event.key == pygame.K_k:
                    ga.best_brain.save("best_rocket_brain.npz")
                    status_msg = f"Saved Gen {ga.generation} brain"
                elif event.key == pygame.K_l:
                    try:
                        ga.best_brain.load("best_rocket_brain.npz")
                        ga.population = [ga.best_brain.clone()]
                        for _ in range(ga.pop_size - 1):
                            child = ga.best_brain.clone()
                            ga._mutate(child)
                            ga.population.append(child)
                        status_msg = "Loaded best_rocket_brain.npz!"
                    except FileNotFoundError:
                        status_msg = "No saved file yet (press K)"
                elif event.key == pygame.K_r and not testing_mode:
                    train_custom_spawn = None
                    train_custom_wind = None
                    train_lock_gens = 0
                    ga = GeneticAlgorithm(pop_size=100, elite_count=8, mutation_rate=0.07, mutation_std=0.14)
                    envs = create_generation_envs(base_env, ga.pop_size, difficulty=min(1.0, ga.generation / 120.0))
                    hover_counts = [0] * ga.pop_size
                    steps_in_gen = 0
                    particles.clear()
                    last_stats = (0.0, 0.0, 0.0)
                    status_msg = "Evolution reset"

        # --- SIMULATION STEP ---
        if not paused:
            if testing_mode:
                if test_env.rocket.alive and drag_start is None:
                    state = test_env.rocket.get_normalized_state(test_env.pad_x, test_env.pad_y, test_env.wind)
                    t, turn = ga.best_brain.forward(state)
                    test_env.step(t, turn)

                    if test_env.rocket.thrusting and test_env.rocket.alive:
                        rk = test_env.rocket
                        nx = rk.x - math.sin(rk.angle) * 16
                        ny = rk.y + math.cos(rk.angle) * 16
                        spread = random.uniform(-0.25, 0.25)
                        spd = random.uniform(2.4, 4.0)
                        particles.append(PixelParticle(
                            nx, ny,
                            rk.vx - math.sin(rk.angle + spread) * spd,
                            rk.vy + math.cos(rk.angle + spread) * spd
                        ))
            else:
                if drag_start is None:
                    for _ in range(speed_mult):
                        any_alive = False
                        for idx, (env, brain) in enumerate(zip(envs, ga.population)):
                            if env.rocket.alive:
                                any_alive = True
                                if env.rocket.vy <= 0.15:
                                    hover_counts[idx] += 1
                                state = env.rocket.get_normalized_state(env.pad_x, env.pad_y, env.wind)
                                t, turn = brain.forward(state)
                                env.step(t, turn)

                                if idx == 0 and env.rocket.thrusting and env.rocket.alive:
                                    rk = env.rocket
                                    nx = rk.x - math.sin(rk.angle) * 16
                                    ny = rk.y + math.cos(rk.angle) * 16
                                    spread = random.uniform(-0.25, 0.25)
                                    spd = random.uniform(2.4, 4.0)
                                    particles.append(PixelParticle(
                                        nx, ny,
                                        rk.vx - math.sin(rk.angle + spread) * spd,
                                        rk.vy + math.cos(rk.angle + spread) * spd
                                    ))

                        steps_in_gen += 1

                        if not any_alive or steps_in_gen >= MAX_STEPS_PER_GEN:
                            fitness_scores = [
                                calculate_fitness(e.rocket, e.pad_x, e.pad_y, steps_in_gen, hover_counts[idx])
                                for idx, e in enumerate(envs)
                            ]
                            landed_flags = [e.rocket.landed for e in envs]
                            last_stats = ga.evolve(fitness_scores, landed_flags)

                            if train_lock_gens > 0:
                                train_lock_gens -= 1
                                if train_lock_gens == 0:
                                    train_custom_spawn = None

                            difficulty = min(1.0, ga.generation / 120.0)
                            envs = create_generation_envs(
                                base_env, ga.pop_size, difficulty=difficulty,
                                custom_spawn=train_custom_spawn, custom_wind=train_custom_wind
                            )
                            hover_counts = [0] * ga.pop_size
                            steps_in_gen = 0
                            particles.clear()
                            break

        for p in particles:
            p.update()
        particles = [p for p in particles if p.life > 0]

        # --- RENDER ---
        active_env = test_env if testing_mode else envs[0]
        draw_pixel_environment(screen, active_env, clouds, birds, tick)

        for p in particles:
            p.draw(screen)

        if not testing_mode and not champion_only:
            for env in envs[1:13]:
                draw_rocket_sprite(screen, env.rocket, champ_spr, ghost_spr, is_champion=False)

        draw_wind_and_distance_overlays(
            screen, active_env.rocket, active_env.pad_x, active_env.pad_y, active_env.wind, fonts[2]
        )
        draw_rocket_sprite(screen, active_env.rocket, champ_spr, ghost_spr, is_champion=True)

        # Aiming preview works in BOTH Training and Testing modes while dragging
        if drag_start is not None and drag_current is not None:
            sx, sy = drag_start
            ex, ey = drag_current
            preview_angle = max(-1.3, min(1.3, (ex - sx) / 90.0))
            tip_x = sx + math.sin(preview_angle) * 38
            tip_y = sy - math.cos(preview_angle) * 38
            pygame.draw.line(screen, (255, 225, 65), (sx, sy), (int(tip_x), int(tip_y)), 2)
            pygame.draw.circle(screen, (255, 225, 65), (sx, sy), 4)
            tag = "TEST TILT" if testing_mode else "DRILL TILT (5g)"
            ang_lbl = fonts[2].render(f"{tag}: {math.degrees(preview_angle):+.0f}°", True, (20, 45, 80))
            screen.blit(ang_lbl, (sx + 8, sy - 8))

        alive_count = 1 if (testing_mode and test_env.rocket.alive) else sum(1 for e in envs if e.rocket.alive)
        mode_btn_rect = draw_dashboard(
            screen, ga, active_env, alive_count, speed_mult, paused, testing_mode, champion_only,
            train_lock_gens, train_custom_wind, last_stats, status_msg, fonts
        )

        pygame.display.flip()
        clock.tick(config.FPS)

    pygame.quit()


if __name__ == "__main__":
    main()