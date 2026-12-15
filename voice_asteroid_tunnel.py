import math
import queue
import random
import sys
import numpy as np
import pygame
import sounddevice as sd

# --- Configuration ---
WIDTH, HEIGHT = 1000, 650
FPS = 60
SAMPLE_RATE = 44100
BLOCK_SIZE = 1024

# Colors
BG_COLOR = (10, 12, 24)
GRID_COLOR = (22, 28, 52)
SHIP_COLOR = (0, 245, 212)
THRUST_COLOR = (255, 159, 28)
ASTEROID_FILL = (58, 62, 84)
ASTEROID_OUTLINE = (130, 138, 175)
TEXT_COLOR = (240, 244, 255)
ACCENT_COLOR = (155, 93, 229)
DANGER_COLOR = (241, 91, 181)
GOOD_COLOR = (56, 176, 0)


class AudioVolumeController:
    """Reads live microphone input via sounddevice and computes normalized volume."""

    def __init__(self, sample_rate=SAMPLE_RATE, block_size=BLOCK_SIZE):
        self.sample_rate = sample_rate
        self.block_size = block_size
        self.audio_queue = queue.Queue(maxsize=20)
        self.stream = None

        # Calibration & smoothing state
        self.noise_floor = 0.008
        self.max_level = 0.14
        self.raw_rms = 0.0
        self.smoothed_volume = 0.0
        self.calibrating = False
        self.calibration_samples = []
        self.calibration_timer = 0.0
        self.calibration_duration = 2.0

    def _audio_callback(self, indata, frames, time_info, status):
        if status:
            pass
        # Compute RMS amplitude across channels
        rms = float(np.sqrt(np.mean(np.square(indata))))
        try:
            self.audio_queue.put_nowait(rms)
        except queue.Full:
            try:
                self.audio_queue.get_nowait()
                self.audio_queue.put_nowait(rms)
            except queue.Empty:
                pass

    def start(self):
        if self.stream is None:
            self.stream = sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                blocksize=self.block_size,
                dtype="float32",
                callback=self._audio_callback,
            )
            self.stream.start()

    def stop(self):
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()
            self.stream = None

    def start_calibration(self):
        self.calibrating = True
        self.calibration_samples = []
        self.calibration_timer = self.calibration_duration

    def update(self, dt):
        latest_rms = None
        while not self.audio_queue.empty():
            try:
                latest_rms = self.audio_queue.get_nowait()
            except queue.Empty:
                break

        if latest_rms is not None:
            self.raw_rms = latest_rms

            if self.calibrating:
                self.calibration_samples.append(latest_rms)
                self.calibration_timer -= dt
                if self.calibration_timer <= 0:
                    self.finish_calibration()

        # Normalize against calibrated noise floor and ceiling
        span = max(self.max_level - self.noise_floor, 1e-4)
        target_vol = (self.raw_rms - self.noise_floor) / span
        target_vol = max(0.0, min(1.0, target_vol))

        # Slight deadzone near silence so background hum doesn't jitter
        if target_vol < 0.04:
            target_vol = 0.0

        # Smooth response
        alpha = 1.0 - math.exp(-14.0 * dt)
        self.smoothed_volume += (target_vol - self.smoothed_volume) * alpha

    def finish_calibration(self):
        self.calibrating = False
        if self.calibration_samples:
            avg_noise = float(np.mean(self.calibration_samples))
            peak_noise = float(np.max(self.calibration_samples))
            # Set noise floor slightly above peak ambient noise during calibration
            self.noise_floor = max(0.002, peak_noise * 1.35 + avg_noise * 0.25)
            # Keep comfortable dynamic range above noise floor
            self.max_level = max(self.noise_floor + 0.08, self.noise_floor * 6.0)
        self.calibration_samples = []


class Asteroid:
    """Procedural jagged asteroid obstacle."""

    def __init__(self, x, y, radius, speed):
        self.x = float(x)
        self.y = float(y)
        self.radius = float(radius)
        self.speed = float(speed)
        self.angle = random.uniform(0, math.tau)
        self.rot_speed = random.uniform(-1.8, 1.8)
        self.passed = False

        # Generate lumpy polygon vertices
        num_pts = random.randint(9, 13)
        self.vertices = []
        for i in range(num_pts):
            theta = (i / num_pts) * math.tau
            dist_factor = random.uniform(0.76, 1.15)
            self.vertices.append((theta, dist_factor))

    def update(self, dt):
        self.x -= self.speed * dt
        self.angle += self.rot_speed * dt

    def draw(self, surface):
        points = []
        for theta, factor in self.vertices:
            a = theta + self.angle
            r = self.radius * factor
            px = self.x + math.cos(a) * r
            py = self.y + math.sin(a) * r
            points.append((px, py))

        if len(points) >= 3:
            pygame.draw.polygon(surface, ASTEROID_FILL, points)
            pygame.draw.polygon(surface, ASTEROID_OUTLINE, points, width=2)


class Star:
    """Parallax background star."""

    def __init__(self):
        self.x = random.uniform(0, WIDTH)
        self.y = random.uniform(0, HEIGHT)
        self.speed = random.uniform(25, 110)
        self.size = random.choice([1, 1, 2])
        self.brightness = random.randint(110, 235)

    def update(self, dt):
        self.x -= self.speed * dt
        if self.x < 0:
            self.x = WIDTH
            self.y = random.uniform(0, HEIGHT)

    def draw(self, surface):
        c = (self.brightness, self.brightness, min(255, self.brightness + 20))
        pygame.draw.rect(surface, c, (int(self.x), int(self.y), self.size, self.size))


class VoiceAsteroidGame:
    def __init__(self):
        pygame.init()
        pygame.display.set_caption("Voice Asteroid Tunnel")
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        self.clock = pygame.time.Clock()

        self.font_large = pygame.font.SysFont("consolas", 44, bold=True)
        self.font_med = pygame.font.SysFont("consolas", 24, bold=True)
        self.font_small = pygame.font.SysFont("consolas", 16)

        self.audio = AudioVolumeController()
        self.stars = [Star() for _ in range(70)]

        # Tunnel bounds (leave right side margin for volume meter)
        self.play_width = WIDTH - 110
        self.tunnel_top = 75
        self.tunnel_bottom = HEIGHT - 55

        self.reset_game()

    def reset_game(self):
        self.ship_x = 180.0
        self.ship_y = (self.tunnel_top + self.tunnel_bottom) * 0.5
        self.ship_vy = 0.0
        self.ship_radius = 16.0

        self.gravity = 560.0        # Pulls ship down in silence
        self.max_lift_accel = 1320.0  # Upward acceleration at 100% volume
        self.max_vy = 430.0
        self.base_speed = 250.0
        self.scroll_distance = 0.0

        self.asteroids = []
        self.spawn_timer = 0.4
        self.score = 0
        self.best_score = getattr(self, "best_score", 0)
        self.game_over = False

        # Seed initial tunnel wave
        self._spawn_tunnel_wave(x_pos=self.play_width + 60)
        self._spawn_tunnel_wave(x_pos=self.play_width + 380)

    def _spawn_tunnel_wave(self, x_pos=None):
        """Creates an asteroid pair forming a navigable tunnel gap that gently waves."""
        if x_pos is None:
            x_pos = self.play_width + 50

        difficulty = min(1.0, self.score / 40.0)
        gap_height = max(145.0, 235.0 - difficulty * 75.0)
        speed = self.base_speed + difficulty * 190.0

        # Wave center using scroll distance for smooth tunnel flow
        wave_norm = 0.5 + 0.28 * math.sin(self.scroll_distance * 0.0022)
        usable_h = (self.tunnel_bottom - self.tunnel_top) - gap_height
        gap_center = self.tunnel_top + gap_height * 0.5 + wave_norm * max(20.0, usable_h)
        gap_center += random.uniform(-35, 35)

        gap_top = max(self.tunnel_top + 25, gap_center - gap_height * 0.5)
        gap_bottom = min(self.tunnel_bottom - 25, gap_center + gap_height * 0.5)

        # Upper asteroid
        top_span = max(30.0, gap_top - self.tunnel_top)
        top_radius = max(24.0, min(75.0, top_span * 0.58))
        top_y = gap_top - top_radius
        self.asteroids.append(Asteroid(x_pos, top_y, top_radius, speed))

        # Lower asteroid
        bot_span = max(30.0, self.tunnel_bottom - gap_bottom)
        bot_radius = max(24.0, min(75.0, bot_span * 0.58))
        bot_y = gap_bottom + bot_radius
        self.asteroids.append(Asteroid(x_pos + random.uniform(-25, 25), bot_y, bot_radius, speed))

        # Optional mid-tunnel smaller asteroid at higher scores
        if self.score >= 8 and random.random() < 0.35:
            mid_y = (gap_top + gap_bottom) * 0.5 + random.uniform(-25, 25)
            self.asteroids.append(Asteroid(x_pos + 160, mid_y, random.uniform(16, 24), speed))

    def update(self, dt):
        self.audio.update(dt)

        for star in self.stars:
            star.update(dt)

        if self.game_over:
            return

        difficulty = min(1.0, self.score / 40.0)
        current_speed = self.base_speed + difficulty * 190.0
        self.scroll_distance += current_speed * dt

        # Audio volume controls upward thrust; silence lets gravity pull ship down
        vol = self.audio.smoothed_volume
        lift_force = vol * self.max_lift_accel
        net_accel = self.gravity - lift_force

        self.ship_vy += net_accel * dt
        self.ship_vy = max(-self.max_vy, min(self.max_vy, self.ship_vy))
        self.ship_y += self.ship_vy * dt

        # Ceiling & floor tunnel boundary collisions
        if self.ship_y - self.ship_radius < self.tunnel_top:
            self.ship_y = self.tunnel_top + self.ship_radius
            self.ship_vy = max(0.0, self.ship_vy)
            self.trigger_game_over()
        elif self.ship_y + self.ship_radius > self.tunnel_bottom:
            self.ship_y = self.tunnel_bottom - self.ship_radius
            self.ship_vy = min(0.0, self.ship_vy)
            self.trigger_game_over()

        # Spawn new tunnel obstacles smoothly
        self.spawn_timer -= dt
        if self.spawn_timer <= 0:
            self._spawn_tunnel_wave()
            spawn_interval = max(0.85, 1.35 - difficulty * 0.42)
            self.spawn_timer = spawn_interval

        # Update asteroids and check collisions / score
        hit_radius_factor = 0.84  # Forgiving hitbox for jagged vertices
        for ast in self.asteroids:
            ast.update(dt)

            # Score when passing asteroid center
            if not ast.passed and ast.x + ast.radius < self.ship_x:
                ast.passed = True
                # Increment once per pair roughly (every 2 passed asteroids = +1 point)
                self.score += 0.5
                if int(self.score) > self.best_score:
                    self.best_score = int(self.score)

            # Circle-to-circle collision check
            dx = ast.x - self.ship_x
            dy = ast.y - self.ship_y
            dist_sq = dx * dx + dy * dy
            min_dist = (self.ship_radius * 0.85) + (ast.radius * hit_radius_factor)
            if dist_sq < min_dist * min_dist:
                self.trigger_game_over()

        # Remove off-screen asteroids
        self.asteroids = [a for a in self.asteroids if a.x + a.radius > -60]

    def trigger_game_over(self):
        self.game_over = True
        if int(self.score) > self.best_score:
            self.best_score = int(self.score)

    def draw_tunnel_guides(self):
        # Subtle space grid
        step = 50
        offset_x = -int(self.scroll_distance * 0.4) % step
        for x in range(offset_x, self.play_width, step):
            pygame.draw.line(self.screen, GRID_COLOR, (x, self.tunnel_top), (x, self.tunnel_bottom), 1)
        for y in range(self.tunnel_top, self.tunnel_bottom + 1, step):
            pygame.draw.line(self.screen, GRID_COLOR, (0, y), (self.play_width, y), 1)

        # Top & bottom tunnel walls
        pygame.draw.rect(self.screen, (28, 34, 62), (0, 0, self.play_width, self.tunnel_top))
        pygame.draw.rect(
            self.screen,
            (28, 34, 62),
            (0, self.tunnel_bottom, self.play_width, HEIGHT - self.tunnel_bottom),
        )
        pygame.draw.line(self.screen, ACCENT_COLOR, (0, self.tunnel_top), (self.play_width, self.tunnel_top), 3)
        pygame.draw.line(self.screen, ACCENT_COLOR, (0, self.tunnel_bottom), (self.play_width, self.tunnel_bottom), 3)

    def draw_ship(self):
        x, y = int(self.ship_x), int(self.ship_y)
        tilt = max(-0.45, min(0.45, self.ship_vy / self.max_vy * 0.45))

        # Thruster flame proportional to microphone volume
        vol = self.audio.smoothed_volume
        if vol > 0.03 and not self.game_over:
            flame_len = 10 + vol * 34 + random.uniform(-4, 5)
            flame_pts = [
                (-14, -6),
                (-14 - flame_len, 0),
                (-14, 6),
            ]
            rotated_flame = []
            cos_t, sin_t = math.cos(tilt), math.sin(tilt)
            for px, py in flame_pts:
                rx = x + px * cos_t - py * sin_t
                ry = y + px * sin_t + py * cos_t
                rotated_flame.append((rx, ry))
            pygame.draw.polygon(self.screen, THRUST_COLOR, rotated_flame)

        # Spaceship triangle hull
        hull_pts = [(18, 0), (-14, -12), (-9, 0), (-14, 12)]
        rotated_hull = []
        cos_t, sin_t = math.cos(tilt), math.sin(tilt)
        for px, py in hull_pts:
            rx = x + px * cos_t - py * sin_t
            ry = y + px * sin_t + py * cos_t
            rotated_hull.append((rx, ry))

        pygame.draw.polygon(self.screen, SHIP_COLOR, rotated_hull)
        pygame.draw.polygon(self.screen, TEXT_COLOR, rotated_hull, width=2)

    def draw_volume_bar(self):
        """Draws the real-time microphone volume bar on the right side of the screen."""
        panel_x = self.play_width + 12
        panel_w = WIDTH - panel_x - 14
        bar_w = 34
        bar_h = HEIGHT - 160
        bar_x = panel_x + (panel_w - bar_w) // 2
        bar_y = 95

        # Panel background
        pygame.draw.rect(self.screen, (18, 22, 40), (panel_x, 20, panel_w, HEIGHT - 40), border_radius=10)
        pygame.draw.rect(self.screen, (55, 65, 105), (panel_x, 20, panel_w, HEIGHT - 40), width=1, border_radius=10)

        label = self.font_small.render("MIC VOL", True, TEXT_COLOR)
        self.screen.blit(label, (panel_x + (panel_w - label.get_width()) // 2, 34))

        # Meter track
        pygame.draw.rect(self.screen, (10, 12, 24), (bar_x, bar_y, bar_w, bar_h), border_radius=6)

        # Fill height from bottom up
        vol = self.audio.smoothed_volume
        fill_h = int(vol * bar_h)
        if fill_h > 0:
            fill_y = bar_y + bar_h - fill_h
            color = GOOD_COLOR if vol < 0.45 else (THRUST_COLOR if vol < 0.8 else DANGER_COLOR)
            pygame.draw.rect(self.screen, color, (bar_x + 3, fill_y, bar_w - 6, fill_h), border_radius=4)

        pygame.draw.rect(self.screen, (140, 150, 190), (bar_x, bar_y, bar_w, bar_h), width=2, border_radius=6)

        # Percentage readout
        pct_text = self.font_small.render(f"{int(vol * 100)}%", True, TEXT_COLOR)
        self.screen.blit(pct_text, (panel_x + (panel_w - pct_text.get_width()) // 2, bar_y + bar_h + 12))

    def draw_hud(self):
        score_int = int(self.score)
        score_surf = self.font_med.render(f"SCORE: {score_int}", True, TEXT_COLOR)
        best_surf = self.font_med.render(f"BEST: {self.best_score}", True, ACCENT_COLOR)
        self.screen.blit(score_surf, (24, 22))
        self.screen.blit(best_surf, (220, 22))

        if self.audio.calibrating:
            rem = max(0.0, self.audio.calibration_timer)
            cal_msg = f"CALIBRATING NOISE FLOOR... STAY QUIET ({rem:.1f}s)"
            cal_surf = self.font_small.render(cal_msg, True, THRUST_COLOR)
            self.screen.blit(cal_surf, (440, 28))
        else:
            hint_surf = self.font_small.render("[C] Calibrate Noise  |  [R] Restart", True, (175, 185, 220))
            self.screen.blit(hint_surf, (440, 28))

        # Bottom controls legend
        bottom_hint = self.font_small.render(
            "Speak / Hum / Clap = Fly Higher   |   Silence = Gravity Pulls Down   |   Press C to Calibrate Background Noise",
            True,
            (190, 198, 228),
        )
        self.screen.blit(bottom_hint, (24, HEIGHT - 34))

    def draw_game_over(self):
        overlay = pygame.Surface((self.play_width, HEIGHT), pygame.SRCALPHA)
        overlay.fill((8, 10, 20, 185))
        self.screen.blit(overlay, (0, 0))

        title = self.font_large.render("GAME OVER", True, DANGER_COLOR)
        final_score = self.font_med.render(f"Final Score: {int(self.score)}   |   Best: {self.best_score}", True, TEXT_COLOR)
        restart_msg = self.font_med.render("Press [R] or [SPACE] to Fly Again", True, SHIP_COLOR)
        cal_msg = self.font_small.render("Press [C] for 2s Background Noise Calibration", True, THRUST_COLOR)

        cx = self.play_width // 2
        self.screen.blit(title, (cx - title.get_width() // 2, HEIGHT // 2 - 110))
        self.screen.blit(final_score, (cx - final_score.get_width() // 2, HEIGHT // 2 - 40))
        self.screen.blit(restart_msg, (cx - restart_msg.get_width() // 2, HEIGHT // 2 + 20))
        self.screen.blit(cal_msg, (cx - cal_msg.get_width() // 2, HEIGHT // 2 + 65))

    def run(self):
        try:
            self.audio.start()
        except Exception as exc:
            print(f"Could not start microphone stream: {exc}")
            pygame.quit()
            sys.exit(1)

        try:
            while True:
                dt = min(0.05, self.clock.tick(FPS) / 1000.0)

                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        return
                    if event.type == pygame.KEYDOWN:
                        if event.key == pygame.K_ESCAPE:
                            return
                        elif event.key == pygame.K_c:
                            self.audio.start_calibration()
                        elif event.key == pygame.K_r:
                            self.reset_game()
                        elif event.key == pygame.K_SPACE and self.game_over:
                            self.reset_game()

                self.update(dt)

                self.screen.fill(BG_COLOR)
                for star in self.stars:
                    star.draw(self.screen)
                self.draw_tunnel_guides()
                for ast in self.asteroids:
                    ast.draw(self.screen)
                self.draw_ship()
                self.draw_volume_bar()
                self.draw_hud()

                if self.game_over:
                    self.draw_game_over()

                pygame.display.flip()
        finally:
            self.audio.stop()
            pygame.quit()


if __name__ == "__main__":
    VoiceAsteroidGame().run()