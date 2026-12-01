# config.py

# Compact Simulation Viewport (total window = 1040 x 580, fits cleanly with title bar)
WIDTH = 760
HEIGHT = 580
FPS = 60

# Earth Physics constants
GRAVITY = 0.13
MAIN_THRUST = 0.33
ROTATION_SPEED = 0.085
ANGULAR_DAMPING = 0.88
MAX_FUEL = 380.0
FUEL_CONSUMPTION = 1.0

# Touchdown safety thresholds
MAX_LANDING_VY = 1.8
MAX_LANDING_VX = 1.2
MAX_LANDING_ANGLE = 0.18

# Fixed Center Pixel Launchpad (scaled down to give plenty of sky room)
PAD_WIDTH = 84
PAD_HEIGHT = 10
GROUND_Y = HEIGHT - 44