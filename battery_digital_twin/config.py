"""Οι παράμετροι του project."""

# καθαρισμός δεδομένων
MIN_CAPACITY = 0.3          # Ah, κάτω από εδώ η δοκιμή είχε διακοπεί
OUTLIER_LIMIT = 0.35        # Ah, μέγιστη απόκλιση από τη διάμεσο των προηγούμενων κύκλων
CLEAN_WINDOW = 7            # πόσοι προηγούμενοι κύκλοι μπαίνουν στη διάμεσο
MIN_CYCLES = 30
INITIAL_RANGE = (1.5, 2.1)  # Ah

# μοντέλο
HORIZON = 120               # κύκλοι πρόβλεψης
FOREST_TREES = 100
FOREST_DEPTH = 6            # μικρό, για να μην απομνημονεύει τις 16 μπαταρίες
SMOOTH_WINDOW = 15
DROP_LIMIT = 0.10           # Ah, μεγαλύτερη πτώση θεωρείται βλάβη

# twin
EOL_OPTIONS = [90, 85, 80, 75, 70]   # % της αρχικής, πιο κάτω φτάνουν πολύ λίγες μπαταρίες του dataset
EOL_DEFAULT = 80
WARNING_RUL = 35
CRITICAL_RUL = 15
FAULT_MEMORY = 10           # κύκλοι που μένει ενεργός ο συναγερμός βλάβης
NORMAL_RATE = 0.75          # C, όπως στο dataset
C_RATE = {"OK": NORMAL_RATE, "WARNING": 0.5, "CRITICAL": 0.25}
TEMP_HIGH, TEMP_LOW = 40, 10  # °C, έξω από αυτά ο ρυθμός πέφτει στο μισό
POLL_SECONDS = 0.25

# προσομοιωμένη μπαταρία
SIM_HOST, SIM_PORT = "127.0.0.1", 8765
SIM_INITIAL = (1.66, 2.03)  # Ah, όρια από τις B0005-B0007, B0018 και B0042-B0044
SIM_FADE = (0.15, 0.27)     # απώλεια ανά 100 κύκλους, από τις ίδιες μπαταρίες
SIM_TEMP = 24
SIM_NOISE = 0.007
SIM_RATE_EXPONENT = 0.5     # υπόθεση: φθορά ~ (C-rate / 0.75)^0.5, δεν βγαίνει από το dataset
SIM_FAULT_DROP = 0.20       # Ah
SIM_CYCLE_SECONDS = 0.5
SIM_SECONDS_RANGE = (0.1, 3.0)
SIM_MAX_CYCLES = 300
DAYS_PER_CYCLE = 1.0        # υπόθεση, μόνο για την ένδειξη στην οθόνη
