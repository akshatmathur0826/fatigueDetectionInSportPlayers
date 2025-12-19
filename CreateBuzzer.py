import numpy as np
from scipy.io.wavfile import write

# 1000 Hz tone for 200ms
rate = 44100
duration = 1.00
freq = 1000

t = np.linspace(0, duration, int(rate * duration), False)
tone = 0.5 * np.sin(freq * 2 * np.pi * t)

write("buzzer.wav", rate, tone.astype(np.float32))
print("buzzer.wav created!")
