Augmented Athlete: Real-Time Fatigue Detection and Embodied Avatar Coaching in Strength Training



Hardware Required

OAK-D Pro Wide (USB version)

USB 3.0 port

Python 3.9 – 3.11

Clone Repository
git clone https://github.com/akshatmathur0826/fatigueDetectionInSportPlayers.git
cd oak-template

Install Python Dependencies

Install the required Python libraries:

pip install opencv-python
pip install mediapipe
pip install numpy
pip install pandas
pip install scikit-learn
pip install matplotlib
pip install depthai
pip install joblib
Install Rhubarb Lip Sync

Rhubarb is not a Python package. It must be installed separately.

macOS

Using Homebrew:

brew install rhubarb-lip-sync

Or download binary from:
https://github.com/DanielSWolf/rhubarb-lip-sync/releases

Extract and add the executable to your PATH.

Windows

Download from:
https://github.com/DanielSWolf/rhubarb-lip-sync/releases

Extract the zip file

Add the extracted folder to your System PATH

Verify installation:

rhubarb --version
Verify OAK-D Connection

Install DepthAI:

pip install depthai

Test device detection:

python -c "import depthai as dai; print(dai.Device().getMxId())"
Run the System
python main.py
