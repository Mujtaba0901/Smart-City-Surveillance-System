# Smart City Surveillance System, No-False-Match Version

This version fixes the problem where the system tracked the only visible person even when that person did not match the reference.

## Main fix

If the reference is a black-shirt person and only a red/maroon-shirt person appears, the system now marks the person as a candidate or no valid match. It should not lock as TRACKED.

## Key improvements

- Strong clothing mismatch rejection
- Improved HSV clothing color profile
- Reference image score must pass Minimum Match To Track
- Locked ID is cleared if score drops below threshold
- Candidate labels show color mismatch
- Results table shows color_mismatch, reference_color, candidate_color, profile_sim
- H264 video conversion for browser playback
- Download processed video and CSV results

## Best settings for black-shirt reference

- Target Mode: Reference Image
- Text Target: person with black shirt
- Object Category: person
- Detection Confidence: 0.10
- Minimum Match To Track: 0.62
- Shape / CLIP Weight: 0.15
- Person Shirt / Body Priority: 0.95
- Strict Reference Priority: ON
- Reject Clothing Color Mismatch: ON
- Show Non-Matching Candidates: ON
- Video Frame Stride: 1

## Run

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```
