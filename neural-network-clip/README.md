# How a neural network works: 75-second clip

- `neural-network.mp4`: finished picture with effects and ambient sound, no voice (1080x1920, 30 fps)
- `recording-guide.mp4`: same clip with the narration as a teleprompter
- `SCRIPT.md`: timed script

The 20-neuron network is real: `train.mjs` finds and trains it, and the turned valve, wrong guesses and final answer are its actual output. The other sizes use random valve settings and are illustrative; the "time" at 1,000 neurons is scripted.

Rebuild: `npm i && npm run train && npm run audio && npm run render`, then combine `frames/` and `audio.wav` with ffmpeg.
Stills: `node render.mjs 3 21 58.9`
