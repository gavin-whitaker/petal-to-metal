# AI Usage Log

Track vibe-coding iterations: prompts, AI outputs, and human verification / edits / rejections.

| Date | Task | Prompt Used (summary) | AI Output Summary | Human Verification / Modification / Rejection |
|------|------|------------------------|-------------------|-----------------------------------------------|
| 2026-03-01 | Full project scaffold | Master prompt: multimodal gesture/face desktop assistant with MediaPipe Tasks, training, fusion, eval, docs | Generated repo structure, config, perception, models, fusion/executor, app, tests, README | Accepted structure; verified Tasks API (not `mp.solutions`); kept `dry_run: true` default; ran synthetic train/eval + pytest |
|  | Fix MediaPipe imports | _(example)_ Prefer Tasks API over solutions | May still suggest `mp.solutions.hands` / `face_mesh` | **Reject** legacy solutions; require `mediapipe.tasks.vision` Hand/Face landmarker |
|  | Hotkey bindings | _(example)_ Screenshot / media keys via pynput | Platform-specific key combos | **Modify** for macOS (`cmd+shift+4`); keep dry-run during tuning |
|  | Feature dims | Hand ~36 / face ~56 specs | Distance + angle + blendshape vectors | **Verify** unit tests for translation/scale invariance and blendshape order |
|  | | | | |

## How to use this log

1. After each AI session, add a row (or several for distinct bugs).  
2. Prefer authentic failures (wrong API, broken key combos, shape mismatches).  
3. Note whether you **accepted**, **modified**, or **rejected** the AI output — graders look for evidence of human oversight.
