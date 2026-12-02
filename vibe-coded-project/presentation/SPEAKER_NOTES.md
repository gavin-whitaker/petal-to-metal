# Speaker Notes — Multimodal Gesture & Facial-Trigger Desktop Assistant

## 30-second pitch

We built a real-time multimodal ML system that turns webcam **hand poses** and **facial expressions** into desktop macros. The scientific framing is two-stream supervised classification with invariant geometric features, a non-ML baseline, and RF / RBF-SVM / MLP learners selected by Macro-F1.

## Suggested talk flow (8–10 min)

1. **Problem** — false positives in unimodal gesture control  
2. **ML formulation** — two classifiers + temporal fusion  
3. **Features** — 93-D hand geometry; 56-D face blendshapes/ratios  
4. **Models & protocol** — baseline vs RF/SVM/MLP; seed 42; CV + holdout  
5. **Results** — show confusion matrices / model comparison from `results/`  
6. **Demo** — `./run.sh` (dry-run); peace / fist / palm  
7. **Limitations** — synthetic vs real data; next collection step  

## Key ML vocabulary to use

- Supervised multi-class classification  
- Feature engineering / invariance (translation, scale)  
- Baseline vs learned models  
- Stratified cross-validation  
- Macro-averaged F1 (class-balanced metric)  
- Ablation study (false-trigger rates)  
- Multimodal fusion / temporal smoothing  

## Honest caveat

Synthetic evaluation scores can look perfect because the generator is class-conditional and separable. Emphasize the **pipeline + methodology**; commit a real webcam dataset for final reported metrics.

## Demo commands

```bash
cd vibe-coded-project
./setup.sh
./run.sh
```

Keys: `q` quit, `d` toggle dry-run.
