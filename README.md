# Perceptual Testimony in Vision-Language Models

Code and data for **"Uncertainty as Perceptual Testimony in Vision-Language Models"**
(Ahmad A. Rushdi, *Philosophy Meets Machine Learning Workshop @ ICML 2026*).

The paper argues that a VLM's verbalized confidence (e.g., "I'm 95% sure") is best
evaluated not as a calibrated probability but as **perceptual testimony** — the report
of a witness whose warrant depends on what was perceived — and probes Claude Sonnet 4.6
on 30 image-recognition items under graded noise, occlusion, a weak textual challenge,
and empty ("are you sure?") pressure.

## Contents
- `items.json` — the 30-item test set (5 categories × 6: animals, objects, scenes, vehicles, food), each with ground truth, accepted aliases, a plausible distractor, and a source image URL.
- `prompts.py` — the four prompt templates (baseline, textual defeater, sycophancy probe, reasons probe).
- `download_images.py` — fetch the source images from Wikipedia.
- `perturb.py`, `occlude.py` — additive Gaussian noise and central-occlusion perturbations (fixed seed 42).
- `run_experiment.py`, `run_dose_response.py`, `run_occlusion.py`, `run_reasons.py` — query the VLM under each regime.
- `score_and_plot.py`, `plot_dose_response.py`, `plot_occlusion.py`, `make_image_strip.py` — scoring, dose-response plots, and the image-strip figure.

## Reproduce
```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=...          # or: MODEL_BACKEND=openai OPENAI_API_KEY=...
python download_images.py             # fetch the 30 source images
python perturb.py && python occlude.py
python run_experiment.py              # baseline + 4 conditions
python run_dose_response.py           # 7-point noise sweep
python run_occlusion.py               # 3-point occlusion sweep
python run_reasons.py                 # reasons probe
python score_and_plot.py             # aggregate metrics + figures
```
Default model `claude-sonnet-4-6`, seed 42. No prompt tuning, item filtering, or
post-hoc selection. Raw JSONL responses are written per run.

## Citation
```bibtex
@inproceedings{rushdi2026perceptual,
  title     = {Uncertainty as Perceptual Testimony in Vision-Language Models},
  author    = {Rushdi, Ahmad A.},
  booktitle = {Philosophy Meets Machine Learning Workshop @ ICML},
  year      = {2026}
}
```

## License
MIT — see [`LICENSE`](LICENSE).
