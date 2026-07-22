# Dream Studio AI V3.2 Alpha Build 001

## Actual coding completed

- Modular `engine/ai_analysis.py`
- Modular `engine/decision_engine.py`
- Modular `engine/ai_restore.py`
- Full-photo analysis: exposure, highlights, shadows, white balance, noise,
  sharpness, dynamic range, resolution and verified faces
- Explainable per-photo restore decision
- Texture-preserving noise reduction
- Conservative detail recovery
- Identity-safe face restore using existing detected-face masks
- Smart 2x/4x upscale recommendation for genuinely low-resolution photos
- Upscale capped near an 8K long edge; this is non-generative and does not
  invent or replace faces
- Batch Processing V2 foundation: every image is analyzed separately,
  receives its own decision, restore, face correction and optional upscale
- Maximum-quality export and EXIF orientation preservation retained

## Test

1. Run `setup_engine.bat`.
2. Run `run_app.bat`.
3. Open a noisy or low-light photo.
4. Check the AI Analysis report.
5. Click `AI Analyze & Auto Fix`.
6. Confirm Undo and Redo.
7. Test Batch Process with 3–5 mixed photos.
8. Check output resolution. Low-resolution photos may be automatically
   upscaled; high-resolution camera photos should remain at original size.

## Important

This build uses conservative image restoration. It does not use a
generative face model and therefore does not promise invented facial
details or true neural super-resolution. Identity is preserved.
