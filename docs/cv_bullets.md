# CV bullets (verified numbers only)

**STRATOS — AI-Powered Decision Intelligence Platform** (Python, PyTorch, Hugging Face, scikit-learn, Streamlit)

- Fine-tuned a multi-task RoBERTa model for explicit and implicit aspect-based sentiment analysis on 4,076 annotated
  laptop-review sentences, raising aspect-sentiment F1 from 0.56 to 0.68 over CRF and rule-based baselines
  (paired-bootstrap validated, 3 seeds, 4 ablations).
- Built a decision-support dashboard (Streamlit/Plotly) that ranks customer pain points with a transparent priority
  score and links every insight to its supporting review sentences; CPU inference at ~40 ms per sentence.
- Quantified how NLP errors distort business priorities (rank correlation 0.75 at category level vs. > 0.92 at
  product-group level) and showed that higher F1 does not guarantee better rankings; analysed 2,874 model errors.
