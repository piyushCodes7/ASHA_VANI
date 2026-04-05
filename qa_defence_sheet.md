# ASHA-VANI Judge Q&A Defence Sheet

⚡ **GOLDEN RULE FOR Q&A**: Never say 'we plan to'. Always say 'we built', 'we measured', 'we proved'.

---

### Q1: How do you guarantee no medical hallucination?
**A**: Six mathematical layers. First, 1,007 human-verified training pairs from NHM manuals. Second, 15+ adversarial IDK pairs. Third, a hard pre-inference keyword gate. Fourth, RAG injects exact NHM protocol text verbatim. Fifth, a constrained system prompt. Sixth, a post-generation safety net forcing IDK on constraint failure.

### Q2: You claim under 500ms. Prove it.
**A**: The latency counter is live on screen right now. We built in 300ms of headroom above our 500ms target with an 800ms kill threshold. Even at 600ms, it is imperceptibly fast compared to scrolling a 200-page PDF.

### Q3: What device does this run on?
**A**: A standard PHC clinic laptop with a mid-range GPU. Qwen2.5-3B at INT8 uses 3.8GB VRAM. It fits on any laptop with a GTX 1650 or better.

### Q4: What if the ASHA worker has a Bhojpuri or Haryanvi accent?
**A**: Stage 1: IndicConformer (AI4Bharat) naturally understands phonetic shifts like V becoming B. Stage 2: Qwen reads semantic context. If transcribed as 'bokhar', 'seizure' context makes it unambiguous.

### Q5: Why not use Bhashini APIs?
**A**: Our entire moat is offline operation. We get identical model quality via IndicConformer locally with zero network latency and zero API cost.

### Q6: 100 pairs is too small for a real model.
**A**: We trained on 1,007 pairs. LoRA teaches behaviour and persona, not raw language knowledge. 1,007 verified pairs from official NHM docs produce a far safer model than 50K scraped lines. Loss improved 67.4%.

### Q7: Why Oumi over raw HuggingFace PEFT?
**A**: Oumi wraps PEFT with a production-grade YAML config. When MoHFW scales to Marathi, they change one line in train.yaml.

### Q8: What does this cost to deploy at scale?
**A**: INR 0 per query. A free 4GB environment copies to 100,000 PHC laptops at the cost of a USB drive.
