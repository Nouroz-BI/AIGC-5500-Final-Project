**Calibration.** Mean validation ECE for the fine-tuned ResNet-18 moved from 0.1115 to 0.0395. The predicted labels stayed identical after temperature scaling.

**Textile decisions.** In seed order, the original rule caught 31, 35, 36 of 47 textiles. The weighted rule caught 36, 39, 36. False textile alarms changed from 5, 8, 9 to 9, 12, 10 among 663 other images. Mean macro F1 moved from 0.8230 to 0.8252.

**Contrast and shift.** With weighting, mean accuracy was 84.7% on low-contrast images and 81.2% on the remaining images. Of the three simulated shifts, noise had the lowest mean accuracy (42.3% versus 81.9% clean).

**Explanations.** The median trained-versus-randomized map correlation was 0.025 across 12 defined comparisons. Inspect the maps for persistent edges or background patterns before attributing them to learning.

**Recommendation.** Hold deployment. The weighted ResNet-18 lacks verified compliance across all three seeds. The weighted rule met the textile threshold on 3/3 seeds and all verified constraints on 0/3. The timing host differs from the approved laptop. All timings are supplemental.
