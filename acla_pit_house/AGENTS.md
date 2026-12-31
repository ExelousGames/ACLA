# Kestrel Motorsport Pit House Instructions

## Kestrel self-driving model

Kestrel outputs a plan that covers all future steps. Preserve this design in training and inference.

Optimize and evaluate Kestrel for accuracy across the entire predicted plan. A correct first step is not evidence that the plan is good enough: errors in later steps can still cause driving to fail. Do not use first-step accuracy as a substitute for full-plan accuracy.

Never use the car’s XYZ position coordinates as inputs to the Kestrel self-driving model during training or inference. This restriction has no exceptions.
