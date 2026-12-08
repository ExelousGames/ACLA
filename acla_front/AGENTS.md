# ACLA Frontend Instructions

## Kestrel self-driving model

Kestrel outputs a plan that covers all future steps. Preserve this design in training and inference.

Never use the car’s XYZ position coordinates as inputs to the Kestrel self-driving model during training or inference. This restriction has no exceptions.
