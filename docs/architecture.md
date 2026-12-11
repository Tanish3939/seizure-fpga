# Architecture

This page will be generated. Phase 7 adds the accelerator parameters from `hw/scripts/gen_params.py`. Phase 8 adds the register map from the HLS-generated `xseizure_accel_hw.h` and the `.hwh` address map (Task 8.4). Until then it shows the system figure from SPEC.md.

![System architecture: PC, processing system, programmable logic](figures/system_architecture.png)

See SPEC.md, "System architecture", "Numeric contract" and "Hardware interface contract".

## Register map

Not generated yet. Phase 8's gate writes this section from the build it checked, once it passes (`make bitstream`, in the cloud session of decisions D81). The driver reads offsets from `ip.register_map` (H1), never from hard-coded values.
