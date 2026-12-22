# Legacy DroneVehicle validation-only detector records

These files preserve the earlier DroneVehicle decoder-annotation experiment that used the old polygon-only label conversion (it missed `bndbox` annotations and some spelling variants of `freight car`). They are retained only for provenance and must not be compared with, or mixed into, the corrected DroneVehicle test results in `../dv_test/`.

The fusion-quality metrics on the 1,469-pair validation split remain valid for the quality tables because they use the same images and checkpoints; the old detector training/evaluation records are superseded by the corrected protocol in `../dv_test/`.
