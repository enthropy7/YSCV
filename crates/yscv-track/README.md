# yscv-track

Multi-object tracking: DeepSORT, ByteTrack, Kalman filter, Hungarian assignment, and Re-ID.

```rust,ignore
use yscv_track::*;

let mut tracker = Tracker::new(TrackerConfig::default());
loop {
    let detections = detect_objects(&frame);
    let tracked = tracker.update(&detections);
    for t in &tracked {
        println!("Track {} at ({}, {})", t.track_id, t.x, t.y);
    }
}
```

## Algorithms

| Algorithm | Use case |
|-----------|----------|
| **DeepSORT** | Appearance + motion, best for re-identification |
| **ByteTrack** | High-speed temporal association, no appearance model |
| **Kalman Filter** | Motion prediction with constant velocity model |
| **Hungarian** | Optimal assignment between tracks and detections |

DeepSORT applies appearance and IoU thresholds before matching to preserve
feasible assignments. The Hungarian solver skips non-finite costs.

## Re-ID

- Color histogram features (no model needed)
- Cosine similarity matching
- VP-Tree approximate nearest neighbor
- Feature gallery with FIFO eviction (max 100 per track)

## Guidance

Vision-based guidance laws over a tracker box, in two flavours.

**Sticks (`LosKf`, `Nav3d`)** — screen-space: a 4-state KF smooths the
normalised pixel error, `Nav3d` adds a 3-state range EKF over the bbox width,
and PN produces a pair of stick signals in [-1, 1].

**NED (`NedGuidance`)** — world-space: the pixel is deprojected through
camera intrinsics into a ray, rotated into NED by the mount pitch and the
body attitude, and filtered by a 6-state KF `[los, los_rate]`. The law is
proportional navigation `a = N·Vc·(Ω × los)` — an acceleration in m/s²,
perpendicular to the LOS, with the navigation constant adaptive in [2, 5] —
plus a standoff drive over the full unit LOS,
`standoff_kp·(los − v/closing_speed)`: at rest it is the LOS itself, so the
platform is driven along it; it fades as the dead-reckoned velocity (the
integral of the issued command, decayed for drag) reaches the reference
closing speed, turns into braking above it and opposes any velocity
component off the LOS. The horizontal components hand that drag decay back
along the LOS (`los_xy·(v·los)/DRAG_TAU`), so the count converges on the
reference speed and the push left there is `closing_speed/DRAG_TAU`; the
vertical axis keeps the plain drive, its count being a measurement whenever
the caller has one. PN's closing velocity is the range EKF's estimate, at
least the dead-reckoned speed along the LOS. No intercept point is computed:
PN nulls the LOS rotation, which is itself the lead. Closer than 4 m a
terminal PID takes over the lateral axes while the standoff drive keeps the
forward one; acceleration clamps are asymmetric vertically (NED z is down).
The flight envelope, the standoff gain and the reference closing speed are
caller-owned via `NedFlight` (`Default` is the reference tuning); the
per-deployment input is the camera calibration (`Cam`) beside
`GuidanceConfig`.

The first steps after a (re)start go through a start ramp
(`NedFlight::ramp_time` / `ramp_level` / `ramp_shape`, `ramp_push`):
`1 − (1 − level)^((t/time)^shape)` scales the horizontal pushes — the
standoff drive and PN — so the commanded acceleration grows along a
saturating curve instead of stepping in at once, while the velocity brake
and the vertical channel act at full gain from the first step. A level of
1 is no ramp. `NedOut::velocity` is the dead-reckoned velocity, m/s, NED;
`set_vertical_velocity` seeds its vertical axis from a measurement.

## Tests

107 tests covering track lifecycle, assignment, Kalman prediction, Re-ID
matching, and the guidance laws (LOS/range filters, PN geometry and lead
direction, velocity-referenced standoff converging on the reference speed,
terminal-PID handover, clamps, coasting, reset, start ramp).
