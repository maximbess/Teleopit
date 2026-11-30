# Incremental swing from the arrested three-support stance

At 20.240 s, two seconds after braking began, the measured left sole was at (−735.323, +106.243, +614.540) mm. The 0.820 s segment requests 10 mm forward, 35 mm upward and 2° of additional yaw. Roll and pitch stay at their attained values. The initial swing trajectory matches the actual world linear and angular velocity, including the floating pelvis contribution. It ends at rest. [Measured state](../../balance/hover/state_20240.npz) · [20 ms sole and six-joint targets](segment.npz)

All 821 scratch geometry samples passed. The smallest distance was 12.535 mm between left knee mesh 065 and tread 3. The narrowest joint-limit margin was 0.162 rad and the peak joint speed was 0.888 rad/s. For an uncertain native mesh–box distance, the check selects a separating direction by fitting the smallest expanded box and then measures the projected gap against every collision-mesh vertex. [Geometry and state digest](geometry.json)

The native run replayed the 18.240 s prefix and continued the active balance and grasp controller for 100 control intervals. The positions, velocities and previous commands at 20.240 s match the archived hover. The short route contributes six left-leg joint offsets and the corresponding change in the balance controller’s desired sole position. The first altered target occurs at 20.260 s.

The planted right foot first slipped at **20.517 s**, compared with 20.490 s in the unchanged hover. Slip reached 20.728 mm/s. Both hands retained loaded opposition. At 20.516 s the swing sole had moved 1.03 mm backward, 6.12 mm sideways and 1.27 mm upward. Its lowest vertex remained 202.08 mm below the top and its toe remained 29.64 mm behind the leading edge. No new transfer event occurred. [First failed sample](outcome.json) · [Measured 1 ms trace](native.npz) · [Executed braking and segment commands](executed.npz)

A separate simulation prepared the lower launch, replayed the 912 original intervals and then applied the 114 recorded braking and route commands. It reproduced every route sample of sole position, planted slip, signed force, individual digit force and fore–aft overlap exactly through the same failure. [Replay receipt](replay.json)

To repeat the recorded-command comparison, run the following from the repository root.

~~~sh
python -m docs.g1_o6.one_rung_ascent.second_foot.routes.hover.verify
~~~

To regenerate the incremental controls, run the following command. It reconstructs the balance and grasp controller history from 18.240 s and checks the archived hover state before applying the segment.

~~~sh
python -m docs.g1_o6.one_rung_ascent.second_foot.routes.hover.controller docs/g1_o6/one_rung_ascent/second_foot/routes/hover/segment.npz outputs/g1_o6/second_foot_a/hover/regenerated
~~~
