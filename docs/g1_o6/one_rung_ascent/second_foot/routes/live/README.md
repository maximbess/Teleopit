# Early floating-base swing tracking

The controller starts at 17.940 s, the first command of the left-foot traverse. It starts at the actual sole pose with world velocity (−268.17, −208.38, +62.24) mm/s and matches the measured angular velocity. The first target equals the archived command on all 41 channels. The six left-leg motors first change at 17.960 s. Other motor commands match the archive exactly through the last executed interval.

Every 20 ms the controller evaluates a cubic Hermite target in the compiled tread frame. It follows the initial retreat below the leading edge, then lifts and advances toward the certified corridor. A world-frame sole Jacobian measures the current twist, including free-root motion. Its six swing-leg columns convert pose and velocity errors to joint corrections, with the archived measured joint preload and the native 1 rad/s limit. [Controller](replay.py) · [Executed targets and live tracking errors](commands.npz)

The first invalid sample occurs at **18.631 s**, when the left ring contact drops out. At 18.630 s the leading edge is 9.218 mm ahead of the toe, compared with 28.152 mm in the unchanged command stream at the same instant. The lowermost foot vertex is 180.895 mm below the tread top, 10.104 mm lower than the nominal path. The right foot supplies 316.01 N upward at the last valid sample and its maximum slip before loss is 13.688 mm/s. No unintended contact occurs. The swing gains fore–aft distance while surrendering vertical progress and does not reach edge clearance or touchdown. [Matched comparison](matched.json) · [First failure and command digest](outcome.json) · [Native 1 ms trace](native.npz)

To repeat from the lower launch, run the following command with the repository root on the Python module search path.

~~~sh
python -m docs.g1_o6.one_rung_ascent.second_foot.routes.live.replay --out outputs/g1_o6/second_foot_a/live_rebuild
~~~
