R() { uv run --project /Users/thijs/Projects/overtone python -u "$@"; }
for c in H1_16 L1_1 L1_1.9464; do R s2_drift.py $c > s2_$c.log 2>&1; done
R s5_subteeth.py > s5.log 2>&1
for c in L1_1.9464 L1_1.9464_nosb L1_1 L1_0.1 H1_16 H1_8odd; do echo "== $c"; R s6_cv.py $c 2>&1 | grep -v -i warn; done > cv_all.log
