#!/bin/bash
# Headless ManhattanSLAM demo on one TUM RGB-D sequence.
#   run_demo.sh [SEQUENCE] [CONFIG] [MAX_ATE_M]
# SEQUENCE: TUM folder name (downloaded to /data if missing), default fr3 structure_texture_far
set -e
SEQ=${1:-rgbd_dataset_freiburg3_structure_texture_far}
CFG=${2:-TUM3.yaml}
MAX_ATE=${3:-0.10}
DATA=${DATA_DIR:-/data}
ROOT=/ManhattanSLAM
mkdir -p "$DATA"
if [ ! -f "$DATA/$SEQ/rgb.txt" ]; then
    case "$SEQ" in *freiburg1*) FR=freiburg1;; *freiburg2*) FR=freiburg2;; *) FR=freiburg3;; esac
    URL="https://cvg.cit.tum.de/rgbd/dataset/$FR/$SEQ.tgz"
    echo "[demo] downloading $URL"
    wget -q -O "$DATA/$SEQ.tgz" "$URL"
    tar -xzf "$DATA/$SEQ.tgz" -C "$DATA" && rm -f "$DATA/$SEQ.tgz"
fi
python3 $ROOT/docker/associate.py "$DATA/$SEQ/rgb.txt" "$DATA/$SEQ/depth.txt" > "$DATA/$SEQ/associations.txt"
echo "[demo] $(wc -l < "$DATA/$SEQ/associations.txt") associated RGB-D frames in $SEQ"

OUT="$DATA/results/$SEQ"; mkdir -p "$OUT"; cd "$OUT"
rm -f CameraTrajectory.txt KeyFrameTrajectory.txt Surfels.ply
CMD=($ROOT/Example/manhattan_slam $ROOT/Vocabulary/ORBvoc.txt $ROOT/Example/$CFG "$DATA/$SEQ" "$DATA/$SEQ/associations.txt")
if [ "${HEADLESS:-1}" = "1" ]; then
    export LIBGL_ALWAYS_SOFTWARE=1
    xvfb-run -a -s "-screen 0 1920x1080x24" "${CMD[@]}" 2>&1 | tee run.log | grep -v "^$" | tail -n 40
    RC=${PIPESTATUS[0]}
else
    "${CMD[@]}" 2>&1 | tee run.log; RC=${PIPESTATUS[0]}
fi
echo "[demo] manhattan_slam exit code $RC"
ls -la "$OUT"
if [ ! -s CameraTrajectory.txt ]; then echo "[demo] RESULT: FAIL (no trajectory)"; exit 1; fi
echo "[demo] trajectory poses: $(wc -l < CameraTrajectory.txt), keyframes: $(wc -l < KeyFrameTrajectory.txt)"
[ -f Surfels.ply ] && echo "[demo] surfels: $(grep -a 'element vertex' Surfels.ply)"
ATE=$(python3 $ROOT/docker/evaluate_ate.py "$DATA/$SEQ/groundtruth.txt" CameraTrajectory.txt | tee /dev/stderr | awk '/RMSE/{print $3}')
if python3 -c "import sys; sys.exit(0 if float('$ATE') < $MAX_ATE else 1)"; then
    echo "[demo] RESULT: PASS ($SEQ ATE RMSE ${ATE} m < ${MAX_ATE} m)"
else
    echo "[demo] RESULT: FAIL ($SEQ ATE RMSE ${ATE} m >= ${MAX_ATE} m)"; exit 1
fi
