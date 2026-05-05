#!/usr/bin/env bash
# Generate MiniVLA dataset for all 5 environments sequentially.
# Runs overnight — each environment appends episodes into data/v0/episodes/.
#
# Usage:
#   chmod +x generate_all_datasets.sh
#   ./generate_all_datasets.sh

set -e

PYTHON="/home/ali/isaacsim/python.sh"
SCRIPT="dataset_generation/generate_dataset_v0.py"
OUTPUT="data/v0"
EPISODES=400
MAX_STEPS=600

cd "$(dirname "$0")"

echo "======================================================"
echo " MiniVLA Full Dataset Generation"
echo " Output : $OUTPUT"
echo " Episodes per environment : $EPISODES"
echo " Max steps per episode    : $MAX_STEPS"
echo " Started : $(date)"
echo "======================================================"

run_env() {
    local name="$1"
    local scene_rel="$2"

    echo ""
    echo "------------------------------------------------------"
    echo " Environment : $name"
    echo " Started     : $(date)"
    echo "------------------------------------------------------"

    if [ -z "$scene_rel" ]; then
        $PYTHON $SCRIPT \
            --output-root $OUTPUT \
            --episodes $EPISODES \
            --max-steps $MAX_STEPS \
            --headless 1
    else
        $PYTHON $SCRIPT \
            --scene-rel "$scene_rel" \
            --output-root $OUTPUT \
            --episodes $EPISODES \
            --max-steps $MAX_STEPS \
            --headless 1
    fi

    echo " Finished $name : $(date)"
}

run_env "Office"            ""
run_env "Hospital"          "Isaac/Environments/Hospital/hospital.usd"
run_env "Warehouse"         "Isaac/Environments/Simple_Warehouse/warehouse.usd"
run_env "Full Warehouse"    "Isaac/Environments/Simple_Warehouse/full_warehouse.usd"
run_env "Warehouse Shelves" "Isaac/Environments/Simple_Warehouse/warehouse_multiple_shelves.usd"

echo ""
echo "======================================================"
echo " All environments done!"
echo " Finished : $(date)"
echo " Episodes saved to : $(pwd)/$OUTPUT/episodes/"
echo "======================================================"
