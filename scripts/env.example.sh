# Copy to env.sh and edit. All scripts in this folder source it.
export ROBOTWIN_ROOT=/path/to/RoboTwin            # RoboTwin 2.0 repo (simulator + official eval script)
export ROBOTWIN_DATA=/path/to/robotwin2_extracted  # <task>/aloha-agilex_clean_50/data/episode*.hdf5 (unzipped from HF dataset TianxingChen/RoboTwin2.0)
export ROLL_JEPA_DIR=/path/to/Roll-JEPA           # teee000/Roll-JEPA with roll_jepa/roll_jepa_robotwin.patch applied
export MINERVA_DIR=/path/to/MINERVA               # k1000dai/MINERVA (unmodified), with its own uv environment
export WORK_DIR=/path/to/work                     # norm stats, index cache, datasets, runs, logs
export TP_MNV_PYTHON=$MINERVA_DIR/.venv/bin/python
export TP_ROLL_CODE=$ROLL_JEPA_DIR
