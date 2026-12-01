cd /home/user/simulator
.venv/bin/python -m simulator.main \
  --web --port 8912 \
  --nav diff_baro_mag_nav \
  --geotiff /home/user/sim_data/google_fm_center_10km_0.29_aligned.tif \
  --mode simulated \
  --web-frame-every 2 \
  --camera-width 1280 --camera-height 720 --camera-fps 30
