# Robot Delivery Dashboard — 3 Modules

The working dashboard is split into exactly three Python modules:

- `gui.py` — NiceGUI layout, ROS subscriptions, workflow state, camera stream, object selection, and operator controls.
- `nav2.py` — Nav2 `NavigateToPose` action client, object stopping-distance calculation, customer navigation, cancel/stop.
- `barcode.py` — live barcode product lookup and uploaded-image barcode decoding/preprocessing.

Keep all three files in the same directory.

## Run

```bash
cd ~/Desktop/workflow
source .venv/bin/activate
source /opt/ros/jazzy/setup.bash
python3 gui.py
```

The GUI remains on port 8080.

## ROS responsibilities

`gui.py` subscribes to the existing perception/camera topics and passes navigation requests to `Nav2Controller` and barcode data to `BarcodeProcessor`.

`nav2.py` owns `/navigate_to_pose` and `/cmd_vel`.

`barcode.py` owns the product database and barcode image processing.
