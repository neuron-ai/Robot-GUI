#!/usr/bin/env python3
import math
import inspect
import threading
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node

from sensor_msgs.msg import Image
from std_msgs.msg import String
from geometry_msgs.msg import PoseWithCovarianceStamped
from nav_msgs.msg import Odometry
from interfaces.msg import ObjectsInfo, Objects3DInfo

from nicegui import ui, app
from fastapi.responses import StreamingResponse

from nav2 import Nav2Controller
from barcode import BarcodeProcessor

CAMERA_TOPIC = '/camera/camera/color/image_raw'
YOLO_TOPIC = '/yolo_node/object_detect'
OBJECTS_3D_TOPIC = '/yolo_depth_node/objects_3d'
BARCODE_TOPIC = '/product/barcode'
LOCALIZATION_TOPIC = '/rtabmap/localization_pose'
ODOM_TOPIC = '/odom'
STOP_DISTANCE = 0.40
JPEG_QUALITY = 75
DISPLAY_WIDTH = 960
DISPLAY_HEIGHT = 720
JPEG_STREAM_QUALITY = 82
CAMERA_STREAM_FPS = 15

lock = threading.Lock()
latest_frame = None
frame_count = 0
last_frame_time = 0.0
detections = {}
# Keep detected objects visible briefly if YOLO misses a frame or two.
# This prevents small detection gaps from making the dashboard flicker.
persistent_detections = {}
DETECTION_MEMORY_SECONDS = 5.0

barcode_processor = BarcodeProcessor()

objects_3d = {}
barcode_value = ''
product_name = ''
product_brand = ''
product_quantity = ''
product_price = None
product_status = 'Waiting for barcode'
uploaded_barcode_image = None
uploaded_barcode_filename = ''
robot_x = robot_y = robot_yaw = None
localization_source = 'none'
selected_object = None
target_locked = False
workflow_state = 'IDLE'
navigation_status = 'WAITING'
navigation_target = 'None'
navigation_distance = None
current_step = 0

workflow_steps = [
    'Object Detection',
    'Object Selection',
    'Navigate to Object',
    'Manual Pickup',
    'Navigate to Customer',
    'Barcode Scan',
    'Billing',
    'Delivery Complete',
]
# Operational state -> visual workflow index.
# The visible workflow order is kept exactly as requested.
WORKFLOW_STATES = {
    'IDLE': 0,
    'OBJECT_SELECTION': 1,
    'NAVIGATING_TO_OBJECT': 2,
    'MANUAL_PICKUP': 3,
    'NAVIGATING_TO_CUSTOMER': 4,
    'SCANNING_BARCODE': 5,
    'BILLING': 6,
    'DELIVERY_COMPLETE': 7,
    'ERROR': 0,
}

def update_workflow_state(state):
    """Update workflow state from any thread.

    ROS callbacks run outside the NiceGUI UI context. Therefore this function
    changes only shared state; the NiceGUI timer updates the visible widgets.
    """
    global workflow_state, current_step
    workflow_state = state
    current_step = WORKFLOW_STATES.get(state, 0)


def update_product_state(barcode, product, source):
    global barcode_value, product_name, product_brand
    global product_quantity, product_price, product_status

    with lock:
        barcode_value = barcode
        if product:
            product_name = product['name']
            product_brand = product['brand']
            product_quantity = product['quantity']
            product_price = float(product.get('price', 30.0))
            product_status = (
                f'Barcode verified — billing information ready ({source} scan)'
            )
        else:
            product_name = 'Unknown Product'
            product_brand = 'Unknown'
            product_quantity = '--'
            product_price = None
            product_status = (
                f'Barcode detected by {source} scan, but product is not in database'
            )


def update_pose(x, y, qz, qw, source):
    global robot_x, robot_y, robot_yaw, localization_source
    yaw = math.atan2(2.0 * qw * qz, 1.0 - 2.0 * qz * qz)
    with lock:
        robot_x, robot_y, robot_yaw = float(x), float(y), float(yaw)
        localization_source = source



class DashboardNode(Node):
    def __init__(self):
        super().__init__('robot_delivery_dashboard')
        self.create_subscription(Image, CAMERA_TOPIC, self.image_cb, 10)
        self.create_subscription(ObjectsInfo, YOLO_TOPIC, self.yolo_cb, 10)
        self.create_subscription(Objects3DInfo, OBJECTS_3D_TOPIC, self.objects3d_cb, 10)
        self.create_subscription(String, BARCODE_TOPIC, self.barcode_cb, 10)
        self.create_subscription(PoseWithCovarianceStamped, LOCALIZATION_TOPIC, self.localization_cb, 10)
        self.create_subscription(Odometry, ODOM_TOPIC, self.odom_cb, 10)
        self.nav = Nav2Controller(self, stop_distance=STOP_DISTANCE)
        self.get_logger().info('Robot Delivery Dashboard ROS node started')

    def image_cb(self, msg):
        global latest_frame, frame_count, last_frame_time
        try:
            a = np.frombuffer(msg.data, dtype=np.uint8)
            if msg.encoding in ('bgr8', '8UC3'):
                frame = a.reshape(msg.height, msg.width, 3)
            elif msg.encoding == 'rgb8':
                frame = a.reshape(msg.height, msg.width, 3)[:, :, ::-1]
            else:
                self.get_logger().warn(f'Unsupported camera encoding: {msg.encoding}', throttle_duration_sec=5.0)
                return
            with lock:
                latest_frame = frame.copy()
                frame_count += 1
                last_frame_time = time.time()
        except Exception as e:
            self.get_logger().error(f'Camera conversion error: {e}')

    def yolo_cb(self, msg):
        global detections
        d = {}
        for o in msg.objects:
            d[str(o.class_name)] = {
                'score': float(o.score), 'box': list(o.box),
                'angle': float(o.angle), 'width': int(o.width), 'height': int(o.height)
            }
        with lock:
            detections = d

    def objects3d_cb(self, msg):
        global objects_3d
        d = {}
        for o in msg.objects:
            p = o.position
            d[str(o.class_name)] = {
                'score': float(o.score), 'x': float(p.x), 'y': float(p.y), 'z': float(p.z),
                'depth': float(o.depth), 'frame_id': str(msg.header.frame_id), 'box': list(o.box)
            }
        with lock:
            objects_3d = d

    def barcode_cb(self, msg):
        value = msg.data.strip()
        if not value:
            return

        if workflow_state != 'SCANNING_BARCODE':
            self.get_logger().info(
                f'Ignoring barcode {value}: workflow is {workflow_state}',
                throttle_duration_sec=5.0,
            )
            return

        barcode, _, product = barcode_processor.process(value)
        update_product_state(barcode, product, 'live camera')
        if product:
            update_workflow_state('BILLING')


    def localization_cb(self, msg):
        p = msg.pose.pose
        update_pose(p.position.x, p.position.y, p.orientation.z, p.orientation.w, 'rtabmap')

    def odom_cb(self, msg):
        with lock:
            use_odom = localization_source != 'rtabmap'
        if use_odom:
            p = msg.pose.pose
            update_pose(p.position.x, p.position.y, p.orientation.z, p.orientation.w, 'odom')


rclpy.init()
ros = DashboardNode()
threading.Thread(target=lambda: [rclpy.spin_once(ros, timeout_sec=0.01) for _ in iter(int, 1)], daemon=True).start()

ui.add_head_html('''
<style>
body { background:#0f172a; color:#e2e8f0; }
.dashboard-card { background:#1e293b; border-radius:14px; padding:18px; box-shadow:0 4px 20px rgba(0,0,0,.25); }
.workflow-item { padding:9px 12px; border-radius:8px; margin:4px 0; background:#334155; }
.workflow-active { background:#2563eb; }
.workflow-complete { background:#166534; }
.metric { background:#0f172a; border-radius:10px; padding:10px 14px; }
.detected-row { background:#0f172a; border-radius:8px; padding:8px; }
</style>
''', shared=True)

@ui.page('/')
def dashboard_page():

    with ui.row().classes('w-full items-center justify-between'):
        with ui.column().classes('gap-0'):
            ui.label('🤖 Autonomous Delivery Robot').classes('text-2xl font-bold')
            ui.label('Delivery Dashboard').classes('text-sm text-gray-400')
        ros_status = ui.label('● ROS ONLINE').classes('text-green-400 text-lg font-bold')
    ui.separator()

    # Three-column dashboard:
    # FIRST  = live robot / perception monitoring
    # SECOND = workflow controls / operator actions
    # THIRD  = workflow + billing information
    with ui.row().classes('w-full items-stretch gap-4 flex-nowrap'):

        # ==========================================================
        # FIRST: LIVE ROBOT / PERCEPTION MONITORING
        # ==========================================================
        with ui.column().classes('w-full lg:w-1/2 min-w-0 gap-4 h-full'):

            # LIVE CAMERA — full width of the monitoring column
            with ui.card().classes('dashboard-card w-full'):
                with ui.row().classes('w-full items-center justify-between'):
                    ui.label('📷 LIVE CAMERA').classes('text-xl font-bold')
                    camera_status = ui.label('WAITING').classes(
                        'text-green-400 font-bold'
                    )
                camera_image = ui.image('/camera.mjpg').classes(
                    'w-full rounded-lg'
                ).style(
                    'width:100%; height:520px; '
                    'object-fit:contain; background:#020617;'
                )
                camera_info = ui.label(
                    f'Waiting for {CAMERA_TOPIC}'
                ).classes('text-sm text-gray-400')

            # Lower monitoring area:
            # LEFT  = Robot Status
            # RIGHT = Objects Detected + Object Position
            with ui.row().classes('w-full items-stretch gap-4 flex-nowrap'):

                with ui.card().classes('dashboard-card flex-1 min-w-0'):
                    ui.label('🤖 ROBOT STATUS').classes('text-xl font-bold')
                    nav_status = ui.label('Navigation: WAITING')
                    robot_pose = ui.label('Robot position: --')
                    target_label = ui.label('Target: --')
                    nav_distance = ui.label('Distance: --')

                with ui.column().classes('flex-1 min-w-0 gap-4'):

                    with ui.card().classes('dashboard-card w-full'):
                        ui.label('🔎 OBJECTS DETECTED').classes(
                            'text-xl font-bold'
                        )
                        detection_box = ui.column().classes('w-full gap-1')

                    with ui.card().classes('dashboard-card w-full'):
                        ui.label('📍 OBJECT POSITION').classes(
                            'text-xl font-bold'
                        )
                        object_name = ui.label(
                            'Object: --'
                        ).classes('text-lg font-bold')
                        object_frame = ui.label(
                            'Object selected'
                        ).classes('text-sm text-gray-400')

                        with ui.row().classes('w-full flex-wrap gap-2'):
                            ox = ui.label('X: --').classes('metric')
                            oy = ui.label('Y: --').classes('metric')
                            oz = ui.label('Z: --').classes('metric')
                            od = ui.label('Depth: --').classes('metric')

        # ==========================================================
        # SECOND: OPERATOR CONTROLS
        # ==========================================================
        with ui.column().classes('w-full lg:w-1/4 min-w-0 gap-4 h-full'):

            with ui.card().classes('dashboard-card w-full'):
                ui.label('🎯 OBJECT SELECTION').classes('text-xl font-bold')
                object_select = ui.select(
                    options=[],
                    label='Available detected objects',
                ).classes('w-full')
                selection_status = ui.label(
                    'Waiting for objects to be detected'
                ).classes('text-sm text-gray-400')
                navigate_btn = ui.button(
                    'Navigate to Selected Object',
                    icon='navigation',
                ).props('color=primary').classes('w-full')

            with ui.card().classes('dashboard-card w-full'):
                ui.label('📷 BARCODE SCANNING').classes('text-xl font-bold')
                barcode_scan_state = ui.label(
                    'Waiting for robot to reach the object'
                ).classes('text-sm text-gray-400')
                ui.label(
                    'The robot waits here after navigation. Scan the bottle '
                    'with the live camera first. If glare prevents scanning, '
                    'use the image fallback below.'
                ).classes('text-xs text-gray-400')
                barcode_upload = ui.upload(
                    label='Choose Barcode Image',
                    auto_upload=True,
                ).props('accept=image/*').classes('w-full')

                barcode_image_status = ui.label(
                    'No barcode image uploaded'
                ).classes('text-sm text-gray-400')

                scan_image_btn = ui.button(
                    'SCAN UPLOADED BARCODE IMAGE',
                    icon='document_scanner',
                ).props('color=secondary').classes('w-full')

                barcode_image_name = ui.label(
                    ''
                ).classes('text-xs text-gray-500')

            with ui.card().classes('dashboard-card w-full'):
                ui.label('✋ MANUAL PICKUP').classes('text-xl font-bold')
                pickup_state = ui.label(
                    'Waiting for barcode/product verification'
                ).classes('text-sm text-gray-400')
                ui.label(
                    'After the barcode is verified, place the bottle manually '
                    'on top of the robot.'
                ).classes('text-xs text-gray-400')
                pickup_btn = ui.button(
                    'LIVE ITEM RECEIVED',
                    icon='inventory_2',
                ).props('color=positive').classes('w-full')

            with ui.card().classes('dashboard-card w-full'):
                ui.label('🚚 DELIVERY TO CUSTOMER').classes('text-xl font-bold')
                customer_select = ui.select(
                    ['Customer 01', 'Customer 02', 'Billing Counter'],
                    value='Customer 01',
                    label='Destination',
                ).classes('w-full')
                customer_btn = ui.button(
                    'Navigate to Customer',
                    icon='local_shipping',
                ).classes('w-full')
                ui.label('Customer 01: X=2.44 m, Y=1.27 m').classes(
                    'text-xs text-gray-400'
                )

        # ==========================================================
        # THIRD: WORKFLOW + BILLING
        # ==========================================================
        with ui.column().classes('w-full lg:w-1/4 min-w-0 gap-4 h-full'):

            with ui.card().classes('dashboard-card w-full'):
                ui.label('🔄 WORKFLOW').classes('text-xl font-bold')
                workflow_state_label = ui.label(
                    'State: IDLE'
                ).classes('text-sm font-bold text-blue-300')
                workflow_labels = [ui.label() for _ in workflow_steps]

            with ui.card().classes('dashboard-card w-full'):
                ui.label('💳 BILLING INFORMATION').classes('text-xl font-bold')
                p_name = ui.label('Product: --').classes('text-lg font-bold')
                p_brand = ui.label('Brand: --')
                p_qty = ui.label('Quantity: --')
                p_barcode = ui.label('Barcode: --').classes('text-lg')
                p_price = ui.label('Price: --').classes('text-xl font-bold')
                p_status = ui.label('Waiting for barcode').classes(
                    'text-sm text-gray-400'
                )
                ui.separator()
                ui.label('Billing status').classes('font-bold')
                billing_state = ui.label('Not verified').classes(
                    'text-sm text-gray-400'
                )

    ui.separator()
    with ui.row().classes('w-full justify-center gap-3 flex-wrap'):
        start_btn = ui.button(
            'START WORKFLOW', icon='play_arrow'
        ).props('color=positive')
        pause_btn = ui.button(
            'PAUSE', icon='pause'
        ).props('color=warning')
        cancel_btn = ui.button('CANCEL', icon='cancel')
        stop_btn = ui.button(
            'EMERGENCY STOP', icon='stop'
        ).props('color=negative')
        complete_btn = ui.button(
            'COMPLETE DELIVERY', icon='check_circle'
        ).props('color=positive')

    async def barcode_image_uploaded(e):
        global uploaded_barcode_image, uploaded_barcode_filename

        try:
            # NiceGUI 3.x: upload data is in e.file, not e.content/e.name.
            uploaded_file = e.file
            content = uploaded_file.read()

            # Support NiceGUI versions where read() is awaitable.
            if inspect.isawaitable(content):
                content = await content

            if not content:
                uploaded_barcode_image = None
                barcode_image_status.text = 'Uploaded image is empty'
                return

            uploaded_barcode_image = bytes(content)
            uploaded_barcode_filename = uploaded_file.name

            barcode_image_name.text = (
                f'Loaded: {uploaded_barcode_filename} '
                f'({len(uploaded_barcode_image) / 1024:.1f} KB)'
            )
            barcode_image_status.text = (
                '✓ Image ready. Press SCAN UPLOADED BARCODE IMAGE.'
            )

            ui.notify(
                f'Barcode image loaded: {uploaded_barcode_filename}',
                type='positive',
            )

        except Exception as exc:
            uploaded_barcode_image = None
            barcode_image_status.text = f'Image upload failed: {exc}'
            ros.get_logger().error(
                f'Barcode image upload failed: {exc}'
            )
            ui.notify(
                f'Image upload failed: {exc}',
                type='negative',
            )


    barcode_upload.on_upload(barcode_image_uploaded)


    def scan_uploaded_barcode():
        global uploaded_barcode_image

        if not uploaded_barcode_image:
            ui.notify(
                'Upload a barcode image first.',
                type='warning',
            )
            return

        # This fallback is intended for the manual barcode stage.
        if workflow_state != 'SCANNING_BARCODE':
            ui.notify(
                'First arrive at the object and confirm Manual Pickup.',
                type='warning',
            )
            return

        barcode_image_status.text = 'Scanning uploaded image...'

        value, barcode_type, data = barcode_processor.scan_uploaded_image(
            uploaded_barcode_image
        )

        if not value:
            barcode_image_status.text = (
                'No barcode found. Try a sharper/cropped barcode image.'
            )
            ui.notify(
                'Barcode could not be decoded from the uploaded image.',
                type='negative',
            )
            return

        update_product_state(value, data, 'uploaded image')

        if data:
            update_workflow_state('BILLING')
            barcode_image_status.text = (
                f'✓ Barcode decoded: {value} ({barcode_type}) | '
                f'{data["brand"]} {data["quantity"]}'
            )
            ui.notify(
                f'Barcode verified: {data["name"]}. Billing information is ready.',
                type='positive',
            )
        else:
            barcode_image_status.text = (
                f'Barcode decoded: {value} ({barcode_type}), '
                'but no product record exists.'
            )
            ui.notify(
                f'Barcode {value} detected, but product is not in database.',
                type='warning',
            )


    scan_image_btn.on_click(scan_uploaded_barcode)


    def set_step(step):
        global current_step
        current_step = max(0, min(step, len(workflow_steps) - 1))
        for i, label in enumerate(workflow_labels):
            if i < current_step:
                label.text = f'✓  {workflow_steps[i]}'
                label.classes(replace='workflow-item workflow-complete')
            elif i == current_step:
                label.text = f'●  {workflow_steps[i]}'
                label.classes(replace='workflow-item workflow-active')
            else:
                label.text = f'○  {workflow_steps[i]}'
                label.classes(replace='workflow-item')

    # Make set_step available to update_workflow_state().
    globals()['_set_step'] = set_step
    set_step(0)


    def select_object(e):
        global selected_object, target_locked

        # Once navigation starts, the selected object is locked.
        if target_locked or workflow_state not in ('IDLE', 'OBJECT_SELECTION'):
            return

        value = e.value
        if not value:
            return

        selected_object = str(value)
        target_locked = False
        selection_status.text = f'Selected: {selected_object}'
        update_workflow_state('OBJECT_SELECTION')


    object_select.on_value_change(select_object)


    def send_object_goal():
        global navigation_status, navigation_target
        global navigation_distance, target_locked, workflow_state

        if not selected_object:
            selection_status.text = 'Select an object first.'
            return
        if target_locked:
            ui.notify(
                f'Navigation target "{selected_object}" is already locked.',
                type='warning',
            )
            return

        with lock:
            obj = dict(objects_3d.get(selected_object, {}))
            rx, ry = robot_x, robot_y

        if not obj:
            selection_status.text = f'No 3D position for "{selected_object}" yet.'
            return
        if obj.get('frame_id') != 'map':
            navigation_status = 'FRAME ERROR'
            selection_status.text = (
                f"Object is not in map frame yet. Current frame: {obj.get('frame_id', '--')}"
            )
            return

        goal = ros.nav.object_goal(obj, rx, ry)
        if goal is None:
            selection_status.text = 'Robot position unavailable.'
            return

        gx, gy, yaw, dist = goal
        target_locked = True
        navigation_target = selected_object
        navigation_distance = dist
        navigation_status = 'SENDING GOAL'
        update_workflow_state('NAVIGATING_TO_OBJECT')
        selection_status.text = (
            f'LOCKED: {selected_object} | Goal {gx:.2f}, {gy:.2f} | '
            f'stopping {STOP_DISTANCE:.2f} m before object'
        )

        def accepted(ok, _handle, _goal_info):
            global navigation_status, target_locked
            if ok:
                navigation_status = 'NAVIGATING'
            else:
                navigation_status = 'GOAL REJECTED'
                target_locked = False
                update_workflow_state('ERROR')

        def result(status):
            global navigation_status, target_locked
            if ros.nav.succeeded(status):
                navigation_status = 'ARRIVED - READY FOR MANUAL PICKUP'
                update_workflow_state('MANUAL_PICKUP')
            elif ros.nav.canceled(status):
                navigation_status = 'CANCELED'
                target_locked = False
                update_workflow_state('IDLE')
            else:
                navigation_status = f'FAILED ({status})'
                target_locked = False
                update_workflow_state('ERROR')

        future = ros.nav.navigate_to_object(
            obj, rx, ry, on_accepted=accepted, on_result=result
        )
        if future is None:
            navigation_status = 'NAV2 NOT AVAILABLE'
            target_locked = False
            update_workflow_state('ERROR')



    def pickup():
        global workflow_state

        if workflow_state != 'MANUAL_PICKUP':
            ui.notify(
                'Navigate to the object first, then place the bottle on the robot.',
                type='warning',
            )
            return

        update_workflow_state('NAVIGATING_TO_CUSTOMER')
        ui.notify(
            'Item received. Navigate to the customer location.',
            type='positive',
        )

    pickup_btn.on_click(pickup)

    # Replace these with your real map coordinates.
    CUSTOMER_GOALS = {
        # Customer location supplied for this workflow.
        'Customer 01': (2.44, 1.27, 0.0),
        'Customer 02': None,
        'Billing Counter': None,
    }


    def customer_nav():
        global navigation_status

        if workflow_state != 'NAVIGATING_TO_CUSTOMER':
            ui.notify(
                'Confirm manual pickup before navigating to the customer.',
                type='warning',
            )
            return

        destination = customer_select.value
        goal = CUSTOMER_GOALS.get(destination)
        if goal is None:
            ui.notify(
                f'Set map coordinates for {destination} in Gui.py first.',
                type='warning',
            )
            return

        gx, gy, yaw = goal
        update_workflow_state('NAVIGATING_TO_CUSTOMER')

        def accepted(ok, _handle):
            global navigation_status
            navigation_status = 'DELIVERING' if ok else 'CUSTOMER GOAL REJECTED'
            if not ok:
                update_workflow_state('ERROR')

        def result(status):
            global navigation_status
            if ros.nav.succeeded(status):
                navigation_status = 'CUSTOMER ARRIVED - READY FOR BARCODE'
                update_workflow_state('SCANNING_BARCODE')
            elif ros.nav.canceled(status):
                navigation_status = 'CUSTOMER NAV CANCELED'
            else:
                navigation_status = 'CUSTOMER NAV FAILED'

        future = ros.nav.navigate_to_customer(
            gx, gy, yaw, on_accepted=accepted, on_result=result
        )
        if future is None:
            navigation_status = 'NAV2 NOT AVAILABLE'
            update_workflow_state('ERROR')


    customer_btn.on_click(customer_nav)


    def complete_delivery():
        global navigation_status
        if workflow_state != 'BILLING':
            ui.notify('Barcode scan and billing must be completed first.', type='warning')
            return
        navigation_status = 'DELIVERY COMPLETE'
        update_workflow_state('DELIVERY_COMPLETE')
        ui.notify('Delivery completed successfully.', type='positive')

    complete_btn.on_click(complete_delivery)


    def emergency_stop():
        global navigation_status, target_locked
        ros.nav.stop()
        navigation_status = 'EMERGENCY STOP'
        target_locked = False
        update_workflow_state('ERROR')
        ui.notify(
            'Emergency stop: zero velocity published',
            type='negative',
        )
    stop_btn.on_click(emergency_stop)


    def cancel():
        global navigation_status, target_locked
        ros.nav.cancel()
        navigation_status = 'CANCELED'
        target_locked = False
        update_workflow_state('IDLE')
    cancel_btn.on_click(cancel)


    def pause():
        global navigation_status
        ros.nav.stop()
        navigation_status = 'PAUSED'
        # Pause does NOT reset the workflow or selected target.
        ui.notify(
            'Robot paused. Selected target remains locked.',
            type='warning',
        )

    pause_btn.on_click(pause)


    def start_workflow():
        global selected_object, target_locked
        global navigation_status, navigation_target, navigation_distance

        selected_object = None
        target_locked = False
        navigation_status = 'WAITING'

        global barcode_value, product_name, product_brand
        global product_quantity, product_price, product_status
        barcode_value = ''
        product_name = ''
        product_brand = ''
        product_quantity = ''
        product_price = None
        product_status = 'Waiting for barcode'
        navigation_target = 'None'
        navigation_distance = None

        update_workflow_state('IDLE')

        selection_status.text = (
            'Workflow started. Waiting for objects to be detected.'
        )

        ui.notify(
            'Workflow started.',
            type='positive',
        )

    start_btn.on_click(start_workflow)


    last_rendered_workflow_state = None

    def update():
        nonlocal last_rendered_workflow_state

        # ROS callbacks only change workflow_state/current_step.
        # This timer runs in the NiceGUI context and updates the UI safely.
        desired_step = WORKFLOW_STATES.get(workflow_state, 0)
        if workflow_state != last_rendered_workflow_state:
            set_step(desired_step)
            last_rendered_workflow_state = workflow_state

        workflow_state_label.text = f'State: {workflow_state}'

        # Keep operator controls synchronized with the workflow.
        navigate_btn.enabled = (
            workflow_state in ('IDLE', 'OBJECT_SELECTION')
            and selected_object is not None
            and not target_locked
        )
        scan_image_btn.enabled = workflow_state == 'SCANNING_BARCODE'
        pickup_btn.enabled = workflow_state == 'MANUAL_PICKUP'
        customer_btn.enabled = workflow_state == 'NAVIGATING_TO_CUSTOMER'
        object_select.enabled = (
            workflow_state in ('IDLE', 'OBJECT_SELECTION')
            and not target_locked
        )

        # Camera status only.
        # The actual image is served continuously by /camera.mjpg.
        with lock:
            frame_available = latest_frame is not None
            fc, last = frame_count, last_frame_time

        if frame_available:
            camera_status.text = '● ONLINE'
            camera_info.text = (
                f'{CAMERA_TOPIC} | 640×480 source | '
                f'display 960×720 | frames {fc} | '
                f'age {time.time()-last:.2f}s'
            )
        else:
            camera_status.text = '● WAITING'
            camera_info.text = f'Waiting for {CAMERA_TOPIC}'

        # Snapshot state
        with lock:
            ds, os3 = dict(detections), dict(objects_3d)
            rx, ry, yaw = robot_x, robot_y, robot_yaw
            bv, pn, pb, pq, pp, ps = barcode_value, product_name, product_brand, product_quantity, product_price, product_status

        # ------------------------------------------------------------
        # PERSISTENT OBJECT DETECTIONS
        # ------------------------------------------------------------
        # Ignore person/human detections completely.
        # Keep valid object classes visible for a few seconds if YOLO
        # temporarily misses a frame.
        now = time.time()

        for name, d in ds.items():
            if name.lower() in ('person', 'human'):
                continue

            persistent_detections[name] = {
                'last_seen': now,
            }

        # Remove objects that have not been seen for the memory duration.
        expired = [
            name for name, info in persistent_detections.items()
            if now - info['last_seen'] > DETECTION_MEMORY_SECONDS
        ]
        for name in expired:
            persistent_detections.pop(name, None)

        detection_box.clear()

        if persistent_detections:
            for name in sorted(persistent_detections):
                with detection_box:
                    with ui.row().classes(
                        'w-full detected-row items-center'
                    ):
                        ui.label(f'●  {name}').classes('font-bold')
        else:
            with detection_box:
                ui.label(
                    'No objects detected currently.'
                ).classes('text-gray-400')

        # ------------------------------------------------------------
        # OBJECT SELECTION
        # ------------------------------------------------------------
        # The first workflow stage is Object Detection. Once a detection
        # exists, advance to Object Selection. This is allowed ONLY while
        # the workflow is still idle, so new detections cannot reset a
        # running/locked workflow.
        # Combine 2D and 3D detections.
        # This is display/selection data only.
        # Use the short-term remembered detections for selection too.
        # Person/human is intentionally excluded.
        remembered_names = {
            name for name in persistent_detections
            if name.lower() not in ('person', 'human')
        }

        names = sorted(remembered_names | set(os3))

        # Never allow person/human into the selectable object list.
        names = [
            name for name in names
            if name.lower() not in ('person', 'human')
        ]

        if workflow_state == 'IDLE' and names:
            update_workflow_state('OBJECT_SELECTION')

        # IMPORTANT:
        # Do NOT automatically select names[0].
        # The user must explicitly choose the object.
        #
        # NiceGUI select widgets need set_options() to reliably refresh
        # the client-side option list.
        object_select.set_options(names, value=selected_object if selected_object in names else None)

        if target_locked and selected_object:
            selection_status.text = (
                f'🔒 Target locked: {selected_object}'
            )
        elif selected_object:
            selection_status.text = (
                f'Selected: {selected_object}'
            )
        elif names:
            selection_status.text = (
                f'{len(names)} object(s) available. Select a target.'
            )
        else:
            selection_status.text = 'Waiting for objects to be detected'

        # ONLY show the selected object in the 3D panel.
        # Never substitute an unrelated object while navigating.
        obj = os3.get(selected_object) if selected_object else None
        if obj:
            object_name.text = f"Object: {selected_object or '--'}"
            object_frame.text = (
                'Target locked' if target_locked else 'Object selected'
            )
            ox.text = f"X: {obj['x']:.3f} m"
            oy.text = f"Y: {obj['y']:.3f} m"
            oz.text = f"Z: {obj['z']:.3f} m"
            od.text = f"Depth: {obj['depth']:.3f} m"

        if rx is not None:
            robot_pose.text = f'Robot position: X={rx:.2f} m, Y={ry:.2f} m, Yaw={math.degrees(yaw):.1f}°'
        else:
            robot_pose.text = 'Robot position: unavailable'
        nav_status.text = f'Navigation: {navigation_status} | Workflow: {workflow_state}'
        target_label.text = f'Target: {navigation_target}'
        nav_distance.text = f'Distance: {navigation_distance:.2f} m' if navigation_distance is not None else 'Distance: --'

        p_barcode.text = f'Barcode: {bv or "--"}'
        p_name.text = f'Product: {pn or "--"}'
        p_brand.text = f'Brand: {pb or "--"}'
        p_qty.text = f'Quantity: {pq or "--"}'
        p_price.text = f'Price: ₹{pp:.2f}' if pp is not None else 'Price: --'
        p_status.text = ps
        if workflow_state == 'MANUAL_PICKUP':
            barcode_scan_state.text = 'Barcode scan will happen after customer navigation.'
            pickup_state.text = 'Place the bottle on the robot, then press LIVE ITEM RECEIVED.'
        elif workflow_state == 'SCANNING_BARCODE':
            barcode_scan_state.text = 'Scanning barcode... Use image fallback if glare prevents detection.'
            pickup_state.text = 'Waiting for barcode verification.'
        elif workflow_state == 'BILLING':
            barcode_scan_state.text = '✓ Barcode and product verified.'
            pickup_state.text = '✓ Billing information verified.'
        elif workflow_state == 'NAVIGATING_TO_OBJECT':
            barcode_scan_state.text = 'Waiting: robot is navigating to the selected object.'
            pickup_state.text = 'Waiting for robot to arrive.'
        elif workflow_state == 'DELIVERY_COMPLETE':
            barcode_scan_state.text = '✓ Product delivered.'
            pickup_state.text = '✓ Delivery complete.'
        else:
            barcode_scan_state.text = 'Barcode scan starts after customer arrival.'
            pickup_state.text = 'Waiting for object navigation.'

        billing_state.text = (
            'Billing verified — product ready for handover'
            if workflow_state in ('BILLING', 'DELIVERY_COMPLETE')
            else 'Not verified'
        )

        ros_status.text = '● ROS ONLINE'
        ros_status.classes(replace='text-green-400 text-lg font-bold')

    ui.timer(0.25, update)



# ============================================================
# SMOOTH DASHBOARD CAMERA STREAM
# ============================================================

def make_dashboard_frame():
    """Create a dashboard-friendly 960x720 frame from the 640x480 ROS image."""
    with lock:
        frame = latest_frame.copy() if latest_frame is not None else None

    if frame is None:
        return None

    # Source is normally 640x480 (4:3). Keep the aspect ratio.
    frame = cv2.resize(
        frame,
        (DISPLAY_WIDTH, DISPLAY_HEIGHT),
        interpolation=cv2.INTER_CUBIC,
    )

    # Mild dashboard-side sharpening.
    # This does NOT change anything on the robot/camera side.
    blurred = cv2.GaussianBlur(frame, (0, 0), 1.0)
    enhanced = cv2.addWeighted(
        frame, 1.18,
        blurred, -0.18,
        0,
    )

    ok, encoded = cv2.imencode(
        '.jpg',
        enhanced,
        [
            cv2.IMWRITE_JPEG_QUALITY,
            JPEG_STREAM_QUALITY,
        ],
    )

    if not ok:
        return None

    return encoded.tobytes()


@app.get('/camera.mjpg')
def camera_mjpeg():
    def generate():
        last_sent_count = -1
        frame_interval = 1.0 / CAMERA_STREAM_FPS

        while True:
            start = time.time()

            with lock:
                current_count = frame_count

            # Wait for a new ROS frame instead of repeatedly sending
            # the same image.
            if current_count == last_sent_count:
                time.sleep(0.005)
                continue

            jpg = make_dashboard_frame()

            if jpg is not None:
                last_sent_count = current_count

                yield (
                    b'--frame\r\n'
                    b'Content-Type: image/jpeg\r\n'
                    b'Cache-Control: no-cache, no-store, must-revalidate\r\n'
                    b'Pragma: no-cache\r\n'
                    b'Expires: 0\r\n'
                    b'\r\n'
                    + jpg
                    + b'\r\n'
                )

            elapsed = time.time() - start
            if elapsed < frame_interval:
                time.sleep(frame_interval - elapsed)

    return StreamingResponse(
        generate(),
        media_type='multipart/x-mixed-replace; boundary=frame',
        headers={
            'Cache-Control': 'no-cache, no-store, must-revalidate',
            'Pragma': 'no-cache',
            'Expires': '0',
        },
    )

ui.run(host='0.0.0.0', port=8080, title='Robot Delivery System', reload=False)
