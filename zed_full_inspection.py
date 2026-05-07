#!/usr/bin/env python3
"""
ZED 摄像头全面检查脚本
- 设备信息、固件版本、序列号
- 相机标定参数（内参、外参、畸变）
- 彩色图像（左/右/并排）
- 深度图（伪彩色 + 原始16位）
- 置信度图 / 法线图
- 点云（XYZ + XYZRGBA）→ PLY 文件
- IMU（加速度、角速度、姿态）
- 气压计
- 各传感器采样率、量程、噪声密度等元数据
- 统计信息文本报告

所有输出写入脚本所在目录的 zed_inspection_output/ 子目录。
"""

import os
import sys
import json
import time
import datetime
import numpy as np

try:
    import pyzed.sl as sl
except ImportError:
    sys.exit("[ERROR] pyzed.sl 未安装，请先安装 ZED Python API。")

try:
    import cv2
except ImportError:
    sys.exit("[ERROR] OpenCV 未安装，请运行 pip install opencv-python-headless。")

# ─── 输出目录 ────────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TIMESTAMP = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
OUT_DIR = os.path.join(SCRIPT_DIR, f"zed_inspection_output_{TIMESTAMP}")
os.makedirs(OUT_DIR, exist_ok=True)
print(f"[INFO] 输出目录: {OUT_DIR}")

LOG_FILE = os.path.join(OUT_DIR, "inspection_report.txt")
log_lines = []

def log(msg: str):
    print(msg)
    log_lines.append(msg)

def save_log():
    with open(LOG_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines))
    print(f"[INFO] 报告已写入: {LOG_FILE}")


# ─── 1. 枚举设备 ─────────────────────────────────────────────────────────────
log("=" * 70)
log(f"ZED 摄像头全面检查  {TIMESTAMP}")
log("=" * 70)

devices = sl.Camera.get_device_list()
log(f"\n[设备列表] 发现 {len(devices)} 台设备:")
if not devices:
    log("  未发现任何 ZED 设备，程序退出。")
    save_log()
    sys.exit(1)

for d in devices:
    log(f"  ID={d.id}  型号={d.camera_model}  路径={d.path}"
        f"  SN={d.serial_number}  状态={d.camera_state}")

# ─── 2. 打开摄像头 ────────────────────────────────────────────────────────────
log("\n[初始化] 正在打开第一台摄像头...")
cam = sl.Camera()

init_params = sl.InitParameters()
init_params.camera_resolution = sl.RESOLUTION.HD1080
init_params.camera_fps = 30
init_params.depth_mode = sl.DEPTH_MODE.NEURAL
init_params.coordinate_units = sl.UNIT.METER
init_params.depth_minimum_distance = 0.2
init_params.depth_maximum_distance = 20.0
init_params.enable_right_side_measure = True

err = cam.open(init_params)
if err != sl.ERROR_CODE.SUCCESS:
    log(f"[ERROR] 打开摄像头失败: {err}")
    save_log()
    sys.exit(1)
log(f"[初始化] 摄像头已成功打开")

# ─── 3. 摄像头信息 ───────────────────────────────────────────────────────────
info = cam.get_camera_information()
cc = info.camera_configuration
sc = info.sensors_configuration

log("\n" + "─" * 60)
log("[摄像头硬件信息]")
log(f"  型号          : {info.camera_model}")
log(f"  序列号        : {info.serial_number}")
log(f"  输入类型      : {info.input_type}")
log(f"  固件版本      : {cc.firmware_version}")
log(f"  分辨率        : {cc.resolution.width} x {cc.resolution.height}")
log(f"  帧率          : {cc.fps} FPS")

# ─── 4. 标定参数 ─────────────────────────────────────────────────────────────
log("\n" + "─" * 60)
log("[相机标定参数]")

cal = cc.calibration_parameters

def fmt_cam(name, c):
    log(f"  [{name}]")
    log(f"    分辨率   : {c.image_size.width} x {c.image_size.height}")
    log(f"    焦距     : fx={c.fx:.4f}  fy={c.fy:.4f}")
    log(f"    主点     : cx={c.cx:.4f}  cy={c.cy:.4f}")
    log(f"    H-FOV    : {c.h_fov:.2f}°  V-FOV={c.v_fov:.2f}°  D-FOV={c.d_fov:.2f}°")
    log(f"    畸变系数 : {np.array(c.disto).tolist()}")

fmt_cam("左目 (校正后)", cal.left_cam)
fmt_cam("右目 (校正后)", cal.right_cam)

baseline = cal.get_camera_baseline()
log(f"  双目基线       : {baseline*1000:.2f} mm")

cal_raw = cc.calibration_parameters_raw
log("  [原始 (未校正)]")
log(f"    左目 fx={cal_raw.left_cam.fx:.4f}  fy={cal_raw.left_cam.fy:.4f}")
log(f"    右目 fx={cal_raw.right_cam.fx:.4f}  fy={cal_raw.right_cam.fy:.4f}")

# ─── 5. 传感器元数据 ──────────────────────────────────────────────────────────
log("\n" + "─" * 60)
log("[传感器元数据]")
log(f"  传感器固件版本: {sc.firmware_version}")

def fmt_sensor(name, p):
    log(f"  [{name}]")
    log(f"    可用       : {p.is_available}")
    if p.is_available:
        log(f"    类型       : {p.sensor_type}")
        log(f"    单位       : {p.sensor_unit}")
        r = p.sensor_range
        log(f"    量程       : [{r[0]:.4f}, {r[1]:.4f}]")
        log(f"    采样率     : {p.sampling_rate:.2f} Hz")
        log(f"    噪声密度   : {p.noise_density:.6f}")
        log(f"    随机游走   : {p.random_walk:.6f}")

fmt_sensor("加速度计", sc.accelerometer_parameters)
fmt_sensor("陀螺仪",   sc.gyroscope_parameters)
fmt_sensor("气压计",   sc.barometer_parameters)
fmt_sensor("磁力计",   sc.magnetometer_parameters)

# ─── 6. 暖机抓帧 ─────────────────────────────────────────────────────────────
log("\n[抓帧] 暖机 30 帧...")
rt = sl.RuntimeParameters()
rt.enable_fill_mode = True

for _ in range(30):
    cam.grab(rt)

# ─── 7. 采集一帧完整数据 ──────────────────────────────────────────────────────
log("[抓帧] 正在采集一帧完整数据...")
grab_err = cam.grab(rt)
if grab_err != sl.ERROR_CODE.SUCCESS:
    log(f"[ERROR] grab 失败: {grab_err}")
    cam.close()
    save_log()
    sys.exit(1)

frame_ts = cam.get_timestamp(sl.TIME_REFERENCE.IMAGE).get_milliseconds()
log(f"[抓帧] 成功，帧时间戳: {frame_ts} ms")

# ─── 8. 彩色图像 ─────────────────────────────────────────────────────────────
log("\n" + "─" * 60)
log("[图像] 采集彩色图像...")

def grab_view(view_enum, filename):
    mat = sl.Mat()
    cam.retrieve_image(mat, view_enum)
    img = mat.get_data()
    path = os.path.join(OUT_DIR, filename)
    cv2.imwrite(path, img)
    log(f"  已保存: {filename}  shape={img.shape}  dtype={img.dtype}")
    return img

img_left  = grab_view(sl.VIEW.LEFT,       "image_left.png")
img_right = grab_view(sl.VIEW.RIGHT,      "image_right.png")
grab_view(sl.VIEW.SIDE_BY_SIDE,          "image_side_by_side.png")
grab_view(sl.VIEW.LEFT_UNRECTIFIED,      "image_left_unrectified.png")
grab_view(sl.VIEW.RIGHT_UNRECTIFIED,     "image_right_unrectified.png")

# 灰度图
img_left_gray = cv2.cvtColor(img_left, cv2.COLOR_BGRA2GRAY) if img_left.shape[2] == 4 else cv2.cvtColor(img_left, cv2.COLOR_BGR2GRAY)
cv2.imwrite(os.path.join(OUT_DIR, "image_left_gray.png"), img_left_gray)
log(f"  已保存: image_left_gray.png  shape={img_left_gray.shape}")

# ─── 9. 深度图 ───────────────────────────────────────────────────────────────
log("\n" + "─" * 60)
log("[深度] 采集深度图...")

depth_mat = sl.Mat()
cam.retrieve_measure(depth_mat, sl.MEASURE.DEPTH)
depth_np = depth_mat.get_data()  # float32, 单位 m

# 有效像素统计
valid_mask = np.isfinite(depth_np) & (depth_np > 0)
valid_count = int(valid_mask.sum())
total_px = depth_np.size
log(f"  深度图 shape={depth_np.shape}  dtype={depth_np.dtype}")
log(f"  有效像素: {valid_count}/{total_px} ({100*valid_count/total_px:.1f}%)")
if valid_count > 0:
    d_valid = depth_np[valid_mask]
    log(f"  深度范围: min={d_valid.min():.3f}m  max={d_valid.max():.3f}m"
        f"  mean={d_valid.mean():.3f}m  median={np.median(d_valid):.3f}m  std={d_valid.std():.3f}m")

# 保存原始 float32 深度（.npy）
np.save(os.path.join(OUT_DIR, "depth_float32.npy"), depth_np)
log("  已保存: depth_float32.npy  (float32, 单位 m)")

# 保存 uint16 深度（mm）
depth_mm = np.clip(depth_np * 1000, 0, 65535).astype(np.uint16)
cv2.imwrite(os.path.join(OUT_DIR, "depth_uint16_mm.png"), depth_mm)
log("  已保存: depth_uint16_mm.png  (uint16, 单位 mm)")

# 深度伪彩色可视化
depth_vis = depth_np.copy()
depth_vis[~valid_mask] = 0
depth_norm = cv2.normalize(depth_vis, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
depth_color = cv2.applyColorMap(depth_norm, cv2.COLORMAP_JET)
cv2.imwrite(os.path.join(OUT_DIR, "depth_colormap_jet.png"), depth_color)
log("  已保存: depth_colormap_jet.png  (伪彩色可视化)")

# SDK 自带深度视图
grab_view(sl.VIEW.DEPTH,      "depth_view_sdk.png")
grab_view(sl.VIEW.DEPTH_RIGHT,"depth_view_right_sdk.png")

# ─── 10. 置信度图 ────────────────────────────────────────────────────────────
log("\n" + "─" * 60)
log("[置信度] 采集深度置信度图...")

conf_mat = sl.Mat()
cam.retrieve_measure(conf_mat, sl.MEASURE.CONFIDENCE)
conf_np = conf_mat.get_data()
log(f"  置信度图 shape={conf_np.shape}  dtype={conf_np.dtype}")
valid_conf = conf_np[np.isfinite(conf_np)]
if len(valid_conf):
    log(f"  置信度范围: min={valid_conf.min():.2f}  max={valid_conf.max():.2f}"
        f"  mean={valid_conf.mean():.2f}")
conf_norm = cv2.normalize(conf_np, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
cv2.imwrite(os.path.join(OUT_DIR, "confidence_gray.png"), conf_norm)
conf_color = cv2.applyColorMap(conf_norm, cv2.COLORMAP_PLASMA)
cv2.imwrite(os.path.join(OUT_DIR, "confidence_colormap.png"), conf_color)
log("  已保存: confidence_gray.png  confidence_colormap.png")

# ─── 11. 法线图 ──────────────────────────────────────────────────────────────
log("\n" + "─" * 60)
log("[法线] 采集表面法线图...")

normals_mat = sl.Mat()
cam.retrieve_measure(normals_mat, sl.MEASURE.NORMALS)
normals_np = normals_mat.get_data()  # XYZW float32
log(f"  法线图 shape={normals_np.shape}  dtype={normals_np.dtype}")
grab_view(sl.VIEW.NORMALS, "normals_view_sdk.png")
# 可视化：将 XYZ 映射到 RGB
normals_xyz = normals_np[:, :, :3].copy()
valid_n = np.all(np.isfinite(normals_xyz), axis=2)
normals_vis = np.zeros((*normals_xyz.shape[:2], 3), dtype=np.uint8)
normals_vis[valid_n] = ((normals_xyz[valid_n] + 1) / 2 * 255).astype(np.uint8)
cv2.imwrite(os.path.join(OUT_DIR, "normals_rgb.png"), normals_vis[:, :, ::-1])
log("  已保存: normals_view_sdk.png  normals_rgb.png")

# ─── 12. 点云 ────────────────────────────────────────────────────────────────
log("\n" + "─" * 60)
log("[点云] 采集点云数据...")

# XYZ 点云
xyz_mat = sl.Mat()
cam.retrieve_measure(xyz_mat, sl.MEASURE.XYZ)
xyz_np = xyz_mat.get_data()

# XYZRGBA 点云
xyzrgba_mat = sl.Mat()
cam.retrieve_measure(xyzrgba_mat, sl.MEASURE.XYZRGBA)
xyzrgba_np = xyzrgba_mat.get_data()

# 提取有效点
xyz_flat = xyz_np.reshape(-1, 4)
valid_pts = np.all(np.isfinite(xyz_flat[:, :3]), axis=1) & (xyz_flat[:, 2] > 0)
pts_valid = xyz_flat[valid_pts, :3]
log(f"  总点数: {xyz_flat.shape[0]}  有效点数: {pts_valid.shape[0]}")
if pts_valid.shape[0] > 0:
    log(f"  X 范围: [{pts_valid[:,0].min():.3f}, {pts_valid[:,0].max():.3f}] m")
    log(f"  Y 范围: [{pts_valid[:,1].min():.3f}, {pts_valid[:,1].max():.3f}] m")
    log(f"  Z 范围: [{pts_valid[:,2].min():.3f}, {pts_valid[:,2].max():.3f}] m")

# 保存 PLY（XYZ）
ply_path = os.path.join(OUT_DIR, "pointcloud_xyz.ply")
with open(ply_path, "w") as f:
    f.write("ply\nformat ascii 1.0\n")
    f.write(f"element vertex {pts_valid.shape[0]}\n")
    f.write("property float x\nproperty float y\nproperty float z\n")
    f.write("end_header\n")
    for p in pts_valid:
        f.write(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n")
log(f"  已保存: pointcloud_xyz.ply  ({pts_valid.shape[0]} 点)")

# 保存 XYZRGBA PLY
xyzrgba_flat = xyzrgba_np.reshape(-1, 4)
valid_rgba = np.all(np.isfinite(xyzrgba_flat[:, :3]), axis=1) & (xyzrgba_flat[:, 2] > 0)
pts_rgba = xyzrgba_flat[valid_rgba]
ply_rgba_path = os.path.join(OUT_DIR, "pointcloud_xyzrgba.ply")
with open(ply_rgba_path, "w") as f:
    f.write("ply\nformat ascii 1.0\n")
    f.write(f"element vertex {pts_rgba.shape[0]}\n")
    f.write("property float x\nproperty float y\nproperty float z\n")
    f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
    f.write("end_header\n")
    for p in pts_rgba:
        # 第4列的 float 字节中存的是 RGBA
        raw = int(p[3]) if np.isfinite(p[3]) else 0
        import struct
        try:
            rgba_bytes = struct.pack('I', raw & 0xFFFFFFFF)
            r, g, b = rgba_bytes[0], rgba_bytes[1], rgba_bytes[2]
        except Exception:
            r, g, b = 128, 128, 128
        f.write(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {r} {g} {b}\n")
log(f"  已保存: pointcloud_xyzrgba.ply  ({pts_rgba.shape[0]} 点)")

# 保存 numpy 原始点云
np.save(os.path.join(OUT_DIR, "pointcloud_xyz_raw.npy"), xyz_np)
log("  已保存: pointcloud_xyz_raw.npy")

# ─── 13. IMU & 传感器数据 ──────────────────────────────────────────────────────
log("\n" + "─" * 60)
log("[传感器数据] 采集 IMU / 气压计...")

sensors_data = sl.SensorsData()
cam.get_sensors_data(sensors_data, sl.TIME_REFERENCE.CURRENT)

imu = sensors_data.get_imu_data()
log(f"  IMU 可用         : {imu.is_available}")
if imu.is_available:
    acc = imu.get_linear_acceleration()
    gyr = imu.get_angular_velocity()
    acc_unc = imu.get_linear_acceleration_uncalibrated()
    gyr_unc = imu.get_angular_velocity_uncalibrated()
    pose = imu.get_pose()
    q = pose.get_orientation()
    qv = q.get()  # numpy array [x, y, z, w]
    log(f"  加速度 (校正后)  : X={acc[0]:+.4f}  Y={acc[1]:+.4f}  Z={acc[2]:+.4f}  m/s²")
    log(f"  加速度 (原始)    : X={acc_unc[0]:+.4f}  Y={acc_unc[1]:+.4f}  Z={acc_unc[2]:+.4f}  m/s²")
    log(f"  角速度 (校正后)  : X={gyr[0]:+.5f}  Y={gyr[1]:+.5f}  Z={gyr[2]:+.5f}  rad/s")
    log(f"  角速度 (原始)    : X={gyr_unc[0]:+.5f}  Y={gyr_unc[1]:+.5f}  Z={gyr_unc[2]:+.5f}  rad/s")
    log(f"  姿态四元数       : Ox={qv[0]:+.5f}  Oy={qv[1]:+.5f}  Oz={qv[2]:+.5f}  Ow={qv[3]:+.5f}")
    log(f"  有效采样率       : {imu.effective_rate:.2f} Hz")
    log(f"  时间戳           : {imu.timestamp.get_milliseconds()} ms")

baro = sensors_data.get_barometer_data()
log(f"  气压计可用       : {baro.is_available}")
if baro.is_available:
    log(f"  气压             : {baro.pressure:.2f} Pa  ({baro.pressure/100:.2f} hPa)")
    log(f"  相对高度         : {baro.relative_altitude:.3f} m")
    log(f"  有效采样率       : {baro.effective_rate:.2f} Hz")

# 采集多帧 IMU 数据写入 CSV
log("\n[传感器数据] 采集 100 帧 IMU 数据写入 CSV...")
csv_path = os.path.join(OUT_DIR, "imu_samples.csv")
with open(csv_path, "w") as csv_f:
    csv_f.write("ts_ms,acc_x,acc_y,acc_z,gyr_x,gyr_y,gyr_z\n")
    for _ in range(100):
        cam.grab(rt)
        sd = sl.SensorsData()
        cam.get_sensors_data(sd, sl.TIME_REFERENCE.CURRENT)
        im = sd.get_imu_data()
        if im.is_available:
            a = im.get_linear_acceleration()
            g = im.get_angular_velocity()
            ts = im.timestamp.get_milliseconds()
            csv_f.write(f"{ts},{a[0]:.6f},{a[1]:.6f},{a[2]:.6f},"
                        f"{g[0]:.6f},{g[1]:.6f},{g[2]:.6f}\n")
log(f"  已保存: imu_samples.csv")

# ─── 14. JSON 摘要 ────────────────────────────────────────────────────────────
log("\n" + "─" * 60)
log("[摘要] 生成 JSON 摘要文件...")

summary = {
    "inspection_time": TIMESTAMP,
    "sdk_version": "5.3.0",
    "device": {
        "model": str(info.camera_model),
        "serial_number": info.serial_number,
        "input_type": str(info.input_type),
    },
    "camera_config": {
        "firmware_version": cc.firmware_version,
        "resolution": {"width": cc.resolution.width, "height": cc.resolution.height},
        "fps": cc.fps,
    },
    "calibration": {
        "baseline_mm": round(baseline * 1000, 4),
        "left": {
            "fx": round(cal.left_cam.fx, 4),
            "fy": round(cal.left_cam.fy, 4),
            "cx": round(cal.left_cam.cx, 4),
            "cy": round(cal.left_cam.cy, 4),
            "h_fov": round(cal.left_cam.h_fov, 3),
            "v_fov": round(cal.left_cam.v_fov, 3),
            "disto": [round(float(v), 8) for v in cal.left_cam.disto],
        },
        "right": {
            "fx": round(cal.right_cam.fx, 4),
            "fy": round(cal.right_cam.fy, 4),
            "cx": round(cal.right_cam.cx, 4),
            "cy": round(cal.right_cam.cy, 4),
            "h_fov": round(cal.right_cam.h_fov, 3),
            "v_fov": round(cal.right_cam.v_fov, 3),
        },
    },
    "depth": {
        "valid_pixels": valid_count,
        "total_pixels": total_px,
        "valid_ratio": round(valid_count / total_px, 4),
        "min_m": round(float(d_valid.min()), 4) if valid_count else None,
        "max_m": round(float(d_valid.max()), 4) if valid_count else None,
        "mean_m": round(float(d_valid.mean()), 4) if valid_count else None,
        "median_m": round(float(np.median(d_valid)), 4) if valid_count else None,
        "std_m": round(float(d_valid.std()), 4) if valid_count else None,
    },
    "pointcloud": {
        "valid_points": int(pts_valid.shape[0]),
        "x_range": [round(float(pts_valid[:,0].min()),3), round(float(pts_valid[:,0].max()),3)] if pts_valid.shape[0] else None,
        "y_range": [round(float(pts_valid[:,1].min()),3), round(float(pts_valid[:,1].max()),3)] if pts_valid.shape[0] else None,
        "z_range": [round(float(pts_valid[:,2].min()),3), round(float(pts_valid[:,2].max()),3)] if pts_valid.shape[0] else None,
    },
    "imu": {
        "available": imu.is_available,
        "acceleration_m_s2": {k: round(v, 6) for k, v in zip("xyz", acc)} if imu.is_available else None,
        "angular_velocity_rad_s": {k: round(v, 6) for k, v in zip("xyz", gyr)} if imu.is_available else None,
        "orientation_quaternion": {k: round(float(v), 6) for k, v in zip("xyzw", qv)} if imu.is_available else None,
        "effective_rate_hz": round(imu.effective_rate, 2) if imu.is_available else None,
    },
    "barometer": {
        "available": baro.is_available,
        "pressure_pa": round(float(baro.pressure), 2) if baro.is_available else None,
        "relative_altitude_m": round(float(baro.relative_altitude), 4) if baro.is_available else None,
    },
    "sensors_firmware_version": sc.firmware_version,
    "sensors": {
        "accelerometer": {
            "available": sc.accelerometer_parameters.is_available,
            "sampling_rate_hz": sc.accelerometer_parameters.sampling_rate,
            "noise_density": sc.accelerometer_parameters.noise_density,
            "random_walk": sc.accelerometer_parameters.random_walk,
        },
        "gyroscope": {
            "available": sc.gyroscope_parameters.is_available,
            "sampling_rate_hz": sc.gyroscope_parameters.sampling_rate,
            "noise_density": sc.gyroscope_parameters.noise_density,
            "random_walk": sc.gyroscope_parameters.random_walk,
        },
        "barometer": {
            "available": sc.barometer_parameters.is_available,
            "sampling_rate_hz": sc.barometer_parameters.sampling_rate,
        },
        "magnetometer": {
            "available": sc.magnetometer_parameters.is_available,
        },
    },
    "output_files": sorted(os.listdir(OUT_DIR)),
}

json_path = os.path.join(OUT_DIR, "inspection_summary.json")
with open(json_path, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)
log(f"  已保存: inspection_summary.json")

# ─── 15. 关闭 ────────────────────────────────────────────────────────────────
cam.close()
log("\n[完成] 摄像头已关闭。")

log("\n" + "=" * 70)
log(f"全部输出文件 ({OUT_DIR}):")
for fn in sorted(os.listdir(OUT_DIR)):
    fpath = os.path.join(OUT_DIR, fn)
    size = os.path.getsize(fpath)
    log(f"  {fn:<45} {size:>10,} 字节")
log("=" * 70)

save_log()
print(f"\n[DONE] 检查完成，所有文件已写入: {OUT_DIR}")
