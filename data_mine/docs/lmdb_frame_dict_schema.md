# LMDB 单帧 `dict` 完整字段结构树

> 数据源示例：`/mnt/cpfs_a800_large/workspace/gac_wengmaonan_ws/cache_update_lmdbs/UptMap261110_T68_Dataset_HQClips/new_clear_train_lmdb_2/data.mdb`
>
> 反序列化链路：`LMDB Key (b'0' ~ b'N-1')` $\rightarrow$ `msgpack.unpackb(raw, raw=True)` $\rightarrow$ `zstandard.decompress(...)` $\rightarrow$ `pickle.loads(...)` $\rightarrow$ `frame_dict (dict)`

---

## 1. 单帧 `dict` 完整字段结构树（9 个顶层 Key）

每帧反序列化后是一个含 **9 个顶层 Key** 的字典（极少数帧不含 `pixel_wise_depths` 时为 8 个 Key），完整层级、类型与真实取值示例如下：

```text
frame_dict (dict)
├── tokens                              # 【身份与时间戳】dict (4 keys)
│   ├── scene_token                     # str, 场景唯一标识，如 'GACRT022_1756902114'
│   ├── clip_id                         # str, Clip UUID，如 '21ea4cb6-0f46-5e96-9f2a-78d499e54dc0'
│   ├── frame_token                     # str, '{scene_token}_{timestamp}'
│   └── timestamp                       # int, UTC 纳秒时间戳 (1e9 量级，相邻帧标准间隔 500_000_000 ns = 0.5s / 2Hz)
│
├── sensor                              # 【传感器数据索引】dict (5 keys)
│   ├── video_info                      # ★ 真正可用的多视角视频源（磁盘 100% 存在）
│   │   ├── video_path                  # str, '.../clips/<clip_id>/video/<clip_id>_virtual_camera_2hz.mp4' (3072x1536, 40帧)
│   │   └── video_id                    # int, 当前样本在该 mp4 中的精确帧索引 (0 ~ 39)
│   ├── cameras                         # dict (12 keys), 12 路虚拟相机元信息
│   │   │                               # 含: front_wide_110, front_wide_60, front_wide_30, front_narrow_30, front_narrow_20,
│   │   │                               #     left_front_99, right_front_99, back_50, left_back_99, right_back_99, left_back_30, right_back_30
│   │   └── <cam_name>                  # dict (4 keys)
│   │       ├── path                    # str, 原始 .jpg 路径（⚠️ 磁盘已不存，图像已打包进 video_info.video_path）
│   │       ├── undist_path             # str, 去畸变 .jpg 路径（⚠️ 磁盘已不存）
│   │       ├── exposure                # str, 曝光状态，如 'exposure normal' | 'underexposure'
│   │       └── artifact                # str, 图像伪影/质量标记，如 'normal'
│   ├── radar                           # dict (3 keys), 内嵌毫米波雷达目标信息: fr_radarIn / rlr_radarIn / rrr_radarIn
│   │   └── <radar_name>                # dict (3 keys)
│   │       ├── sensor_stamp            # int, 毫秒级时间戳
│   │       ├── radar_state             # dict (9 keys), 含 NumOfObjects, SensorType, ObjectMeaTimestamp_1/2 等
│   │       └── radar_objects           # list[dict], 目标级属性 (ObjectID, ObjectDx/Dy, ObjectVx/Vy, ObjectAx/Ay, ObjRCS 等)
│   ├── lidar                           # dict (2 keys): pandar128 / AT128
│   │   └── <lidar_name>.path           # str, 点云 .pcd 路径（⚠️ 磁盘已清理）
│   └── fisheyecameras                  # dict (4 keys): fisheye_front / fisheye_back / fisheye_left / fisheye_right (path 均为 None)
│
├── calibration                         # 【相机标定与自车位姿】dict (5 keys)
│   ├── ego                             # dict (2 keys)
│   │   ├── ego2global                  # ★ ndarray (4, 4) float64, 自车系(x前 y左 z上) -> 全局 UTM 系位姿齐次矩阵
│   │   └── utm_zone                    # int, UTM 分带号，如 51
│   ├── cameras                         # dict (12 keys), 对应上述 12 路虚拟相机的内外参矩阵
│   │   └── <cam_name>                  # dict (4 keys)
│   │       ├── cam2img                 # ndarray (4, 4) float64, 相机内参矩阵
│   │       ├── cam2ego                 # list[list[float]] (4x4), 相机系 -> 自车系外参矩阵
│   │       ├── undist_cam2img          # list[list[float]] (4x4), 去畸变内参矩阵
│   │       └── undist_cam2ego          # list[list[float]] (4x4), 去畸变外参矩阵
│   ├── lidar                           # dict (2 keys): pandar128 / AT128 的 lidar2ego (4x4 list)
│   ├── fisheyecameras                  # dict (4 keys): cam2img / cam2ego 均为 None
│   └── calib_path                      # str, 原始标定目录路径（磁盘存在）
│
├── ground_truth                        # 【感知真值（此库专供静态建图）】dict (7 keys)
│   ├── map                             # ★ 静态感知 3D 矢量真值（clear 库内 gt_valid=True 占比 100%，版本 'AY7HQ'）
│   │   ├── gt_valid                    # bool, True
│   │   ├── gt_version                  # str, 'AY7HQ' (融合 HQ / SDPRO 真值)
│   │   ├── upd_time                    # str, 真值更新时间，如 '2026-11-11 13:54:36'
│   │   ├── visible_mask                # ndarray (M, 2) int64, 可见区域网格点坐标
│   │   ├── ego_info                    # None
│   │   ├── drivable_polygons_valid     # bool, False
│   │   ├── drivable_polygons_points    # None
│   │   └── annos                       # dict: {'CAMERA_FRONT_WIDE': {'cam_annos': [], 'ego_annos': list[dict]}}
│   │       └── CAMERA_FRONT_WIDE
│   │           ├── cam_annos           # list (空列表 [])
│   │           └── ego_annos           # list[dict], 自车系(约 ±200m) 3D 矢量要素列表，单实例结构如下：
│   │               └── [i]             # dict (10 keys)
│   │                   ├── category            # str: 'lane' | 'curb' | 'centerline' | 'stopline' | 'crosswalk'
│   │                   ├── polyline3d          # list[{'x': float, 'y': float, 'z': float}], 3D 折线点序列
│   │                   ├── polyline3d_type     # list[int], 逐点类型标记
│   │                   ├── instance            # str, 实例 ID，如 '13835058060727531323'
│   │                   ├── merged_instance     # list[str], 合并前原始实例 ID 列表
│   │                   ├── name                # str
│   │                   ├── attributes          # dict: {'color': 'white'|'yellow'|'none',
│   │                   │                       #        'line_type': 'solid'|'dash'|'double-solid'|'double-dash'|'solid-dash'|'dash-solid'|'none',
│   │                   │                       #        'line_subclass': str, 'group_id': str}
│   │                   ├── predecessor         # list, 前驱拓扑实例 ID
│   │                   ├── successor           # list, 后继拓扑实例 ID
│   │                   └── bound_properties    # list
│   ├── localization                    # dict (6 keys), 定位状态与粗/精位姿
│   │   ├── coarse_ego2global           # ndarray (4, 4) float64
│   │   ├── fine_ego2global             # ndarray (4, 4) float64
│   │   ├── ins_status                  # int
│   │   ├── gps_fix_info                # int
│   │   ├── rtk_state_code              # int
│   │   └── prior_map_path              # str
│   ├── mark                            # dict (4 keys), 路面箭头/标识真值（此库 gt_valid=False，ego_annos 为空）
│   └── 3d_detection / tlsr / topo / nolabelzone_info   # 均为 None
│
├── tags                                # ★ 【粗粒度时段级场景标签】dict
│   └── <TagName>                       # list[{'start_time': 'YYYYMMDDHHMMSS', 'end_time': 'YYYYMMDDHHMMSS'}] (北京时间秒级字符串)
│                                       # 常见标签: 'CrossRoads', 'MajorIntersection', 'RightTurnLane', 'Uturn',
│                                       #          'Bend', 'StraightPath', 'CityExpress', 'Expressway', 'TrafficLights',
│                                       #          'LightRain', 'LightsAtNight', 'NewAndOldLaneMarkings' 等
│
├── pixel_wise_depths                   # str, 激光下采样投影深度 .npz 路径（磁盘存在；极少数帧无此键）
├── is_key_frame                        # bool, 全库恒为 True
├── sweeps                              # None
└── tmc_pixel_wise_depths               # None
```

---

## 2. 补充说明：`sensor.video_info` 九宫格图像布局与字段对齐要点

1. **多视角九宫格拼接布局（`3072 × 1536`，`3 × 3` 网格，单格 `1024 × 512`）**：
   - `(0, 0)`：`front_wide_110`（前视广角 110°）
   - `(0, 1)`：`front_wide_30`（前视裁切 30°）
   - `(0, 2)`：`front_narrow_30`（前视长焦 30°）
   - `(1, 0)`：`left_front_99`（左前视）
   - `(1, 1)`：`right_front_99`（右前视）
   - `(1, 2)`：`back_50`（后视）
   - `(2, 0)`：`left_back_99`（左后视）
   - `(2, 1)`：`right_back_99`（右后视）
   - `(2, 2)`：全黑空置块
2. **视频帧索引对齐**：清洗库可能剔除个别无效帧，读取 MP4 时必须使用 `sensor['video_info']['video_id']` 定位帧号，不可直接用同一 `scene_token` 下的局部序号代替。
3. **时间戳与 `tags` 时区对齐**：`tokens['timestamp']` 为 UTC 纳秒整数，除以 `1e9` 并转为东八区（`UTC+8`）格式化为 `YYYYMMDDHHMMSS` 后，即可与 `tags[<TagName>][i]['start_time' / 'end_time']` 直接做区间匹配。
