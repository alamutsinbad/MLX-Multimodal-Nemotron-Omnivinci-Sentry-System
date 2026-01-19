# Copyright © 2025 PhysicalAI Autonomous Vehicles Dataset Loader & Sentry System
# Integrates with OmniVinci multimodal model for Apple Silicon

"""
PhysicalAI Sentry - Multimodal Autonomous Vehicle Perception System

Integrates:
- NVIDIA PhysicalAI-Autonomous-Vehicles dataset
- OmniVinci multimodal vision model
- Nemotron Speech streaming ASR
- LiDAR/Radar sensor fusion

For local sentry/monitoring applications on Apple Silicon.
"""

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Tuple, List, Dict, Any, Generator, Union
from concurrent.futures import ThreadPoolExecutor
import asyncio

import mlx.core as mx
import mlx.nn as nn


@dataclass
class SensorConfig:
    """Configuration for sensor data loading."""
    
    # Camera settings
    cameras: List[str] = field(default_factory=lambda: [
        "camera_front_wide_120fov",
        "camera_cross_left_120fov", 
        "camera_cross_right_120fov",
        "camera_front_tele_30fov",
        "camera_rear_left_70fov",
        "camera_rear_right_70fov",
        "camera_rear_tele_30fov",
    ])
    camera_resolution: Tuple[int, int] = (1920, 1080)
    camera_fps: int = 30
    
    # LiDAR settings
    lidar_enabled: bool = True
    lidar_hz: int = 10
    
    # Radar settings
    radar_enabled: bool = True
    radar_config: str = "high"  # "NA", "low", "med", "high"
    
    # Audio settings (for sentry mode)
    audio_enabled: bool = True
    audio_sample_rate: int = 16000


@dataclass 
class ClipMetadata:
    """Metadata for a single clip in the dataset."""
    clip_id: str
    country: str
    month: int
    hour_of_day: int
    platform_class: str
    sensor_presence: Dict[str, bool] = field(default_factory=dict)


class PhysicalAIDataset:
    """
    Loader for NVIDIA PhysicalAI-Autonomous-Vehicles dataset.
    
    Dataset structure:
    - 310,895 clips of 20 seconds each
    - 7 cameras, 1 LiDAR, up to 10 radars
    - Parquet metadata for filtering
    - ZIP archives for sensor data
    
    Usage:
        dataset = PhysicalAIDataset("/path/to/dataset")
        
        # Filter by country
        us_clips = dataset.filter(country="United States")
        
        # Load a clip
        clip = dataset.load_clip("clip_uuid")
        
        # Stream frames
        for frame in dataset.stream_clip("clip_uuid"):
            process(frame)
    """
    
    def __init__(
        self,
        data_path: Union[str, Path],
        sensor_config: Optional[SensorConfig] = None
    ):
        self.data_path = Path(data_path)
        self.config = sensor_config or SensorConfig()
        
        # Load metadata
        self.metadata = self._load_metadata()
        self.sensor_presence = self._load_sensor_presence()
        
    def _load_metadata(self) -> Dict[str, ClipMetadata]:
        """Load clip metadata from parquet files."""
        metadata = {}
        
        metadata_path = self.data_path / "metadata" / "data_collection.parquet"
        if metadata_path.exists():
            try:
                import pyarrow.parquet as pq
                table = pq.read_table(metadata_path)
                df = table.to_pandas()
                
                for _, row in df.iterrows():
                    clip_id = row['clip_id']
                    metadata[clip_id] = ClipMetadata(
                        clip_id=clip_id,
                        country=row.get('country', 'Unknown'),
                        month=row.get('month', 0),
                        hour_of_day=row.get('hour_of_day', 0),
                        platform_class=row.get('platform_class', 'unknown')
                    )
            except ImportError:
                print("[WARNING] pyarrow not installed, metadata loading limited")
        
        return metadata
    
    def _load_sensor_presence(self) -> Dict[str, Dict[str, bool]]:
        """Load sensor presence information."""
        presence = {}
        
        presence_path = self.data_path / "metadata" / "sensor_presence.parquet"
        if presence_path.exists():
            try:
                import pyarrow.parquet as pq
                table = pq.read_table(presence_path)
                df = table.to_pandas()
                
                for _, row in df.iterrows():
                    clip_id = row['clip_id']
                    presence[clip_id] = {
                        col: bool(row[col]) 
                        for col in df.columns 
                        if col != 'clip_id'
                    }
            except ImportError:
                pass
        
        return presence
    
    def filter(
        self,
        country: Optional[str] = None,
        month: Optional[int] = None,
        hour_range: Optional[Tuple[int, int]] = None,
        has_radar: bool = False,
        radar_config: Optional[str] = None
    ) -> List[str]:
        """
        Filter clips based on criteria.
        
        Args:
            country: Filter by country name
            month: Filter by month (1-12)
            hour_range: Filter by hour range (start, end)
            has_radar: Only clips with radar data
            radar_config: Required radar config level
            
        Returns:
            List of matching clip IDs
        """
        matching = []
        
        for clip_id, meta in self.metadata.items():
            # Country filter
            if country and meta.country != country:
                continue
            
            # Month filter
            if month and meta.month != month:
                continue
            
            # Hour range filter
            if hour_range:
                if not (hour_range[0] <= meta.hour_of_day <= hour_range[1]):
                    continue
            
            # Radar filters
            if clip_id in self.sensor_presence:
                presence = self.sensor_presence[clip_id]
                
                if has_radar:
                    has_any_radar = any(
                        v for k, v in presence.items() 
                        if k.startswith('radar_')
                    )
                    if not has_any_radar:
                        continue
                
                if radar_config and presence.get('radar_config') != radar_config:
                    continue
            
            matching.append(clip_id)
        
        return matching
    
    def load_clip(self, clip_id: str) -> Dict[str, Any]:
        """
        Load all sensor data for a clip.
        
        Returns dict with keys:
        - cameras: Dict[camera_name, video_frames]
        - lidar: List of point clouds
        - radar: Dict[radar_name, point_clouds]
        - ego_motion: Ego pose trajectory
        - calibration: Sensor calibration data
        """
        clip_data = {
            'clip_id': clip_id,
            'metadata': self.metadata.get(clip_id),
            'cameras': {},
            'lidar': None,
            'radar': {},
            'ego_motion': None,
            'calibration': None
        }
        
        # Load camera data
        for camera in self.config.cameras:
            camera_data = self._load_camera(clip_id, camera)
            if camera_data is not None:
                clip_data['cameras'][camera] = camera_data
        
        # Load LiDAR
        if self.config.lidar_enabled:
            clip_data['lidar'] = self._load_lidar(clip_id)
        
        # Load radar
        if self.config.radar_enabled:
            clip_data['radar'] = self._load_radar(clip_id)
        
        # Load ego motion
        clip_data['ego_motion'] = self._load_ego_motion(clip_id)
        
        # Load calibration
        clip_data['calibration'] = self._load_calibration(clip_id)
        
        return clip_data
    
    def _load_camera(self, clip_id: str, camera_name: str) -> Optional[mx.array]:
        """Load camera video frames."""
        # Find the chunk containing this clip
        camera_dir = self.data_path / "camera" / camera_name
        
        # In practice, you'd decode the MP4 video
        # Placeholder for frame loading
        return None
    
    def _load_lidar(self, clip_id: str) -> Optional[List[mx.array]]:
        """Load LiDAR point clouds."""
        lidar_dir = self.data_path / "lidar" / "lidar_top_360fov"
        
        # Load parquet with Draco-encoded point clouds
        # Decode using DracoPy
        return None
    
    def _load_radar(self, clip_id: str) -> Dict[str, List[mx.array]]:
        """Load radar point clouds from all available radars."""
        radar_data = {}
        radar_dir = self.data_path / "radar"
        
        if not radar_dir.exists():
            return radar_data
        
        for radar_subdir in radar_dir.iterdir():
            if radar_subdir.is_dir():
                # Load radar parquet
                pass
        
        return radar_data
    
    def _load_ego_motion(self, clip_id: str) -> Optional[Dict]:
        """Load ego motion trajectory."""
        labels_dir = self.data_path / "labels" / "ego_motion"
        return None
    
    def _load_calibration(self, clip_id: str) -> Optional[Dict]:
        """Load sensor calibration (intrinsics and extrinsics)."""
        calib_dir = self.data_path / "calibration"
        return None
    
    def stream_clip(
        self,
        clip_id: str,
        fps: int = 10
    ) -> Generator[Dict[str, Any], None, None]:
        """
        Stream clip data frame-by-frame.
        
        Yields synchronized sensor data at specified FPS.
        """
        clip_data = self.load_clip(clip_id)
        
        # Calculate frame indices
        total_frames = 20 * fps  # 20 second clips
        
        for frame_idx in range(total_frames):
            timestamp = frame_idx / fps
            
            frame_data = {
                'timestamp': timestamp,
                'frame_idx': frame_idx,
                'clip_id': clip_id
            }
            
            # Sample cameras at frame time
            for camera_name, frames in clip_data['cameras'].items():
                if frames is not None:
                    cam_idx = int(timestamp * self.config.camera_fps)
                    if cam_idx < len(frames):
                        frame_data[camera_name] = frames[cam_idx]
            
            # Sample LiDAR (10Hz)
            if clip_data['lidar'] is not None:
                lidar_idx = int(timestamp * self.config.lidar_hz)
                if lidar_idx < len(clip_data['lidar']):
                    frame_data['lidar'] = clip_data['lidar'][lidar_idx]
            
            # Sample ego motion
            if clip_data['ego_motion'] is not None:
                frame_data['ego_pose'] = self._interpolate_ego(
                    clip_data['ego_motion'],
                    timestamp
                )
            
            yield frame_data
    
    def _interpolate_ego(self, ego_motion: Dict, timestamp: float) -> Dict:
        """Interpolate ego motion at given timestamp."""
        return {}


class SensorFusion(nn.Module):
    """
    Multi-sensor fusion module for combining camera, LiDAR, and radar data.
    
    Projects all sensors to a common BEV (Bird's Eye View) representation.
    """
    
    def __init__(
        self,
        camera_dim: int = 256,
        lidar_dim: int = 128,
        radar_dim: int = 64,
        fusion_dim: int = 512,
        bev_size: Tuple[int, int] = (200, 200),
        bev_resolution: float = 0.5  # meters per pixel
    ):
        super().__init__()
        
        self.bev_size = bev_size
        self.bev_resolution = bev_resolution
        
        # Camera feature encoder (per-camera)
        self.camera_encoder = nn.Sequential(
            nn.Conv2d(3, 64, 7, stride=2, padding=3),
            nn.BatchNorm(64),
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.BatchNorm(128),
            nn.ReLU(),
            nn.Conv2d(128, camera_dim, 3, stride=2, padding=1),
        )
        
        # Camera to BEV projection (learned)
        self.camera_to_bev = nn.Linear(camera_dim, bev_size[0] * bev_size[1])
        
        # LiDAR point cloud encoder
        self.lidar_encoder = PointNetEncoder(lidar_dim)
        
        # Radar encoder
        self.radar_encoder = nn.Sequential(
            nn.Linear(7, 64),  # x,y,z,vx,vy,vz,rcs
            nn.ReLU(),
            nn.Linear(64, radar_dim)
        )
        
        # Fusion network
        self.fusion = nn.Sequential(
            nn.Conv2d(camera_dim + lidar_dim + radar_dim, fusion_dim, 3, padding=1),
            nn.BatchNorm(fusion_dim),
            nn.ReLU(),
            nn.Conv2d(fusion_dim, fusion_dim, 3, padding=1),
            nn.BatchNorm(fusion_dim),
            nn.ReLU(),
        )
        
    def __call__(
        self,
        cameras: Dict[str, mx.array],
        lidar: Optional[mx.array] = None,
        radar: Optional[Dict[str, mx.array]] = None,
        calibration: Optional[Dict] = None
    ) -> mx.array:
        """
        Fuse multi-sensor data into BEV representation.
        
        Args:
            cameras: Dict of camera images (H, W, 3)
            lidar: (N, 4) point cloud [x, y, z, intensity]
            radar: Dict of radar point clouds
            calibration: Sensor calibration for projection
            
        Returns:
            (B, C, H_bev, W_bev) fused BEV features
        """
        B = 1  # Batch size
        H, W = self.bev_size
        
        # Process cameras
        camera_bev = mx.zeros((B, self.camera_encoder.layers[-1].weight.shape[0], H, W))
        for cam_name, cam_img in cameras.items():
            cam_features = self.camera_encoder(cam_img.reshape(1, *cam_img.shape))
            # Project to BEV using calibration
            # Simplified: use learned projection
            bev_proj = self.camera_to_bev(cam_features.reshape(B, -1))
            camera_bev = camera_bev + bev_proj.reshape(B, -1, H, W)
        
        # Process LiDAR
        if lidar is not None:
            lidar_bev = self._lidar_to_bev(lidar)
        else:
            lidar_bev = mx.zeros((B, 128, H, W))
        
        # Process radar
        if radar:
            radar_bev = self._radar_to_bev(radar)
        else:
            radar_bev = mx.zeros((B, 64, H, W))
        
        # Concatenate and fuse
        fused = mx.concatenate([camera_bev, lidar_bev, radar_bev], axis=1)
        fused = self.fusion(fused)
        
        return fused
    
    def _lidar_to_bev(self, points: mx.array) -> mx.array:
        """Convert LiDAR points to BEV feature map."""
        # Voxelize and encode
        return mx.zeros((1, 128, *self.bev_size))
    
    def _radar_to_bev(self, radar_data: Dict[str, mx.array]) -> mx.array:
        """Convert radar points to BEV feature map."""
        return mx.zeros((1, 64, *self.bev_size))


class PointNetEncoder(nn.Module):
    """Simple PointNet encoder for LiDAR point clouds."""
    
    def __init__(self, output_dim: int):
        super().__init__()
        
        self.mlp1 = nn.Sequential(
            nn.Linear(4, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, 256)
        )
        
        self.mlp2 = nn.Sequential(
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, output_dim)
        )
        
    def __call__(self, points: mx.array) -> mx.array:
        """
        Args:
            points: (N, 4) point cloud [x, y, z, intensity]
        Returns:
            (output_dim,) global feature
        """
        x = self.mlp1(points)
        x = mx.max(x, axis=0)  # Global max pooling
        x = self.mlp2(x)
        return x


class PhysicalAISentry(nn.Module):
    """
    Complete multimodal sentry system integrating:
    - OmniVinci vision-language model
    - Nemotron Speech streaming ASR
    - Sensor fusion (camera + LiDAR + radar)
    - Temporal reasoning
    
    For local autonomous monitoring applications.
    """
    
    def __init__(
        self,
        omnivinci_args,
        nemotron_args,
        fusion_dim: int = 512,
        temporal_dim: int = 256,
        num_temporal_layers: int = 4
    ):
        super().__init__()
        
        # Import model architectures
        from .omnivinci import Model as OmniVinciModel
        from .nemotron_speech import Model as NemotronModel
        
        # Vision-language model
        self.vision_model = OmniVinciModel(omnivinci_args)
        
        # Speech recognition
        self.speech_model = NemotronModel(nemotron_args)
        
        # Sensor fusion
        self.sensor_fusion = SensorFusion(fusion_dim=fusion_dim)
        
        # Temporal reasoning (transformer over time)
        self.temporal_encoder = nn.TransformerEncoder(
            num_layers=num_temporal_layers,
            dims=temporal_dim,
            num_heads=8,
            mlp_dims=temporal_dim * 4
        )
        
        # Fusion projection
        self.fusion_proj = nn.Linear(fusion_dim, temporal_dim)
        
        # Alert classification head
        self.alert_head = nn.Sequential(
            nn.Linear(temporal_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, 8)  # Alert types
        )
        
        # Object detection head
        self.detection_head = nn.Sequential(
            nn.Linear(temporal_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
        )
        
        # Scene description head (uses OmniVinci)
        self.description_proj = nn.Linear(temporal_dim, omnivinci_args.hidden_size)
        
    def __call__(
        self,
        cameras: Dict[str, mx.array],
        audio: Optional[mx.array] = None,
        lidar: Optional[mx.array] = None,
        radar: Optional[Dict[str, mx.array]] = None,
        calibration: Optional[Dict] = None,
        temporal_cache: Optional[List[mx.array]] = None
    ) -> Dict[str, Any]:
        """
        Process multimodal sensor data for sentry monitoring.
        
        Args:
            cameras: Multi-camera images
            audio: Audio waveform for speech recognition
            lidar: LiDAR point cloud
            radar: Radar point clouds
            calibration: Sensor calibration
            temporal_cache: Previous frame features for temporal reasoning
            
        Returns:
            Dict with:
            - alerts: Detected alert conditions
            - detections: Object detections
            - transcription: Speech transcription
            - scene_description: Natural language scene description
            - features: Fused features for caching
        """
        results = {}
        
        # 1. Sensor fusion (camera + LiDAR + radar)
        fused_features = self.sensor_fusion(
            cameras, lidar, radar, calibration
        )
        
        # Project to temporal dim
        B, C, H, W = fused_features.shape
        spatial_features = fused_features.reshape(B, C, -1).transpose(0, 2, 1)
        spatial_features = self.fusion_proj(spatial_features.mean(axis=1, keepdims=True))
        
        # 2. Temporal reasoning
        if temporal_cache is not None:
            temporal_input = mx.concatenate([
                mx.stack(temporal_cache, axis=1),
                spatial_features
            ], axis=1)
        else:
            temporal_input = spatial_features
        
        temporal_features = self.temporal_encoder(temporal_input)
        current_features = temporal_features[:, -1, :]
        
        # 3. Speech recognition (if audio provided)
        if audio is not None:
            # Extract mel features
            transcription, _ = self.speech_model.greedy_decode(audio)
            results['transcription'] = transcription
        
        # 4. Alert classification
        alert_logits = self.alert_head(current_features)
        results['alerts'] = mx.softmax(alert_logits, axis=-1)
        
        # 5. Object detection
        detection_features = self.detection_head(current_features)
        results['detection_features'] = detection_features
        
        # 6. Scene description (using OmniVinci)
        # Project features to vision model space
        vision_features = self.description_proj(current_features)
        # Could use for caption generation with OmniVinci
        results['vision_features'] = vision_features
        
        # Cache for next frame
        results['features'] = spatial_features
        
        return results
    
    def generate_description(
        self,
        cameras: Dict[str, mx.array],
        prompt: str = "Describe the current scene and any potential hazards:",
        max_tokens: int = 100
    ) -> str:
        """
        Generate natural language description of the scene.
        
        Uses OmniVinci vision-language model for description generation.
        """
        # Get front camera for primary view
        front_cam = cameras.get('camera_front_wide_120fov')
        if front_cam is None:
            front_cam = list(cameras.values())[0]
        
        # Use OmniVinci for description
        # This would integrate with the generate.py infrastructure
        return ""


class SentryAlertTypes:
    """Standard alert types for sentry monitoring."""
    
    NONE = 0
    PEDESTRIAN_CROSSING = 1
    VEHICLE_APPROACHING = 2
    OBSTACLE_DETECTED = 3
    UNUSUAL_ACTIVITY = 4
    TRAFFIC_VIOLATION = 5
    EMERGENCY_VEHICLE = 6
    WEATHER_HAZARD = 7


# CLI Integration
def create_sentry_cli():
    """Create MLX CLI commands for sentry system."""
    
    import argparse
    
    parser = argparse.ArgumentParser(
        description="PhysicalAI Sentry - Multimodal monitoring system"
    )
    
    subparsers = parser.add_subparsers(dest='command')
    
    # Dataset commands
    dataset_parser = subparsers.add_parser('dataset', help='Dataset operations')
    dataset_parser.add_argument('--path', type=str, required=True)
    dataset_parser.add_argument('--list', action='store_true')
    dataset_parser.add_argument('--filter-country', type=str)
    dataset_parser.add_argument('--filter-month', type=int)
    dataset_parser.add_argument('--has-radar', action='store_true')
    
    # Inference commands
    infer_parser = subparsers.add_parser('infer', help='Run sentry inference')
    infer_parser.add_argument('--model-path', type=str, required=True)
    infer_parser.add_argument('--clip-id', type=str)
    infer_parser.add_argument('--camera-source', type=str)
    infer_parser.add_argument('--audio-source', type=str)
    infer_parser.add_argument('--stream', action='store_true')
    
    # Live monitoring
    live_parser = subparsers.add_parser('live', help='Live monitoring mode')
    live_parser.add_argument('--model-path', type=str, required=True)
    live_parser.add_argument('--cameras', nargs='+', default=['0'])
    live_parser.add_argument('--microphone', action='store_true')
    live_parser.add_argument('--alert-threshold', type=float, default=0.7)
    
    return parser


async def run_live_sentry(
    model_path: str,
    camera_sources: List[str],
    enable_audio: bool = True,
    alert_threshold: float = 0.7
):
    """
    Run live sentry monitoring.
    
    Processes camera feeds and optional audio in real-time,
    generating alerts and scene descriptions.
    """
    print(f"[INFO] Starting live sentry monitoring...")
    print(f"[INFO] Model: {model_path}")
    print(f"[INFO] Cameras: {camera_sources}")
    print(f"[INFO] Audio enabled: {enable_audio}")
    
    # Load model
    # model = load_sentry_model(model_path)
    
    # Initialize camera capture
    # In production, use cv2 or similar
    
    # Main loop
    temporal_cache = []
    max_temporal_frames = 16
    
    while True:
        # Capture frame
        # frame = capture_cameras(camera_sources)
        
        # Process
        # results = model(
        #     cameras=frame,
        #     audio=audio_buffer if enable_audio else None,
        #     temporal_cache=temporal_cache
        # )
        
        # Update temporal cache
        # if results['features'] is not None:
        #     temporal_cache.append(results['features'])
        #     if len(temporal_cache) > max_temporal_frames:
        #         temporal_cache.pop(0)
        
        # Check alerts
        # for alert_type, prob in enumerate(results['alerts'][0]):
        #     if prob > alert_threshold:
        #         handle_alert(alert_type, prob)
        
        await asyncio.sleep(0.033)  # ~30 FPS


if __name__ == "__main__":
    parser = create_sentry_cli()
    args = parser.parse_args()
    
    if args.command == 'dataset':
        dataset = PhysicalAIDataset(args.path)
        
        if args.list:
            clips = dataset.filter(
                country=args.filter_country,
                month=args.filter_month,
                has_radar=args.has_radar
            )
            print(f"Found {len(clips)} matching clips")
            for clip_id in clips[:10]:
                print(f"  - {clip_id}")
            if len(clips) > 10:
                print(f"  ... and {len(clips) - 10} more")
    
    elif args.command == 'live':
        asyncio.run(run_live_sentry(
            args.model_path,
            args.cameras,
            args.microphone,
            args.alert_threshold
        ))
