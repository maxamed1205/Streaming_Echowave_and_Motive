#!/usr/bin/env python3
"""
Synchronisation temporelle avancée Image-Pose
=============================================

Ce module propose différentes stratégies pour synchroniser précisément
les images avec les poses OptiTrack malgré leurs fréquences différentes.
"""

import time
import numpy as np
from typing import Tuple, Optional, List, Deque
from collections import deque
from dataclasses import dataclass
import logging

LOG = logging.getLogger("sync")

@dataclass
class TimestampedPose:
    """Pose avec timestamp précis"""
    timestamp: float
    matrix: np.ndarray
    valid: bool
    frame_number: int = 0

class PoseInterpolator:
    """
    Interpolateur de poses pour synchronisation temporelle précise.
    
    Stratégies:
    1. Nearest: Prendre la pose la plus proche dans le temps
    2. Linear: Interpolation linéaire entre deux poses
    3. Predictive: Prédiction basée sur la vitesse
    """
    
    def __init__(self, buffer_size: int = 100, max_age_s: float = 0.1):
        self.buffer_size = buffer_size
        self.max_age_s = max_age_s
        self._pose_buffer: Deque[TimestampedPose] = deque(maxlen=buffer_size)
        
    def add_pose(self, timestamp: float, matrix: np.ndarray, valid: bool, frame_num: int = 0):
        """Ajoute une nouvelle pose au buffer avec timestamp"""
        pose = TimestampedPose(timestamp, matrix, valid, frame_num)
        self._pose_buffer.append(pose)
        
        # Tri pour maintenir l'ordre chronologique
        if len(self._pose_buffer) > 1 and pose.timestamp < self._pose_buffer[-2].timestamp:
            self._pose_buffer = deque(
                sorted(self._pose_buffer, key=lambda p: p.timestamp),
                maxlen=self.buffer_size
            )
    
    def get_synchronized_pose(self, target_timestamp: float, 
                            strategy: str = "nearest") -> Tuple[np.ndarray, bool]:
        """
        Retourne la pose synchronisée pour un timestamp donné.
        
        Args:
            target_timestamp: Timestamp cible (moment de capture d'image)
            strategy: "nearest", "linear", "predictive"
            
        Returns:
            (pose_matrix, is_valid)
        """
        
        if not self._pose_buffer:
            return np.eye(4, dtype=np.float32), False
            
        # Filtrer les poses trop anciennes
        current_time = time.time()
        valid_poses = [p for p in self._pose_buffer 
                      if (current_time - p.timestamp) <= self.max_age_s and p.valid]
        
        if not valid_poses:
            LOG.debug(f"Aucune pose valide dans la fenêtre {self.max_age_s}s")
            return np.eye(4, dtype=np.float32), False
            
        if strategy == "nearest":
            return self._nearest_pose(target_timestamp, valid_poses)
        elif strategy == "linear":
            return self._linear_interpolation(target_timestamp, valid_poses)
        elif strategy == "predictive":
            return self._predictive_pose(target_timestamp, valid_poses)
        else:
            raise ValueError(f"Stratégie inconnue: {strategy}")
    
    def _nearest_pose(self, target_ts: float, poses: List[TimestampedPose]) -> Tuple[np.ndarray, bool]:
        """Stratégie 1: Pose la plus proche temporellement"""
        closest_pose = min(poses, key=lambda p: abs(p.timestamp - target_ts))
        
        time_diff = abs(closest_pose.timestamp - target_ts)
        if time_diff > self.max_age_s:
            LOG.debug(f"Pose la plus proche trop éloignée: {time_diff:.3f}s")
            return np.eye(4, dtype=np.float32), False
            
        return closest_pose.matrix.astype(np.float32), True
    
    def _linear_interpolation(self, target_ts: float, poses: List[TimestampedPose]) -> Tuple[np.ndarray, bool]:
        """Stratégie 2: Interpolation linéaire entre deux poses"""
        
        # Trouver les deux poses encadrant le timestamp cible
        before_poses = [p for p in poses if p.timestamp <= target_ts]
        after_poses = [p for p in poses if p.timestamp >= target_ts]
        
        if not before_poses or not after_poses:
            # Fallback sur nearest
            return self._nearest_pose(target_ts, poses)
            
        pose_before = max(before_poses, key=lambda p: p.timestamp)
        pose_after = min(after_poses, key=lambda p: p.timestamp)
        
        # Si c'est la même pose
        if pose_before.timestamp == pose_after.timestamp:
            return pose_before.matrix.astype(np.float32), True
            
        # Interpolation linéaire
        dt = pose_after.timestamp - pose_before.timestamp
        if dt <= 0:
            return pose_before.matrix.astype(np.float32), True
            
        alpha = (target_ts - pose_before.timestamp) / dt
        alpha = np.clip(alpha, 0.0, 1.0)
        
        # Interpolation de position (simple)
        pos_before = pose_before.matrix[:3, 3]
        pos_after = pose_after.matrix[:3, 3]
        interpolated_pos = pos_before + alpha * (pos_after - pos_before)
        
        # Pour la rotation, on devrait faire de la SLERP, mais pour simplifier
        # on prend la rotation la plus proche
        if alpha < 0.5:
            result_matrix = pose_before.matrix.copy()
        else:
            result_matrix = pose_after.matrix.copy()
            
        result_matrix[:3, 3] = interpolated_pos
        
        LOG.debug(f"Interpolation: α={alpha:.3f}, dt={dt:.3f}ms")
        return result_matrix.astype(np.float32), True
    
    def _predictive_pose(self, target_ts: float, poses: List[TimestampedPose]) -> Tuple[np.ndarray, bool]:
        """Stratégie 3: Prédiction basée sur la vitesse récente"""
        
        if len(poses) < 2:
            return self._nearest_pose(target_ts, poses)
            
        # Prendre les deux poses les plus récentes
        recent_poses = sorted(poses, key=lambda p: p.timestamp)[-2:]
        pose1, pose2 = recent_poses
        
        dt = pose2.timestamp - pose1.timestamp
        if dt <= 0:
            return pose2.matrix.astype(np.float32), True
            
        # Calculer la vitesse
        velocity = (pose2.matrix[:3, 3] - pose1.matrix[:3, 3]) / dt
        
        # Prédire la position au timestamp cible
        time_extrapolation = target_ts - pose2.timestamp
        
        # Limiter l'extrapolation pour éviter les dérives
        if abs(time_extrapolation) > 0.05:  # 50ms max
            return self._nearest_pose(target_ts, poses)
            
        predicted_pos = pose2.matrix[:3, 3] + velocity * time_extrapolation
        
        # Utiliser la rotation de la pose la plus récente
        result_matrix = pose2.matrix.copy()
        result_matrix[:3, 3] = predicted_pos
        
        LOG.debug(f"Prédiction: Δt={time_extrapolation:.3f}ms, v={np.linalg.norm(velocity):.3f}")
        return result_matrix.astype(np.float32), True
    
    def get_stats(self) -> dict:
        """Statistiques du buffer de poses"""
        if not self._pose_buffer:
            return {"count": 0, "valid_count": 0, "time_span": 0.0}
            
        valid_poses = [p for p in self._pose_buffer if p.valid]
        timestamps = [p.timestamp for p in self._pose_buffer]
        
        return {
            "count": len(self._pose_buffer),
            "valid_count": len(valid_poses),
            "time_span": max(timestamps) - min(timestamps) if timestamps else 0.0,
            "frequency_hz": len(self._pose_buffer) / max(0.001, max(timestamps) - min(timestamps)) if len(timestamps) > 1 else 0.0
        }

# Exemple d'utilisation
if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG)
    
    interpolator = PoseInterpolator()
    
    # Simuler des poses à 120Hz
    base_time = time.time()
    for i in range(10):
        ts = base_time + i * (1/120)  # 120Hz
        pos = np.array([i*0.001, 0, 0])  # Mouvement linéaire
        matrix = np.eye(4)
        matrix[:3, 3] = pos
        interpolator.add_pose(ts, matrix, True, i)
    
    # Tester synchronisation pour timestamp intermédiaire
    target_ts = base_time + 4.5 * (1/120)  # Entre frame 4 et 5
    
    for strategy in ["nearest", "linear", "predictive"]:
        pose, valid = interpolator.get_synchronized_pose(target_ts, strategy)
        print(f"{strategy:10}: valid={valid}, pos={pose[:3,3]}")
    
    print("Stats:", interpolator.get_stats())