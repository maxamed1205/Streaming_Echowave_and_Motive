# optitrack/natnet_pose_source.py
import socket
import struct
import threading
import time
from typing import Optional, Tuple

import numpy as np
from pose_synchronizer import PoseInterpolator


def quat_pos_to_matrix(x, y, z, qx, qy, qz, qw) -> np.ndarray:
    """Convertit position + quaternion en matrice 4x4 (float32)."""
    # Quaternion normalisé (sécurité)
    norm = (qx*qx + qy*qy + qz*qz + qw*qw) ** 0.5
    if norm > 0:
        qx, qy, qz, qw = qx/norm, qy/norm, qz/norm, qw/norm

    # Matrice de rotation
    xx, yy, zz = qx*qx, qy*qy, qz*qz
    xy, xz, yz = qx*qy, qx*qz, qy*qz
    wx, wy, wz = qw*qx, qw*qy, qw*qz

    R = np.eye(4, dtype=np.float32)
    R[0, 0] = 1.0 - 2.0 * (yy + zz)
    R[0, 1] = 2.0 * (xy - wz)
    R[0, 2] = 2.0 * (xz + wy)

    R[1, 0] = 2.0 * (xy + wz)
    R[1, 1] = 1.0 - 2.0 * (xx + zz)
    R[1, 2] = 2.0 * (yz - wx)

    R[2, 0] = 2.0 * (xz - wy)
    R[2, 1] = 2.0 * (yz + wx)
    R[2, 2] = 1.0 - 2.0 * (xx + yy)

    # Convert position from meters (NatNet) to millimeters (Slicer)
    R[0, 3] = x * 1000.0
    R[1, 3] = y * 1000.0
    R[2, 3] = z * 1000.0
    return R


class NatNetPoseSource:
    """
    Listener NatNet simple qui garde en mémoire la dernière pose d'un rigid body.
    - écoute en UDP multicast
    - parse les paquets comme UDP_NatNetParser.py
    - stocke la dernière matrice 4x4 + timestamp
    """

    def __init__(
        self,
        rigid_body_id: Optional[int] = None,
        multicast_group: str = "239.255.42.99",
        port: int = 1511,
    ) -> None:
        self.multicast_group = multicast_group
        self.port = port
        self.rigid_body_id = rigid_body_id  # None => premier RB trouvé

        self._sock: Optional[socket.socket] = None
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

        self._lock = threading.Lock()
        self._latest_pose: Optional[np.ndarray] = None
        self._latest_ts: float = 0.0
        self._latest_valid: bool = False
        
        # Métadonnées essentielles du tracking
        self._latest_rb_id: Optional[int] = None
        self._latest_quaternion: Optional[Tuple[float, float, float, float]] = None
        self._latest_position: Optional[Tuple[float, float, float]] = None
        
        # Synchroniseur pour interpolation temporelle
        self._pose_interpolator = PoseInterpolator(buffer_size=200, max_age_s=0.2)

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._sock is not None:
            try:
                self._sock.close()
            except Exception:
                pass
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self._thread = None

    def _init_socket(self) -> socket.socket:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.bind(("", self.port))
        mreq = struct.pack("4sl", socket.inet_aton(self.multicast_group), socket.INADDR_ANY)
        sock.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, mreq)
        sock.settimeout(0.5)
        return sock

    def _loop(self) -> None:
        self._sock = self._init_socket()
        while not self._stop_event.is_set():
            try:
                data, addr = self._sock.recvfrom(32768)
            except socket.timeout:
                continue
            except OSError:
                break

            if len(data) < 16:
                continue

            try:
                msg_id, pkt_size = struct.unpack_from("HH", data, 0)
            except struct.error:
                continue

            # On garde seulement les paquets de rigid bodies
            if msg_id != 7:
                continue

            # Parsing minimal (inspiré de UDP_NatNetParser.py)
            try:
                frame_number = struct.unpack_from("I", data, 4)[0]
                offset = 8

                # Marker sets
                n_marker_sets = struct.unpack_from("I", data, offset)[0]
                offset += 4
                for _ in range(n_marker_sets):
                    # skip name string
                    while offset < len(data) and data[offset] != 0:
                        offset += 1
                    offset += 1
                    n_markers = struct.unpack_from("I", data, offset)[0]
                    offset += 4 + n_markers * 12

                # Unlabeled markers
                n_unlabeled = struct.unpack_from("I", data, offset)[0]
                offset += 4 + n_unlabeled * 12

                # Rigid bodies
                n_rigid = struct.unpack_from("I", data, offset)[0]
                offset += 4

                # on prend le premier RB valable ou celui avec l'ID demandé
                chosen_pose: Optional[Tuple[np.ndarray, bool]] = None

                for i in range(n_rigid):
                    rb_id = struct.unpack_from("I", data, offset)[0]
                    x, y, z = struct.unpack_from("fff", data, offset + 4)
                    qx, qy, qz, qw = struct.unpack_from("ffff", data, offset + 16)
                    offset_rb = offset + 32  # après ID + pos + rot

                    # n_rb_markers (optionnel / parfois corrompu)
                    n_rb_markers = 0
                    if offset_rb + 4 <= len(data):
                        n_rb_markers = struct.unpack_from("I", data, offset_rb)[0]

                    if n_rb_markers > 50 or offset_rb + 4 + n_rb_markers * 12 > len(data):
                        # skip markers
                        pass
                    else:
                        offset_rb += 4 + n_rb_markers * 12
                        offset_rb += n_rb_markers * 4 * 2

                    # mean error (optionnel)
                    mean_error = 0.0
                    if offset_rb + 4 <= len(data):
                        mean_error = struct.unpack_from("f", data, offset_rb)[0]
                        offset_rb += 4

                    params = 0
                    if offset_rb + 2 <= len(data):
                        params = struct.unpack_from("H", data, offset_rb)[0]
                        offset_rb += 2

                    tracking_valid = (params & 0x01) != 0

                    # Avancer l'offset principal pour RB suivant
                    offset = offset_rb

                    # Filtrage par ID si demandé
                    if self.rigid_body_id is not None and rb_id != self.rigid_body_id:
                        continue

                    pose_mat = quat_pos_to_matrix(x, y, z, qx, qy, qz, qw)
                    # Capturer les métadonnées essentielles
                    chosen_pose = (
                        pose_mat, 
                        tracking_valid, 
                        rb_id, 
                        (qx, qy, qz, qw), 
                        (x, y, z)
                    )

                    # si on avait demandé un ID précis, on peut sortir direct
                    if self.rigid_body_id is not None:
                        break

                if chosen_pose is not None:
                    pose_mat, valid, rb_id, quat, pos = chosen_pose
                    current_ts = time.time()
                    with self._lock:
                        self._latest_pose = pose_mat
                        self._latest_ts = current_ts
                        self._latest_valid = valid
                        # Stocker les métadonnées essentielles
                        self._latest_rb_id = rb_id
                        self._latest_quaternion = quat
                        self._latest_position = pos
                        
                        # Ajouter au synchroniseur pour interpolation
                        self._pose_interpolator.add_pose(
                            current_ts, pose_mat, valid, frame_number
                        )

            except struct.error:
                continue

    def get_latest_pose_matrix(
        self,
        max_age_s: float = 0.02,
    ) -> Tuple[np.ndarray, bool]:
        """
        Retourne (matrice 4x4, valid).
        - valid=False si pas de pose ou si trop ancienne ou tracking invalid.
        """
        with self._lock:
            if self._latest_pose is None:
                return np.eye(4, dtype=np.float32), False
            age = time.time() - self._latest_ts
            if age > max_age_s or not self._latest_valid:
                return self._latest_pose.astype(np.float32), False
            return self._latest_pose.astype(np.float32), True
    
    def get_synchronized_pose_matrix(
        self,
        target_timestamp: float,
        strategy: str = "linear",
        max_age_s: float = 0.1,
    ) -> Tuple[np.ndarray, bool]:
        """
        Retourne une pose synchronisée pour un timestamp précis.
        
        Args:
            target_timestamp: Timestamp cible (moment capture image)
            strategy: "nearest", "linear", "predictive"
            max_age_s: Age maximum acceptable
            
        Returns:
            (matrice 4x4, valid)
        """
        with self._lock:
            return self._pose_interpolator.get_synchronized_pose(
                target_timestamp, strategy
            )
    
    def get_latest_pose_complete(self, max_age_s: float = 0.1):
        """Retourne un objet Pose complet avec les métadonnées essentielles."""
        from core.types import Pose
        
        with self._lock:
            if self._latest_pose is None:
                return Pose(matrix=np.eye(4, dtype=np.float32), valid=False)
            
            age = time.time() - self._latest_ts
            valid = age <= max_age_s and self._latest_valid
            
            return Pose(
                matrix=self._latest_pose.astype(np.float32),
                valid=valid,
                rigid_body_id=self._latest_rb_id,
                quaternion=self._latest_quaternion,
                position=self._latest_position
            )
    
    def get_sync_stats(self) -> dict:
        """Statistiques de synchronisation"""
        with self._lock:
            return self._pose_interpolator.get_stats()
