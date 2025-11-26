import logging
import time
import threading
import numpy as np
import av
import cv2
import os
import sys
from typing import Optional, Callable, Any

from core.types import RawFrame, FrameMeta, Pose
from service.natnet_pose_source import NatNetPoseSource

# Import pour lecture simple des fichiers NRRD
try:
    import nrrd
    HAS_NRRD = True
except ImportError:
    HAS_NRRD = False
    LOG = logging.getLogger("igt.plus_client")
    LOG.warning("pynrrd non disponible - mode séquence désactivé")

LOG = logging.getLogger("igt.plus_client")

# Globals RTSP (protégés par un lock)
_rtsp_lock = threading.Lock()
_rtsp_container = None
_rtsp_stream = None


# ============================================================================
#  OUVERTURE RTSP (PyAV)
# ============================================================================
def _open_rtsp(rtsp_url: str) -> bool:
    global _rtsp_container, _rtsp_stream

    with _rtsp_lock:

        # Reset ancienne session
        if _rtsp_container is not None:
            try:
                _rtsp_container.close()
            except Exception:
                pass
            _rtsp_container = None
            _rtsp_stream = None

        try:
            LOG.warning(f"[RTSP] → tentative d'ouverture : {rtsp_url}")
            _rtsp_container = av.open(
                rtsp_url,
                options={
                    "rtsp_transport": "tcp",
                    "fflags": "nobuffer",
                    "timeout": "5000000",
                }
            )
        except Exception as e:
            LOG.error(f"[RTSP] Impossible d'ouvrir : {e}")
            _rtsp_container = None
            return False

        try:
            _rtsp_stream = next(s for s in _rtsp_container.streams if s.type == "video")
        except StopIteration:
            LOG.error("[RTSP] Aucun flux vidéo trouvé dans le container")
            _rtsp_stream = None
            return False

        LOG.info(
            f"[RTSP] Flux vidéo initialisé: "
            f"{_rtsp_stream.codec_context.width}x{_rtsp_stream.codec_context.height}"
        )

        return True

# ============================================================================
#  THREAD RX PRINCIPAL
# ============================================================================
def run_plus_client(
    mailbox,
    stop_event,
    host,
    port,
    stats_cb: Optional[Callable] = None,
    event_cb: Optional[Callable] = None,
    rx_ready_event: Optional[Any] = None,
    config: Optional[Any] = None,
    *,
    obs_streams: bool = False,
    rtsp_url: str = "rtsp://localhost:8554/live/obs",
    natnet_enabled: bool = True,
    natnet_rigid_body_id: Optional[int] = None,
    natnet_multicast_group: str = "239.255.42.99",
    natnet_port: int = 1511
) -> None:
    """Thread RX : client IGTLink vers PlusServer.

    # - Reçoit des messages IMAGE (et plus tard TRANSFORM),
    # - Empile les RawFrame dans la mailbox (file d'entrEe de la passerelle),
    # - Appelle stats_cb(fps, ts) toutes les 2 secondes si fourni,
    # - Appelle event_cb('rx_connect', {...}) / ('rx_disconnect', {...}) pour notifier les connexions.
    # - Signale rx_ready_event quand une frame est ajoutEe à la mailbox.
    # """
    LOG.info(f"[RX] Thread démarré (RTSP mode = {obs_streams})")

    frame_id = 0
    
    # Variables pour mode séquence NRRD (plus simple)
    nrrd_data = None
    nrrd_current_frame = 0
    nrrd_num_frames = 0
    
    # a) Initialisation du NatNetPoseSource
    natnet_pose_source = None
    if natnet_enabled:
        try:
            natnet_pose_source = NatNetPoseSource(
                rigid_body_id=natnet_rigid_body_id,
                multicast_group=natnet_multicast_group,
                port=natnet_port
            )
            natnet_pose_source.start()
            LOG.info(f"[NatNet] Pose source démarré (RigidBody ID={natnet_rigid_body_id})")
        except Exception as e:
            LOG.error(f"[NatNet] Impossible de démarrer le pose source: {e}")
            natnet_pose_source = None
    
    if event_cb:
        try:
            event_cb("rx_connect", {"host": host, "port": port})
        except Exception:
            LOG.exception("event_cb a échoué lors de rx_connect")

    # Première tentative d'ouverture
    if obs_streams:
        if not _open_rtsp(rtsp_url):
            time.sleep(1.0)
    # ----------------------------------------------------------------------
    # BOUCLE RX
    # ----------------------------------------------------------------------
    while not stop_event.is_set():
        t_start = time.time()
        if obs_streams:
            global _rtsp_container, _rtsp_stream
            if _rtsp_container is None or _rtsp_stream is None:
                if not _open_rtsp(rtsp_url):
                    time.sleep(0.5)
                    continue

            frame = None
            # lecture paquet → frame
            try:
                for packet in _rtsp_container.demux(_rtsp_stream):
                    frames = packet.decode()
                    if frames:
                        frame = frames[0]
                        break
            except Exception as e:
                LOG.warning(f"[RTSP] Erreur de décodage : {e}")
                if not _open_rtsp(rtsp_url):
                    time.sleep(0.2)
                continue

            # if frame is None:
            #     time.sleep(0.001)
            #     continue

            # Conversion image
            try:
                img = frame.to_ndarray(format="rgb24")
                # =============================================
                # 🔥 APPLY CROP + RESIZE (from GatewayConfig)
                # =============================================
                if config is not None:
                    # --- CROP ---
                    if (config.rtsp_crop_width > 0 and config.rtsp_crop_height > 0 ):
                        try:
                            x1 = config.rtsp_crop_x
                            y1 = config.rtsp_crop_y
                            x2 = x1 + config.rtsp_crop_width
                            y2 = y1 + config.rtsp_crop_height
                            img = img[y1:y2, x1:x2]
                        except Exception as e:
                            LOG.error(f"[RTSP] Erreur crop: {e}")
                    # --- RESIZE ---
                    if (config.rtsp_resize_width > 0 and config.rtsp_resize_height > 0):
                        try:
                            img = cv2.resize(img,(config.rtsp_resize_width, config.rtsp_resize_height),interpolation=cv2.INTER_AREA)
                        except Exception as e:
                            LOG.error(f"[RTSP] Erreur resize: {e}")
            except Exception as e:
                LOG.error(f"[RTSP] Conversion numpy échouée: {e}")
                continue

            # Metadata avec pose acquise depuis NatNet
            current_ts = time.time()
            
            # Acquisition de la pose complète avec métadonnées
            pose = Pose(matrix=np.eye(4, dtype=np.float32), valid=False)  # pose par défaut
            if natnet_pose_source is not None:
                try:
                    # Utiliser la méthode complète avec métadonnées (ID, position, rotation)
                    pose = natnet_pose_source.get_latest_pose_complete(max_age_s=0.02)
                    
                    if not pose.valid:
                        # LOG.debug(f"[NatNet] Pose invalide ou trop ancienne pour frame {frame_id}")
                        pass
                    else:
                        # Log occasionnel des stats de synchronisation
                        if frame_id % 100 == 0:
                            stats = natnet_pose_source.get_sync_stats()
                            # LOG.info(f"[NatNet] Sync stats: {stats['valid_count']}/{stats['count']} poses, "
                                #    f"{stats['frequency_hz']:.1f}Hz")
                except Exception as e:
                    LOG.warning(f"[NatNet] Erreur lors de l'acquisition de la pose: {e}")
                    pose = Pose(matrix=np.eye(4, dtype=np.float32), valid=False)
            
            meta = FrameMeta(
                frame_id=frame_id,
                ts=current_ts,
                pose=pose,
                device_name="RTSPStream",
            )
            rf = RawFrame(image=img, meta=meta)
            # print(f"[RTSP] Frame reçue ID={frame_id} shape={img.shape}")

            # Enqueue
            try:
                mailbox.append(rf)
            except Exception as e:
                LOG.warning(f"[RTSP] mailbox.append() failed: {e}")
                continue

            if rx_ready_event:
                try:
                    rx_ready_event.set()
                except Exception:
                    LOG.exception("rx_ready_event.set() failed")

            if stats_cb:
                try:
                    stats_cb(
                        frame_id=frame_id,
                        bytes_count=img.nbytes,
                        ts=time.time()
                    )
                except Exception:
                    LOG.exception("stats_cb() failed")

            frame_id += 1
            # ----------------------------------------------------------------------
            # PRINT FPS MOYEN (seul print autorisé)
            # # ----------------------------------------------------------------------
            # elapsed = time.time() - t_start
            # fps = frame_id / elapsed if elapsed > 0 else 0.0
            # print(f"\n🎯 RTSP RX terminé — {frame_id} frames reçues, FPS moyen = {fps:.2f}\n")
            continue

    # ----------------------------------------------------------------------
    # Fin du thread
    # ----------------------------------------------------------------------
    LOG.info("[RX] Arrêt du thread RX")
    
    # Arrêter le NatNetPoseSource
    if natnet_pose_source is not None:
        try:
            natnet_pose_source.stop()
            LOG.info("[NatNet] Pose source arrêté")
        except Exception as e:
            LOG.error(f"[NatNet] Erreur lors de l'arrêt du pose source: {e}")

    if event_cb:
        try:
            event_cb("rx_disconnect", {"host": host, "port": port})
        except Exception:
            LOG.exception("event_cb a échoué lors de rx_disconnect")
