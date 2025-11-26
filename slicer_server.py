# -*- coding: utf-8 -*-
"""
Thread TX amélioré : serveur OpenIGTLink simple pour 3D Slicer.
- Crée un serveur TCP simple qui attend les connexions de 3D Slicer
- Prépare les images/masks dans le thread TX principal
- Envoi direct via socket TCP avec build_igtl_image()
"""

from typing import Optional, Callable, Any
import time
import logging
import numpy as np
import cv2
import threading
import socket
from queue import Queue, Full, Empty
import os

# 🚀 OPTIMISATION 3.1B: Import torch pour GPU-aware detection
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    torch = None

from service.igtl_fast import build_igtl_image, build_igtl_transform, build_igtl_image_from_gpu
from service.SimpleIGTLServer import SimpleIGTLServer
from core.types import FrameMeta

LOG = logging.getLogger("igt.slicer_server")

# Flag global pour sauvegarder une seule fois
_DEBUG_SAVED = False
_DEBUG_LOCK = threading.Lock()


def run_slicer_server(outbox, stop_event, port,
                      stats_cb: Optional[Callable] = None,
                      event_cb: Optional[Callable] = None,
                      tx_ready: Optional[Any] = None,
                      gateway_stats: Optional[Any] = None,
                      server: Optional[Any] = None):
    """Thread TX principal : serveur OpenIGTLink simple pour 3D Slicer."""
    
    # Créer le serveur OpenIGTLink simple
    # igtl_server = SimpleIGTLServer(port, stop_event)
    igtl_server = server if isinstance(server, SimpleIGTLServer) else SimpleIGTLServer(port, stop_event)
    # File d'envoi interne
    send_queue: Queue[bytes] = Queue(maxsize=8)

    # ----------------------------------------------------------------------
    # Thread serveur réseau
    # ----------------------------------------------------------------------
    def server_worker():
        """Thread serveur qui écoute les connexions."""
        if not igtl_server.start_server():
            LOG.error("[IGTL-SERVER] Impossible de démarrer le serveur")
            return
        
        try:
            igtl_server.accept_connections()
        except Exception as e:
            LOG.error(f"[IGTL-SERVER] Erreur serveur: {e}")
        finally:
            igtl_server.stop_server()
            LOG.info("[IGTL-SERVER] Serveur arrêté")

    # ----------------------------------------------------------------------
    # Sous-thread d'envoi des paquets
    # ----------------------------------------------------------------------
    def send_worker():
        """Sous-thread chargé d'envoyer les paquets OpenIGTLink."""
        # LOG.info("[TX-SEND] Thread started")

        while not stop_event.is_set():
            try:
                packet = send_queue.get(timeout=0.05)
            except Empty:
                continue

            if packet is None:
                continue

            try:
                if igtl_server.client_connected:
                    t0 = time.time()
                    success = igtl_server.send_packet(packet)
                    if success:
                        dt = (time.time() - t0) * 1000.0
                        # LOG.info(f"[TX-SEND] Sent {len(packet)} bytes in {dt:.2f} ms")
                        # Petit délai après envoi d'un gros volume pour laisser Slicer respirer
                        if len(packet) > 1000000:  # > 1 MB
                            time.sleep(0.01)  # 10ms
                else:
                    # Pas de client connecté, ignorer
                    pass
            except Exception as e:
                LOG.warning(f"[TX-SEND] sendall failed: {e}")
            finally:
                send_queue.task_done()

        # LOG.info("[TX-SEND] Thread stopped")

    # Démarrage des threads
    server_thread = threading.Thread(target=server_worker, name="IGTL-SERVER", daemon=True)
    server_thread.start()
    
    send_thread = threading.Thread(target=send_worker, name="IGT-TX-SEND", daemon=True)
    send_thread.start()

    # Notifier le démarrage
    if event_cb:
        try:
            event_cb("tx_server_started", {"port": port})
        except Exception:
            LOG.exception("event_cb failed on start")

    # ----------------------------------------------------------------------
    # Boucle principale
    # ----------------------------------------------------------------------
    while not stop_event.is_set():
        try:
            # Attente de disponibilité
            if tx_ready is not None:
                if not tx_ready.wait(timeout=0.05):
                    continue
                tx_ready.clear()
                if stop_event.is_set():
                    break
            elif not outbox:
                time.sleep(0.001)
                continue

            # Lire un résultat
            try:
                result = outbox.popleft()
            except Exception:
                continue
            if result is None:
                continue

            mask = getattr(result, "mask", None)
            meta = getattr(result, "meta", None)
            volume_3d = getattr(result, "volume_3d", None)  # Volume 3D généré par VolumeBuffer
            
            # 🔍 LOGS DÉTAILLÉS POUR TRACER VOLUME 3D
            frame_id = getattr(meta, 'frame_id', '?') if meta else '?'

            t_before_send = time.time()
            # ------------------------------------------------------------
            # Préparation des images
            # ------------------------------------------------------------
            def convert_to_2d_grayscale(arr: np.ndarray) -> np.ndarray:
                a = np.asarray(arr)
                if a.ndim == 4:  # batch
                    a = a[0]
                if a.ndim == 3 and a.shape[0] in (1, 3):
                    a = a.transpose(1, 2, 0)
                if a.ndim == 3 and a.shape[2] == 3:
                    a = (0.299 * a[:, :, 0] + 0.587 * a[:, :, 1] + 0.114 * a[:, :, 2]).astype(np.uint8)
                if a.ndim == 3 and a.shape[2] == 1:
                    a = a[:, :, 0]
                while a.ndim > 2:
                    a = a[0]
                if a.dtype != np.uint8:
                    a = (a * 255.0).astype(np.uint8) if np.issubdtype(a.dtype, np.floating) else a.astype(np.uint8)
                if not a.flags["C_CONTIGUOUS"]:
                    a = np.ascontiguousarray(a)
                return a

            def fix_orientation_for_slicer(img: np.ndarray) -> np.ndarray:
                img = cv2.flip(img, 1)
                img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
                return img

            # Image principale
            try:
                original_image = getattr(result, "image", None)
                if hasattr(original_image, "image"):
                    img_array = original_image.image
                else:
                    img_array = original_image
                    
                img_gray = convert_to_2d_grayscale(img_array)
                img_fixed = fix_orientation_for_slicer(img_gray) # fix_orientation_for_slicer(img_gray)
                
                # IMPORTANT: NE PAS ajouter de dimension supplémentaire !
                # pyigtl attend l'image en 2D ou 3D, pas 4D artificielle
                # Si l'image est 2D, build_igtl_image s'en occupera
                    
            except Exception as e:
                LOG.exception(f"[TX] Image preparation failed: {e}")
                continue


            # ------------------------------------------------------------
            # Construction du message principal
            # ------------------------------------------------------------
            try:
                # Log de la shape de l'image avant transmission IGTLink
                # LOG.info(f"[TX] Frame {frame_id}: Image shape avant transmission = {img_fixed.shape}, dtype = {img_fixed.dtype}")
                
                # 🚀 OPTIMISATION 3.1B: GPU-aware transmission pour images
                packet = build_igtl_image_from_gpu(
                    img_fixed,
                    device_name=getattr(meta, "device_name", "Image"),
                    spacing=getattr(meta, "spacing", (0.3, 0.3, 1.0)),
                    world_coordinate_system="ras",
                    crc_enable=True,  # Activer le CRC pour plus de compatibilité
                )

                # Vider la queue et ajouter le nouveau paquet
                while not send_queue.empty():
                    try:
                        send_queue.get_nowait()
                    except Empty:
                        break
                send_queue.put_nowait(packet)

                # LOG.info(
                #     f"[TX] enqueue ID={getattr(meta, 'frame_id', '?')} "
                #     f"| img_shape={img_fixed.shape} | outbox=({len(outbox)}/16) "
                #     f"| client_connected={igtl_server.client_connected}"
                # )

            except Full:
                LOG.warning("[TX] send_queue pleine – impossible d'insérer le dernier message")
            except Exception:
                LOG.exception("[TX] build_igtl_image failed")


            # ------------------------------------------------------------
            # Envoi de la transformation (pose) si disponible
            # ------------------------------------------------------------
            pose = getattr(meta, "pose", None)
            
            # 🔍 LOG POSITION SLICER_SERVER - TRAITEMENT FINAL
            # LOG.info(f"[SLICER_SERVER_POSE] Frame {frame_id}, pose object: {type(pose)}")
            # if pose is not None:
            #     LOG.info(f"[SLICER_SERVER_POSE] Frame {frame_id}, pose.valid: {getattr(pose, 'valid', 'NO_VALID_ATTR')}")
            
            if pose is not None and hasattr(pose, "valid") and pose.valid:
                try:
                    transform_matrix = getattr(pose, "matrix", None)
                    if transform_matrix is not None:
                        # 🔍 LOG POSITION SLICER_SERVER - VALEURS FINALES
                        # LOG.info(f"[SLICER_SERVER_POSE] Frame {frame_id}, matrix shape: {transform_matrix.shape}")
                        # LOG.info(f"[SLICER_SERVER_POSE] Frame {frame_id}, Translation TO SLICER: [{transform_matrix[0,3]:.3f}, {transform_matrix[1,3]:.3f}, {transform_matrix[2,3]:.3f}]")
                        # LOG.info(f"[SLICER_SERVER_POSE] Frame {frame_id}, Full matrix TO SLICER:\n{transform_matrix}")
                        
                        packet_transform = build_igtl_transform(
                            matrix=transform_matrix,
                            device_name="ProbeToTracker",
                            crc_enable=True,
                        )
                        send_queue.put_nowait(packet_transform)
                        # LOG.info(f"[TX] Transform envoyée pour frame {frame_id}")
                    else:
                        LOG.warning(f"[SLICER_SERVER_POSE] Frame {frame_id}, Pose présente mais matrice manquante!")
                except Full:
                    LOG.warning("[TX] send_queue pleine – transformation ignorée")
                except Exception as e:
                    LOG.exception(f"[TX] Transform send failed: {e}")
            else:
                # LOG.warning(f"[SLICER_SERVER_POSE] Frame {frame_id}, Pas de pose valide!")
                pass

            # ------------------------------------------------------------
            # Mesure de latence TX
            # ------------------------------------------------------------
            t_after_send = time.time()
            try:
                meta.extras["tx_emit_start_time"] = t_before_send
                tx_enqueue_time = meta.extras.get("tx_enqueue_time_to_outbox")
                meta.extras["time_tx_total_latency_ms"] = (
                    (t_after_send - tx_enqueue_time) * 1000.0
                    if tx_enqueue_time else (t_after_send - t_before_send) * 1000.0
                )
            except Exception:
                LOG.exception("Failed to inject TX timings into meta.extras")

        except Exception:
            LOG.exception("Exception in run_slicer_server loop")

    # ----------------------------------------------------------------------
    # Cleanup
    # ----------------------------------------------------------------------
    try:
        igtl_server.stop_server()
    except Exception:
        pass

    if event_cb:
        try:
            event_cb("tx_stopped", {"port": port})
        except Exception:
            LOG.exception("event_cb failed on stop")

    LOG.info("[TX] run_slicer_server stopped")