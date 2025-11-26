# -*- coding: utf-8 -*-
"""
Simple Streamer: Images (RTSP) + Positions (NatNet) -> OpenIGTLink (Slicer)

Ce script remplace l'ancienne pipeline complexe. Il est autonome.
"""

import time
import threading
import logging
import numpy as np
import cv2
import av  # PyAV pour lecture RTSP rapide
from queue import Queue, Empty, Full
from typing import Optional, Tuple

# Import des services existants (fournis)
from SimpleIGTLServer import SimpleIGTLServer
from igtl_fast import build_igtl_image, build_igtl_transform
from natnet_pose_source import NatNetPoseSource

# Configuration du Logging
logging.basicConfig(
    level=logging.DEBUG,  # Niveau DEBUG pour plus de détails
    format="%(asctime)s [%(levelname)s] [%(name)s] %(message)s",
    datefmt="%H:%M:%S"
)
LOG = logging.getLogger("SimpleStreamer")

# ============================================================================
# CONFIGURATION
# ============================================================================
class Config:
    # --- RTSP (Images) ---
    RTSP_URL = "rtsp://localhost:8554/live/obs"  # URL du flux vidéo
    
    # Crop (0 = désactivé)
    RTSP_CROP_X = 0
    RTSP_CROP_Y = 0
    RTSP_CROP_WIDTH = 0
    RTSP_CROP_HEIGHT = 0
    
    # Resize (0 = désactivé)
    RTSP_RESIZE_WIDTH = 640  # Réduire à 640x360 pour Slicer
    RTSP_RESIZE_HEIGHT = 360
    
    # --- NatNet (Positions) ---
    NATNET_ENABLED = True
    NATNET_MULTICAST = "239.255.42.99"
    NATNET_PORT = 1511
    NATNET_BODY_ID = 5  # ID spécifique détecté dans le parser UDP
    
    # --- OpenIGTLink (Sortie vers Slicer) ---
    IGTL_PORT = 18944
    IGTL_IMAGE_DEVICE = "Image"
    IGTL_TRANSFORM_DEVICE = "ProbeToTracker"


# ============================================================================
# MAIN STREAMER
# ============================================================================
def main():
    stop_event = threading.Event()
    
    # Compteurs pour debug
    frame_count = 0
    last_log_time = time.time()
    
    # 1. Démarrer Source Positions (NatNet)
    natnet = None
    if Config.NATNET_ENABLED:
        try:
            LOG.info(f"Démarrage NatNet: ID={Config.NATNET_BODY_ID}, Multicast={Config.NATNET_MULTICAST}:{Config.NATNET_PORT}")
            natnet = NatNetPoseSource(
                rigid_body_id=Config.NATNET_BODY_ID,
                multicast_group=Config.NATNET_MULTICAST,
                port=Config.NATNET_PORT
            )
            natnet.start()
            LOG.info("NatNet démarré avec succès.")
            
            # Test de réception après quelques secondes
            time.sleep(2.0)
            test_pose, test_valid = natnet.get_latest_pose_matrix(max_age_s=5.0)
            LOG.info(f"Test NatNet: Pose reçue={test_valid}, Shape={test_pose.shape}")
            if test_valid:
                LOG.info(f"Première pose reçue:\n{test_pose}")
        except Exception as e:
            LOG.error(f"Impossible de démarrer NatNet: {e}")

    # 2. Démarrer Serveur OpenIGTLink
    server = SimpleIGTLServer(Config.IGTL_PORT, stop_event)
    if not server.start_server():
        LOG.error("Impossible de démarrer le serveur IGTLink.")
        if natnet: natnet.stop()
        return

    # Thread pour accepter les connexions clients (Slicer)
    accept_thread = threading.Thread(target=server.accept_connections, daemon=True)
    accept_thread.start()
    
    LOG.info(f"Serveur prêt sur le port {Config.IGTL_PORT}. En attente de Slicer...")

    # 3. Boucle Principale (Lecture RTSP Synchrone comme plus_client.py)
    rtsp_container = None
    rtsp_stream = None
    
    def open_rtsp():
        nonlocal rtsp_container, rtsp_stream
        try:
            if rtsp_container:
                try: rtsp_container.close()
                except: pass
            
            LOG.info(f"Connexion RTSP: {Config.RTSP_URL}...")
            rtsp_container = av.open(
                Config.RTSP_URL,
                options={"rtsp_transport": "tcp", "fflags": "nobuffer", "timeout": "5000000"}
            )
            rtsp_stream = next(s for s in rtsp_container.streams if s.type == "video")
            rtsp_stream.thread_type = "AUTO"
            LOG.info(f"RTSP Connecté: {rtsp_stream.codec_context.width}x{rtsp_stream.codec_context.height}")
            LOG.info(f"RTSP Format: {rtsp_stream.codec_context.format}, FPS: {rtsp_stream.average_rate}")
            return True
        except Exception as e:
            LOG.error(f"Erreur connexion RTSP: {e}")
            rtsp_container = None
            rtsp_stream = None
            return False

    # Première connexion
    if not open_rtsp():
        time.sleep(1.0)

    try:
        while not stop_event.is_set():
            # A. Reconnexion si nécessaire
            if rtsp_container is None or rtsp_stream is None:
                if not open_rtsp():
                    time.sleep(0.5)
                    continue

            # B. Lecture bloquante du prochain paquet (comme plus_client.py)
            frame = None
            try:
                for packet in rtsp_container.demux(rtsp_stream):
                    frames = packet.decode()
                    if frames:
                        frame = frames[0]
                        break # On a trouvé une frame, on sort du demux pour la traiter
            except Exception as e:
                LOG.warning(f"Erreur lecture flux: {e}")
                rtsp_container = None # Force reconnexion
                continue
            
            if frame is None:
                # Pas de frame (fin de stream ou timeout), on boucle
                LOG.debug("Aucune frame reçue du flux RTSP")
                continue

            # C. Traitement Image (Crop -> Resize -> Numpy)
            try:
                frame_count += 1
                img = frame.to_ndarray(format="rgb24")
                
                # Log périodique des statistiques
                current_time = time.time()
                if current_time - last_log_time >= 5.0:  # Log toutes les 5 secondes
                    fps = frame_count / (current_time - last_log_time + 5.0)
                    LOG.info(f"[STATS] Frames reçues: {frame_count}, FPS: {fps:.2f}")
                    LOG.info(f"[IMAGE-RAW] Shape: {img.shape}, Type: {img.dtype}, Min: {img.min()}, Max: {img.max()}")
                    last_log_time = current_time
                    frame_count = 0
                
                # --- CROP (comme plus_client.py) ---
                if Config.RTSP_CROP_WIDTH > 0 and Config.RTSP_CROP_HEIGHT > 0:
                    x1 = Config.RTSP_CROP_X
                    y1 = Config.RTSP_CROP_Y
                    x2 = x1 + Config.RTSP_CROP_WIDTH
                    y2 = y1 + Config.RTSP_CROP_HEIGHT
                    img_before_crop = img.shape
                    img = img[y1:y2, x1:x2]
                    LOG.debug(f"[CROP] {img_before_crop} -> {img.shape} (x1={x1}, y1={y1}, x2={x2}, y2={y2})")
                
                # --- RESIZE (comme plus_client.py) ---
                if Config.RTSP_RESIZE_WIDTH > 0 and Config.RTSP_RESIZE_HEIGHT > 0:
                    img_before_resize = img.shape
                    img = cv2.resize(img, (Config.RTSP_RESIZE_WIDTH, Config.RTSP_RESIZE_HEIGHT), interpolation=cv2.INTER_AREA)
                    LOG.debug(f"[RESIZE] {img_before_resize} -> {img.shape}")
                    
            except Exception as e:
                LOG.error(f"Erreur traitement image: {e}")
                continue

            # Timestamp actuel
            ts = time.time()
            
            # D. Récupérer Position Synchronisée (si dispo)
            pose_matrix = None
            if natnet:
                # Test de réception basique d'abord
                latest_pose, latest_valid = natnet.get_latest_pose_matrix(max_age_s=0.5)
                LOG.debug(f"[NATNET] Latest pose valid: {latest_valid}, shape: {latest_pose.shape}")
                
                # On cherche une pose proche du timestamp de l'image
                pose_matrix, valid = natnet.get_synchronized_pose_matrix(
                    target_timestamp=ts,
                    strategy="linear",
                    max_age_s=0.1
                )
                LOG.debug(f"[NATNET] Synchronized pose valid: {valid}, timestamp: {ts}")
                if not valid:
                    pose_matrix = None
                else:
                    LOG.debug(f"[NATNET] Pose matrix:\n{pose_matrix}")
            
            # E. Envoyer à Slicer (si connecté)
            if server.client_connected:
                
                # Préparation finale pour Slicer (Flip/Rotate + Conversion Gris)
                # Note: plus_client.py ne le faisait pas, mais slicer_server.py OUI.
                # On garde cette étape car c'est souvent requis pour que l'image soit à l'endroit dans Slicer.
                img_before_flip = img.shape
                img_slicer = cv2.flip(img, 1) 
                img_slicer = cv2.rotate(img_slicer, cv2.ROTATE_90_CLOCKWISE)
                
                # Conversion en niveaux de gris pour image échographique
                img_slicer_gray = cv2.cvtColor(img_slicer, cv2.COLOR_RGB2GRAY)
                LOG.debug(f"[TRANSFORM] {img_before_flip} -> flip -> rotate -> {img_slicer.shape} -> gray -> {img_slicer_gray.shape}")
                
                try:
                    # Construire paquet IMAGE (en niveaux de gris) - Paramètres compatibles slicer_server.py
                    LOG.debug(f"[IGTL-BUILD] Création paquet IMAGE: shape={img_slicer_gray.shape}, device={Config.IGTL_IMAGE_DEVICE}")
                    packet_img = build_igtl_image(
                        image=img_slicer_gray,
                        device_name=Config.IGTL_IMAGE_DEVICE,
                        spacing=(0.3, 0.3, 1.0),  # Même espacement que slicer_server.py
                        world_coordinate_system="ras",  # Système RAS pour Slicer (au lieu de "lps")
                        crc_enable=True  # Activer CRC pour compatibilité
                    )
                    success_img = server.send_packet(packet_img)
                    LOG.debug(f"[IGTL-SEND] IMAGE envoyé: {success_img}, taille: {len(packet_img)} bytes")
                    
                    # Construire paquet TRANSFORM (si pose valide)
                    if pose_matrix is not None:
                        LOG.info(f"[TRANSFORM-DEBUG] Matrice avant envoi à Slicer:\n{pose_matrix}")
                        LOG.info(f"[TRANSFORM-DEBUG] Translation: [{pose_matrix[0,3]:.3f}, {pose_matrix[1,3]:.3f}, {pose_matrix[2,3]:.3f}]")
                        
                        LOG.debug(f"[IGTL-BUILD] Création paquet TRANSFORM: device={Config.IGTL_TRANSFORM_DEVICE}")
                        packet_pose = build_igtl_transform(
                            matrix=pose_matrix,
                            device_name=Config.IGTL_TRANSFORM_DEVICE,
                            crc_enable=True  # Activer CRC comme dans slicer_server.py
                        )
                        success_pose = server.send_packet(packet_pose)
                        LOG.debug(f"[IGTL-SEND] TRANSFORM envoyé: {success_pose}, taille: {len(packet_pose)} bytes")
                    else:
                        LOG.debug("[POSE] Aucune pose valide disponible")
                        
                except Exception as e:
                    LOG.error(f"Erreur envoi paquet: {e}", exc_info=True)
            else:
                LOG.debug("[IGTL] Aucun client Slicer connecté")
            
            # Pas de sleep ici car demux() est bloquant et cadence la boucle sur le FPS de la caméra
                
    except KeyboardInterrupt:
        LOG.info("Arrêt demandé...")
    finally:
        stop_event.set()
        if rtsp_container:
            try: rtsp_container.close()
            except: pass
        if natnet: natnet.stop()
        server.stop_server()
        LOG.info("Terminé.")

if __name__ == "__main__":
    main()
