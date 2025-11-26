# -*- coding: utf-8 -*-
"""
Test Client pour OpenIGTLink
Se connecte à simple_streamer.py et vérifie la réception des paquets.
"""

import socket
import struct
import time

HOST = '127.0.0.1'
PORT = 18944

def run_test_client():
    print(f"Tentative de connexion à {HOST}:{PORT}...")
    
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.connect((HOST, PORT))
        print("✅ Connecté au serveur!")
    except ConnectionRefusedError:
        print("❌ Impossible de se connecter. Vérifiez que simple_streamer.py est lancé.")
        return

    try:
        count_images = 0
        count_transforms = 0
        start_time = time.time()
        
        while True:
            # 1. Lire le Header (58 bytes)
            header_data = b''
            while len(header_data) < 58:
                chunk = sock.recv(58 - len(header_data))
                if not chunk:
                    print("Serveur déconnecté.")
                    return
                header_data += chunk
            
            # 2. Parser le Header
            # Version(H), Type(12s), Device(20s), Time(II), BodySize(Q), CRC(Q)
            version = struct.unpack(">H", header_data[0:2])[0]
            msg_type = header_data[2:14].decode('ascii').strip('\x00')
            device_name = header_data[14:34].decode('ascii').strip('\x00')
            body_size = struct.unpack(">Q", header_data[42:50])[0]
            
            # 3. Lire le Body (pour vider le buffer)
            body_data = b''
            while len(body_data) < body_size:
                chunk = sock.recv(body_size - len(body_data))
                if not chunk:
                    break
                body_data += chunk
                
            # 4. Stats
            if msg_type == "IMAGE":
                count_images += 1
                # On pourrait vérifier la taille de l'image ici
            elif msg_type == "TRANSFORM":
                count_transforms += 1
                # On pourrait afficher la matrice ici
            
            elapsed = time.time() - start_time
            if elapsed > 1.0:
                print(f"Flux reçu: {count_images} Images/s, {count_transforms} Transforms/s | Dernier type: {msg_type} ({device_name})")
                count_images = 0
                count_transforms = 0
                start_time = time.time()

    except KeyboardInterrupt:
        print("Arrêt du test.")
    finally:
        sock.close()

if __name__ == "__main__":
    run_test_client()
