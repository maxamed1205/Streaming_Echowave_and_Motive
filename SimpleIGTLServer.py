
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import socket
import time
import threading
import logging
import sys
import os

LOG = logging.getLogger("igt.simple_server")
class SimpleIGTLServer:
    """Serveur OpenIGTLink simple avec socket TCP."""
    
    def __init__(self, port, stop_event):
        self.port = port
        self.stop_event = stop_event
        self.client_socket = None
        self.client_connected = False
        self.server_socket = None
        
    def start_server(self):
        """Démarre le serveur TCP."""
        try:
            self.server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self.server_socket.bind(('0.0.0.0', self.port))
            self.server_socket.listen(1)
            self.server_socket.settimeout(1.0)  # Timeout non-bloquant
            LOG.info(f"[IGTL-SERVER] Serveur TCP démarré sur le port {self.port}")
            return True
        except Exception as e:
            LOG.error(f"[IGTL-SERVER] Erreur démarrage serveur: {e}")
            return False
    
    def accept_connections(self):
        """Accepte les connexions en boucle."""
        LOG.info("[IGTL-SERVER] Début de accept_connections()")
        while not self.stop_event.is_set():
            try:
                if self.server_socket:
                    LOG.debug("[IGTL-SERVER] En attente de connexion...")
                    client_sock, client_addr = self.server_socket.accept()
                    LOG.info(f"[IGTL-SERVER] Client connecté: {client_addr}")
                    
                    # Fermer la connexion précédente si elle existe
                    if self.client_socket:
                        try:
                            self.client_socket.close()
                        except:
                            pass
                    
                    self.client_socket = client_sock
                    self.client_connected = True
                    
                    # Configurer le socket client
                    self.client_socket.settimeout(0.01)  # Timeout court comme pyigtl
                    
                    # Rester connecté avec ce client jusqu'à déconnexion
                    self.handle_client_connection()
                    
            except socket.timeout:
                # Timeout normal, continuer la boucle
                continue
            except Exception as e:
                if not self.stop_event.is_set():
                    LOG.warning(f"[IGTL-SERVER] Erreur accept: {e}")
                break
        LOG.info("[IGTL-SERVER] Fin de accept_connections()")
    
    def handle_client_connection(self):
        """Gère une connexion client active (similaire à TCPRequestHandler.handle de pyigtl)."""
        LOG.info("[IGTL-SERVER] Gestion de la connexion client active")
        
        try:
            while not self.stop_event.is_set() and self.client_connected:
                # Vérifier si la connexion est toujours active
                try:
                    # Test de connexion - essaie de recevoir des données sans bloquer
                    self.client_socket.settimeout(0.01)
                    data = self.client_socket.recv(1, socket.MSG_PEEK)
                    if not data:
                        # Connexion fermée par le client
                        LOG.info("[IGTL-SERVER] Client déconnecté")
                        break
                except socket.timeout:
                    # Pas de données reçues, c'est normal
                    pass
                except Exception as e:
                    LOG.info(f"[IGTL-SERVER] Connexion client perdue: {e}")
                    break
                
                # Petite pause pour éviter une boucle trop agressive
                time.sleep(0.01)
                
        except Exception as e:
            LOG.warning(f"[IGTL-SERVER] Erreur gestion client: {e}")
        finally:
            # Nettoyer la connexion
            self.client_connected = False
            if self.client_socket:
                try:
                    self.client_socket.close()
                except:
                    pass
                self.client_socket = None
            LOG.info("[IGTL-SERVER] Connexion client fermée")
    
    def send_packet(self, packet_bytes):
        """Envoie un paquet OpenIGTLink au client connecté."""
        if self.client_socket and self.client_connected:
            try:
                self.client_socket.sendall(packet_bytes)
                return True
            except Exception as e:
                LOG.warning(f"[IGTL-SERVER] Erreur envoi: {e}")
                self.client_connected = False
                try:
                    self.client_socket.close()
                except:
                    pass
                self.client_socket = None
        return False
    
    def stop_server(self):
        """Arrête le serveur."""
        try:
            if self.client_socket:
                self.client_socket.close()
            if self.server_socket:
                self.server_socket.close()
        except:
            pass
