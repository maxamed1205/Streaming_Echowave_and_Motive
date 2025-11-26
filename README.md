# Streaming Echowave and Motive

Système de streaming en temps réel combinant:
- **Images échographiques** via flux RTSP 
- **Positions 3D** via OptiTrack NatNet
- **Transmission** vers 3D Slicer via OpenIGTLink

## Architecture

`
RTSP Stream  Image Processing  OpenIGTLink  3D Slicer
                                   
NatNet  Position Tracking 
`

## Fonctionnalités

 Réception flux RTSP (1920x1080  640x360 grayscale)  
 Tracking OptiTrack (rigid body ID=5)  
 Synchronisation image-position  
 Streaming OpenIGTLink vers Slicer  
 Transformations géométriques optimisées  

## Utilisation

`ash
python simple_streamer.py
`

Puis connecter 3D Slicer au port **18944** via le module **OpenIGTLink IF**.

## Configuration

- **RTSP URL**: tsp://localhost:8554/live/obs
- **NatNet**: 239.255.42.99:1511 (rigid body ID=5)
- **OpenIGTLink**: Port 18944
- **Devices**: Image + ProbeToTracker

## Dépendances

- PyAV (RTSP)
- OpenCV (traitement image) 
- NumPy (calculs matriciels)
- NatNet SDK (OptiTrack)
